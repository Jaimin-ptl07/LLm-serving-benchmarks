"""Streaming OpenAI-compatible client that timestamps every streamed chunk.

Definitions (see docs/methodology.md):
  TTFT  time from sending the request to the first streamed token
  TPOT  (end-to-end latency - TTFT) / (output tokens - 1): mean decode time per token of one request
  ITL   gap between consecutive streamed chunks (vLLM streams one chunk per engine step)
  E2E   time from sending the request to the last byte of the response
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import httpx

from .workload import BenchRequest, synthetic_corpus


@dataclass
class RequestResult:
    idx: int
    cls: str
    input_len: int
    target_output_len: int
    start: float
    end: float = 0.0
    first_token: float | None = None
    chunk_times: list[float] = field(default_factory=list)
    output_tokens: int = 0
    prompt_tokens: int = 0
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.first_token is not None

    @property
    def ttft(self) -> float | None:
        return None if self.first_token is None else self.first_token - self.start

    @property
    def e2e(self) -> float:
        return self.end - self.start

    @property
    def tpot(self) -> float | None:
        if self.first_token is None or self.output_tokens < 2:
            return None
        return (self.end - self.first_token) / (self.output_tokens - 1)

    @property
    def itls(self) -> list[float]:
        t = self.chunk_times
        return [b - a for a, b in zip(t, t[1:], strict=False)]


def make_client(max_connections: int, timeout: float) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        limits=httpx.Limits(max_connections=max_connections + 16, max_keepalive_connections=max_connections + 16),
        timeout=httpx.Timeout(timeout, connect=30.0),
    )


async def send(client: httpx.AsyncClient, base_url: str, model: str, req: BenchRequest) -> RequestResult:
    payload = {
        "model": model,
        "prompt": req.prompt_ids,
        "max_tokens": req.output_len,
        "min_tokens": req.output_len,
        "ignore_eos": True,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    res = RequestResult(req.idx, req.cls, req.input_len, req.output_len, start=time.perf_counter())
    try:
        async with client.stream("POST", f"{base_url}/v1/completions", json=payload) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode(errors="replace")
                res.error = f"HTTP {resp.status_code}: {body[:300]}"
            else:
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    ev = json.loads(data)
                    if ev.get("choices"):
                        now = time.perf_counter()
                        if res.first_token is None:
                            res.first_token = now
                        res.chunk_times.append(now)
                    usage = ev.get("usage")
                    if usage:
                        res.output_tokens = usage.get("completion_tokens", 0)
                        res.prompt_tokens = usage.get("prompt_tokens", 0)
                if res.first_token is None:
                    res.error = "stream ended without tokens"
    except Exception as exc:  # noqa: BLE001 - every failure is recorded, never raised
        res.error = f"{type(exc).__name__}: {exc}"[:300]
    res.end = time.perf_counter()
    if res.ok and res.output_tokens == 0:  # server without usage in stream: count chunks
        res.output_tokens = len(res.chunk_times)
    if res.prompt_tokens == 0:
        res.prompt_tokens = req.input_len
    return res


async def token_pool(client: httpx.AsyncClient, base_url: str, model: str, n_tokens: int) -> list[int]:
    """Tokenize a seeded synthetic corpus with the server's tokenizer until it has n_tokens ids."""
    words = max(1024, int(n_tokens * 0.9))
    while True:
        r = await client.post(
            f"{base_url}/tokenize",
            json={"model": model, "prompt": synthetic_corpus(words), "add_special_tokens": False},
        )
        r.raise_for_status()
        tokens = r.json()["tokens"]
        if len(tokens) >= n_tokens:
            return tokens[:n_tokens]
        words *= 2


async def server_version(client: httpx.AsyncClient, base_url: str) -> str | None:
    try:
        r = await client.get(f"{base_url}/version")
        return r.json().get("version")
    except Exception:  # noqa: BLE001
        return None
