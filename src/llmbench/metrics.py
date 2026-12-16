"""Scrape vLLM's Prometheus /metrics while a benchmark runs.

Metric names changed across vLLM versions (gpu_cache_usage_perc -> kv_cache_usage_perc); both are read.
Series with several label sets (e.g. one per engine) are summed.
"""

from __future__ import annotations

import asyncio
import time

import httpx

GAUGES = {
    "vllm:num_requests_running": "running",
    "vllm:num_requests_waiting": "waiting",
    "vllm:kv_cache_usage_perc": "kv_usage",
    "vllm:gpu_cache_usage_perc": "kv_usage",
}
COUNTERS = {
    "vllm:num_preemptions_total": "preemptions",
    "vllm:prefix_cache_hits_total": "prefix_hits",
    "vllm:prefix_cache_queries_total": "prefix_queries",
    "vllm:prompt_tokens_total": "prompt_tokens",
    "vllm:generation_tokens_total": "generation_tokens",
}
FIELDS = ["running", "waiting", "kv_usage", "preemptions", "prefix_hits", "prefix_queries",
          "prompt_tokens", "generation_tokens"]


def parse_prometheus(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        key = GAUGES.get(name) or COUNTERS.get(name)
        if key is None:
            continue
        try:
            value = float(line.rsplit(" ", 1)[1])
        except (IndexError, ValueError):
            continue
        out[key] = out.get(key, 0.0) + value
    return out


class ServerSampler:
    """Polls /metrics every `interval` seconds in the benchmark's event loop."""

    def __init__(self, client: httpx.AsyncClient, base_url: str, interval: float = 1.0):
        self.client, self.base_url, self.interval = client, base_url, interval
        self.samples: list[tuple[float, dict[str, float]]] = []
        self._task: asyncio.Task | None = None

    async def _run(self) -> None:
        while True:
            try:
                r = await self.client.get(f"{self.base_url}/metrics", timeout=5)
                self.samples.append((time.perf_counter(), parse_prometheus(r.text)))
            except Exception:  # noqa: BLE001 - a missed sample is not fatal
                pass
            await asyncio.sleep(self.interval)

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        try:  # one final sample so counter deltas cover the whole run
            r = await self.client.get(f"{self.base_url}/metrics", timeout=5)
            self.samples.append((time.perf_counter(), parse_prometheus(r.text)))
        except Exception:  # noqa: BLE001
            pass
