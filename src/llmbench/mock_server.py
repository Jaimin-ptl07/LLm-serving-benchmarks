"""A tiny simulated vLLM server: try the whole pipeline (run -> results -> report) without a GPU.

It is a toy continuous-batching scheduler, not a performance model of any GPU. It does honour the
knobs the experiments sweep, so the *direction* of each effect is visible:

  max_num_seqs            slots for concurrently running sequences
  max_num_batched_tokens  per-step token budget shared by decode tokens and prefill chunks
  enable_chunked_prefill  if false, a prompt is prefilled in one step and must fit in the budget
  gpu_memory_utilization  -> KV-cache capacity in tokens; when full, the newest sequence is preempted
  kv_cache_dtype=fp8      doubles KV capacity
  enable_prefix_caching   16-token blocks of earlier prompts are reused instead of recomputed

Numbers it produces are synthetic. Mock runs are written under results/_mock/ and never mixed with
real results.
"""

from __future__ import annotations

import json
import queue
import threading
import time
import zlib
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BLOCK = 16
MODEL = "mock-model"


@dataclass
class Seq:
    prompt: list[int]
    max_tokens: int
    out: queue.Queue = field(default_factory=queue.Queue)
    prefilled: int = 0
    generated: int = 0
    ctx_target: int = 0  # tokens that must be in KV before decoding (prompt, + output after a preemption)

    def __post_init__(self) -> None:
        self.ctx_target = len(self.prompt)

    @property
    def kv_tokens(self) -> int:
        return self.prefilled + self.generated - (self.ctx_target - len(self.prompt))


class Engine(threading.Thread):
    def __init__(self, flags: dict, time_scale: float = 1.0):
        super().__init__(daemon=True)
        self.max_seqs = int(flags.get("max_num_seqs", 256))
        self.budget = int(flags.get("max_num_batched_tokens", 8192))
        self.chunked = bool(flags.get("enable_chunked_prefill", True))
        self.prefix_caching = bool(flags.get("enable_prefix_caching", True))
        util = float(flags.get("gpu_memory_utilization", 0.9))
        kv = max(4096, int((util - 0.35) * 400_000))
        if str(flags.get("kv_cache_dtype", "auto")).startswith("fp8"):
            kv *= 2
        self.kv_capacity = kv
        self.max_model_len = int(flags.get("max_model_len", 8192))
        self.time_scale = time_scale
        self.waiting: list[Seq] = []
        self.running: list[Seq] = []
        self.blocks: set[int] = set()
        self.lock = threading.Condition()
        self.counters = {"preemptions": 0, "prefix_hits": 0, "prefix_queries": 0,
                         "prompt_tokens": 0, "generation_tokens": 0}
        self.stopped = False
        self.startup_log = (
            f"INFO Model loading took 1.00 GiB memory and 0.1 seconds\n"
            f"INFO Available KV cache memory: {kv * 32 / 1024**2:.2f} GiB\n"
            f"INFO GPU KV cache size: {kv:,} tokens, Maximum concurrency for {self.max_model_len:,} "
            f"tokens per request: {kv / self.max_model_len:.2f}x\n"
        )

    def submit(self, seq: Seq) -> None:
        with self.lock:
            self.waiting.append(seq)
            self.lock.notify()

    def _block_hashes(self, prompt: list[int]) -> list[int]:
        hashes, h = [], 0
        for i in range(0, len(prompt) - BLOCK + 1, BLOCK):
            h = zlib.crc32(bytes(str(prompt[i:i + BLOCK]), "ascii"), h)
            hashes.append(h)
        return hashes

    def _admit(self) -> None:
        used = sum(s.kv_tokens for s in self.running)
        while self.waiting and len(self.running) < self.max_seqs:
            s = self.waiting[0]
            if used + s.ctx_target > self.kv_capacity:
                break
            self.waiting.pop(0)
            if self.prefix_caching:
                hits = 0
                for h in self._block_hashes(s.prompt):
                    if h not in self.blocks:
                        break
                    hits += BLOCK
                hits = min(hits, s.ctx_target - 1)
                s.prefilled = hits
                self.counters["prefix_hits"] += hits
                self.counters["prefix_queries"] += len(s.prompt)
            self.running.append(s)
            used += s.ctx_target

    def step(self) -> bool:
        with self.lock:
            self._admit()
            if not self.running:
                return False
            budget = self.budget
            decode = [s for s in self.running if s.prefilled >= s.ctx_target]
            prefill = [s for s in self.running if s.prefilled < s.ctx_target]
            budget -= len(decode)
            chunks: list[tuple[Seq, int]] = []
            for s in prefill:
                need = s.ctx_target - s.prefilled
                take = min(need, budget) if self.chunked else (need if need <= budget else 0)
                if take > 0:
                    chunks.append((s, take))
                    budget -= take
            n_prefill = sum(t for _, t in chunks)
        # a step costs a fixed overhead plus work proportional to the tokens in it
        step_s = (0.008 + 0.00004 * len(decode) + 0.000015 * n_prefill) * self.time_scale
        time.sleep(step_s)
        with self.lock:
            for s, take in chunks:
                s.prefilled += take
                self.counters["prompt_tokens"] += take
                if self.prefix_caching and s.prefilled >= s.ctx_target:
                    self.blocks.update(self._block_hashes(s.prompt))
            for s in decode:
                s.generated += 1
                self.counters["generation_tokens"] += 1
                s.out.put(("token", s.generated))
                if s.generated >= s.max_tokens:
                    self.running.remove(s)
                    s.out.put(("done", s))
            # KV full: preempt the newest sequence (recompute later), like vLLM's default policy
            while sum(s.kv_tokens for s in self.running) > self.kv_capacity and len(self.running) > 1:
                victim = self.running.pop()
                self.counters["preemptions"] += 1
                victim.ctx_target = len(victim.prompt) + victim.generated  # recompute prompt + output so far
                victim.prefilled = 0
                self.waiting.insert(0, victim)
        return True

    def run(self) -> None:
        while not self.stopped:
            if not self.step():
                with self.lock:
                    self.lock.wait(timeout=0.05)

    def metrics(self) -> str:
        with self.lock:
            used = sum(s.kv_tokens for s in self.running)
            lines = [
                f'vllm:num_requests_running{{model_name="{MODEL}"}} {len(self.running)}',
                f'vllm:num_requests_waiting{{model_name="{MODEL}"}} {len(self.waiting)}',
                f'vllm:kv_cache_usage_perc{{model_name="{MODEL}"}} {used / self.kv_capacity:.4f}',
                f'vllm:num_preemptions_total{{model_name="{MODEL}"}} {self.counters["preemptions"]}',
                f'vllm:prefix_cache_hits_total{{model_name="{MODEL}"}} {self.counters["prefix_hits"]}',
                f'vllm:prefix_cache_queries_total{{model_name="{MODEL}"}} {self.counters["prefix_queries"]}',
                f'vllm:prompt_tokens_total{{model_name="{MODEL}"}} {self.counters["prompt_tokens"]}',
                f'vllm:generation_tokens_total{{model_name="{MODEL}"}} {self.counters["generation_tokens"]}',
            ]
        return "\n".join(lines) + "\n"


def make_handler(engine: Engine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # silence per-request logging
            pass

        def _json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                self._json(200, {})
            elif self.path == "/version":
                self._json(200, {"version": "mock"})
            elif self.path == "/v1/models":
                self._json(200, {"data": [{"id": MODEL, "max_model_len": engine.max_model_len}]})
            elif self.path == "/metrics":
                body = engine.metrics().encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if self.path == "/tokenize":
                ids = [100 + zlib.crc32(w.encode()) % 30000 for w in req.get("prompt", "").split()]
                self._json(200, {"tokens": ids, "count": len(ids), "max_model_len": engine.max_model_len})
                return
            if self.path != "/v1/completions":
                self._json(404, {"error": "not found"})
                return
            prompt = req["prompt"]
            if isinstance(prompt, str):
                prompt = [100 + zlib.crc32(w.encode()) % 30000 for w in prompt.split()]
            max_tokens = int(req.get("max_tokens", 16))
            if len(prompt) + max_tokens > engine.max_model_len:
                self._json(400, {"error": {"message": "prompt + max_tokens exceeds max_model_len"}})
                return
            seq = Seq(prompt, max_tokens)
            engine.submit(seq)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                while True:
                    kind, _ = seq.out.get()
                    if kind == "done":
                        break
                    chunk = {"choices": [{"index": 0, "text": " tok", "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                usage = {"choices": [], "usage": {"prompt_tokens": len(prompt), "completion_tokens": max_tokens}}
                self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


class MockHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 1024

    def __init__(self, addr, engine: Engine):
        self.state = engine
        super().__init__(addr, make_handler(engine))

    def shutdown(self) -> None:
        self.state.stopped = True
        super().shutdown()


def start_in_thread(port: int, flags: dict, time_scale: float = 1.0) -> MockHTTPServer:
    engine = Engine(flags, time_scale)
    engine.start()
    srv = MockHTTPServer(("127.0.0.1", port), engine)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def serve_forever(port: int, flags: dict) -> None:
    srv = start_in_thread(port, flags)
    print(f"mock vLLM listening on http://127.0.0.1:{port} (simulated, not a real model)")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        srv.shutdown()
