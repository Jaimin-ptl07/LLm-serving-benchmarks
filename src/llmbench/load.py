"""Load generators.

closed loop ("concurrency"): exactly N requests in flight; a new one starts when one finishes.
    Answers "what latency and throughput do I get with N concurrent users?"
open loop ("rate"): Poisson arrivals at R requests/s, independent of how fast the server answers.
    Answers "what happens when traffic arrives faster than the server can serve it?" -- queueing shows
    up as exploding TTFT, which a closed loop hides by slowing its own arrivals.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Callable

import httpx

from .client import RequestResult, send
from .workload import BenchRequest


async def closed_loop(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    requests: list[BenchRequest],
    concurrency: int,
    on_done: Callable[[RequestResult], None] | None = None,
) -> list[RequestResult]:
    results: list[RequestResult | None] = [None] * len(requests)
    next_i = 0

    async def worker() -> None:
        nonlocal next_i
        while next_i < len(requests):
            i = next_i
            next_i += 1
            results[i] = await send(client, base_url, model, requests[i])
            if on_done:
                on_done(results[i])

    await asyncio.gather(*(worker() for _ in range(max(1, concurrency))))
    return [r for r in results if r is not None]


async def open_loop(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    requests: list[BenchRequest],
    rate: float,
    seed: int = 0,
    on_done: Callable[[RequestResult], None] | None = None,
) -> list[RequestResult]:
    """rate <= 0 means send everything at once (a burst)."""
    rng = random.Random(seed)
    t0 = time.perf_counter()
    at = 0.0

    async def one(req: BenchRequest) -> RequestResult:
        r = await send(client, base_url, model, req)
        if on_done:
            on_done(r)
        return r

    tasks = []
    for req in requests:
        if rate > 0:
            at += rng.expovariate(rate)
            delay = t0 + at - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
        tasks.append(asyncio.create_task(one(req)))
    return list(await asyncio.gather(*tasks))
