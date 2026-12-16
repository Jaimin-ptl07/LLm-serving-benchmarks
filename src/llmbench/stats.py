"""Turn raw request results and sampled time series into one flat summary per benchmark point."""

from __future__ import annotations

import statistics

from .client import RequestResult


def pct(xs: list[float], p: float) -> float | None:
    """Percentile with linear interpolation (numpy's default)."""
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _dist(prefix: str, xs: list[float], scale: float = 1000.0) -> dict:
    unit = "ms" if scale == 1000.0 else "s"
    out = {f"{prefix}_mean_{unit}": statistics.fmean(xs) * scale if xs else None}
    for p in (50, 90, 99):
        v = pct(xs, p)
        out[f"{prefix}_p{p}_{unit}"] = None if v is None else v * scale
    return out


def latency_stats(ok: list[RequestResult]) -> dict:
    out = {}
    out.update(_dist("ttft", [r.ttft for r in ok if r.ttft is not None]))
    out.update(_dist("tpot", [r.tpot for r in ok if r.tpot is not None]))
    out.update(_dist("itl", [x for r in ok for x in r.itls]))
    out.update(_dist("e2e", [r.e2e for r in ok], scale=1.0))
    return out


def summarize_requests(results: list[RequestResult], warmup: int, slo: dict | None = None) -> tuple[dict, tuple]:
    """Stats over requests issued after the first `warmup`. Returns (summary, (t_start, t_end))."""
    ordered = sorted(results, key=lambda r: r.idx)
    measured = ordered[warmup:] if len(ordered) > warmup else ordered
    ok = [r for r in measured if r.ok]
    failed = [r for r in measured if not r.ok]
    t0 = min(r.start for r in measured)
    t1 = max(r.end for r in measured)
    dur = max(t1 - t0, 1e-9)
    out_tok = sum(r.output_tokens for r in ok)
    in_tok = sum(r.prompt_tokens for r in ok)
    s: dict = {
        "requests_ok": len(ok),
        "requests_failed": len(failed),
        "first_error": failed[0].error if failed else None,
        "duration_s": dur,
        "request_throughput": len(ok) / dur,
        "output_tok_s": out_tok / dur,
        "input_tok_s": in_tok / dur,
        "total_tok_s": (in_tok + out_tok) / dur,
        "mean_input_len": in_tok / len(ok) if ok else None,
        "mean_output_len": out_tok / len(ok) if ok else None,
    }
    s.update(latency_stats(ok))
    if slo:
        good = [r for r in ok
                if (r.ttft or 0) * 1000 <= slo.get("ttft_ms", float("inf"))
                and (r.tpot or 0) * 1000 <= slo.get("tpot_ms", float("inf"))]
        s["goodput_req_s"] = len(good) / dur
        s["slo_attainment"] = len(good) / len(measured) if measured else None
    by_cls: dict[str, list[RequestResult]] = {}
    for r in ok:
        by_cls.setdefault(r.cls, []).append(r)
    if len(by_cls) > 1:
        s["classes"] = {c: {"requests_ok": len(rs), **latency_stats(rs)} for c, rs in sorted(by_cls.items())}
    return s, (t0, t1)


def _in_window(samples: list[tuple[float, dict]], window: tuple[float, float]) -> list[dict]:
    t0, t1 = window
    return [v for t, v in samples if t0 <= t <= t1]


def summarize_server(samples: list[tuple[float, dict]], window: tuple[float, float]) -> dict:
    inside = _in_window(samples, window)
    out: dict = {}
    for key in ("running", "waiting", "kv_usage"):
        xs = [v[key] for v in inside if key in v]
        if key == "kv_usage":
            xs = [x * 100 for x in xs]  # vLLM reports a 0..1 fraction
        out[f"{key}_mean"] = statistics.fmean(xs) if xs else None
        out[f"{key}_max"] = max(xs) if xs else None
    # counters: delta across the window, using the nearest samples on either side
    t0, t1 = window
    before = [v for t, v in samples if t <= t0] or [v for _, v in samples[:1]]
    after = [v for t, v in samples if t >= t1] or [v for _, v in samples[-1:]]
    if before and after:
        a, b = before[-1], after[0]
        for key in ("preemptions", "prefix_hits", "prefix_queries"):
            if key in a and key in b:
                out[key] = b[key] - a[key]
        if out.get("prefix_queries"):
            out["prefix_hit_rate"] = out.get("prefix_hits", 0) / out["prefix_queries"] * 100
    return out


def summarize_gpu(samples: list[tuple[float, dict]], window: tuple[float, float]) -> dict:
    inside = _in_window(samples, window)
    if not inside:
        return {}
    power = [v["power_w"] for v in inside if v.get("power_w") is not None]
    return {
        "gpu_util_mean": statistics.fmean(v["util"] for v in inside),
        "gpu_mem_used_max_gib": max(v["mem_used_gib"] for v in inside),
        "gpu_mem_total_gib": inside[0]["mem_total_gib"],
        "gpu_power_mean_w": statistics.fmean(power) if power else None,
    }
