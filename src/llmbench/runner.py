"""Run an experiment: for each server point launch vLLM, then for each workload point and load level
send the seeded workload, sample /metrics and the GPU, and write one result folder per point.

results/<experiment>/<profile>/<tag>/
    run.json                         environment, resolved experiment and profile
    <server point>/server.json       flags, startup figures (KV-cache tokens, weights), vLLM version
    <server point>/server.log        last lines of the vLLM log (managed runtimes only)
    <server point>/<workload>/<load>/summary.json    every metric for this point
                                    /requests.csv    one row per request
                                    /timeline.csv    /metrics and GPU samples over time
"""

from __future__ import annotations

import asyncio
import csv
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import __version__, gpu
from .client import make_client, server_version, token_pool
from .config import REPO_ROOT, Plan, load_slug
from .load import closed_loop, open_loop
from .metrics import FIELDS, ServerSampler
from .server import DockerServer, LocalServer, MockServerHandle, Server, parse_startup_log, serve_command
from .stats import summarize_gpu, summarize_requests, summarize_server
from .workload import build_requests, max_input_len, num_requests


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                             text=True, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True,
                               text=True, timeout=5).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "") if out.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def environment(gpu_index: int) -> dict:
    # Deliberately no hostname, user name or IP: results are meant to be published.
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "llmbench_version": __version__,
        "repo_commit": _git_commit(),
        "python": sys.version.split()[0],
        "os": f"{platform.system()} {platform.release()}",
        "gpu": gpu.info(gpu_index),
    }


def make_server(runtime: str, plan: Plan, flags: dict, opts: dict, point_dir: Path) -> Server:
    env = plan.profile["server"].get("env", {})
    if runtime in ("docker-cuda", "docker-rocm"):
        return DockerServer(runtime, opts.get("image") or plan.profile.get("image", {}).get(runtime), plan.model,
                            flags, opts["port"], opts["gpu"], env)
    if runtime == "local":
        return LocalServer(plan.model, flags, opts["port"], opts["gpu"], point_dir / "vllm.log", env)
    if runtime == "mock":
        return MockServerHandle(flags, opts["port"])
    if runtime == "external":
        if not opts.get("base_url"):
            raise ValueError("--runtime external needs --base-url")
        return Server(opts["base_url"])
    raise ValueError(f"unknown runtime {runtime!r}")


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _request_rows(results, t0: float) -> list[dict]:
    rows = []
    for r in sorted(results, key=lambda x: x.idx):
        itls = r.itls
        rows.append({
            "idx": r.idx, "class": r.cls, "input_len": r.input_len, "output_tokens": r.output_tokens,
            "start_s": round(r.start - t0, 4), "end_s": round(r.end - t0, 4),
            "ttft_ms": None if r.ttft is None else round(r.ttft * 1000, 2),
            "tpot_ms": None if r.tpot is None else round(r.tpot * 1000, 3),
            "itl_max_ms": round(max(itls) * 1000, 2) if itls else None,
            "e2e_s": round(r.e2e, 4), "error": r.error,
        })
    return rows


def _timeline_rows(server_samples, gpu_samples, t0: float) -> list[dict]:
    rows = [{"t_s": round(t - t0, 3), "source": "vllm", **{k: v.get(k) for k in FIELDS}}
            for t, v in server_samples]
    rows += [{"t_s": round(t - t0, 3), "source": "gpu", **v} for t, v in gpu_samples]
    return sorted(rows, key=lambda r: r["t_s"])


async def _run_point(base_url: str, model: str, requests, mode: str, level: float, seed: int, timeout: float,
                     gpu_index: int, gpu_metrics: bool, progress) -> tuple:
    client = make_client(int(level) if mode == "concurrency" else len(requests), timeout)
    sampler = ServerSampler(client, base_url)
    gpu_sampler = gpu.GpuSampler(gpu_index) if gpu_metrics else None
    sampler.start()
    if gpu_sampler:
        gpu_sampler.start()
    t0 = time.perf_counter()
    try:
        if mode == "concurrency":
            results = await closed_loop(client, base_url, model, requests, int(level), progress)
        else:
            results = await open_loop(client, base_url, model, requests, level, seed, progress)
    finally:
        await sampler.stop()
        if gpu_sampler:
            gpu_sampler.stop()
        await client.aclose()
    return results, sampler.samples, (gpu_sampler.samples if gpu_sampler else []), t0


async def _prepare(base_url: str, model: str, pool_tokens: int) -> tuple[list[int], str | None]:
    async with make_client(4, 120) as client:
        return await token_pool(client, base_url, model, pool_tokens), await server_version(client, base_url)


class Progress:
    def __init__(self, total: int):
        self.total, self.done, self.failed, self.t0 = total, 0, 0, time.monotonic()

    def __call__(self, r) -> None:
        self.done += 1
        self.failed += 0 if r.ok else 1
        if self.done % max(1, self.total // 10) == 0 or self.done == self.total:
            print(f"      {self.done}/{self.total} done, {self.failed} failed, "
                  f"{time.monotonic() - self.t0:.0f}s", flush=True)


def run(plan: Plan, runtime: str, opts: dict) -> Path:
    results_root = Path(opts.get("results_dir") or REPO_ROOT / "results")
    if runtime == "mock":
        results_root = results_root / "_mock"
    tag = opts.get("tag") or ("mock" if runtime == "mock" else gpu.gpu_slug(int(opts["gpu"].split(",")[0])))
    run_dir = results_root / plan.experiment_id / plan.profile["name"] / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    gpu_index = int(opts["gpu"].split(",")[0])
    gpu_metrics = opts.get("gpu_metrics", True) and runtime != "mock"

    points = plan.server_points
    if opts.get("point"):
        points = [p for p in points if p.name == opts["point"]]
        if not points:
            raise ValueError(f"no server point {opts['point']!r}; see `llmbench plan`")
    if runtime == "external" and len(points) > 1:
        names = "\n  ".join(p.name for p in plan.server_points)
        raise ValueError("an external server cannot be reconfigured: run one server point at a time with "
                         f"--point (and start vLLM with that point's flags, see `llmbench plan`):\n  {names}")

    model = "mock-model" if runtime == "mock" else plan.model
    (run_dir / "run.json").write_text(json.dumps({
        "experiment_id": plan.experiment_id, "profile": plan.profile["name"], "runtime": runtime, "model": model,
        "environment": environment(gpu_index), "experiment": plan.experiment, "profile_spec": plan.profile,
        "overrides": plan.overrides,
    }, indent=2, default=str), encoding="utf-8")

    seconds = plan.profile.get("startup_timeout_s", 1200)
    for sp in points:
        sp_dir = run_dir / sp.name
        todo = [(wp, lvl) for wp in plan.workload_points for lvl in plan.load_levels
                if opts.get("force") or not (sp_dir / wp.name / load_slug(plan.load_mode, lvl) / "summary.json").exists()]
        if not todo:
            print(f"[skip] {sp.name}: already measured (use --force to redo)")
            continue
        sp_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== server point {sp.name}\n    {' '.join(serve_command(plan.model, sp.flags))}")
        server = make_server(runtime, plan, sp.flags, opts, sp_dir)
        try:
            server.start()
            server.wait_healthy(seconds)
            startup = parse_startup_log(server.logs())
            pool_n = max(32768, 2 * max(max_input_len(wp.spec) for wp in plan.workload_points))
            pool, version = asyncio.run(_prepare(server.base_url, model, pool_n))
            server_info = {
                "point": sp.name, "swept": sp.swept, "flags": sp.flags, "model": plan.model, "runtime": runtime,
                "managed": server.managed, "vllm_version": version, "startup_s": server.startup_s,
                "image": getattr(server, "image", None),
                "image_digest": server.image_digest() if isinstance(server, DockerServer) else None,
                **startup,
            }
            (sp_dir / "server.json").write_text(json.dumps(server_info, indent=2), encoding="utf-8")
            if startup.get("kv_cache_tokens"):
                print(f"    KV cache: {startup['kv_cache_tokens']:,} tokens; vLLM {version}")

            for wp, level in todo:
                spec = wp.spec
                n = num_requests(spec, level)
                warmup = min(int(spec.get("warmup_requests", 0)), n // 4)
                requests = build_requests(spec, pool, n + warmup, sp.flags.get("max_model_len"))
                point_dir = sp_dir / wp.name / load_slug(plan.load_mode, level)
                point_dir.mkdir(parents=True, exist_ok=True)
                print(f"  -> {wp.name} {load_slug(plan.load_mode, level)}: {n} requests (+{warmup} warmup)")
                results, s_samples, g_samples, t0 = asyncio.run(_run_point(
                    server.base_url, model, requests, plan.load_mode, level, int(spec.get("seed", 0)),
                    float(opts.get("timeout", 1800)), gpu_index, gpu_metrics, Progress(len(requests))))
                summary, window = summarize_requests(results, warmup, plan.experiment.get("slo"))
                summary.update(summarize_server(s_samples, window))
                summary.update(summarize_gpu(g_samples, window))
                record = {
                    "experiment_id": plan.experiment_id, "profile": plan.profile["name"], "tag": tag,
                    "model": plan.model, "server_point": sp.name, "workload_point": wp.name,
                    "swept": {**sp.swept, **wp.swept}, "load_mode": plan.load_mode, "load_level": level,
                    "num_requests": n, "warmup_requests": warmup,
                    "server": {k: v for k, v in server_info.items() if k not in ("flags", "swept")},
                    "flags": sp.flags, "workload": spec, "metrics": summary,
                }
                (point_dir / "summary.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
                _write_csv(point_dir / "requests.csv", _request_rows(results, t0))
                _write_csv(point_dir / "timeline.csv", _timeline_rows(s_samples, g_samples, t0))
                m = summary
                print(f"     out {m['output_tok_s']:.0f} tok/s | TTFT p50 {m.get('ttft_p50_ms') or 0:.0f} ms "
                      f"p99 {m.get('ttft_p99_ms') or 0:.0f} ms | TPOT p50 {m.get('tpot_p50_ms') or 0:.1f} ms | "
                      f"ITL p99 {m.get('itl_p99_ms') or 0:.1f} ms | KV max {m.get('kv_usage_max') or 0:.0f}% | "
                      f"failed {m['requests_failed']}")
        finally:
            if server.managed:
                log = server.logs()
                if log:
                    tail = "\n".join(line for line in log.splitlines()[-400:] if "HF_TOKEN" not in line)
                    (sp_dir / "server.log").write_text(tail, encoding="utf-8")
            server.stop()
    print(f"\nresults: {run_dir}")
    return run_dir
