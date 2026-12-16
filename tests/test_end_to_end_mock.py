"""The full pipeline against the simulated server: run -> summary.json -> report."""

import json
import socket

from llmbench.config import parse_set, resolve
from llmbench.report import report
from llmbench.runner import run


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _opts(tmp_path):
    return {"port": _free_port(), "gpu": "0", "results_dir": str(tmp_path), "gpu_metrics": False, "timeout": 60}


def test_concurrency_run_and_report(tmp_path):
    plan = resolve("01", "tiny", parse_set([
        "load.levels=[1,4]", "workload.output_len=8", "workload.input_len=64",
        "workload.num_requests=8", "workload.warmup_requests=1"]))
    run_dir = run(plan, "mock", _opts(tmp_path))
    summaries = sorted(run_dir.rglob("summary.json"))
    assert len(summaries) == 2
    m = json.loads(summaries[0].read_text())["metrics"]
    assert m["requests_failed"] == 0 and m["requests_ok"] == 8  # warmup requests are sent in addition to num_requests
    assert m["ttft_p50_ms"] > 0 and m["tpot_p50_ms"] > 0 and m["output_tok_s"] > 0
    assert json.loads((run_dir / "default" / "server.json").read_text())["kv_cache_tokens"] > 0
    paths = report(tmp_path / "_mock")
    assert paths and "Concurrency" in paths[0].read_text()


def test_prefix_caching_hits_only_with_caching_on(tmp_path):
    plan = resolve("07", "tiny", parse_set([
        "sweep.workload.shared_prefix_len=[512]", "workload.input_len=640", "workload.output_len=4",
        "workload.num_requests=6", "workload.warmup_requests=1", "load.levels=[2]"]))
    run_dir = run(plan, "mock", _opts(tmp_path))
    on = json.loads(next((run_dir / "caching-on").rglob("summary.json")).read_text())["metrics"]
    off = json.loads(next((run_dir / "caching-off").rglob("summary.json")).read_text())["metrics"]
    assert on["prefix_hit_rate"] > 50
    assert not off.get("prefix_hit_rate")
