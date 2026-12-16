from llmbench.client import RequestResult
from llmbench.metrics import parse_prometheus
from llmbench.server import flags_to_args, parse_startup_log
from llmbench.stats import pct, summarize_requests, summarize_server

PROM = """# HELP vllm:num_requests_running x
vllm:num_requests_running{engine="0",model_name="m"} 3.0
vllm:num_requests_running{engine="1",model_name="m"} 2.0
vllm:gpu_cache_usage_perc{model_name="m"} 0.5
vllm:num_preemptions_total{model_name="m"} 7.0
vllm:num_preemptions_created{model_name="m"} 1.7e9
"""


def test_parse_prometheus_sums_labels_and_reads_old_names():
    m = parse_prometheus(PROM)
    assert m == {"running": 5.0, "kv_usage": 0.5, "preemptions": 7.0}


def test_startup_log_parsing():
    log = ("Model loading took 14.25 GiB memory and 9.1 seconds\n"
           "Available KV cache memory: 4.92 GiB\n"
           "GPU KV cache size: 92,128 tokens, Maximum concurrency for 8,192 tokens per request: 11.25x\n")
    assert parse_startup_log(log) == {"kv_cache_tokens": 92128, "max_concurrency_len": 8192,
                                      "max_concurrency_x": 11.25, "kv_cache_gib": 4.92, "weights_gib": 14.25}


def test_flags_to_args():
    assert flags_to_args({"max_num_seqs": 8, "enable_prefix_caching": False, "enable_chunked_prefill": True,
                          "x": None, "cfg": {"a": 1}}) == [
        "--max-num-seqs", "8", "--no-enable-prefix-caching", "--enable-chunked-prefill", "--cfg", '{"a":1}']


def test_pct_interpolates():
    assert pct([1, 2, 3, 4], 50) == 2.5
    assert pct([], 50) is None


def _req(i, start, first, end, n=11):
    r = RequestResult(i, "all", 100, n, start=start, end=end, first_token=first, output_tokens=n,
                      prompt_tokens=100)
    r.chunk_times = [first + k * (end - first) / (n - 1) for k in range(n)]
    return r


def test_summarize_requests_excludes_warmup_and_computes_tpot():
    rs = [_req(0, 0.0, 5.0, 6.0)] + [_req(i, float(i), i + 0.1, i + 1.1) for i in range(1, 5)]
    s, window = summarize_requests(rs, warmup=1, slo={"ttft_ms": 200, "tpot_ms": 200})
    assert s["requests_ok"] == 4
    assert abs(s["ttft_p50_ms"] - 100) < 1e-6
    assert abs(s["tpot_p50_ms"] - 100) < 1e-6
    assert window == (1.0, 5.1)
    assert s["slo_attainment"] == 1.0


def test_summarize_server_counter_deltas():
    samples = [(0.0, {"preemptions": 2, "prefix_hits": 0, "prefix_queries": 0, "kv_usage": 0.1}),
               (1.0, {"preemptions": 3, "prefix_hits": 50, "prefix_queries": 100, "kv_usage": 0.9}),
               (2.0, {"preemptions": 5, "prefix_hits": 150, "prefix_queries": 200, "kv_usage": 0.5})]
    s = summarize_server(samples, (0.5, 2.0))
    assert s["preemptions"] == 3 and s["prefix_hit_rate"] == 75.0 and s["kv_usage_max"] == 90.0
