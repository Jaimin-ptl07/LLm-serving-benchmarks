from llmbench.config import deep_merge, parse_set, resolve


def test_parse_set_nested_yaml_values():
    assert parse_set(["load.levels=[1,2]", "server.enable_prefix_caching=false", "model=x/y"]) == {
        "load": {"levels": [1, 2]}, "server": {"enable_prefix_caching": False}, "model": "x/y"}


def test_deep_merge_replaces_lists_and_merges_dicts():
    assert deep_merge({"a": {"b": 1, "c": [1]}}, {"a": {"c": [2]}}) == {"a": {"b": 1, "c": [2]}}


def test_server_sweep_is_cartesian_over_profile_flags():
    plan = resolve("03", "small")
    assert [p.swept["max_num_seqs"] for p in plan.server_points] == [8, 16, 32, 64, 128, 256]
    assert all(p.flags["max_model_len"] == 8192 for p in plan.server_points)
    assert plan.model == "Qwen/Qwen2.5-7B-Instruct"


def test_profile_override_replaces_sweep_values():
    plan = resolve("06", "small")
    assert [p.flags["gpu_memory_utilization"] for p in plan.server_points] == [0.75, 0.8, 0.85, 0.9, 0.95]


def test_variants_and_flag_templates():
    plan = resolve("08", "xl")
    no_chunk = next(p for p in plan.server_points if p.name == "no-chunking")
    assert no_chunk.flags["max_num_batched_tokens"] == 32768
    assert no_chunk.flags["enable_chunked_prefill"] is False


def test_set_overrides_win():
    plan = resolve("01", "tiny", parse_set(["load.levels=[2]", "server.max_num_seqs=4"]))
    assert plan.load_levels == [2.0]
    assert plan.server_points[0].flags["max_num_seqs"] == 4


def test_workload_sweep_points():
    plan = resolve("05", "xl")
    assert [w.spec["input_len"] for w in plan.workload_points][-1] == 32000


def test_every_experiment_resolves_and_fits_context_for_every_profile():
    from llmbench.config import EXPERIMENTS_DIR, PROFILES_DIR
    from llmbench.workload import classes, max_len

    for exp in sorted(EXPERIMENTS_DIR.glob("*.yaml")):
        for prof in sorted(PROFILES_DIR.glob("*.yaml")):
            plan = resolve(exp.stem, prof.stem)
            for wp in plan.workload_points:
                for c in classes(wp.spec):
                    need = max_len(c["input_len"]) + max_len(c["output_len"])
                    assert need <= plan.max_model_len, (exp.stem, prof.stem, need)
