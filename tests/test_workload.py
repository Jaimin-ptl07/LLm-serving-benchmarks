import random

from llmbench.workload import build_requests, num_requests, sample_len, synthetic_corpus

POOL = list(range(1000, 21000))


def test_exact_lengths_and_determinism():
    spec = {"seed": 3, "input_len": 300, "output_len": 50}
    a = build_requests(spec, POOL, 10)
    b = build_requests(spec, POOL, 20)
    assert all(r.input_len == 300 and r.output_len == 50 for r in a)
    assert [r.prompt_ids for r in a] == [r.prompt_ids for r in b[:10]]


def test_shared_prefix_and_unique_bodies():
    reqs = build_requests({"seed": 0, "input_len": 200, "output_len": 4, "shared_prefix_len": 64}, POOL, 5)
    assert len({tuple(r.prompt_ids[:64]) for r in reqs}) == 1
    assert len({tuple(r.prompt_ids[64:80]) for r in reqs}) == 5


def test_classes_mix_and_context_clamp():
    spec = {"seed": 1, "classes": [
        {"name": "a", "weight": 0.9, "input_len": 10, "output_len": 5},
        {"name": "b", "weight": 0.1, "input_len": 5000, "output_len": 100}]}
    reqs = build_requests(spec, POOL, 500, max_model_len=4096)
    share_b = sum(r.cls == "b" for r in reqs) / len(reqs)
    assert 0.05 < share_b < 0.15
    assert max(r.input_len + r.output_len for r in reqs) < 4096


def test_length_distributions():
    rng = random.Random(0)
    xs = [sample_len({"dist": "lognormal", "mean": 1000, "sigma": 0.5}, rng) for _ in range(5000)]
    assert 900 < sum(xs) / len(xs) < 1100
    assert all(100 <= sample_len({"dist": "uniform", "min": 100, "max": 200}, rng) <= 200 for _ in range(100))


def test_num_requests_scales_with_level():
    spec = {"num_requests": {"per_level": 4, "min": 32, "max": 100}}
    assert [num_requests(spec, x) for x in (1, 16, 64)] == [32, 64, 100]


def test_corpus_is_seeded():
    assert synthetic_corpus(50) == synthetic_corpus(50)
