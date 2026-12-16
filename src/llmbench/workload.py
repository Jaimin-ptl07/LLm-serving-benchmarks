"""Synthetic, seeded, token-exact workloads.

Prompts are sent to /v1/completions as token-id lists, so the input length is exact for any model and
no tokenizer is needed on the client. Token ids come from tokenizing a seeded synthetic English corpus
with the server's own /tokenize endpoint, so every prompt is real text for that model, not random ids.

Output length is pinned with max_tokens = min_tokens = N and ignore_eos, so two configs that are
compared always generate exactly the same number of tokens.

Workload spec (YAML):

    num_requests: 200            # or {per_level: 4, min: 32, max: 800}: n = clamp(level * per_level)
    warmup_requests: 10          # first N issued requests are excluded from statistics
    seed: 0
    shared_prefix_len: 0         # first K tokens identical across requests (prefix-caching experiments)
    input_len: 1024              # int, or {dist: uniform|normal|lognormal, ...}
    output_len: 256
    classes:                     # optional mix; replaces input_len/output_len
      - {name: chat, weight: 0.85, input_len: {dist: uniform, min: 128, max: 512}, output_len: 256}
      - {name: document, weight: 0.15, input_len: 4096, output_len: 32}
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

# A neutral vocabulary; no domain or company text.
WORDS = (
    "the of and to in is was for on that with as by at from it this be are or an which have has not but had "
    "they you were their one all we can her his there been if more when will would who so no she other its "
    "time two may first then do any like my now over such our man me even most made after also did many "
    "before must through back years where much your way well down should because each just those people how "
    "too little state good very make world still own see men work long get here between both life being under "
    "never day same another know while last might us great old year off come since against go came right used "
    "take three small large river mountain city water light house garden window road morning evening winter "
    "summer music paper letter number system program question during without again place around however home "
    "point hand high keep last school every order early often country study night open seem together white "
    "children begin example begin learn plant cover food sun four between thought head under story saw left "
    "few while along might close something seem next hard open example begin life always those both paper "
    "together got group often run important until children side feet car mile night walk white sea began grow "
    "took river four carry state once book hear stop without second later miss idea enough eat face watch far "
    "indian really almost let above girl sometimes mountains cut young talk soon list song being leave family"
).split()


def synthetic_corpus(n_words: int, seed: int = 1234) -> str:
    rng = random.Random(seed)
    out = []
    sentence_len = 0
    for _ in range(n_words):
        w = rng.choice(WORDS)
        if sentence_len == 0:
            w = w.capitalize()
        out.append(w)
        sentence_len += 1
        if sentence_len > rng.randint(8, 20):
            out[-1] += "."
            sentence_len = 0
    return " ".join(out)


@dataclass
class BenchRequest:
    idx: int
    cls: str
    prompt_ids: list[int]
    output_len: int

    @property
    def input_len(self) -> int:
        return len(self.prompt_ids)


def sample_len(spec: Any, rng: random.Random) -> int:
    """int -> fixed; dict -> {dist: fixed|uniform|normal|lognormal, ...} clamped to [min, max]."""
    if isinstance(spec, (int, float)):
        return max(1, int(spec))
    dist = spec.get("dist", "fixed")
    lo, hi = int(spec.get("min", 1)), int(spec.get("max", 10**9))
    if dist == "fixed":
        v = spec["value"]
    elif dist == "uniform":
        v = rng.randint(lo, hi)
    elif dist == "normal":
        v = rng.gauss(spec["mean"], spec["std"])
    elif dist == "lognormal":
        # parameterised by the desired mean and sigma of the underlying normal
        sigma = float(spec.get("sigma", 0.5))
        mu = math.log(spec["mean"]) - sigma**2 / 2
        v = rng.lognormvariate(mu, sigma)
    else:
        raise ValueError(f"unknown length distribution {dist!r}")
    return int(min(max(round(v), lo, 1), hi))


def max_len(spec: Any) -> int:
    if isinstance(spec, (int, float)):
        return int(spec)
    if spec.get("dist", "fixed") == "fixed":
        return int(spec["value"])
    if "max" in spec:
        return int(spec["max"])
    return int(spec.get("mean", 1) * 4)


def classes(spec: dict) -> list[dict]:
    if spec.get("classes"):
        return spec["classes"]
    return [{"name": "all", "weight": 1.0, "input_len": spec["input_len"], "output_len": spec["output_len"]}]


def max_input_len(spec: dict) -> int:
    return max(max_len(c["input_len"]) for c in classes(spec))


def num_requests(spec: dict, level: float) -> int:
    n = spec.get("num_requests", 200)
    if isinstance(n, dict):
        v = int(round(level * n.get("per_level", 4)))
        return max(int(n.get("min", 1)), min(v, int(n.get("max", 10**9))))
    return int(n)


def build_requests(
    spec: dict, pool: list[int], n: int, max_model_len: int | None = None
) -> list[BenchRequest]:
    """Deterministic for a given (spec, pool, seed): request i is identical whatever n is."""
    if len(pool) < 16:
        raise ValueError("token pool is too small")
    rng = random.Random(spec.get("seed", 0))
    cls_list = classes(spec)
    weights = [float(c.get("weight", 1.0)) for c in cls_list]
    prefix_len = int(spec.get("shared_prefix_len", 0))
    prefix = [pool[j % len(pool)] for j in range(prefix_len)]
    out = []
    for i in range(n):
        c = rng.choices(cls_list, weights)[0]
        in_len = sample_len(c["input_len"], rng)
        out_len = sample_len(c["output_len"], rng)
        if max_model_len:
            in_len = min(in_len, max_model_len - out_len - 1)
        body_len = max(in_len - prefix_len, 1)
        # Each request starts at a random offset of a large pool, so bodies differ from the first token:
        # only the explicit shared prefix can produce prefix-cache hits.
        off = rng.randrange(len(pool))
        body = [pool[(off + j) % len(pool)] for j in range(body_len)]
        out.append(BenchRequest(i, c.get("name", "all"), prefix + body, out_len))
    return out
