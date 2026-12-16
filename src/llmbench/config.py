"""Load hardware profiles and experiment specs, and expand an experiment into concrete points.

An experiment has three nested dimensions:

  server points    one vLLM launch each (sweep.server is a cartesian product, or `variants` is an explicit list)
  workload points  one request set each (sweep.workload, applied over `workload`)
  load levels      concurrency or request rate (load.levels); no restart between levels

Resolution order, later wins: profile.server.flags < experiment.server < experiment.profiles.<profile>
< --set overrides.
"""

from __future__ import annotations

import copy
import itertools
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
PROFILES_DIR = REPO_ROOT / "profiles"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"


def deep_merge(base: Any, over: Any) -> Any:
    """Recursively merge `over` into a copy of `base`. Dicts merge; everything else (lists too) is replaced."""
    if isinstance(base, dict) and isinstance(over, dict):
        out = copy.deepcopy(base)
        for k, v in over.items():
            out[k] = deep_merge(out[k], v) if k in out else copy.deepcopy(v)
        return out
    return copy.deepcopy(over)


def parse_set(items: list[str] | None) -> dict:
    """['load.levels=[1,2]', 'server.max_num_seqs=64'] -> nested dict. Values are parsed as YAML."""
    out: dict = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        key, raw = item.split("=", 1)
        value = yaml.safe_load(raw)
        node = out
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return out


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _find(name: str, folder: Path, kind: str) -> Path:
    p = Path(name)
    if p.suffix in (".yaml", ".yml") and p.exists():
        return p
    candidates = sorted(folder.glob("*.yaml"))
    exact = [c for c in candidates if c.stem == name]
    if exact:
        return exact[0]
    prefixed = [c for c in candidates if c.stem.startswith(name)]
    if len(prefixed) == 1:
        return prefixed[0]
    names = ", ".join(c.stem for c in candidates)
    raise FileNotFoundError(f"unknown {kind} {name!r}; available: {names}")


def find_profile(name: str) -> Path:
    return _find(name, PROFILES_DIR, "profile")


def find_experiment(name: str) -> Path:
    return _find(name, EXPERIMENTS_DIR, "experiment")


def fmt_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    if isinstance(v, dict):
        return "-".join(f"{k}{fmt_value(x)}" for k, x in v.items())
    return str(v)


def slug(d: dict, default: str = "default") -> str:
    if not d:
        return default
    s = "__".join(f"{k}={fmt_value(v)}" for k, v in d.items())
    return re.sub(r"[^A-Za-z0-9_.=+-]", "-", s)


def _cartesian(sweep: dict) -> list[dict]:
    if not sweep:
        return [{}]
    keys = list(sweep)
    values = [v if isinstance(v, list) else [v] for v in sweep.values()]
    return [dict(zip(keys, combo, strict=False)) for combo in itertools.product(*values)]


_TEMPLATE = re.compile(r"^\$\{flags\.([a-z0-9_]+)\}$")


def _substitute(flags: dict, base: dict) -> dict:
    """Allow `max_num_batched_tokens: ${flags.max_model_len}` in an experiment."""
    out = {}
    for k, v in flags.items():
        m = _TEMPLATE.match(v) if isinstance(v, str) else None
        out[k] = base[m.group(1)] if m else v
    return out


@dataclass
class ServerPoint:
    name: str  # directory name
    flags: dict  # full vLLM flags for this launch
    swept: dict  # only what this experiment varies


@dataclass
class WorkloadPoint:
    name: str
    spec: dict
    swept: dict


@dataclass
class Plan:
    experiment_id: str
    experiment: dict  # resolved (profile overrides and --set applied)
    profile: dict
    model: str
    server_points: list[ServerPoint]
    workload_points: list[WorkloadPoint]
    load_mode: str
    load_levels: list[float]
    overrides: dict = field(default_factory=dict)

    @property
    def max_model_len(self) -> int | None:
        lens = [sp.flags.get("max_model_len") for sp in self.server_points]
        lens = [x for x in lens if x]
        return min(lens) if lens else None


def resolve(experiment: str | Path, profile: str | Path, overrides: dict | None = None) -> Plan:
    exp_path = find_experiment(str(experiment))
    prof_path = find_profile(str(profile))
    exp = load_yaml(exp_path)
    prof = load_yaml(prof_path)
    overrides = overrides or {}

    eff = deep_merge(exp, exp.get("profiles", {}).get(prof["name"], {}))
    eff = deep_merge(eff, overrides)
    eff.pop("profiles", None)

    model = eff.get("model") or prof["server"]["model"]
    base_flags = deep_merge(prof["server"].get("flags", {}), eff.get("server", {}) or {})

    sweep = eff.get("sweep", {}) or {}
    server_points: list[ServerPoint] = []
    if eff.get("variants"):
        for var in eff["variants"]:
            flags = deep_merge(base_flags, _substitute(var.get("flags", {}), base_flags))
            server_points.append(ServerPoint(var["name"], flags, {"variant": var["name"]}))
    else:
        for combo in _cartesian(sweep.get("server", {}) or {}):
            flags = deep_merge(base_flags, combo)
            server_points.append(ServerPoint(slug(combo), flags, combo))

    workload_base = eff.get("workload", {}) or {}
    workload_points = []
    for combo in _cartesian(sweep.get("workload", {}) or {}):
        workload_points.append(WorkloadPoint(slug(combo), deep_merge(workload_base, combo), combo))

    load = eff.get("load", {}) or {}
    mode = load.get("mode", "concurrency")
    if mode not in ("concurrency", "rate"):
        raise ValueError(f"load.mode must be concurrency or rate, got {mode!r}")
    levels = load.get("levels", [1])
    levels = levels if isinstance(levels, list) else [levels]

    return Plan(
        experiment_id=eff.get("id", exp_path.stem),
        experiment=eff,
        profile=prof,
        model=model,
        server_points=server_points,
        workload_points=workload_points,
        load_mode=mode,
        load_levels=[float(x) for x in levels],
        overrides=overrides,
    )


def load_slug(mode: str, level: float) -> str:
    return f"{'c' if mode == 'concurrency' else 'rate'}={fmt_value(level)}"
