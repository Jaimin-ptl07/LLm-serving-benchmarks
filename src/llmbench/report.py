"""Collect summary.json files into a Markdown report with tables and charts per experiment.

    llmbench report                 # every experiment under results/
    llmbench report --experiment 03 # one experiment

Writes results/<experiment>/REPORT.md and results/<experiment>/plots/*.png. Each experiment's YAML
`report:` block picks the x axis and the metrics; class metrics are written "<class>.<metric>".
"""

from __future__ import annotations

import json
from pathlib import Path

from .config import find_experiment, fmt_value, load_yaml

# Categorical slots in fixed order (validated light-mode palette); a series keeps its slot.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

LABELS = {
    "output_tok_s": "Output throughput (tok/s)",
    "total_tok_s": "Total throughput (tok/s)",
    "input_tok_s": "Prefill throughput (input tok/s)",
    "request_throughput": "Requests/s",
    "goodput_req_s": "Goodput (req/s within SLO)",
    "kv_usage_max": "Peak KV-cache usage (%)",
    "kv_usage_mean": "Mean KV-cache usage (%)",
    "kv_cache_tokens": "KV-cache capacity (tokens)",
    "preemptions": "Preemptions",
    "prefix_hit_rate": "Prefix-cache hit rate (%)",
    "running_mean": "Mean running requests",
    "waiting_max": "Peak waiting requests",
    "gpu_util_mean": "Mean GPU utilisation (%)",
    "gpu_mem_used_max_gib": "Peak GPU memory (GiB)",
    "concurrency": "Concurrent requests",
    "rate": "Arrival rate (req/s)",
}


def label(key: str) -> str:
    if key in LABELS:
        return LABELS[key]
    cls, _, metric = key.rpartition(".")
    base = metric.replace("_ms", " (ms)").replace("_s", " (s)").replace("_", " ")
    base = base.replace("ttft", "TTFT").replace("tpot", "TPOT").replace("itl", "ITL").replace("e2e", "E2E")
    return f"{base} [{cls}]" if cls else base


def flatten(rec: dict) -> dict:
    row = {"profile": rec["profile"], "tag": rec["tag"], "model": rec["model"]}
    row.update(rec.get("swept", {}))
    row["concurrency" if rec["load_mode"] == "concurrency" else "rate"] = rec["load_level"]
    for k in ("kv_cache_tokens", "kv_cache_gib", "weights_gib", "vllm_version", "max_concurrency_x"):
        if k in rec.get("server", {}):
            row[k] = rec["server"][k]
    m = dict(rec["metrics"])
    for cls, cm in (m.pop("classes", None) or {}).items():
        for k, v in cm.items():
            row[f"{cls}.{k}"] = v
    row.update(m)
    return row


def collect(results_dir: Path) -> dict[str, list[dict]]:
    by_exp: dict[str, list[dict]] = {}
    for p in sorted(results_dir.rglob("summary.json")):
        if "_mock" in p.parts and "_mock" not in results_dir.parts:
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        by_exp.setdefault(rec["experiment_id"], []).append(flatten(rec))
    return by_exp


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _cell(v) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.2f}" if abs(v) >= 1 else f"{v:.3f}"
    if isinstance(v, int) and not isinstance(v, bool):
        return f"{v:,}"
    return fmt_value(v)


def _series_key(row: dict, x: str, swept_keys: list[str]) -> str:
    parts = [f"{row['tag']}"]
    multi_profile = row.get("_multi_profile")
    if multi_profile:
        parts.insert(0, row["profile"])
    parts += [f"{k}={fmt_value(row[k])}" for k in swept_keys if k != x and k in row]
    return " · ".join(parts)


def plot(rows: list[dict], x: str, metric: str, out: Path, title: str) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    series: dict[str, list[tuple]] = {}
    for r in rows:
        if r.get(metric) is None or r.get(x) is None:
            continue
        series.setdefault(r["_series"], []).append((r[x], r[metric]))
    if not series:
        return False
    categorical = not all(_num(v) for pts in series.values() for v, _ in pts)
    cats = list(dict.fromkeys(fmt_value(v) for pts in series.values() for v, _ in pts)) if categorical else []

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    for i, (name, pts) in enumerate(sorted(series.items())):
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        pts = sorted(pts, key=lambda p: cats.index(fmt_value(p[0])) if categorical else p[0])
        xs = [cats.index(fmt_value(p[0])) if categorical else p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=6, label=name,
                markeredgecolor="white", markeredgewidth=1.5)
        if 2 <= len(series) <= 4:  # direct label at the line end, identity is never colour alone
            ax.annotate(name, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", fontsize=7,
                        color=TEXT_2, va="center")
    if categorical:
        ax.set_xticks(range(len(cats)), cats)
    elif x in ("concurrency", "max_num_seqs", "max_num_batched_tokens", "input_len", "rate") and \
            max(p[0] for pts in series.values() for p in pts) / max(min(p[0] for pts in series.values()
                                                                      for p in pts), 1e-9) >= 16:
        ax.set_xscale("log", base=2)
        ticks = sorted({p[0] for pts in series.values() for p in pts})
        ax.set_xticks(ticks, [fmt_value(t) for t in ticks])
        ax.minorticks_off()
    ax.set_xlabel(label(x), color=TEXT_2)
    ax.set_ylabel(label(metric), color=TEXT_2)
    ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    ax.set_ylim(bottom=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    if len(series) > 1:
        ax.legend(fontsize=7, frameon=False, loc="best")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return True


def write_report(exp_id: str, rows: list[dict], out_dir: Path) -> Path:
    try:
        spec = load_yaml(find_experiment(exp_id))
    except FileNotFoundError:
        spec = {}
    rep = spec.get("report", {})
    x = rep.get("x", "concurrency")
    metrics = rep.get("metrics", ["output_tok_s", "ttft_p50_ms", "tpot_p50_ms"])
    swept_keys = list(dict.fromkeys(k for k in (spec.get("sweep", {}).get("server", {}) or {}))) + \
        list(spec.get("sweep", {}).get("workload", {}) or {}) + (["variant"] if spec.get("variants") else [])
    multi = len({r["profile"] for r in rows}) > 1
    for r in rows:
        r["_multi_profile"] = multi
        r["_series"] = _series_key(r, x, swept_keys)

    lines = [f"# {spec.get('title', exp_id)}", ""]
    if all(r["tag"] == "mock" for r in rows):
        lines += ["> **Simulated data** from `--runtime mock`. These numbers show the pipeline, not any GPU.", ""]
    if spec.get("question"):
        lines += [f"**Question.** {spec['question'].strip()}", ""]
    if spec.get("expectation"):
        lines += [f"**What to look for.** {spec['expectation'].strip()}", ""]
    runs = sorted({(r["profile"], r["tag"], r["model"], r.get("vllm_version")) for r in rows})
    lines += ["| Profile | Hardware tag | Model | vLLM |", "|---|---|---|---|"]
    lines += [f"| {p} | {t} | `{m}` | {v or '–'} |" for p, t, m, v in runs]
    lines.append("")

    for metric in metrics:
        png = out_dir / "plots" / f"{metric.replace('.', '_')}.png"
        title = f"{label(metric)} vs {label(x).lower()}"
        if all(r["tag"] == "mock" for r in rows):
            title += "  (SIMULATED: mock server, not a GPU)"
        if plot(rows, x, metric, png, title):
            lines += [f"![{label(metric)}](plots/{png.name})", ""]

    cols = [x] + [k for k in swept_keys if k != x] + metrics
    for (profile, tag), group in sorted(_groups(rows).items()):
        lines += [f"## {profile} · {tag}", ""]
        lines += ["| " + " | ".join(label(c) for c in cols) + " |", "|" + "---|" * len(cols)]
        def key(r):
            return ((str(r.get(x)) if not _num(r.get(x)) else "", r.get(x) if _num(r.get(x)) else 0))
        for r in sorted(group, key=key):
            lines.append("| " + " | ".join(_cell(r.get(c)) for c in cols) + " |")
        lines.append("")
    lines += ["Generated by `llmbench report` from the summary.json files next to this report.", ""]
    path = out_dir / "REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _groups(rows: list[dict]) -> dict[tuple, list[dict]]:
    g: dict[tuple, list[dict]] = {}
    for r in rows:
        g.setdefault((r["profile"], r["tag"]), []).append(r)
    return g


def report(results_dir: Path, experiment: str | None = None) -> list[Path]:
    paths = []
    for exp_id, rows in sorted(collect(results_dir).items()):
        if experiment and not exp_id.startswith(experiment):
            continue
        paths.append(write_report(exp_id, rows, results_dir / exp_id))
    return paths
