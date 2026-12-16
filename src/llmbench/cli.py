"""llmbench command line.

  llmbench profiles                       list hardware profiles
  llmbench experiments                    list experiments
  llmbench plan EXP --profile P           show every point and the exact `vllm serve` command for it
  llmbench run EXP --profile P --runtime docker-cuda|docker-rocm|local|external|mock
  llmbench report [--experiment EXP]      tables + charts from results/
  llmbench kv MODEL --gpu-mem-gib 24      KV-cache sizing estimate
  llmbench mock-server                    simulated vLLM endpoint (no GPU)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import EXPERIMENTS_DIR, PROFILES_DIR, REPO_ROOT, load_slug, load_yaml, parse_set, resolve
from .server import serve_command

RUNTIMES = ["docker-cuda", "docker-rocm", "local", "external", "mock"]


def cmd_profiles(_args) -> None:
    for p in sorted(PROFILES_DIR.glob("*.yaml")):
        d = load_yaml(p)
        print(f"{d['name']:<8} {d['server']['model']:<34} {d.get('description', '')}")


def cmd_experiments(_args) -> None:
    for p in sorted(EXPERIMENTS_DIR.glob("*.yaml")):
        d = load_yaml(p)
        print(f"{p.stem:<34} {d.get('title', '')}")


def cmd_plan(args) -> None:
    plan = resolve(args.experiment, args.profile, parse_set(args.set))
    e = plan.experiment
    print(f"{plan.experiment_id}: {e.get('title', '')}\nprofile {plan.profile['name']}, model {plan.model}\n")
    if e.get("question"):
        print(f"Question: {e['question'].strip()}\n")
    total = 0
    for sp in plan.server_points:
        print(f"server point: {sp.name}")
        print(f"  {' '.join(serve_command(plan.model, sp.flags))}")
        for wp in plan.workload_points:
            for lvl in plan.load_levels:
                from .workload import num_requests

                n = num_requests(wp.spec, lvl)
                total += n
                print(f"    {wp.name:<28} {load_slug(plan.load_mode, lvl):<12} {n} requests")
    print(f"\n{len(plan.server_points)} server launches, {total} measured requests")


def cmd_run(args) -> None:
    from .runner import run

    plan = resolve(args.experiment, args.profile, parse_set(args.set))
    opts = {"port": args.port, "gpu": args.gpu, "image": args.image, "base_url": args.base_url, "tag": args.tag,
            "point": args.point, "force": args.force, "results_dir": args.results_dir,
            "gpu_metrics": not args.no_gpu_metrics, "timeout": args.timeout}
    run(plan, args.runtime, opts)


def cmd_report(args) -> None:
    from .report import report

    paths = report(Path(args.results_dir), args.experiment)
    for p in paths:
        print(p)
    if not paths:
        print(f"no summary.json under {args.results_dir}")


def cmd_kv(args) -> None:
    from .kvcalc import estimate

    r = estimate(args.model, args.gpu_mem_gib, args.util, args.kv_dtype, args.weights_gib, args.max_model_len)
    if args.json:
        print(json.dumps(r, indent=2))
        return
    print(f"{r['model']}: {r['kv_kib_per_token']:.1f} KiB of KV cache per token ({args.kv_dtype})")
    if "kv_tokens" in r:
        print(f"weights ~{r['weights_gib']:.1f} GiB; KV budget ~{r['kv_budget_gib']:.1f} GiB "
              f"-> ~{r['kv_tokens']:,} tokens (upper bound)")
        if "max_full_length_sequences" in r:
            print(f"   = {r['max_full_length_sequences']:.1f} sequences of {args.max_model_len:,} tokens")
    for n in r["notes"]:
        print(f"note: {n}")


def cmd_mock(args) -> None:
    from .mock_server import serve_forever

    serve_forever(args.port, parse_set(args.set).get("server", {}))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="llmbench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("profiles").set_defaults(fn=cmd_profiles)
    sub.add_parser("experiments").set_defaults(fn=cmd_experiments)

    def common(p):
        p.add_argument("experiment", help="id or prefix, e.g. 03 or 03-max-num-seqs")
        p.add_argument("--profile", required=True, help="tiny | small | large | xl, or a YAML path")
        p.add_argument("--set", action="append", metavar="KEY=VALUE",
                       help="override, e.g. server.max_num_seqs=64, load.levels=[1,8], model=Qwen/...")

    p = sub.add_parser("plan")
    common(p)
    p.set_defaults(fn=cmd_plan)

    p = sub.add_parser("run")
    common(p)
    p.add_argument("--runtime", choices=RUNTIMES, default="docker-cuda")
    p.add_argument("--base-url", help="with --runtime external, e.g. http://127.0.0.1:8000")
    p.add_argument("--point", help="run one server point only (required for external with a server sweep)")
    p.add_argument("--image", help="override the container image")
    p.add_argument("--gpu", default="0", help="GPU index (or comma list for tensor parallel)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--tag", help="hardware tag for the results folder (default: detected GPU name)")
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    p.add_argument("--timeout", type=float, default=1800, help="per-request timeout, seconds")
    p.add_argument("--force", action="store_true", help="re-measure points that already have results")
    p.add_argument("--no-gpu-metrics", action="store_true", help="server is on another host")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("report")
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    p.add_argument("--experiment")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("kv")
    p.add_argument("model", help="Hugging Face id or local path to config.json")
    p.add_argument("--gpu-mem-gib", type=float, default=24)
    p.add_argument("--util", type=float, default=0.9)
    p.add_argument("--kv-dtype", default="auto")
    p.add_argument("--weights-gib", type=float)
    p.add_argument("--max-model-len", type=int)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_kv)

    p = sub.add_parser("mock-server")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--set", action="append", metavar="server.KEY=VALUE")
    p.set_defaults(fn=cmd_mock)

    args = ap.parse_args(argv)
    try:
        args.fn(args)
    except (ValueError, FileNotFoundError, RuntimeError, TimeoutError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
