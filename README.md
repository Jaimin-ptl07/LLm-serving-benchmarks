# llm-serving-benchmarks

**What does each vLLM serving knob actually do to latency, throughput and GPU memory?**
This repo answers that with nine controlled, reproducible experiments that you can rerun on anything
from a free 16 GB T4 to a 192 GB MI300X, with any model vLLM supports.

This is not a deployment template. Every experiment changes **one** thing (`max_num_seqs`,
`max_num_batched_tokens`, prompt length, concurrency, KV-cache size, prefix caching, chunked prefill,
KV dtype), keeps the workload identical down to the token, and records what moved: TTFT, TPOT,
inter-token latency, throughput, goodput, KV-cache use, preemptions, queue depth and GPU memory.

```bash
pip install -e ".[report]"
llmbench run 03-max-num-seqs --profile small --runtime docker-cuda   # one experiment, one 24 GB GPU
llmbench report                                                       # tables + charts in results/
```

## Experiments

| # | Experiment | Knob | The question |
|---|---|---|---|
| 01 | [Concurrency](experiments/01-concurrency.yaml) | in-flight requests 1 → 256 | Where is the knee of the latency-throughput curve? |
| 02 | [Request rate](experiments/02-request-rate.yaml) | Poisson arrivals 0.5 → 32 req/s | When does the queue run away, and what happens to goodput under an SLO? |
| 03 | [max_num_seqs](experiments/03-max-num-seqs.yaml) | `--max-num-seqs` 8 → 256 | How big should the batch be before KV memory, not the cap, limits it? |
| 04 | [max_num_batched_tokens](experiments/04-max-num-batched-tokens.yaml) | `--max-num-batched-tokens` 512 → 16k | Prefill/decode trade-off: long-document TTFT vs. chat token cadence |
| 05 | [Prompt length](experiments/05-prompt-length.yaml) | 128 → context limit | How do prefill cost and decode speed scale with context? |
| 06 | [KV-cache capacity](experiments/06-kv-cache-capacity.yaml) | `--gpu-memory-utilization` | What happens when the load needs more KV cache than the GPU has? |
| 07 | [Prefix caching](experiments/07-prefix-caching.yaml) | on/off × shared prefix 0 → 94% | How much prefill does a shared system prompt save? |
| 08 | [Chunked prefill](experiments/08-chunked-prefill.yaml) | on (2k, 8k budget) / off | How long do decodes stall behind a long prompt? |
| 09 | [FP8 KV cache](experiments/09-kv-cache-dtype.yaml) | `--kv-cache-dtype auto/fp8` | What does twice the KV capacity buy on a memory-bound load? |

Each YAML file states the question, the expected behaviour and why, and the metrics its report plots.
`llmbench plan <experiment> --profile <p>` prints every point with its exact `vllm serve` command.

## Results

Measured results are committed under [`results/`](results/), one folder per
experiment / profile / GPU, each with a generated `REPORT.md` (tables and charts), the raw per-request
CSV, the `/metrics` timeline, the server's startup figures and the full environment record.

| Experiment | Hardware | Report |
|---|---|---|
| _pending_ | | First measured runs will be listed here. |

Want to add your GPU? Run any experiment and open a pull request with the result folder; see
[results/README.md](results/README.md).

## Hardware profiles: same experiments, any GPU

A profile pins a public model and context length sized for a class of GPU. The experiments are the
same for every profile; only a few sweep ranges are scaled (see the `profiles:` block in an experiment).

| Profile | GPU memory | Examples | Default model |
|---|---|---|---|
| `tiny` | ≥ 12 GB | T4, RTX 3060/4060 Ti, free Colab/Kaggle | `Qwen/Qwen2.5-1.5B-Instruct` |
| `small` | 24 GB | L4, A10G, RTX 3090/4090 | `Qwen/Qwen2.5-7B-Instruct` |
| `large` | 80 GB | A100 80GB, H100 | `google/gemma-3-27b-it` |
| `xl` | ≥ 140 GB | H200, B200, MI300X | `google/gemma-4-31B-it` |

Any other model: `--set model=mistralai/Mistral-7B-Instruct-v0.3`. Any other flag:
`--set server.max_model_len=4096`.

## How it runs

```
llmbench run 04 --profile small --runtime docker-cuda
 └─ for each server point          start vLLM (docker / local / external), wait for /health,
    │                              read KV-cache capacity and weight memory from the startup log
    ├─ build the workload          tokenize a seeded synthetic corpus with the server's own tokenizer,
    │                              slice token-exact prompts (+ shared prefix, + request classes)
    └─ for each load level         closed loop (N in flight) or open loop (Poisson rate),
                                   stream every response and timestamp each chunk,
                                   sample /metrics and nvidia-smi / rocm-smi every second
                                   -> summary.json, requests.csv, timeline.csv
```

Runtimes: `docker-cuda` (NVIDIA), `docker-rocm` (AMD Instinct), `local` (`vllm serve` in your Python
environment, for Colab/RunPod without Docker), `external` (a server you started yourself), and `mock`
(a simulated server, no GPU, to try the pipeline in a minute; mock results are kept apart and labelled
"simulated" in every chart).

### Reproducibility

- **Identical workloads.** Prompts are sent as token-id lists, so input length is exact; output length
  is pinned with `max_tokens = min_tokens` and `ignore_eos`. Every request is seeded: request *i* is
  the same tokens in every configuration and on every GPU.
- **No private data.** Prompts are generated from a fixed public word list; nothing is downloaded but
  the model.
- **Recorded environment.** Each run stores the vLLM version (from `/version`), the image digest, the
  GPU model and driver, the resolved flags, the repo commit and the startup KV-cache figures.
  No hostnames, IPs or user names are recorded.
- **Pinned server.** Docker runtimes default to a fixed vLLM release; override with `--image`.
- **Resumable.** A point with a `summary.json` is skipped; `--force` remeasures it.

## Quick start

```bash
git clone https://github.com/Jaimin-ptl07/LLm-serving-benchmarks && cd llm-serving-benchmarks
python -m venv .venv && . .venv/bin/activate
pip install -e ".[report]"

# 1. No GPU: check the pipeline against the simulator (about a minute)
llmbench run 01 --profile tiny --runtime mock --set load.levels=[1,8,32] --set workload.output_len=32
llmbench report --results-dir results/_mock

# 2. One GPU: one real experiment
export HF_TOKEN=...            # only needed for gated models (Gemma)
llmbench plan 01 --profile small
llmbench run 01 --profile small --runtime docker-cuda

# 3. Everything for a profile (hours, not minutes: see docs/running.md)
scripts/run_all.sh small docker-cuda

# KV-cache sizing for any model before you run
llmbench kv Qwen/Qwen2.5-7B-Instruct --gpu-mem-gib 24 --util 0.9 --max-model-len 8192
```

## Documentation

- [Methodology](docs/methodology.md): metric definitions, closed vs. open loop, warm-up, windows, caveats
- [vLLM knobs and KV-cache math](docs/vllm-knobs.md): what each flag does and how to size the cache
- [Running on your hardware](docs/running.md): runtimes, cloud GPUs, AMD and time estimates
- [Lessons from serving a 31B model in production](docs/production-lessons.md): the incidents that
  motivated these experiments

## Repository layout

```
experiments/    one YAML per experiment: question, expectation, sweep, workload, load, report
profiles/       hardware profiles: model, context length, memory fraction
src/llmbench/   runner, load generators, streaming client, samplers, stats, report, KV calculator, mock server
results/        measured results (committed) and generated reports
scripts/        run_all.sh
tests/          unit tests and an end-to-end run against the mock server
```

## License

MIT. Models are subject to their own licences.
