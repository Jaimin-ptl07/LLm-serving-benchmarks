# Running on your hardware

## Pick a profile

```bash
llmbench profiles
llmbench kv <model> --gpu-mem-gib <your GPU> --util 0.9      # will it fit, and how much KV cache is left?
```

If your GPU is between two profiles, use the smaller one, or the larger one with a smaller model:
`--set model=Qwen/Qwen2.5-3B-Instruct`. Keep the model the same across every experiment you want to
compare.

## Pick a runtime

| Runtime | Use when | Needs |
|---|---|---|
| `docker-cuda` | NVIDIA GPU with Docker | NVIDIA Container Toolkit |
| `docker-rocm` | AMD Instinct (MI210/MI250/MI300) with Docker | `/dev/kfd`, `/dev/dri`, `video` group |
| `local` | Colab, Kaggle, RunPod or any box with `pip install vllm` and no Docker | vLLM in the same environment |
| `external` | you start vLLM yourself (Kubernetes, a shared server) | `--base-url`, one `--point` per run |
| `mock` | no GPU; check the pipeline | nothing |

The Docker runtimes start a container named `llmbench-vllm` on `127.0.0.1:8000` (change with `--port`),
mount `~/.cache/llmbench` (compile caches) and `$HF_HOME` (model weights), and pass `HF_TOKEN` through
from your environment by name.

### External servers

With a server you manage yourself, llmbench cannot restart it with new flags, so run one server point
at a time:

```bash
llmbench plan 03 --profile xl                     # prints each point's `vllm serve` command
# start vLLM with the max_num_seqs=64 command, then:
llmbench run 03 --profile xl --runtime external --base-url http://127.0.0.1:8000 --point max_num_seqs=64
```

The flags you started the server with are recorded as given (`"managed": false`), so start it with
exactly the printed command. Add `--no-gpu-metrics` when the benchmark client is on another host.

### Colab / Kaggle (T4)

```bash
pip install vllm -e ".[report]"
llmbench run 01 --profile tiny --runtime local --set server.dtype=half
```

T4 has no bfloat16, hence `dtype=half`. Experiment 09 (FP8 KV) needs a newer GPU.

### AMD

```bash
llmbench run 01 --profile xl --runtime docker-rocm
```

The default ROCm image is pinned to the same vLLM release as the CUDA one; override with `--image`.

## How long it takes

Rough numbers; most time is model loading on each restart and the slow low-concurrency points.

| | server launches | tiny / small | xl (31B) |
|---|---|---|---|
| 01 concurrency | 1 | 20–40 min | 40–70 min |
| 02 request rate | 1 | 15–25 min | 15–25 min |
| 03 max_num_seqs | 6 | 30–60 min | 1–2 h |
| 04 max_num_batched_tokens | 6 | 30–60 min | 1–2 h |
| 05 prompt length | 1 | 10–20 min | 20–40 min |
| 06 KV capacity | 5 | 30–60 min | 1–2 h |
| 07 prefix caching | 2 | 15–30 min | 30–60 min |
| 08 chunked prefill | 3 | 15–30 min | 30–60 min |
| 09 FP8 KV | 2 | 15–30 min | 30–60 min |

For a quick pass, shrink request counts: `--set workload.num_requests=100`.
The first start of a large model compiles kernels (can take 10+ minutes); restarts reuse the cache.

## Good practice

- Nothing else on the GPU during a run (check `nvidia-smi` / `rocm-smi`).
- Run the client on the GPU host to keep network latency out of TTFT.
- Use `--tag` to name the hardware when the detected name is ambiguous (e.g. `--tag h100-sxm`).
- Commit the whole result folder, not just the report: the raw CSVs are what make it checkable.
