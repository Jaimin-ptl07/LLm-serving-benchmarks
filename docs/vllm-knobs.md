# vLLM knobs and KV-cache math

## How a vLLM engine step works

vLLM runs continuous batching: every engine step is one forward pass over a batch made of

- one new token for each sequence that is **decoding**, and
- a chunk of prompt tokens for sequences that are still **prefilling**.

Decode is memory-bandwidth bound (each step reads all the weights and every running sequence's KV
cache to produce just one token per sequence), so adding sequences to the batch is almost free until
the batch becomes compute bound. Prefill is compute bound (thousands of tokens per step).
Every serving knob below is a way of deciding what goes into a step.

## The knobs the experiments vary

| Flag | Controls | Raise it and... | Experiment |
|---|---|---|---|
| `--max-num-seqs` | max sequences in one batch | throughput ↑ until KV or compute is saturated; TPOT ↑ | 03 |
| `--max-num-batched-tokens` | token budget per step (decode tokens + prefill chunks) | long prompts reach their first token sooner; decodes stall longer when a big chunk runs | 04 |
| `--enable-chunked-prefill` | split prompts across steps | off: a prompt is prefilled in one step, and every decode waits for it | 08 |
| `--gpu-memory-utilization` | fraction of **total** GPU memory vLLM may use | more KV cache → more concurrent sequences, fewer preemptions | 06 |
| `--kv-cache-dtype fp8` | bytes per KV element | about 2× KV capacity; small accuracy and kernel-speed effects | 09 |
| `--enable-prefix-caching` | reuse KV blocks of identical prompt prefixes | lower TTFT and prefill cost when prompts share a prefix | 07 |
| `--max-model-len` | longest prompt + output accepted | must fit the KV cache: see below | (all) |

## KV-cache math

Per token, a transformer stores a key and a value vector in every layer:

```
bytes per token = 2 (K, V) × num_layers × num_kv_heads × head_dim × bytes per element
```

| Model | layers | KV heads | head dim | KV per token (bf16) |
|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 28 | 2 | 128 | 28 KiB |
| Qwen2.5-7B-Instruct | 28 | 4 | 128 | 56 KiB |
| Qwen2.5-14B-Instruct | 48 | 8 | 128 | 192 KiB |

Grouped-query attention (few KV heads) is why a 7B model can hold ~100k tokens of KV cache in the
few GB a 24 GB GPU has left after its weights.

The memory vLLM gets for KV cache:

```
KV memory = total GPU memory × gpu_memory_utilization − weights − activations (profiled) − CUDA graphs
KV tokens = KV memory / bytes per token
```

`llmbench kv <model> --gpu-mem-gib 24 --util 0.9` computes the upper bound from the model's
`config.json`; vLLM's own figure ("KV cache size: N tokens" at startup) is recorded with every
result, so the report shows estimate vs. reality. Models with sliding-window layers (Gemma, some
Mistral) or compressed KV (MLA) need less than the formula says.

What it means:

- **Concurrency ceiling.** With prompts + outputs of L tokens, at most KV tokens / L sequences can be
  running, whatever `max_num_seqs` says. Experiment 06 makes this the binding limit on purpose.
- **Preemption.** Running sequences grow by one token per step. When the cache is full vLLM evicts a
  sequence and recomputes it later: throughput is lost and that request's latency jumps.
- **`gpu_memory_utilization` is a fraction of the whole device**, not of free memory. Two processes
  on one GPU must have fractions that add up to less than 1, and startup fails if the requested
  amount is not free.
- **`max_model_len` vs. KV capacity.** If one request may need more KV than the cache can hold free,
  it cannot be scheduled until the cache empties. Keep `max_model_len` within what the cache can
  actually serve, so oversize requests are rejected at once (HTTP 400) instead of waiting.
