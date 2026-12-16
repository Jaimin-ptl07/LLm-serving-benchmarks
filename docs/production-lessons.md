# Lessons from serving a 31B model in production

These experiments come from running a dense ~31B instruction model (Gemma family) on a single
large-memory datacenter GPU with vLLM, behind an OpenAI-compatible gateway, for internal document
workloads. Below are the lessons that were not obvious from the documentation, written up in general
terms. No prompts, traffic data or deployment configuration from that system are in this repo; every
experiment here uses public models and synthetic, seeded workloads.

## 1. A single oversized prompt can stall the whole queue

**Symptom.** The waiting queue grew, running requests dropped to zero, the GPU sat idle and KV usage
read 0%, until clients timed out. A restart "fixed" it until the next time.

**Cause.** `max_model_len` was left at the model's native context, far above the number of tokens the
KV cache could actually hold. A rare request whose prompt alone was larger than the cache passed
validation, reached the head of the queue, and could never be scheduled; requests behind it waited
too (head-of-line blocking).

**Fix and lesson.** Set `max_model_len` to what the KV cache can actually serve (vLLM logs the cache
size at startup; `llmbench kv` estimates it before you start). Oversize requests are then rejected at
once with HTTP 400, and the client can split them. Always compare `max_model_len` with the startup KV
figure, and watch for "running = 0 while waiting > 0" in monitoring. → experiments 05 and 06.

## 2. `gpu_memory_utilization` is a fraction of the whole GPU

With other models sharing the same GPU, a value that had worked before made vLLM fail at startup and
crash-loop: it asks for that fraction of total memory and refuses to start if that much is not free.
Fractions of everything that shares the device must sum below 1, with headroom. Every point of
these benchmarks records the actual KV capacity it got, because the same fraction gives different KV
sizes on different GPUs and next to different neighbours. → experiment 06.

## 3. Tune the batch knobs against your own traffic shape

Raising `max_num_batched_tokens` above the default helped long-document prefill, and capping
`max_num_seqs` at a moderate value kept latency predictable under bursts: extra requests queue
instead of slowing every running one down. Those settings were found by changing things on a live
system, several at a time. Measuring each knob alone with a fixed workload is what this repo is
built around.
→ experiments 03, 04 and 08.

## 4. Keep one queue, and make it visible

The gateway's concurrency cap should match the engine's `max_num_seqs`. A larger gateway cap only
moves the backlog into vLLM's internal queue, where it is less visible and counts against client
timeouts; a smaller one leaves batch slots unused. → experiments 01 and 02.

## 5. Benchmark kernel and backend switches; do not assume

A vendor-optimised attention/GEMM backend that is faster for many models was measurably slower
(single-digit percent) for this dense model on this GPU. Backend flags are configuration like any
other: measure them with the same workload before switching.

## 6. Structured output can loop on whitespace

With JSON-schema constrained decoding, a grammar that allows arbitrary whitespace between tokens let
the model emit blank space until `max_tokens`. Disabling free whitespace in the structured-output
backend (a launch-time option in the version used) fixed it. Worth knowing before blaming the model.

## 7. Persist compile caches

`torch.compile` / Triton / kernel JIT caches cut cold starts of a 31B model from around a quarter of an
hour to a few minutes. That matters in an incident, and it is what makes a sweep with many restarts
practical: `llmbench` mounts a persistent cache for the same reason.

## 8. Compare configurations only on identical work

Early comparisons used real prompts with free-running generation. Different configurations then
produced different output lengths, and throughput differences were partly differences in work done.
Pinning output length (`min_tokens = max_tokens`, `ignore_eos`) and seeding the request sequence made
results repeatable. → docs/methodology.md.
