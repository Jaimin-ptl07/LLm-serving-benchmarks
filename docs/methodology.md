# Methodology

## Metrics

All latencies are measured by the client, from just before the HTTP request is sent.

| Metric | Definition | What it tells you |
|---|---|---|
| **TTFT** | time to the first streamed token | queueing + prefill; what a chat user feels as "it started answering" |
| **TPOT** | (E2E − TTFT) / (output tokens − 1), per request | average decode speed of one request |
| **ITL** | gap between consecutive streamed chunks, pooled over all requests | smoothness of streaming; its p99 exposes stalls that TPOT averages away |
| **E2E** | request start to last byte | total latency |
| **Output throughput** | generated tokens / measurement window | decode capacity |
| **Input throughput** | prompt tokens / window | prefill capacity |
| **Goodput** | requests meeting the experiment's SLO (TTFT and TPOT) / window | useful work under a latency target |

Every latency is reported as mean, p50, p90 and p99. Per-class statistics are reported when a workload
mixes request classes (for example `chat` and `document` in experiments 04 and 08).

Server-side, from vLLM's Prometheus `/metrics`, sampled every second: running and waiting requests,
KV-cache usage (%), preemptions, prefix-cache hit rate. From `nvidia-smi` / `rocm-smi`: utilisation,
memory used (whole device) and power. From the vLLM startup log: KV-cache capacity in tokens and GiB,
weight memory, maximum concurrency at full context.

## Workload

- **Token-exact prompts.** The client tokenizes a seeded synthetic English corpus with the server's
  `/tokenize` endpoint once, then builds each prompt as a slice of that token pool and sends it to
  `/v1/completions` as a list of token ids. The model sees real text in its own vocabulary, and the
  input length is exactly what the experiment asks for, on any model.
- **Fixed output length.** `max_tokens = min_tokens = N`, `ignore_eos = true`, `temperature = 0`.
  Without this, two configurations would generate different amounts of text and could not be compared.
- **No accidental cache hits.** Each prompt starts at a random offset of a large pool, so prompts share
  nothing except an explicit `shared_prefix_len`, the knob experiment 07 varies.
- **Seeded.** Request *i* is the same for any request count, configuration or GPU.
- **Classes.** A workload can mix classes with weights and length distributions (fixed, uniform,
  normal, lognormal).

## Load

- **Closed loop (`concurrency`)**: exactly N requests in flight; a finished request is replaced at once.
  It measures the server at a fixed occupancy, which is what the latency-throughput curve needs.
  Its blind spot: when the server slows down, so do its clients, so it never shows a runaway queue.
- **Open loop (`rate`)**: Poisson arrivals at R requests/s, regardless of the server. Beyond capacity
  the queue grows for the whole run, which is what real traffic does. Use it for SLO and goodput
  questions (experiment 02).

## Measurement window and warm-up

The first `warmup_requests` issued requests are sent but excluded. Statistics cover requests issued
after them; the window runs from the first measured request's start to the last one's end, and
server and GPU samples are averaged over the same window. vLLM is restarted for every server point
(a fresh process: empty prefix cache, no leftover state); compile caches are kept between restarts
so restarts are fast, which does not affect steady-state performance.

## Caveats

- The client runs in Python with asyncio. At very high token rates (tens of thousands of chunks per
  second) the client itself can add latency. Run the client on the GPU host and watch its CPU.
- ITL is measured per streamed chunk. vLLM streams one chunk per engine step, but a slow client can
  receive two steps in one read; TPOT, computed from token counts, is not affected.
- The tail of each run (the last requests finishing with fewer in flight) is inside the window and
  lowers throughput slightly; larger request counts reduce the effect.
- Memory figures from `nvidia-smi` / `rocm-smi` are for the whole device, including anything else on it.
- Numbers from different vLLM versions are not comparable: kernels and scheduler defaults change.
  Every result records the version.
- Synthetic text is not your traffic. It isolates the serving system; it does not predict
  output quality or a production prompt mix.
