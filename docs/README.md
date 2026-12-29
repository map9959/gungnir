# Gungnir documentation

[Build and serve a model](../README.md#quickstart) · [Benchmark summary](../README.md#qwen4-benchmarks) · [Current work](PLAN.md#3-current-qwen4-tasks)

## Run and understand the engine

| Question | Where to start |
| :--- | :--- |
| How do I serve several requests at once? | [Continuous batching](architecture/continuous-batching.md#running-the-implementation) covers slots, context limits, scheduling and the HTTP client. |
| Why do prefill and decode perform differently? | [Inference performance](architecture/inference-performance.md) explains weight traffic, reuse and bandwidth on Strix Halo. |
| How do I run a kernel experiment? | [Test tiers](PLAN.md#experiment-test-tiers) and [benchmark commands](../bench/README.md#focused-qwen4-verification-replay) describe the checks and timing protocol. |
| How do I compare logits and token IDs? | [External target validation](qwen4/reference.md) describes the reference format, replay procedure and model checksums. |

## Qwen4 results

Read the [experiment history after Phase 43](qwen4/README.md) for the
changes that made it into the engine and the trials that stopped early.
The links below go directly to the measurements and test protocols.

| Topic | Measurements and methods |
| :--- | :--- |
| Single-stream decode | [Original 50 prompts, coding and tables](qwen4/comparison/integrated.md#fixed-work-in-gllg-order-at-bc68b54) · [Warmed coding](qwen4/comparison/integrated.md#warm-coding-in-both-orders-at-bc68b54) |
| Latency | [First text and streaming completion](qwen4/latency/matched-streams.md#streaming-in-both-orders-at-bc68b54) · [Non-streaming completion](qwen4/comparison/integrated.md#non-streaming-completion-in-both-orders-at-bc68b54) |
| Four simultaneous requests | [Changing essays and structured prompts](qwen4/concurrency/overlap.md#four-stream-http-with-the-combined-solo-forecasts-bc68b54) |
| Answer quality | [200-prompt protocol](history/34-43-serving/phase41.md#frozen-evaluation-protocol) · [Grading and results](history/34-43-serving/phase41.md#natural-answers-gung-563) · [Thinking enabled](history/34-43-serving/phase41.md#thinking-trial) |
| Numerical correctness | [Internal regression tests](qwen4/comparison/integrated.md#combined-forecast-and-fallback-checks-at-bc68b54) · [Independent FP32 discrepancies](history/34-43-serving/phase40.md) |
| Speculative decoding | [DFlash2 proposals and fallback](qwen4/proposals.md) · [Repeated fragments](qwen4/repeat-tail.md) |

## Reproduce an earlier result

- [Benchmarks and prompt sets](benchmarks/README.md) lists the fixed inputs,
  historical comparisons and replay instructions.
- [Loom 0.3.0 audit](audits/loom-audit-summary.md) compares the earlier
  Phase 13 implementation with Loom. Its performance gaps describe that build.
- [Experiment history](history/README.md) covers the numbered experiments
  and the later work organized by task.

For new work, use descriptive filenames in the relevant topic directory.
Record the tested revision, model, settings and outcome. Keep the frozen
inputs unchanged so earlier measurements remain reproducible.
