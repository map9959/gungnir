# Gungnir

Gungnir is a standalone C++/HIP inference engine for AMD Strix Halo
(Radeon 8060S, `gfx1151`). It runs Qwen3.6 and Qwen4 35B-A3B GGUF models
locally and serves text chat through an OpenAI-compatible HTTP endpoint.
The engine includes its own GGUF loader, GPU kernels, speculative decoder
and continuous batching scheduler. Inference and benchmarking require
neither Python nor `llama.cpp`/`ggml`.

On the [Qwen4 benchmarks](#qwen4-benchmarks), Gungnir averaged **113.59
tokens/s** on 50 single-stream prompts and **221.79 tokens/s aggregate**
across four concurrent essay streams. These workloads use different
drafting strategies.

## Quickstart

### Build

Use Linux with CMake 3.24+, Ninja, Git and ROCm Clang with `gfx1151`
support. The optional `gungnir-concurrent` HTTP client and its tests
also need C++20, `pkg-config` and the libcurl development package.

```sh
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151
scripts/run_build.sh -- cmake --build build
```

If CMake cannot find ROCm Clang, add `-DCMAKE_HIP_COMPILER=/path/to/clang++`
and `-DCMAKE_CXX_COMPILER=/path/to/clang++` to the configure command.
CMake fetches [toks](https://github.com/actual-computer/toks) `v0.4.2`
for tokenization. To use a local checkout, add
`-DGUNGNIR_TOKS_SOURCE=/path/to/toks`.

### Start the server

Supply your own model files. For Qwen4, put both
[Unsloth `UD-Q4_K_XL` shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-Q4_K_XL)
in the same directory and point `--model` at the first one.
Gungnir reads the tokenizer from the GGUF. See the
[shard checksums](docs/qwen4/reference.md#phase-90-run-qwen4-35b-a3b-ud-q4_k_xl).

```sh
MODEL=/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
./build/gungnir-serve --model "$MODEL"
```

This starts one autoregressive stream on `127.0.0.1:8005`. For Qwen3.6,
use `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` instead. The engine defaults to a
32 GiB GPU memory cap with a 2 GiB reserve. Check available GPU **and**
host memory before loading a model, especially if another server is running.

### Send a request

In a second terminal:

```sh
curl -fsS http://127.0.0.1:8005/health
curl -fsS http://127.0.0.1:8005/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "gungnir-qwen4",
    "messages": [{"role": "user", "content": "Why do lighthouses flash?"}],
    "max_tokens": 128
  }'
```

`GET /v1/models` lists the loaded model. Set `"stream": true` and use
`curl -N` for server-sent events. Generation is greedy. The formatted
prompt and `max_tokens` must fit together in the context window.

## Choose a decoding mode

Stop the previous server before starting another. All examples keep
the original target weights and FP16 key/value (KV) cache.

| Workload | Mode | Requirements |
| :--- | :--- | :--- |
| Simple baseline | M3, the default | Target GGUF only |
| Speculative decoding | M4 with multi-token prediction (MTP) | Target GGUF with MTP weights |
| Single-stream Qwen4 benchmark | M4 with DFlash2 and MTP fallback | Target GGUF with MTP plus a separate Q8_0 drafter |
| Concurrent requests | `--parallel 2` through `--parallel 16` | Shared target weights and a separate context per slot |

**One Qwen4 stream.** For the fixed-length comparison below, supply the
[DFlash2 checkpoint](docs/history/09-10-baselines/phase9-dflash2.md#checkpoint-and-precision).
With no other decoding flags, `--dflash2` selects
`--mode m4 --depth 7 --draft-vocab 65536`. Gungnir verifies proposals
against the target model and [switches to MTP automatically](docs/history/27-33-drafting/phase33.md#using-the-drafter).
DFlash2 requires one slot. The natural-answer tests used `--ctx 8192`.

```sh
DRAFT=/path/to/Qwen4-35B-A3B-DFlash2-Q8_0.gguf
./build/gungnir-serve --model "$MODEL" --dflash2 "$DRAFT" --ctx 4096
```

**Four concurrent streams.** The essay benchmark uses the target model's
MTP weights, four predictors and a 1,024-token context **per slot**:

```sh
./build/gungnir-serve --model "$MODEL" --mode m4 --depth 3 \
  --draft-vocab 65536 --parallel 4 --speculative-slots 4 --ctx 1024
```

Increase `--ctx` for longer conversations. Reduce it or `--parallel` if
the histories exceed available memory. With batched M4 and positive depth,
the server defaults to `min(4, parallel)` speculative slots and
[adjusts verification width](docs/history/34-43-serving/phase42.md#automatic-width-for-predictable-streams)
for predictable four-stream workloads.

<details>
<summary>Qwen4 thinking, prefix reuse and memory options</summary>

- **Thinking is off by default.** Set `reasoning_effort` to `off`, `low`,
  `high` or `xhigh` at the top level or in `chat_template_kwargs`.
  `enable_thinking: true` selects `high` if no effort is given. Conflicting
  settings return HTTP 400.
- Read `message.reasoning_content` separately from `message.content`
  (or the same fields under `delta` for streams). Both consume the
  completion budget. If the budget runs out during reasoning, the answer
  can be empty. Set `preserve_thinking: false` to clear earlier reasoning
  before the last user turn.
- **Prefix reuse is opt-in.** On a trusted server, use `--prefix-cache`
  and send a private `cache_session` with each request. It requires Qwen4
  M4 with positive depth and FP16 KV. Use `--ctx 8192` for one slot.
  With multiple slots, use 256-token prefill chunks and a context above
  256 tokens. Only slot zero reuses the checkpoint. See
  [prefix caching](docs/history/34-43-serving/phase38.md) and [retry tests](docs/history/34-43-serving/phase41.md#checkpoint-profiling-gung-565).
- **Precision options:** `--repack mq4` requantizes eligible weights.
  `--kv-q8` quantizes the KV cache. Both can change outputs. The Qwen4
  results below use neither option.

</details>

## Qwen4 benchmarks

The [integrated build](docs/qwen4/comparison/integrated.md#combined-forecast-and-fallback-checks-at-bc68b54)
(`bc68b54`) and Loom 0.3.0 ran on the same Radeon 8060S at 100 W PPT
with the same `Qwen4-35B-A3B-UD-Q4_K_XL` target shards, greedy decoding
and thinking off. The results below separate fixed-length generation,
time to a complete answer and answer quality.

### Single-stream HTTP decode

| Workload | Gungnir (tokens/s) | Loom (tokens/s) |
| :--- | ---: | ---: |
| Original 50 prompts | **113.59** | 105.99 |
| Five coding prompts in the mixed run | 134.98 | 134.22 |
| Same five coding prompts after warmup | 136.18 | 135.46 |
| Five table prompts | 208.39 | 204.02 |

Each request generated 512 tokens. Timing covered the 511 after the
first. Rates pool tokens and elapsed decode time across four runs per
engine, with both starting orders. Gungnir was **7.16% faster** on the
original 50. Coding was close: Gungnir won three of four mixed pairs and
all four warmed pairs. The engines could generate different text.
See the [fixed-work comparison](docs/qwen4/comparison/integrated.md#fixed-work-in-gllg-order-at-bc68b54)
and [warmed coding runs](docs/qwen4/comparison/integrated.md#warm-coding-in-both-orders-at-bc68b54).

### Answer quality and latency

On the [frozen 200-prompt evaluation](docs/history/34-43-serving/phase41.md#natural-answers-gung-563),
Gungnir passed **158/200** and Loom **151/200**. The one-sided 95% upper
bound on Gungnir's deficit was 2.60 percentage points, within the
five-point margin. The panel was partly templated and used one blinded
AI reviewer for writing. The separate [20-prompt thinking trial](docs/history/34-43-serving/phase41.md#thinking-trial)
was too small to establish parity with thinking enabled.

The integrated build reproduced the graded responses. On the **138
prompts where both engines returned identical answers**, the following
times are sums across those prompts, averaged over four runs per engine.
Lower is better.

| HTTP time for 138 answers | Gungnir | Loom |
| :--- | ---: | ---: |
| First text, streaming | 31.835 s | 32.776 s |
| Complete response, streaming | 46.485 s | 47.255 s |
| Complete response, non-streaming | 46.273 s | 47.112 s |

Gungnir finished sooner overall in every pair. On the 33 identical C++
answers, completion took **2.44% longer** in both modes. See
[streaming](docs/qwen4/latency/matched-streams.md#streaming-in-both-orders-at-bc68b54)
and [non-streaming](docs/qwen4/comparison/integrated.md#non-streaming-completion-in-both-orders-at-bc68b54)
measurements.

### Four concurrent streams

Gungnir averaged **221.79 tokens/s aggregate** over ten overlapping HTTP
windows with changing essay prompts. The range was 219.21–223.89 tokens/s,
mean time to first text was 207.89 ms, and each server allocated 23.91 GiB.
The 230 tokens/s goal remains open. This was a
[Gungnir-only measurement](docs/qwen4/concurrency/overlap.md#four-stream-http-with-the-combined-solo-forecasts-bc68b54).

### Numerical checks

The integrated build passed 43 CTests and matched all 716 greedy tokens
across five frozen reference runs with zero top-k KL divergence and
zero maximum logit error. The [independent FP32 comparison](docs/history/34-43-serving/phase40.md)
remains unresolved: 438 of 2,112 positions exceeded the 0.001-nat KL
limit and 22 selected a different top token.

## Run tests and benchmarks

Stop the server first. The wrappers coordinate jobs that use the same
locks. `--bench` also excludes builds during timing. Check for other GPU
users separately.

```sh
scripts/run_gpu.sh --status
scripts/run_gpu.sh -- ctest --test-dir build --output-on-failure
scripts/run_gpu.sh --bench -- ./build/gungnir-bench \
  --model "$MODEL" --mode m4 --depth 3 --draft-vocab 65536 \
  --prompt "Explain how a lighthouse lens works." \
  --max-tokens 128 --warmup 1 --reps 3 --print-text
```

That command measures native generation. To test HTTP request overlap,
start a multi-slot server and run the optional client in another terminal:

```sh
./build/gungnir-concurrent local 3 --agents --require-overlap \
  --url http://127.0.0.1:8005/v1/chat/completions
```

## Further reading

- [Documentation index](docs/README.md) — guides, test inputs, measurements and experiment history
- [Qwen4 experiments after Phase 43](docs/qwen4/README.md) — latency, drafting, numerical checks and four-stream results
- [Continuous batching](docs/architecture/continuous-batching.md) — client workloads, scheduling and memory limits
- [Qwen4 drafting](docs/qwen4/proposals.md) — proposal selection, verification and fallback
- [Earlier benchmarks](docs/benchmarks/history.md) — Qwen3.6 and Qwen4 results against `llama.cpp`, `strix-llama.cpp` and Loom
- [Inference performance](docs/architecture/inference-performance.md) — prefill, decode and Strix Halo bandwidth
- [Development plan](docs/PLAN.md) — architecture, open work and test criteria

## Tokenizer attribution

Gungnir statically links [toks](https://github.com/actual-computer/toks),
Copyright 2026 Actual Computer Inc., under the
[Apache License 2.0](third_party/toks/LICENSE). This license applies to
toks only. When distributing binaries, include `build/licenses/toks/`
with its license, [NOTICE](third_party/toks/NOTICE) and
[third-party notices](third_party/toks/THIRD_PARTY_NOTICES.md).
