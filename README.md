# Gungnir

Standalone C++/HIP megakernel inference engine for AMD Strix Halo (`gfx1151`),
built from scratch with zero `llama.cpp`/`ggml` dependency and zero Python in
the inference or benchmark loop.

See [`docs/PLAN.md`](docs/PLAN.md) for the standalone v2 architecture and
execution milestones, and [`docs/architecture/inference-performance.md`](docs/architecture/inference-performance.md)
for Strix Halo bandwidth math and empirical findings.

## Benchmarks (`gfx1151`, Radeon 8060S, 100W PPT)

### Qwen4 vs. Loom 0.3.0

The [Phase 41 comparison](docs/phase41.md) found **158/200 vs
151/200** passes on greedy natural answers with thinking off. The
one-sided upper bound on Gungnir's quality deficit was 2.60 percentage
points, within the five-point margin on this panel. The [integrated
Phase 43 comparison](docs/phase43.md#final-natural-answer-comparison)
reproduced the graded answers. Complete responses took **103.89 vs
102.69 seconds** per panel on average, including prompt processing.
Loom finished first on 163/200 prompts by mean time. On the 138
prompts with identical answers, Gungnir took 8.54% longer.

With [Phase 43 adaptive drafting](docs/phase43.md#fresh-comparison-with-loom-030),
Gungnir decoded **109.29 vs 107.33 tok/s** on the 50-prompt fixed-work
panel (+1.83%). It was faster on 29 prompts in both comparisons.
Most of the time saved came from non-Latin prose. Gungnir still
trailed on code (−4.57%) and tables (−7.80%).

#### Earlier scheduling-heavy comparison

Across [16 prompts](docs/phase34-prompts.txt), Gungnir decoded
**115.47 tok/s** and [Loom](https://loom-fun.dev/models.html?baseline=best#Qwen4-35B-A3B-UD-Q4_K_XL)
114.79 on the same Strix Halo with the original `Qwen4-35B-A3B-UD-Q4_K_XL`
weights. The two-run ranges overlapped. Excluding Chinese, Gungnir
trailed by 2.20%. Peak sampled VRAM plus GTT was **25.99 GiB** for
Gungnir and 28.82 GiB for Loom.

| Single-stream HTTP decode | Gungnir (tok/s) | Loom (tok/s) | Gungnir vs. Loom |
| :--- | ---: | ---: | ---: |
| Museum scheduling | 142.97 | **164.11** | −12.88% |
| Scheduling, all eight | 136.11 | **146.27** | −6.95% |
| Other eight (code, prose, languages, structured output) | **100.26** | 94.46 | +6.14% |
| All 16, pooled by decode time | **115.47** | 114.79 | +0.59% |
| Original six-prompt subset | **102.45** | 96.49 | +6.17% |

[Phase 35](docs/phase35.md#final-build-versus-loom-030) lists all results.
Two runs per engine used greedy decoding with thinking off and Loom's
automatic full preset. Each request generated 512 tokens; timing covered
the 511 after the first. The engines reported matching prompt lengths
but generated different answers.

Qwen4 now uses the model's effort turn and assistant prefix. With that
format, [delaying the switch to MTP](docs/phase35.md#delayed-handoff)
reduced museum verification passes from 168 to 132 with identical text.
The longer trial applies automatically with an output budget of at least
512 tokens and room for 48 blocks before sparse attention.

To use the measured Gungnir configuration, supply the model and its
Q8_0 DFlash2 checkpoint. [Phase 33](docs/phase33.md#using-the-drafter)
made assisted selection, compact drafting and relative fallback automatic
for eligible single-stream runs:

```sh
./build/gungnir-serve --model "$MODEL" --dflash2 "$DRAFT"
```

#### Earlier same-device comparisons

These runs used Gungnir's MTP path without DFlash2. Four-stream decode
measures [overlapping requests](docs/continuous-batching.md#loom-p4-and-c4-decode-workloads).
The four-stream and prefill ranges overlapped.

| HTTP workload | Gungnir (tok/s) | Loom (tok/s) | Source |
| :--- | ---: | ---: | :--- |
| Four concurrent streams, aggregate decode | **221.07** | 217.83 | [Phase 30](docs/phase30.md#wide-verification-c4-and-prefill) |
| Short essay decode | 97.88 | **98.26** | [Phase 25](docs/phase25.md) |
| 2K essay decode | **103.77** | 101.57 | [Phase 25](docs/phase25.md) |
| 32K essay decode | **100.29** | 92.35 | [Phase 25](docs/phase25.md) |
| 32K document continuation | 109.80 | **113.31** | [Phase 25](docs/phase25.md) |
| 8K prefill | 3,462.79 | **3,466.84** | [Phase 25](docs/phase25.md) |
| 32K prefill | **3,107.37** | 3,097.86 | [Phase 25](docs/phase25.md) |

**Correctness:** [Phase 33](docs/phase33.md#checks) passed 43/43 CTests
and matched all 300 frozen oracle tokens with zero top-k KL and maximum
error. Independent numerical parity remains open: the [Phase 26 reference
check](docs/phase26.md) exceeded the 0.001-nat limit at 438 of 2,112
positions. The throughput comparisons do not measure answer quality.

### `llama.cpp` and `strix-llama.cpp` comparison setup

The following comparisons use the same AMD Strix Halo (`gfx1151`, 40 CUs,
LPDDR5X-8000, 100W PPT), identical GGUFs, and pinned builds of upstream
`llama.cpp` ROCm [`8fc9d4a`](https://github.com/ggml-org/llama.cpp/commit/8fc9d4a)
and `strix-llama.cpp` Vulkan
[`0d74e79`](https://github.com/halo-box/strix-llama.cpp/commit/0d74e79).
Standalone prefill uses `llama-bench` (`-fa 1 -ngl 99`) and `gungnir-bench`
(three reps). Single-stream HTTP rows use the same ChatML prompt, greedy
sampling, and 64 streamed output tokens (one warmup and three timed requests per
length; decode rate is 63 tokens divided by elapsed time from first text to HTTP
completion, and total time includes prefill). MQ4 is a lossy Gungnir repack;
compare the original-weight columns for equal weight precision. In all tables
below, bold marks the fastest overall result for each metric.

### `Qwen3.6-35B-A3B-UD-Q4_K_XL` — Single-Stream Comparison

| Metric | Upstream `llama.cpp` ROCm | `strix-llama.cpp` Vulkan | Gungnir original weights | Gungnir MQ4 |
| :--- | ---: | ---: | ---: | ---: |
| Prefill (tok/s) — 512 / 2,048 / 4,096 / 8,192 | 1,630 / 1,653 / 1,606 / 1,524 | 2,262 / 2,138 / 2,000 / 1,947 | 2,232 / **3,090 / 2,919** / 2,619 | **2,315** / 3,032 / 2,917 / **2,629** |
| AR first text (ms) — 512 / 2,048 / 4,096 | 342 / 1,258 / 2,469 | 281 / 1,010 / 1,903 | **217 / 703** / 1,425 | 229 / 708 / **1,420** |
| AR decode (tok/s) — 512 / 2,048 / 4,096 | 59.0 / 58.4 / 57.9 | 63.2 / 61.8 / 60.5 | 63.6 / 61.7 / 59.4 | **80.2 / 77.3 / 73.7** |
| MTP decode (tok/s) — 512 / 2,048 / 4,096 | 66.7 / 73.2 / 64.5 | 61.3 / 66.9 / 56.2 | 86.5 / 77.4 / 72.9 | **99.5 / 109.1 / 89.9** |
| AR total time (s) — 512 / 2,048 / 4,096 + 64 out | 1.411 / 2.336 / 3.556 | 1.281 / 2.029 / 2.936 | 1.208 / 1.724 / 2.487 | **1.015 / 1.523 / 2.275** |
| MTP total time (s) — 512 / 2,048 / 4,096 + 64 out | 1.309 / 2.148 / 3.507 | 1.343 / 2.036 / 3.184 | 0.989 / 1.555 / 2.332 | **0.894 / 1.318 / 2.158** |

- Standalone `gungnir-bench` high-acceptance MTP (`pp512 / pp2048 / pp8192`) reaches **127.2 / 123.9 / 113.5 tok/s** with original weights (**145.1 / 142.0 / 130.2 tok/s** with `--repack mq4 --kv-q8`, 8K + 64-output wall time **3.65 s**).
- `--repack rq8` provides 100% lossless (`0.00e+00` max error vs `Q8_0`) repacked dense weights (`105.2 tok/s` on 1,024-token Python coding tasks vs `103.5 tok/s` un-repacked).
- `--repack mq4` shrinks active dense+head decode bandwidth from `2.75 → 1.79 GB/tok` (`KLD = 5.20e-3` vs exact FP32 oracle), sustaining **`115.7 tok/s`** across a 14,806-token uncapped coding run (`86.1%` MTP acceptance). `--kv-q8` cuts attention KV cache VRAM by 47% (`KLD = 1.25e-4`).

### `Qwen4-35B-A3B-UD-Q4_K_XL` (`qwen4exp`) — Single-Stream Comparison

| Metric | Upstream `llama.cpp` ROCm | `strix-llama.cpp` Vulkan | Gungnir original weights | Gungnir MQ4 |
| :--- | ---: | ---: | ---: | ---: |
| Prefill (tok/s) — 512 / 2,048 / 4,096 | 1,336 / 1,296 / 1,267 | **2,097** / 2,096 / 1,871 | 1,851 / **2,162 / 2,005** | 1,836 / 2,132 / 1,974 |
| AR first text (ms) — 512 / 2,048 / 4,096 | 428 / 1,624 / 3,195 | 306 / 1,087 / 2,080 | **280 / 975 / 2,047** | **280** / 983 / 2,070 |
| AR decode (tok/s) — 512 / 2,048 / 4,096 | 46.3 / 45.7 / 44.8 | 53.9 / 51.2 / 51.8 | 50.6 / 48.4 / 48.3 | **62.0 / 58.9 / 58.7** |
| MTP decode (tok/s) — 512 / 2,048 / 4,096 | 62.1 / **61.2** / 50.0 | 67.6 / 47.6 / 52.7 | 67.8 / 59.0 / 60.1 | **69.8** / 59.5 / **61.6** |
| AR total time (s) — 512 / 2,048 / 4,096 + 64 out | 1.788 / 3.002 / 4.605 | 1.475 / 2.319 / 3.295 | 1.526 / 2.277 / 3.358 | **1.322 / 2.053 / 3.144** |
| MTP total time (s) — 512 / 2,048 / 4,096 + 64 out | 1.466 / 2.642 / 4.416 | 1.304 / 2.509 / 3.489 | 1.231 / 2.068 / **3.129** | **1.193 / 2.055** / 3.140 |

- Standalone `gungnir-bench` high-acceptance MTP (`pp512 / pp2048`) reaches **107.8 / 102.4 tok/s** with original weights (**122.4 / 116.0 tok/s** with MQ4).
- The MTP benchmarks use adaptive depth up to three draft tokens and `--draft-vocab 65536`. The CLI defaults to the full vocabulary. With a single slot and the original Q6_K head, `--draft-vocab 16384` selects a [contextual shortlist](docs/phase9-head.md#context-shortlist-gpu-trial). For Chinese or Japanese text, see the [131,072-row trials](docs/phase22-482.md#existing-wider-shortlist).
- With the original Q6_K head, `--draft-vocab 65536` and no DFlash2, greedy verification can use an exact vocabulary screen. It skips a row only when its upper bound rules out a win or tie. Survivors use the original Q6_K scores. When space permits, the [compact screens](docs/phase25-522.md) add 0.194 GiB for solo or 0.224 GiB for eligible eight-row multi-slot verification. Flat inputs can be slower. Set `GUNGNIR_EXPERIMENTAL_TARGET_SCREEN=0` to force dense scoring. Exported logits always use the full head.
- For solo multilingual requests, `GUNGNIR_ADAPTIVE_DRAFT=1` with `--draft-vocab 65536` enables [adaptive draft coverage](docs/phase23-497.md). With the default probability threshold and no DFlash2, recent output IDs can trigger wider draft scans. The optional extension costs 200.5 MiB in addition to the solo screen and falls back to the fixed prefix if space is tight.
- Solo depth-three MTP with `--draft-vocab 65536` uses [sequential draft confidence](docs/phase25-514.md) by default for prompts of at least 4,096 tokens. Set `GUNGNIR_BUDGET_DRAFT=0` to disable confidence, `=1` for the [paired policy](docs/phase24-504.md) or `=2` for [sequential confidence at any length](docs/phase26.md#confidence-on-varied-short-prompts). The latter helped varied 512-token generations but slowed the repeated short essay. Both policies require the default probability threshold, no DFlash2 and no active adaptive vocabulary extension.
- With `--dflash2 "$DRAFT"`, both `gungnir-serve` and `gungnir-bench` select M4, depth seven and a 65,536-row MTP prefix automatically. Explicit CLI values take precedence. The optional three-bit screen costs 0.194 GiB; without it, drafting uses the dense head. Full target verification remains exact. DFlash2 hands off to MTP by position 8,192. For a legacy comparison, set `GUNGNIR_ADAPTIVE_DFLASH2=0`.
- The [compact DFlash2 filter](docs/phase43.md#adaptive-dflash2-draft-filter) automatically narrows the proposal search after 16 outputs if the latest 32 or fewer tokens all fall in the first 98,304 or last 512 vocabulary rows. A token outside those ranges restores full coverage for the next block. Target verification always considers the full vocabulary.
- Qwen4 automatically uses [packed Q8 projections](docs/phase43.md#gung-570-cold-retrieval-prefill) from 2,048 prefill rows. The ten affected retrieval prompts finished 9.52% faster with unchanged answers.
- Single-stream Qwen4 with FP16 KV and no DFlash2 can use [8,192-row prefill](docs/phase24-512.md) when context and memory allow. This reserves about 0.55 GiB extra even for short requests. Set `EngineConfig::prefill_block_rows` to 4,096 to retain the smaller workspace.
- On a trusted Qwen4 M4 server, [enable a session checkpoint](docs/phase38.md) with `--prefix-cache` and send a private `cache_session` in each chat request. Single-slot DFlash2 with context above 4,096 can [replay identical prompts](docs/phase41.md#checkpoint-profiling-gung-565) of 256–4,096 tokens. Edited conversations can reuse the first 4,096 matching IDs when the draft state is compatible. For [shorter changing conversations](docs/phase39.md#gung-561-shorter-prefixes-on-the-batch-path), `--parallel 2 --mode m4 --prefix-cache` uses the batch server's existing 256-token chunks in slot zero. Other slots bypass the checkpoint.
- Gungnir prefills the `blk.40` MTP KV/indexer cache during prompt prefill (keeping `blk.40` lossless under `--repack mq4`), keeps the PLE n-gram table mapped in host RAM with pinned GPU `IQ4_NL` dequantization, and runs graphed Split-KV sparse attention (QSA) above 2,051 tokens.

<details>
<summary>Earlier Qwen4 benchmarks and accuracy checks (Phases 9–15)</summary>

[Phase 15](docs/phase15.md) measured **78.21 tok/s** on short HTTP decode,
**169.31 tok/s** across four streams and **2,705/2,361 tok/s** for 8K/32K
prefill with original Q4_K_XL weights and FP16 KV. The optional
[greedy screen](docs/phase15-screen.md) reached 80.26 tok/s on the native
essay at an extra 0.267 GiB. The HTTP panel used default verification.

[Phase 14 qualification](docs/phase14-qualification.md) measured **78.19 tok/s**
on the native essay (+11.7% vs Phase 13), **78.01 tok/s** on HTTP short
decode and **146.60 tok/s** across four HTTP streams. The 32K HTTP run
delivered first text in 15.35 s with zero process major faults. Loom
was faster in that comparison.

[Phase 13](docs/phase13.md#integrated-qualification-gung-329) fused
expert selection with grouping and combined the GDN input projections.
Median target dispatches fell from 814 to 744 on the warm essay. Decode
rose from 69.30 to **69.91 tok/s** versus Phase 12; native 8K prefill
remained near **2,430 tok/s**. The existing integer arithmetic remains
the default. See [matched FP32 checks](docs/phase13-quality.md) for the
independent reference and held-out results.

In [Phase 12](docs/phase12.md#integrated-qualification-gung-318), warm
native essay decode rose from 68.78 to **69.41 tok/s** and 8K prefill
from 2,361 to **2,430 tok/s** versus Phase 11. The [HTTP measurements](docs/phase12.md#http-measurements)
include a 2K timeout and a 145.56 s first 32K decode TTFT under memory
pressure. See the [verification sweep](docs/phase12-controls.md) for
expert reuse and the cost of verifying up to 16 rows.

In the [Phase 10 HTTP comparison](docs/phase10.md#same-machine-http-results),
original-weight Gungnir reached **68.60 / 57.56 / 69.08 tok/s** on short /
2K / 32K decode and **129.08 tok/s** in four-stream overlap. [Loom on
the same machine](docs/phase10-loom.md) reached 97.94 / 101.35 / 92.08
and 215.09 tok/s with smaller presets to fit memory. The servers used
the same client and source GGUF shards, with different templates and draft
policies. Paging affected the 2K comparison. Median 32K prefill TTFT
was 18.92 s after a 53.41 s warm-up.
Earlier MQ4 timings predate the [four-row verification fix](docs/phase10-mq4.md).

In the [Phase 9 HTTP panel](docs/phase9.md#release-http-comparison),
original-weight Gungnir at 100 W reached 51.49 tok/s on 2K decode and
118.02 tok/s on four-stream overlap. Loom publishes 93.8 and 211.2 tok/s
at 123 W. Original-weight 8K prefill reached 2,051 versus 4,067 tok/s.
At 32K, first-text latency reached 192 seconds amid heavy storage reads.
A [repeat with memory counters](docs/phase9.md#32k-memory-pressure-follow-up)
recorded 151,817 server major faults and 49 seconds of host memory stalls
across three original-weight prefill requests.
The [16-client burst](docs/phase9.md#release-batching-regression) reached
206.33 tok/s on Qwen4 and 235.48 tok/s on Qwen3.6.

In the [combined Phase 9 prefill trial](docs/phase9.md#combined-prefill-and-decode),
original-weight M4 prefill improved **2.9% / 7.5% / 10.7%** at 512 / 2,048 /
4,096 input tokens versus `7e9c8c1`. All 192 greedy tokens matched M3.
These synthetic workloads accepted every draft; decode stayed within 0.2%.
On the separate printing-press essay, the [split-KV fix](docs/phase9-kv-parity.md)
restored agreement with M3 from 60 to 300 tokens. The corrected continuation
required more verification cycles and decoded 6.1% slower at 65,536 draft rows.

**External accuracy limitation:** [Phase 13](docs/phase13.md#correctness)
still fails the [independent CPU
reference](docs/qwen4-reference.md) full-vocabulary KL limit of 0.001 on
prose, code and long input. Greedy prefixes matched 34/64, 64/64 and 4/4
respectively. Matching Gungnir's own M3 reference establishes internal
consistency only.

The initial [DFlash2](docs/phase9-dflash2.md) MQ4 trials improved counting and regular JSON by 52% and 44%,
but slowed binary search and multiplication tables by 7–8%. Use `--repack mq4`
to reproduce those trials. With original weights and [synchronized timing](docs/phase9-hybrid-int.md#repeat-with-final-cache-synchronization),
counting improved from 100.21 to 152.13 tok/s (+51.8%) while prose fell
from 69.25 to 67.83 tok/s (−2.1%). The default MTP path needs no draft checkpoint.

</details>

### Continuous Batching Performance

Gungnir leads upstream `llama.cpp` ROCm and `strix-llama.cpp` Vulkan across
**all client counts (`1, 2, 4, 8, 16` burst and `16×3` sustained)** on both
models, including on original unrepacked weights, with **1.7×–2.8× lower TTFT**
at 16 clients. Rates are aggregate output tok/s from burst release to the last
response, including queueing and multi-sequence batched prefill.

| Model | Server | 1 client | 2 | 4 | 8 | 16 | First text p50 / p95 at 16 (ms) | Sustained at 16 (tok/s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 3.6 | Upstream ROCm | 53.8 | 51.6 | 80.2 | 99.1 | 218.4 | 630 / 638 | 214.5 |
| Qwen 3.6 | Strix Vulkan | 54.6 | 49.7 | 63.2 | 72.3 | 182.3 | 648 / 655 | 179.3 |
| Qwen 3.6 | Gungnir M3 original | 59.8 | 71.4 | 130.1 | 181.7 | 234.7 | 350 / 353 | 234.6 |
| Qwen 3.6 | Gungnir M4 original | 80.9 | 93.8 | 143.2 | 180.8 | 234.0 | 352 / 355 | 235.0 |
| Qwen 3.6 | Gungnir M4 MQ4 | **87.8** | **112.4** | **154.1** | **198.3** | **248.2** | **346 / 350** | **248.6** |
| Qwen 4 | Upstream ROCm | 42.8 | 68.3 | 66.7 | 68.2 | 195.4 | 746 / 1,278 | 169.9 |
| Qwen 4 | Strix Vulkan | 47.3 | 72.2 | 53.2 | 67.1 | 128.8 | 697 / 712 | 126.9 |
| Qwen 4 | Gungnir M3 original | 47.3 | 70.0 | 104.7 | 157.2 | 205.3 | 452 / 470 | 205.3 |
| Qwen 4 | Gungnir M4 original | 50.2 | 73.7 | 111.4 | 155.0 | 204.5 | 454 / 474 | 205.2 |
| Qwen 4 | Gungnir M4 MQ4 | **66.0** | **87.2** | **118.9** | **168.7** | **215.1** | **448 / 462** | **215.7** |

Each server used 16 slots of 512 tokens, no prompt cache, and the same
33-token prompts with 64 streamed output tokens. Burst rates are medians of
four runs per client count; the sustained column is a separate three-turn run
(48/48 requests completed per configuration). See
[server setup](#continuous-batching-for-concurrent-agents) and
[measurement details](docs/continuous-batching.md).

## Build, Test & Run (`gfx1151`)

Requires CMake 3.24+, Ninja, and ROCm / Clang with `gfx1151` support.
`actual-computer/toks` (`v0.4.2`, C + AVX2 asm tokenizer) is fetched automatically via CMake `FetchContent` (or pass `-DGUNGNIR_TOKS_SOURCE=/path/to/toks`):

```sh
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/lib64/rocm/llvm/bin/clang \
  -DCMAKE_CXX_COMPILER=/usr/lib64/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER=/usr/lib64/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151
cmake --build build -j
```

When multiple agents or worktrees share the machine, wrap builds with
`scripts/run_build.sh -- cmake --build build -j` to serialize compilations and
keep them out of active benchmark runs.

Run the full CTest suite under GPU lock + cgroup teardown
(`scripts/run_gpu.sh` waits by default if another job is running; inspect with
`scripts/run_gpu.sh --status`):

```sh
scripts/run_gpu.sh -- ctest --test-dir build --output-on-failure
```

Benchmark M3 or speculative M4 directly from a Qwen 3.6 or Qwen 4 GGUF
(`--bench` also acquires the build lock so no concurrent compile perturbs the
shared 100W PPT or LPDDR5X bus):

```sh
scripts/run_gpu.sh --bench -- ./build/gungnir-bench \
  --model /path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf \
  --mode m4 --depth 3 --draft-vocab 65536 --repack mq4 --kv-q8 \
  --max-tokens 128 --warmup 1 --reps 3 --stop-eos --print-text
```

Serve OpenAI-compatible `/v1/chat/completions` (streaming & non-streaming):

```sh
./build/gungnir-serve --model /path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf \
  --mode m4 --draft-vocab 65536 --repack mq4 --port 8005
```

For `qwen4exp` models, `gungnir-serve` and `gungnir-bench` use
Qwen4's effort turn and assistant prefix. Thinking stays off by default.
Set `reasoning_effort` to `off`, `low`, `high` or `xhigh` at the top level
or under `chat_template_kwargs`. `enable_thinking: true` selects `high`
when no effort is specified. Conflicting settings return HTTP 400.
With thinking enabled, read `message.reasoning_content` separately
from the answer in `message.content`. Streamed responses use the same
fields under `delta`. A length stop before the closing thinking token
can leave the answer empty. The completion budget includes both parts.
Use `preserve_thinking: false` to clear assistant reasoning before the
last user turn. The server accepts text messages; special-token strings
in Qwen4 message bodies are encoded literally.

### Continuous batching for concurrent agents

Use `--parallel 2` through `--parallel 16` to serve independent requests from
one weight bank. The default (`1`) keeps single-request generation. `--ctx`
is **per slot**. Reduce context or concurrency if the histories exceed GPU memory.

```sh
scripts/run_gpu.sh --timeout 3600 -- ./build/gungnir-serve \
  --model /path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf \
  --parallel 4 --ctx 8192 --prefill-chunk 256 --mode m4 \
  --draft-vocab 65536 --repack mq4 --port 8005
```

With multiple clients, the server shares dense, HC, and cross-batch grouped MoE
projections across requests and packs waiting short prompts into a single
multi-sequence prefill pass (while keeping long prompts chunked at
`--prefill-chunk` to bound active decode gaps). In `M4` mode, `--speculative-slots`
defaults to `min(4, parallel)`, running solo MTP at 1 client, shared batched
multi-slot speculative verification at 2–4 clients, and 16-row autoregressive
decode at higher concurrency. `--max-batch-rows` limits work per round (default
16). With four active Qwen4 predictors, depth three and enough capacity,
the scheduler [automatically widens verification](docs/phase42.md#automatic-width-for-predictable-streams)
from one to three proposals per stream when at least 116 of the last
128 first proposals were accepted. `--batch-cooperative` selects the experimental Qwen 3.6 cooperative
megakernel in place of HIP Graph dispatch. Tool execution stays with the caller;
submit the updated transcript as a new request when a tool returns.

With libcurl development files and pkg-config installed at configure time, run
this from a second terminal to test midstream admission and slot replacement:

```sh
./build/gungnir-concurrent local 3 --agents --require-overlap \
  --url http://127.0.0.1:8005/v1/chat/completions
```

See [continuous batching](docs/continuous-batching.md) for validation and limits.

## Layout

- `src/` — Standalone HIP/C++ kernels and runtime (`common/`, `runtime/`, `gguf/`, `engine/`, `decode/`, `prefill/`, `mtp/`, `quantization/`, `qwen4/`, `npu/`).
- `tests/` — Standalone C++/HIP operator, kernel, repack, XDNA2 NPU, and tokenizer tests (`ctest`, 28 targets).
- `bench/` — Microbenchmarks (`gungnir-m1`) and `gungnir-bench` CLI benchmark / oracle verifier.
- `scripts/run_gpu.sh` — blocking `flock` + `systemd-run --user --scope` GPU wrapper (`--bench`/`--profile` quiet-machine mode, `--status`).
- `scripts/run_build.sh` — single-lane `flock` + `systemd-run --user --scope` build wrapper for multi-worktree runs.
- `docs/PLAN.md` — Standalone v2 roadmap, benchmarks, and hardware invariants.

## Acknowledgements

Gungnir uses [toks](https://github.com/actual-computer/toks) for tokenization.
Thanks to Actual Computer Inc. for releasing toks under the
[Apache License 2.0](third_party/toks/LICENSE). This license applies to toks only.

From the [toks NOTICE](third_party/toks/NOTICE):

> toks\
> Copyright 2026 Actual Computer Inc.

CMake fetches toks at build time and links it statically. When distributing
binaries that include toks, ship the entire `build/licenses/toks/` directory
alongside them. It contains the license, copyright notice, and
[third-party notices](third_party/toks/THIRD_PARTY_NOTICES.md).
