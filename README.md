# Gungnir

Standalone C++/HIP megakernel inference engine for AMD Strix Halo (`gfx1151`),
built from scratch with zero `llama.cpp`/`ggml` dependency and zero Python in
the inference or benchmark loop.

See [`docs/PLAN.md`](docs/PLAN.md) for the standalone v2 architecture and
execution milestones, and [`docs/architecture/inference-performance.md`](docs/architecture/inference-performance.md)
for Strix Halo bandwidth math and empirical findings.

## Benchmarks (`gfx1151`, Radeon 8060S, 100W PPT)

The single-request benchmarks use three-repetition medians on AMD Strix Halo
(`gfx1151`, 40 CUs, LPDDR5X-8000, 100W PPT). Continuous batching results below
measure concurrent HTTP requests.

### `Qwen3.6-35B-A3B-UD-Q4_K_XL` — Engine Comparison

| Metric | Upstream `llama.cpp` ROCm | `strix-llama.cpp` Vulkan (`4e0d91775`) | Gungnir (`--repack none`, lossless) | Gungnir (`--repack mq4`) |
| :--- | ---: | ---: | ---: | ---: |
| **`pp512` prefill** | ~1,380 tok/s | 1,731 tok/s | **2,286 tok/s** | **2,317 tok/s** |
| **`pp2048` prefill** | ~1,650 tok/s | 2,194 tok/s | **3,012 tok/s** | **3,020 tok/s** (peak) |
| **`pp4096` prefill** | ~1,600 tok/s | 2,121 tok/s | **2,987 tok/s** (peak) | **2,892 tok/s** |
| **`pp8192` prefill** | ~1,580 tok/s | 1,943 tok/s | **2,694 tok/s** | **2,625 tok/s** |
| **Short AR decode (`m3`)** | ~55 tok/s | 64.2 tok/s | 63.4 tok/s | **80.5 tok/s** (+25% vs Vulkan) |
| **M4 speculative (`depth=3`, `dv=65536`, prose/code)** | — | — | **87.5–105.2 tok/s** | **94.9–125.1 tok/s** |
| **M4 speculative (`pp512` / `pp2048` / `pp8192`)** | — | 62.3 / 59.6 tok/s (AR) | **127.2 / 123.9 / 113.5 tok/s** | **145.1 / 142.0 / 130.2 tok/s** (`--kv-q8`) |
| **8K prompt + 64 output wall time** | — | 5.29 s | 3.68 s | **3.65 s** |

- `--repack rq8` provides 100% lossless (`0.00e+00` max error vs `Q8_0`) repacked dense weights (`105.2 tok/s` on 1,024-token Python coding tasks vs `103.5 tok/s` un-repacked).
- `--repack mq4` shrinks active dense+head decode bandwidth from `2.75 → 1.79 GB/tok` (`KLD = 5.20e-3` vs exact FP32 oracle), sustaining **`115.7 tok/s`** across a 14,806-token uncapped coding run (`86.1%` MTP acceptance).
- `--kv-q8` cuts attention KV cache VRAM by 47% (`KLD = 1.25e-4`).

### `Qwen4-35B-A3B-UD-Q4_K_XL` (`qwen4exp`) — Single-stream comparison

All three servers used the same two-shard GGUF, ChatML prompt, greedy sampling
and 64 streamed output tokens. Each cell lists medians for **512 / 2,048 / 4,096**
input tokens, with one warmup and three timed requests per length.

| Single stream | Upstream `llama.cpp` ROCm | `strix-llama.cpp` Vulkan | Gungnir original weights | Gungnir MQ4 |
| :--- | ---: | ---: | ---: | ---: |
| AR first text (ms) | 428 / 1,624 / 3,195 | 306 / 1,087 / 2,080 | 301 / 1,091 / 2,729 | 304 / 1,089 / 2,726 |
| AR decode (tok/s) | 46.3 / 45.7 / 44.8 | 53.9 / 51.2 / 51.8 | 42.4 / 28.9 / 28.4 | 59.1 / 35.8 / 34.6 |
| MTP decode (tok/s) | 62.1 / 61.2 / 50.0 | 67.6 / 47.6 / 52.7 | 47.5 / 45.2 / 41.9 | 56.1 / 44.5 / 44.0 |
| AR total time (s) | 1.788 / 3.002 / 4.605 | 1.475 / 2.319 / 3.295 | 1.785 / 3.273 / 4.950 | 1.368 / 2.850 / 4.547 |
| MTP total time (s) | 1.466 / 2.642 / 4.416 | 1.304 / 2.509 / 3.489 | 1.634 / 2.507 / 4.259 | 1.430 / 2.520 / 4.180 |

Decode rate is 63 tokens divided by elapsed time from first text to HTTP
completion. Total time includes prefill. MTP uses up to three draft tokens;
Gungnir uses a 65,536-token draft vocabulary. Gungnir keeps the PLE n-gram
table mapped in host RAM and switches to sparse attention above 2,051 tokens.

The Qwen 4 single-stream and both batching comparisons use upstream `llama.cpp`
[`8fc9d4a`](https://github.com/ggml-org/llama.cpp/commit/8fc9d4a) and
`strix-llama.cpp` [`0d74e79`](https://github.com/halo-box/strix-llama.cpp/commit/0d74e79).
MQ4 is a lossy Gungnir repack; compare the original-weight columns for equal weight precision.

For context, earlier Gungnir-only MQ4 benchmarks measured **1,732 / 1,862 /
1,509 tok/s** prefill at the same lengths and **92.6 tok/s** MTP decode
with 79.3% draft acceptance on a different workload.

### Continuous batching performance

Gungnir led at **4 and 8 clients** on both models with original weights.
Upstream ROCm led at **16 clients**. Rates are aggregate output tok/s from
burst release to the last response, including queueing and prefill.

| Model | Server | 1 client | 2 | 4 | 8 | 16 | First text p50 / p95 at 16 (ms) | Sustained at 16 (tok/s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 3.6 | Upstream ROCm | 53.8 | 51.6 | 80.2 | 99.1 | 218.4 | 630 / 638 | 214.5 |
| Qwen 3.6 | Strix Vulkan | 54.6 | 49.7 | 63.2 | 72.3 | 182.3 | 648 / 655 | 179.3 |
| Qwen 3.6 | Gungnir M3 original | 60.0 | 67.1 | 111.7 | 141.2 | 160.6 | 717 / 1,384 | 162.5 |
| Qwen 3.6 | Gungnir M4 MQ4 | 87.3 | 88.3 | 122.9 | 147.6 | 166.4 | 718 / 1,387 | 167.3 |
| Qwen 4 | Upstream ROCm | 42.8 | 68.3 | 66.7 | 68.2 | 195.4 | 746 / 1,278 | 169.9 |
| Qwen 4 | Strix Vulkan | 47.3 | 72.2 | 53.2 | 67.1 | 128.8 | 697 / 712 | 126.9 |
| Qwen 4 | Gungnir M3 original | 40.9 | 62.3 | 93.4 | 113.8 | 130.9 | 826 / 1,588 | 131.6 |
| Qwen 4 | Gungnir M4 MQ4 | 56.6 | 80.4 | 107.8 | 133.4 | 159.0 | 787 / 1,513 | 159.7 |

Each server used 16 slots of 512 tokens, no prompt cache, and the same
33-token prompts with 64 streamed output tokens. Burst rates are medians of
four runs per client count. Results varied most at intermediate widths:
at eight Qwen 4 clients, upstream ranged from 66.7 to 138.4 tok/s, Strix
from 66.7 to 127.2, and Gungnir M3 from 110.3 to 113.9.
The sustained column is a separate three-turn run (48/48 requests completed
per configuration). See [server setup](#continuous-batching-for-concurrent-agents)
and [measurement details](docs/continuous-batching.md).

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

Run all 28 GPU, NPU, and tokenizer tests under GPU lock + cgroup teardown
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

With multiple clients the server shares decode projections across requests.
M4 can speculate when the first slot starts alone. It switches to autoregressive
decode as other clients join. `--max-batch-rows` limits work per round (default
16). `--batch-cooperative` selects the experimental Qwen 3.6 cooperative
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
