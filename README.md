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

### `Qwen4-35B-A3B-UD-Q4_K_XL` (`qwen4exp`)

Native 2-shard GGUF support (keeps shard 1's 11.5 GiB `IQ4_NL` PLE n-gram table lazily `mmap`'d in host RAM with 0 GPU VRAM), fused Hyper-Connections (`hc=4`), PLE/Engram (`blk.1`), sigmoid-gated GDN, QSA sparse attention (`top_k=2048`), and in-file `blk.40` MTP speculation:

| Metric (`Qwen4-35B-A3B-UD-Q4_K_XL`) | Gungnir (`--repack none`, lossless) | Gungnir (`--repack mq4`) |
| :--- | ---: | ---: |
| **`pp512` / `pp2048` / `pp4096` prefill** | — | **1,732 / 1,862 / 1,509 tok/s** (QSA active >2K) |
| **AR decode (`m3`)** | 39.3 tok/s | **53.6 tok/s** (peak `54.1`, +36.3%) |
| **M4 speculative (`blk.40`, `depth=3`, `dv=65536`)** | **78.9 tok/s** (`81.1%` accept) | **92.6 tok/s** (`36.5 ms/cyc`, `79.3%` accept; 1K PDE: **78.5 tok/s**) |

*(Upstream ROCm `llama.cpp` and `strix-llama.cpp` `4e0d91775` on the same machine could not load the released `Qwen4-35B-A3B` GGUF due to `unknown model architecture: 'qwen4exp'` / `unknown pre-tokenizer type: 'qwen4'`.)*

### Continuous batching performance

With 16 simultaneous clients, Gungnir delivered **166.5 tok/s on Qwen 3.6**
and **158.9 tok/s on Qwen 4**. Throughput is aggregate output tokens per
second from burst release to the last response, including queueing and prefill.

| Model | 1 client | 2 | 4 | 8 | 16 | First text p50 / p95 at 16 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 3.6 35B-A3B | 87.4 | 88.7 | 123.4 | 147.9 | **166.5** | 707 / 1,378 ms |
| Qwen 4 35B-A3B | 57.2 | 80.8 | 107.8 | 134.0 | **158.9** | 785 / 1,512 ms |

Each request used a 33-token prompt and streamed 64 output tokens. Both servers
used `--parallel 16 --ctx 512 --mode m4 --draft-vocab 65536 --repack mq4`
(lossy MQ4). Throughput is the median of four bursts per client count for
Qwen 3.6 and two for Qwen 4.

With 16 clients each submitting three requests in succession, both models
completed **48/48 requests**. Qwen 3.6 sustained **168.4 tok/s** and Qwen 4
**160.4 tok/s**. See [how to run concurrent requests](#continuous-batching-for-concurrent-agents)
and [benchmark methodology and limits](docs/continuous-batching.md).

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

Run all 28 GPU, NPU, and tokenizer tests under exclusive GPU lock + cgroup teardown:

```sh
scripts/run_gpu.sh -- ctest --test-dir build --output-on-failure
```

Benchmark M3 or speculative M4 directly from a Qwen 3.6 or Qwen 4 GGUF:

```sh
scripts/run_gpu.sh -- ./build/gungnir-bench \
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
- `scripts/run_gpu.sh` — `flock` + `systemd-run --user --scope` GPU wrapper.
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
