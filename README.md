# Gungnir

Standalone C++/HIP megakernel inference engine for AMD Strix Halo (`gfx1151`),
built from scratch with zero `llama.cpp`/`ggml` dependency and zero Python in
the inference or benchmark loop.

See [`docs/PLAN.md`](docs/PLAN.md) for the standalone v2 architecture and
execution milestones, and [`docs/architecture/inference-performance.md`](docs/architecture/inference-performance.md)
for Strix Halo bandwidth math and empirical findings.

> **Historical archive:** The pre-rewrite repository (custom Python optimization
> harness, `llama.cpp` `4e0d9177` bridges, `src/experimental/` probes, and
> historical benchmark reports) is preserved at git tag
> **`archive/pre-standalone-rewrite`** (`97a56e5`).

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

Run all 23 GPU & tokenizer tests under exclusive GPU lock + cgroup teardown:

```sh
scripts/run_gpu.sh -- ctest --test-dir build --output-on-failure
```

Benchmark M3 or speculative M4 directly from a GGUF:

```sh
scripts/run_gpu.sh -- ./build/gungnir-bench \
  --model /path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf \
  --mode m4 --depth 3 --max-tokens 128 --warmup 1 --reps 3 --print-text
```

Serve OpenAI-compatible `/v1/chat/completions` (streaming & non-streaming):

```sh
./build/gungnir-serve --model /path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf --mode m4 --port 8005
```

## Layout

- `src/` — Standalone HIP/C++ kernels (`common/`, `runtime/`, `decode/`, `prefill/`, `mtp/`, `quantization/`, and upcoming `gguf/` + `engine/`).
- `tests/gpu/` — Standalone C++/HIP operator and pipeline tests (`ctest`).
- `bench/` — Microbenchmarks, ISA probes, and upcoming `gungnir-bench` ABBA driver.
- `scripts/run_gpu.sh` — `flock` + `systemd-run --user --scope` GPU wrapper.
- `docs/PLAN.md` — Standalone v2 roadmap and hardware invariants.
