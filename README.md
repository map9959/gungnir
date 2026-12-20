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

## Build & Test (`gfx1151`)

Requires CMake 3.24+, Ninja, and ROCm / TheRock with `gfx1151` support:

```sh
export ROCM_PATH=/path/to/rocm
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++" \
  -DCMAKE_CXX_COMPILER="$ROCM_PATH/llvm/bin/clang++" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151
cmake --build build -j
```

Run GPU operator tests under exclusive GPU lock + cgroup teardown:

```sh
scripts/run_gpu.sh -- ctest --test-dir build --output-on-failure
```

Capture kernel trace / stats with `rocprofv3`:

```sh
scripts/run_gpu.sh --profile /tmp/opencode/prof -- ./build/gungnir-m1
```

## Layout

- `src/` — Standalone HIP/C++ kernels (`common/`, `runtime/`, `decode/`, `prefill/`, `mtp/`, `quantization/`, and upcoming `gguf/` + `engine/`).
- `tests/gpu/` — Standalone C++/HIP operator and pipeline tests (`ctest`).
- `bench/` — Microbenchmarks, ISA probes, and upcoming `gungnir-bench` ABBA driver.
- `scripts/run_gpu.sh` — `flock` + `systemd-run --user --scope` GPU wrapper.
- `docs/PLAN.md` — Standalone v2 roadmap and hardware invariants.
