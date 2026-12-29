# Gungnir Agent Instructions

Gungnir is a **standalone C++/HIP megakernel inference engine** targeting AMD
Strix Halo (`gfx1151`). The entire focus of this repository is writing faster,
cleaner HIP/C++ kernels and engine code—**not** building Python orchestration,
custom job schedulers, or attestation harnesses.

Read [`docs/PLAN.md`](docs/PLAN.md) for current architecture and active tasks.

## Engineering Rules

- **C++/HIP first:** Keep inference, loading, tokenization, benchmarking, and
  tests in C++/HIP. Do not reintroduce Python orchestration frameworks, custom
  guardians, queue DAGs, or `llama.cpp`/`ggml` dependencies.
- **Formatting:** Use `clang-format` for C++/HIP formatting.
- **Fast closed-loop GPU iteration:**
  1. Work in a `git worktree` (or clean branch) for candidate kernel changes.
  2. Build incrementally with Ninja via `scripts/run_build.sh -- cmake --build build`
     (serializes builds across worktrees and avoids competing with benchmarks).
  3. Follow the [three test tiers](docs/PLAN.md#experiment-test-tiers).
     Start with relevant `ctest` cases (SNR / max-abs-err / finiteness) and
     end-to-end KLD / greedy-token checks against the reference oracle. Do not
     block valid optimizations on `-0.0` vs `+0.0` signed-zero artifacts.
  4. Run GPU tests through `scripts/run_gpu.sh` and ABBA benchmarks/profiling
     through `scripts/run_gpu.sh --bench` / `--profile` (blocking `flock` +
     `systemd-run --user --scope`; `--bench` and `--profile` also lock out
     concurrent builds for a quiet 100W PPT / LPDDR5X bus; `--status` inspects
     active lock holders). Use `rocprofv3` hardware counters (bandwidth,
     VALU/WMMA/VMEM waits, VGPR/LDS occupancy) to pick the next hypothesis.
  5. Confirm promising native wins over targeted HTTP before integration.
     Reserve full qualification and matched Loom runs for the combined build.
     Keep measured end-to-end wins; revert regressions cleanly.
- **Strix Halo (`gfx1151`) invariants:**
  - Respect the 32 GiB GPU cap / 2 GiB reserve unless explicitly overridden.
  - Native `wave32`; cap LDS occupancy calculations at 64 KiB/CU on newer ROCm
    runtimes that report 128 KiB/WGP.
  - Never use `hipMallocManaged` / `GGML_CUDA_ENABLE_UNIFIED_MEMORY` (`XNACK: 0`).
- **Profiling skill:** For performance investigations and optimization rounds,
  load `.opencode/skills/profiling-loop/SKILL.md`.

## Database and trace analysis

- Put a wall-clock limit on every ad hoc analysis. Default to
  `timeout --kill-after=5s 60s sqlite3 -readonly -bail trace.db < analysis.sql`.
  For remote work, run `timeout` on the host executing the query. Keep GPU
  lock waits (`--wait`) separate from job runtime limits (`--timeout`).
- Analyze a local copy of the completed trace whenever possible. Keep CPU and
  temporary-file traffic off the benchmark machine during timed runs.
- Check `EXPLAIN QUERY PLAN` before expensive joins. For profiler self-joins,
  [materialize and index the required columns](.opencode/skills/profiling-loop/references/gungnir.md#sqlite-trace-analysis)
  and confirm the inner lookup uses an indexed search.
- If an analysis times out or runs unexpectedly long, diagnose it before
  retrying, increasing the limit or queuing related work. Discard partial
  results and repeat any benchmark affected by interference.
