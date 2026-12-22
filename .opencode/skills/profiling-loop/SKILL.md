---
name: profiling-loop
description: Run fast, evidence-driven GPU kernel optimization in Gungnir. Profile hardware counters with rocprofv3, form one concrete hypothesis, gate with ctest + KLD/SNR checks, measure interleaved ABBA timings, and keep or revert.
---

# Profiling loop (KernelForge / GEAK style)

Optimize real end-to-end throughput/latency on `gfx1151`, not ceremony. Keep every
iteration tight, hardware-grounded, and reversible via git.

Read `references/gungnir.md` before GPU work.

## 1. Profile real hardware counters first

- Run the current baseline through `scripts/run_gpu.sh --profile /tmp/opencode/prof -- ...`
  using `rocprofv3` (`--kernel-trace --stats`, and hardware PMCs when diagnosing
  compute vs. memory vs. latency stalls: achieved GB/s, VALU/WMMA/VMEM waits,
  VGPR count, LDS usage, occupancy).
- Separate **prefill/TTFT** from **steady-state decode**.
- Check physical ceilings (e.g., active payload bytes ÷ ~210–230 GB/s sustained
  LPDDR5X-8000) before spending effort on a kernel already near bandwidth saturation.

## 2. Pick one high-leverage hypothesis

Write a short hypothesis before editing:

> Kernel/phase X takes Y ms per token/request. Counter evidence Z shows bottleneck W
> (e.g., launch gaps, VGPR spill, redundant KV/weight reads, unfused GDN launches).
> Change C removes W. Expected impact: Δ.

Prefer architecture-level wins (dispatch elimination / persistent megakernel,
DFlash / Draft Vocab Shortlist, fused GDN, RDNA3.5 WMMA FA, KV/weight bandwidth cuts)
over sub-1% micro-tweaks.

## 3. Implement in an isolated git worktree / branch

- Edit the HIP/C++ kernel directly; do not add new CMake flag permutations or
  Python wrapper layers.
- Build incrementally with `scripts/run_build.sh -- cmake --build build -j`.

## 4. Gate correctness before timing

- Run operator tests: `scripts/run_gpu.sh -- ctest --test-dir build -R <op> --output-on-failure`.
- Require:
  - zero NaNs/Infs,
  - bounded SNR / max-abs-error / relative tolerance against the reference,
  - end-to-end KLD and greedy token checks when touching full-model paths.
- Do **not** reject valid fusions over harmless signed-zero (`-0.0` vs `+0.0`) or
  FP reduction-order differences that pass SNR/KLD gates.
- Keep **lossless-target optimizations** (e.g., Draft Vocab Shortlist, DFlash, fused
  GDN, persistent dispatch) clearly distinguished from **precision tradeoffs**
  (e.g., `Q8_0` KV cache, 4-bit dense/head weights).

## 5. Measure paired ABBA, then keep or revert

- Run warm, interleaved ABBA timings (`gungnir-bench` / `gungnir-m1`) via
  `scripts/run_gpu.sh --bench`, recording `git rev-parse HEAD`, compiler version, prompt
  depth, and median + min/max across repetitions.
- **Keep** if correctness passes and end-to-end target metric improves without
  unacceptable regressions on long context or adverse shapes.
- **Revert** cleanly if it misses or regresses; record a brief note of what failed
  and why (e.g., VGPR cliff 65→64, LDS occupancy drop) so we don't repeat it.
