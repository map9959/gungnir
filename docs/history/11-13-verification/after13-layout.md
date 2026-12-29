# GUNG-335: channel-interleaved Q4_K gate/up

**Stop; leave this on `trial-335`.** Relative to `58e07fa` (A), `9d49b37`
(B) cost 5.7% at three rows and saved 3.0% at eight on captured routes.
On the model, three rows slowed and the eight-row median gained only
0.23% in committed tokens/s. Both fell short of the historical Phase 13
integer result (70.88 / 163.94 tok/s in the GUNG-331 comparison).

## Layout and checks

On gfx1151 a wave reads the same 16-byte fragment of 32 rows. A spaces
those addresses 1,152 bytes apart. B transposes each 32 × 72 array of
`uint4` in place after upload. One workgroup owns the tile, reads all
36 KiB into LDS, synchronizes, then writes `[fragment][channel]`.
Each wave now addresses a contiguous 512 bytes. No other GPU bank,
padding, scale changes or WMMA reordering. Only paired Q4_K gate/up
with `GUNGNIR_QWEN4_MIXED_Q4=1` changes. Both BF16 prefill tile sizes
read the new layout; the short model runs exercise the 32-row tile.
Conversion and prefill are outside the decode timings.

Release Ninja, HIP Clang 22.0.0. `qwen4-mixed` and `qwen4-kernels`
passed on both builds. B compared every fragment of the 11-expert
test banks to the original host bytes. Both builds reported identical
operator metrics, including 98.32 dB / 9.04806e-7 max absolute for
SwiGLU against rounded scalar operands, 42.42 dB for Q8 conversion,
142.91 dB / 2.57251e-9 for Q6_K down against decoded-Q8 scalar dots.

## Captured routes

Use the [Phase 13 capture](phase13-routed.md), SHA-256
`158291d4d0b3f59b887c7b571be51e05611a007b448faf8172ede988db6e6314`.
First eight cycles × 40 layers per width, one synthetic 256-expert
bank. HIP events include grouping, staging, projection, SwiGLU, Q8 and
down, excluding router, shared expert and rank sum. B restores native
bytes for the integer control and transposes before mixed intervals,
outside the events. This can change initial cache state. Each process
reports four intervals per mode. Take their median, then median [range]
across four processes per arm, ABBA then BAAB, µs/layer.

| Rows | A mixed | B mixed | A / B integer median |
|---:|---:|---:|---:|
| 3 | 190.50 [190.46–191.18] | 201.41 [201.34–201.45] | 207.65 / 207.68 |
| 4 | 235.87 [235.56–237.36] | 243.09 [243.02–243.36] | 251.39 / 251.80 |
| 8 | 352.50 [350.42–355.48] | 341.68 [341.22–341.88] | 385.28 / 382.85 |

All four paired process medians agreed in direction at each width.
Even extrapolating the eight-row difference to the 24 Q4_K layers
gives only 0.26 ms/cycle, well below the roughly 2.4 ms needed to
reach 163.94 tok/s with 162 commits in 24 cycles.

## ISA and counters

`llvm-objdump --offloading` then `-dC` on the gfx1151 image: both
`mixed_gu_detail::project` bodies contain 11 static `global_load_b128`,
four WMMA and 16 `s_waitcnt` instructions. B replaces one `v_mul_lo_u32`
with a `v_lshlrev_b64` by static count. rocprofv3 with ROCm 7.2.1
runtime and matching AQL profiler, synthetic `--screen` at eight rows
(162 calls including operator checks): both use 104 VGPRs, 512 bytes
LDS, zero scratch and average 2,048 waves; SQ_INSTS_VALU averages
10.212M → 10.210M. The new address pattern leaves register pressure
and dequantization work essentially unchanged.

Separate `GL2C_HIT_sum,GL2C_MISS_sum` pass, same synthetic screen,
mean events per projection (162 calls per width):

| Rows | A hits / misses | B hits / misses |
|---:|---:|---:|
| 3 | 131,766 / 178,165 | 371 / 73,806 |
| 4 | 106,727 / 294,318 | 476 / 87,656 |
| 8 | 80,474 / 605,139 | 6,708 / 146,299 |

At eight rows total L2 events fell 78%. These counts support improved
coalescing; they do not measure DRAM bytes or explain the narrow-row
slowdown. Synthetic reuse differs from the captured routes.

## Practical check

Original Qwen4-35B-A3B-UD-Q4_K_XL, FP16 KV, four predictors. B passed
16 verification rows, three rejected spans and subsequent AR max KL
zero. Depth transitions 0–3 and matched-schedule isolation agreed
greedily with zero KL. Original-path greedy prefix diagnostics A–D:
0/9, 5/5, 3/5, 3/3. These are internal checks; no cross-build logit
oracle or long-context test was run.

`gungnir-verify-width`, 53-token essays, capacity 1024, shortlist
65,536, one/four slots at three/eight rows. One ABBA, 24 cycles per
rep including proposal, verification, acceptance and rollback. Drop
rep 0, keep reps 1–2 (four samples per arm). Identical commit counts
at widths 1/2/3/4/8/12/16: 24/39/47/53/162/201/223.

| Rows | A ms/cycle median [range] | B ms/cycle median [range] | A → B median committed tok/s |
|---:|---:|---:|---:|
| 3 | 27.935 [27.904–28.273] | 28.153 [28.138–28.157] | 70.10 → 69.56 |
| 8 | 43.548 [43.501–53.220] | 43.451 [43.442–43.459] | 155.00 → 155.35 |

No major faults or read bytes at these widths. A's slowest eight-row
sample had 23,087 µs host memory full pressure. Requiring zero pressure
on both sides by leg and rep leaves three pairs at three rows (B slower
in all), one at eight (43.556 → 43.459 ms). Too little evidence for a
reliable eight-row throughput gain.

## Reproduce

Build each revision separately. Use absolute build paths `$A` and `$B`
and the corresponding shared libraries. Run each sweep under one lock.

```sh
scripts/run_build.sh -- cmake --build build --target gungnir-mixed-test \
  gungnir-qwen4-kernels-test gungnir-batch-test gungnir-verify-width
scripts/run_gpu.sh -- ctest --test-dir build -V -R 'qwen4-(mixed|kernels)'
scripts/run_gpu.sh --profile "$OUT/pmc" --pmc SQ_WAVES,SQ_INSTS_VALU \
  -- build/gungnir-mixed-test --screen
scripts/run_gpu.sh --profile "$OUT/l2" --pmc GL2C_HIT_sum,GL2C_MISS_sum \
  -- build/gungnir-mixed-test --screen
export A B ROUTES MODEL
scripts/run_gpu.sh --bench -- bash -ec '
  for arm in A B B A B A A B; do
    LD_LIBRARY_PATH=${!arm} "${!arm}/gungnir-mixed-test" --screen "$ROUTES"
  done'
export GUNGNIR_QWEN4_MIXED_Q4=1
scripts/run_gpu.sh -- env LD_LIBRARY_PATH="$B" "$B/gungnir-batch-test" "$MODEL" --mtp --four
scripts/run_gpu.sh --bench --timeout 600 -- bash -ec '
  for leg in A1 B1 B2 A2; do
    arm=${leg:0:1}
    LD_LIBRARY_PATH=${!arm} "${!arm}/gungnir-verify-width" "$MODEL" 24 > "$leg.json"
  done'
```
