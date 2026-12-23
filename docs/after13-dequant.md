# GUNG-336: packed half Q4_K dequantization

Trial `62d26fd` on `58e07fa`, isolated branch `trial-336`. **Reject:
Story lost four forced matches and mean KL rose against Phase 12.**
The packed kernel improved committed throughput on two short workloads.
Acceptance changed, accounting for most of the gain at three rows.

## Arithmetic and ISA

Keep the 32-channel wave, four-slot grouping, FP16 activation staging,
FP32 accumulation and integer down path. Round the scale and negative
minimum products to FP16 once per 32 weights. After shifting and masking
each plane, interleave adjacent bytes with `0x64` to form two binary16
values of 1024 + code. Subtract 1024 exactly and use a packed half FMA.
This preserves K order and introduces coefficient rounding before the FMA.

Release Ninja, ROCm Clang 22.0.0, gfx1151. In the mixed test's `project`
kernel (`llvm-objdump --offloading`, then `-d` on the GPU bundle), the
four WMMA instructions remain. Static byte-to-float conversions fell
from 66 to 2 and mixed lo/hi FMAs from 64 to 4. New instructions:
32 each of `v_perm_b32`, `v_pk_add_f16` and `v_pk_fma_f16`.
Both report 101 VGPRs in ELF metadata, 104 allocated and zero scratch
in rocprofv3. On the synthetic eight-row screen (162 matching dispatches
including operator checks), mean SQ_INSTS_VALU fell from 10.212M to
5.283M at 2,048 SQ_WAVES. Use matching ROCm 7.2.1 AQL and HIP profiling
libraries; the system AQL combination aborted and supplied no counters.

## Numerical checks

`qwen4-mixed` and `qwen4-kernels` passed. The scalar decoder uses
double dots, rounding the two coefficients separately and rounding the
affine result once for the packed reference. The original reference
rounds the weight after FP32 dequantization. Sampled 10 hidden and 20
down channels per assignment across 136 assignments; Q8 covers all
hidden outputs. Width agreement, finiteness, zeros and tails passed.

| Comparison | SNR dB | Relative L2 | Max absolute |
|---|---:|---:|---:|
| GPU SwiGLU vs packed reference | 98.26 | 1.22e-5 | 8.66e-7 |
| GPU vs original FP16 operands | 63.42 | 6.74e-4 | 7.38e-5 |
| GPU vs unrounded | 63.62 | 6.59e-4 | 3.65e-5 |
| Q8 vs GPU | 42.42 | 7.57e-3 | 4.67e-4 |
| Down vs scalar with decoded Q8 | 142.67 | 7.35e-8 | 1.65e-9 |

On Qwen4-35B-A3B-UD-Q4_K_XL, the four-predictor batch test passed
16 verification rows, two rejected spans, subsequent AR and isolated
greedy parity, and transitions at depths 0–3 with max KL zero.
Original-path greedy prefix diagnostics were 0/9, 5/5, 5/5 and 3/3.
Rollback consistency alone cannot establish cross-path quality.

### Held-out replay

Verified the Phase 13 plain archive checksums. Ran `check-cached` with
the mixed path enabled, one active slot, full vocabulary, 704 steps each.
The [quality gate](phase13-quality.md) requires mean and p95 KL no
higher and forced matches no lower than Phase 12 on every workload.
Source and Ledger passed that comparison. Story failed on mean
(0.004610 vs 0.004567) and forced matches (686 vs 690). All three
failed the strict 0.001 per-row and exact greedy checks.

| Case | Mean KL | p95 | Max (step) | Over 0.001 | Forced | Free prefix |
|---|---:|---:|---:|---:|---:|---:|
| Story | .00461017 | .0234641 | .174685 (623) | 247 | 686 | 11 |
| Source | .00138924 | .00600683 | .164568 (552) | 134 | 702 | 429 |
| Ledger | .00504633 | .0140531 | .388255 (243) | 89 | 700 | 242 |

## Captured routes

Replay the first eight 40-layer cycles per width from Phase 13 archive
`158291d4d0b3f59b887c7b571be51e05611a007b448faf8172ede988db6e6314`.
Use synthetic 256-expert weights and Q6_K down. HIP events include
grouping through down, excluding routing, shared expert and rank sum.
Run original, packed, packed, original; each runs integer vs mixed
ABBA then BAAB. Median [range] µs/layer, 16 pooled integer samples
and eight per mixed arm. Retain the integer outlier.

| Rows | Integer | Original WMMA | Packed |
|---:|---:|---:|---:|
| 3 | 207.1 [206.5–472.5] | 189.8 [189.3–191.4] | 193.9 [193.3–195.3] |
| 4 | 251.1 [250.9–253.9] | 235.4 [235.1–237.3] | 238.9 [238.8–239.1] |
| 8 | 382.3 [380.4–383.5] | 351.3 [348.5–359.7] | 334.2 [332.3–341.9] |

## Practical throughput

`gungnir-verify-width`, FP16 KV, fixed 53-token prompts, capacity 1024,
65,536 draft shortlist. Include proposals through rollback, exclude
prefill and HTTP. A = integer `1989120`, B = `58e07fa`, C = `62d26fd`.
Order ABCCBA then CBAABC under the benchmark lock. The 300 s scope
expired during the last C; discard that partial process and rerun C
under a fresh lock. Keep reps 1 and 2 of each process after warm-up,
eight samples per arm. Within each arm the 24-cycle commit sequence
repeated exactly. No warm major faults or read bytes. Host memory full
time peaked at 38.9 ms summed over B at eight rows. All samples retained.

| Rows / slots | Arm | Committed | ms/cycle median [range] | Committed tok/s median [range] |
|---|---|---:|---:|---:|
| 3 / 1 | A | 48 | 28.236 [28.134–30.021] | 70.83 [66.62–71.09] |
| 3 / 1 | B | 47 | 27.928 [27.894–27.991] | 70.12 [69.96–70.21] |
| 3 / 1 | C | 52 | 27.775 [27.709–28.021] | 78.01 [77.32–78.19] |
| 8 / 4 | A | 167 | 42.388 [42.296–42.608] | 164.16 [163.31–164.51] |
| 8 / 4 | B | 162 | 43.605 [43.508–45.144] | 154.80 [149.52–155.15] |
| 8 / 4 | C | 170 | 41.782 [41.723–42.153] | 169.53 [168.04–169.77] |

Versus integer, cycles shortened 1.6% and 1.4%, while throughput rose
10.1% and 3.3%. These live paths can visit different experts. The
captured three-row regression against B cautions against extrapolating
the short-prompt acceptance advantage.

## Reproduction

Use separate build directories for A, B and C. Run each interleaved
sweep inside one `scripts/run_gpu.sh --timeout 600 --bench -- bash` scope.

```sh
scripts/run_build.sh -- cmake --build build --target gungnir-mixed-test \
  gungnir-qwen4-kernels-test gungnir-batch-test gungnir-verify-width \
  gungnir-qwen4-reference
scripts/run_gpu.sh -- ctest --test-dir build -V -R 'qwen4-(mixed|kernels)'
scripts/run_gpu.sh --profile "$OUT" --pmc SQ_WAVES,SQ_INSTS_VALU \
  -- build/gungnir-mixed-test --screen
scripts/run_gpu.sh --bench -- build/gungnir-mixed-test --screen "$ROUTES"
export GUNGNIR_QWEN4_MIXED_Q4=1
scripts/run_gpu.sh -- build/gungnir-batch-test "$MODEL" --mtp --four
for c in story source ledger; do
  (cd "$REF" && sha256sum -c "$c.sha256") || exit 2
  scripts/run_gpu.sh -- build/gungnir-qwen4-reference check-cached \
    "$REF/$c.ids" "$REF/$c.f32" "$MODEL" 0.001 || test "$?" = 1
done
scripts/run_gpu.sh --timeout 600 --bench -- bash -ec '
  for arm in A B C C B A C B A A B C; do
    "${!arm}/gungnir-verify-width" "$MODEL" 24 >> "$arm.json"
  done'
```

Set `REF` to the plain archive directory. Export `A`, `B`, `C` as
absolute build paths and `MODEL` as the first
model shard before the sweep. Use fresh output files.
