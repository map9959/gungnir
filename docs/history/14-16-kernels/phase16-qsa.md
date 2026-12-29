# GUNG-382: separate QSA scoring and KV reuse

Control `95e2c5c`, Release, ROCm Clang 22.0.0, gfx1151, Qwen4-35B-A3B
UD-Q4_K_XL with original weights and FP16 KV. Use the 8,143- and
33,370-token documents with capacities 10,240 and 34,816.

## Baseline and hypotheses

The [Phase 15 audit](phase15-audit.md) profiled M4 depth 3, draft vocabulary
65,536, one output token. Summed GPU dispatch time from the original traces:

| Tokens | Calls per stage | Block scoring | Top-k selection | Shared KV attention |
|---:|---:|---:|---:|---:|
| 8,143 | 30 | 32.13 ms | 12.25 ms | 208.10 ms |
| 33,370 | 160 | 598.88 ms | 139.01 ms | 1,899.97 ms |

Scoring grows 18.6× versus 9.1× for attention. The scorer uses 40 VGPRs
and no LDS; the consumer uses 256 VGPRs and 50,176 bytes of LDS. Neither
reports scratch. Test two changes independently, avoiding the WMMA scorer
and four-query grouping that [lost frozen prefixes](phase14-qualification.md).

* **Scoring:** double the blocks per wave from four to eight (32 per
  128-thread workgroup). A wave loads 2,048 bytes of FP32 queries, so a
  full wave requests 256 instead of 512 query bytes per score. Keep the
  four nested products, wave reduction, head order and partial-wave clamps.
  The saving counts logical loads; cache hits and register pressure determine
  how much time it buys.
* **KV reuse:** keep the original scorer. Exchange the two grid axes of
  the FP16 consumer so consecutive workgroups cover neighboring 16-query
  groups of one KV head. This may improve cache reuse for overlapping
  unions. It leaves the eight-head sharing, tile boundaries, masks and
  softmax arithmetic intact. The grid order cannot guarantee cache hits.

## Correctness and isolated timings

Both builds passed `qwen4-kernels` before timing. The scorer test used 39
rows across the dense cutoff to exercise all eight-block tails against the
decode scorer, including untouched sentinel slots. The KV tests used the
transposed grid for partial and disjoint groups. Each build matched the
control's M3 oracle at both lengths: 8/8 greedy tokens, top-64 KLD 0,
maximum logit difference 0.

`rocprofv3` recorded two prefills per oracle check (last logits, then
generation). For each stage use the unchanged kernel in the other build as
its control. These are dispatch sums in ms, separate from the older M4
trace above. Grid dimensions confirmed the intended variant in each run.

| Tokens | Stage | Unchanged | Changed |
|---:|---|---:|---:|
| 8,143 | Scoring | 32.37 / 34.50 | 32.15 / 34.15 |
| 33,370 | Scoring | 621.06 / 630.05 | 616.14 / 622.83 |
| 8,143 | KV | 209.73 / 219.82 | 208.90 / 218.90 |
| 33,370 | KV | 1,971.44 / 1,999.78 | 1,937.82 / 1,969.00 |

The scorer stayed at 40 VGPRs and the consumer at 256, both with zero
scratch. Halving full-wave query loads saved only about 1% of scoring at
32K. The KV change saved about 1.6% of consumer time there. Dispatch
times alone cannot establish a change in DRAM traffic.

## Warm end-to-end decision

Use `run_gpu.sh --bench` with the M4 settings above, `--memory-stats`,
one warmup and two timed repetitions per process at 8K, one at 32K.
Share the outer controls (A) across two ABBA comparisons, with scoring
(S) and KV (K) always in separate builds. Process medians in prefill tok/s:

| Tokens | A1 | S1 | K1 | K2 | S2 | A2 |
|---:|---:|---:|---:|---:|---:|---:|
| 8,143 | 2731.706 | 2730.937 | 2733.588 | 2735.684 | 2731.468 | 2735.315 |
| 33,370 | 2387.878 | 2389.922 | 2388.431 | 2389.008 | 2387.340 | 2386.235 |

Pooled median [min–max] across timed samples, with zero major faults
and zero storage reads:

| Tokens | A | S | K |
|---:|---:|---:|---:|
| 8,143 | 2733.31 [2705.99–2761.43] | 2731.47 [2704.37–2757.51] | 2732.45 [2706.78–2764.59] |
| 33,370 | 2387.06 [2386.24–2387.88] | 2388.63 [2387.34–2389.92] | 2388.72 [2388.43–2389.01] |

**Keep the control.** Both changes gained about 0.07% at 32K, comparable
to the difference between the two control legs. Neither improved the
pooled 8K median. With two timed samples per arm at 32K, these results
cannot establish a repeatable prefill win. No decode or cold-start claim.
