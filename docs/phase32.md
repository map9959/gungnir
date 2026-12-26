# Phase 32: Qwen4 implementation and measurements (GUNG-545)

Base `b9e3a59`, gfx1151, ROCm 7.2.1, Clang 22, Release. Original
Qwen4-35B-A3B-UD-Q4_K_XL, FP16 KV and exact greedy target. The
[Phase 30 profile](phase30.md) sets the kernel priorities; the
[Phase 31 probes](phase31.md) separate proposal quality, cost and
fallback. Treat each comparison as specific to its workload.

## Compact DFlash2 projection (GUNG-546)

The dense draft head reads 417 MB per block at about 220 GB/s.
Reuse the solo three-bit bank (832 bytes per vocabulary row) to
reduce that traffic. Each of seven mask positions nominates 16
candidates per 2,048-token partition. Rescore the union, including
duplicates, in one Q6_K gather. The final merge uses each mask's
own candidates and scores. This is approximate **draft** ranking;
a dropped candidate cannot re-enter through another mask. The
target's exact verification is unchanged.

`GUNGNIR_COMPACT_DFLASH2=1` at engine creation opts in with adaptive
mode 1 or 2. Reuse FFN gate scratch for valid gather indices and the
unused eighth logit row for 7 × 14,336 scores. No new GPU allocation.
Use dense projection if the optional three-bit bank is absent.
The selector test checks padded partitions, per-mask score placement
and untouched entries. [Assisted SQL](../scripts/qwen4_assisted.sql)
now separates the filter from Q6_K rescoring. On the two Phase 31
and Phase 30 C++ traces it accounts for 138 blocks each: 0.935 ms
filter, 0.106 ms rescore and indexing, 0.116 ms selection versus
1.897 ms dense and 0.118 ms selection.

Two targeted CTests passed. The 300-token oracle matched with zero
top-k KL and maximum error both with the compact head and with
`GUNGNIR_EXPERIMENTAL_TARGET_SCREEN=0` forcing dense fallback.
Native ABBA, 4,096 capacity, 512 outputs each, assisted mode 2,
original fallback policy. Every leg matched the 1,024 reference IDs.

| Request | Full tok/s | Compact tok/s | Passes full / compact |
|---|---:|---:|---:|
| C++ | 132.59 / 132.58 | 135.91 / 136.15 | 138 / 138 |
| Scheduling | 123.20 / 124.04 | 124.07 / 124.13 | 183 / 183 |

C++ gained 2.60%. Its draft interval fell from 5.21 to 4.38 ms per
pass. Scheduling switched after three blocks in all legs.

## Relative fallback (GUNG-547)

[Relative pricing and mask ranking](phase32-547.md) tests the budget
separately. The controller observes the fraction of committed IDs
outside MTP coverage. The new budget is opt-in and only applies to
assisted mode 2. Four ranking alternatives failed to improve trimmed
scheduling pass counts. Keep the existing selector.

## Combined opt-in validation

Release build `dcecf7d` passed 43/43 CTests. With both options and
adaptive mode 2, five frozen oracles matched 716/716 IDs (essay, code,
reasoning, JSON, 16K), zero top-k KL and maximum error. All 5,120
native replay IDs matched across the ten prior prompts. These are
regression checks against fixed outputs, not independent numerical
parity with another engine.

Five fresh native requests, 512 outputs each, 4,096 context. A = Phase
29 assisted, B = both options. Order A1 then B1/B2/A2; separate locks
with builds and other jobs between A1 and B1. Both libraries reported
26,465,818,112 allocated bytes. All legs matched A1's 2,560 IDs.
Pooled throughput improved 13.84% across this multilingual set.

| Request | A tok/s | B tok/s | Change |
|---|---:|---:|---:|
| Japanese submarine cables | 66.73 / 68.86 | 63.51 / 67.65 | −3.34% |
| Korean urban heat | 60.42 / 61.86 | 67.93 / 69.50 | +12.39% |
| Arabic desalination | 59.48 / 60.84 | 73.90 / 75.45 | +24.12% |
| Chinese volunteer schedule | 85.10 / 87.07 | 119.43 / 121.53 | +39.97% |
| Rust interval merging | 142.13 / 146.55 | 147.18 / 150.78 | +3.22% |

On Japanese, the timing decision varied by one block (13 versus 14)
and the complete request took 426 versus 361 passes. A took 360
both times. Coverage is an imperfect cost predictor: 293 of 512
Japanese IDs fell outside MTP coverage. Keep opt-in. The Chinese
schedule is a separate prompt from the original museum request.

## Projection kernels and prefill

* [Width-four projections](phase32-549.md): dense payload rates
  reached 217–225 GB/s. Raising the Q4_K gate/up occupancy bound
  cut register usage but slowed both C++ (−0.33%) and scheduling
  (−0.51%). Reverted.

* [Width-eight routed experts](phase32-550.md): unpacking pairs of
  scales reduced VGPRs but increased cycle time by 1.03%. Reverted
  before the C4 HTTP stage; 230 tok/s remains open.
* [Sparse KV reuse](phase32-551.md): checking positions during staging
  gained 0.76% at 32K but results at 8K were mixed (−0.69% overall).
  Reverted pending evidence of where a distinct dispatch pays off.
