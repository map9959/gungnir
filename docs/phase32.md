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
