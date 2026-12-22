# Phase 10.9 — Exact Q6_K greedy head (GUNG-290)

Baseline: `6b62be2`, Qwen4-35B-A3B-UD-Q4_K_XL, gfx1151, ROCm Clang
22.0.0, Release. The benchmark and Qwen 4 engine and kernel sources in
the release comparison tree matched the baseline by SHA-256.

## Hypothesis

The [previous trace](phase9-head.md) measured 2.508 ms for the four-query
verifier. Its 248,320 rows × eight 210-byte blocks cost 417.18 MB per
verification, or 1.90 ms at 220 GB/s. The existing one-wave-per-row
kernel shares weights across queries. At four queries the logits occupy
3.97 MB and the eight argmax launches cost about 26 µs in that trace.
The projection offers more room for improvement than eliminating stores.

The candidate changes how each wave reads the original Q6_K values.
For lane `l`, the low word is always `l` and the high word is
`8 * floor(l / 16) + l % 8` in both planes. Read these words directly
and load the signed scale byte for each plane. This removes masked loads
and cross-lane shuffles inside the eight-block loop. All queries use the
same unpacked words, keeping the original dot products, scaling order,
accumulation and wave reduction.

The target also runs each argmax stage once for all queries. The first
grid has one row per query and writes 128 disjoint partial winners per
row. The second uses one workgroup per query and breaks ties by lower
token ID. The complete vocabulary is scored for every target query.
Keeping logits available covers contextual 16K drafts, prompt evaluation
and batch diagnostics without adding another graph variant. The draft
shortlist, remapping and wider WMMA projection remain unchanged.

Disassembly of the four-query specialization shows 25 → 20 static
`ds_bpermute_b32` instructions (the remaining 20 implement four wave
reductions), 6 → 3 `s_and_saveexec_b32`, 45 → 36 `s_waitcnt`, and eight
`v_dot4_i32_iu8` in both versions. Direct scale addressing introduces two
`global_load_i8` instructions. These are instruction counts in the binary;
they do not measure stalled cycles.

## Isolated probe

A temporary HIP event probe ran 28 consecutive projections per sample,
using synthetic constant buffers, 248,320 rows and a fixed eight-block
loop. Each sequence ran baseline, direct, packed, packed, direct, baseline.
The packed variant first transposes the query words and replicates their
scales in a 16 KiB buffer; timing includes preparation. Sample means in
ms, averaged across both directions (two sequences for four queries):

| Queries | Baseline | Direct | Direct + packed queries |
|---:|---:|---:|---:|
| 1 | 2.167 | 1.777 | 1.779 |
| 2 | 2.392 | 1.807 | 1.805 |
| 3 | 2.488 | 1.809 | 1.808 |
| 4 | 2.565 | 1.840 | 1.820 |

The small additional difference for packing did not justify another launch
and buffer. The engine candidate uses direct addressing with dynamic block
count and retains support for gathered draft rows.

In a separate `rocprofv3` counter pass, the four-query probe executed
248,320 waves per projection for all three variants (112 dispatches each).
`SQ_INSTS_VALU / SQ_WAVES` was 1,131 for baseline, 669 for direct loads
and 579 for packed inputs, excluding the packing kernel. The direct probe
used 41% fewer VALU instructions per wave. These counts include the probe's
fixed-size loop specialization; the engine timings below use the general
kernel.

## Correctness

`qwen4-kernels` and `repack` passed. Operator checks cover exact scores
for two through four simultaneous queries against individual projections,
a partial final workgroup, gathered draft IDs, and tied negative maxima
in different partitions across 16 queries. `gungnir-batch-test --four
--mtp` passed with zero maximum KLD and absolute error for matched chunk
boundaries, including 16 verification rows and two rejected spans. The
separate [known chunked versus contiguous diagnostic](phase9-batch.md)
still reported 0/9 on A; contiguous prefill seeds agreed.

All frozen checks had zero prompt top-64 KLD and maximum absolute
difference. M4 depth 3 with the 65,536 prefix matched 64/64 greedy tokens
at each of 512, 2,048 and 4,096 prompt tokens. Full-vocabulary drafting
and M3 each matched 64/64 at 512. Both the 65,536 prefix and contextual
16,384 draft matched the frozen AR printing-press essay 300/300.

## Engine trace

`run_gpu.sh --profile` with the profiler-enabled ROCm 7.2.1 runtime and
matching AQL library, M4 depth 3, draft prefix 65,536, 512+32, no warmup,
one repetition per binary. Both runs accepted 23/23 drafts in eight
cycles. The default runtime produced no records. Mean projection times:

| Phase | Calls | Baseline ms | Candidate ms | VGPRs |
|---|---:|---:|---:|---:|
| Last prefill row | 1 | 2.315 | 1.917 | 40 → 32 |
| Draft | 23 | 0.609 | 0.504 | 40 → 32 |
| Three-query verifier | 1 | 2.502 | 1.825 | 64 → 56 |
| Four-query verifier | 7 | 2.508 | 1.827 | 72 → 64 |

All projections used zero LDS and scratch. Four-query verification
went from 2.490–2.527 to 1.814–1.845 ms, or 166 → 228 GB/s of logical
weight traffic. Its argmax stages totaled 29.5 → 22.2 µs per call.
Most of the savings came from the projection.

## Warm end-to-end ABBA

`run_gpu.sh --bench`, release → candidate → candidate → release, each
process using `--mode m4 --depth 3 --draft-vocab 65536 --warmup 1 --reps 2
--spec-stats`. The prose prompt was `Write a detailed 300-word essay about
the history of the printing press.` Other inputs used `--prompt-tokens`.
Decode tok/s, median [min, max] over four timed generations per binary:

| Prompt + output | Release | Candidate | Change | Accepted/drafted |
|---|---:|---:|---:|---:|
| 512 + 96 | 106.79 [105.94, 107.45] | 108.87 [103.44, 110.43] | +1.9% | 71/71 |
| Prose 29 + 300 | 60.94 [60.49, 61.15] | 62.43 [61.15, 62.69] | +2.4% | 148/307 |
| 4,096 + 96 | 99.33 [92.22, 101.46] | 103.78 [103.57, 103.87] | +4.5% | 71/71 |

Keep the direct loads and batched reduction. Acceptance and cycle counts
were unchanged (24 cycles on each repeated input, 151 on prose). The
512-token ranges overlap, and two slow release samples at 4,096 make
that percentage sensitive to run variation. The paired kernel trace and
the consistent direction across all three medians support the change.
