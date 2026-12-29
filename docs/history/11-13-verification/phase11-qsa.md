# Phase 11.8: sharing a sparse KV tile across eight heads

Baseline `d924222`, Phase 10 release binaries with PLE caching, gfx1151,
ROCm Clang 22.0.0, Qwen4-35B-A3B UD-Q4_K_XL, original weights, M3, FP16 KV.

## Opportunity

On the 16,576-token document, `rocprofv3 --kernel-trace --stats` with
`FETCH_SIZE` measured 80 launches of each stage in the timed generation
after one warmup. The grouped consumer took 1,422 ms, scoring 236 ms,
selection 41 ms and union construction 4 ms. Across both generations the
consumer accounted for 15.05% of dispatch time. Only 13 of 80 timed grouped
launches had nonzero fetch counters, so traffic comparisons below count
logical accesses. The timed generation recorded no major faults or storage
reads. Profile with the 7.2.1 AQL and HIP libraries and the same document
bytes as the benchmark, using `--prompt-file` to pass the trimmed text.

Phase 10 found little removable work when splitting the 16 queries without
changing softmax tiles. Instead exploit the identical union across all eight
query heads that address one KV head. The old kernel stages that union twice,
with four heads in each workgroup. Keep all 16 queries together and assign
one 512-thread workgroup per KV head. Two waves handle each query head.
Keep the 256 scaled Q elements per lane in registers for the entire union;
this frees LDS for the whole 32-token K tile, transposed V, probabilities
and row statistics. Reuse K storage for the scores after QK. This halves the
logical K and V loads and removes the barriers between dimension halves.

Keep every eight-block boundary, lane position, causal check and FP16
probability rounding point. The query and value products accumulate in the
original order. There are no changes to pooling, selection, rollback,
small-span fallback, Q8 KV or decode.

## Iteration

The initial eight-head version used 49,408 LDS bytes, 256 VGPRs and zero
private bytes. Both 32-token oracles and mixed verification passed. In a
16K ABBA with one warmup and two timed samples, both first-pair processes
had timed major faults. The clean second pair improved from 1,987.08 to
2,028.78 tok/s (+2.10%).

The final kernel implements the same XOR 16, 8, 4, 2, 1 wave reduction
with permlane and DPP in place of ten `ds_bpermute` instructions per row
for maximum and sum. Q loads use guarded float4 vectors. Pad each group of
eight transposed V rows by eight halves so successive lanes do not all
store to the same bank. The code object uses 49,920 LDS bytes, 255 VGPRs,
zero spills and zero private bytes. An alternative XOR layout required
eight VGPR spills; avoid removing the scheduling barriers or changing the
layout without rechecking the code object. The measurements compare the
complete kernel, so individual contributions are unknown.

## Gates and warm ABBA

`ctest -R '^qwen4-kernels$'` passed. The 19-row partial-group comparison
against sparse GQA gave 60.4 dB SNR and 6.10e−5 maximum error. A new case
uses disjoint 32-token stripes and partial causal tails, including completely
masked tiles. Every BF16 output matched the previous grouped kernel, allowing
signed zero. The 8,143- and 16,576-token serialized oracles each matched
32/32 greedy tokens with zero top-64 KLD and zero maximum logit difference.
`gungnir-batch-test MODEL --long --mtp --repack mq4` matched both 10-token
prefixes, rolled back one pooled block and reported zero AR KLD after both
mixed verification schedules. Depths 0–3 matched greedy tokens with zero KLD.

Run A (release), B (candidate), B, A under `scripts/run_gpu.sh --bench`.
Use `--prompt "$(cat doc_16000.txt)" --ctx 17408` or the 8K document
`doc_8000.txt` with `--ctx 9216`, plus `--max-tokens 2 --warmup 2 --reps 3
--memory-stats`. Process medians in prefill tok/s:

| Tokens | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| 16,576 | 1982.08 | 2154.47 | 2150.54 | 1981.09 |
| 8,143 | 2159.41 | 2287.88 | 2289.51 | 2159.11 |

Median [min–max] over all six timed samples per implementation:

| Tokens | A tok/s | B tok/s | Change | Median TTFT A → B (ms) |
|---|---:|---:|---:|---:|
| 16,576 | 1981.85 [1968.30–1982.95] | 2154.19 [2128.04–2157.45] | +8.70% | 8363.92 → 7694.78 |
| 8,143 | 2159.26 [2141.16–2164.45] | 2289.00 [2260.38–2289.95] | +6.01% | 3771.20 → 3557.45 |

All 24 timed generations recorded zero major faults and zero storage reads.
Minor faults ranged from 0–3 at 16K and 12–14 at 8K. One timed 16K B2
sample had 55 ms of host full-memory pressure and is included. Warmups
are excluded; the first 16K A1 warmup alone incurred 15,616 major faults.

**Keep eight-head FP16 sharing.** Both pairs improved at both lengths and
the 16K median exceeded the 5% target. These runs measure warm prefill;
two output tokens cannot establish steady decode throughput.
