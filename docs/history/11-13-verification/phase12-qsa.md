# GUNG-313: sparse prefill after eight-head KV sharing

Source `e06bbab`, Phase 11 release control, gfx1151, ROCm Clang 22.0.0,
Qwen4-35B-A3B UD-Q4_K_XL, original weights and FP16 KV for timings.

## Where the time goes

The [Phase 12 trace](phase12.md#real-8k-prefill) covers 8,143 tokens
in two chunks. In the middle timed generation the 30 eight-head calls
took 236.23 ms, block scoring 59.82 ms, selection 13.37 ms and union
construction 1.21 ms. These four stages alone total 310.63 ms. The
300 ms target includes other work such as dense attention and KV prep.
The consumer already loads V alongside K before QK. The trace reports
256 allocated VGPRs and no scratch. Keeping another tile live across
softmax risks spilling.

## Experiment

Reuse each lane's four query vectors for four consecutive index blocks.
Keep the original nested FMAs and head order. Use the eight-head
kernel's DPP and permlane XOR sum in the same 16, 8, 4, 2, 1 order.
Clamp the final wave's spare reads to the last complete block and
predicate its stores. Skip scores that selection never reads: the dense
prefix and incomplete blocks. Leave radix selection and tie order intact.

In the consumer, stage adjacent token pairs per wave so the V transpose
can write two halves together. Fetch the next eight block IDs and masks
during softmax, publishing them after the current readers finish and
using the existing PV barrier. Preserve the 16-query union, column order,
causal mask, FP16 probability conversion and softmax tile boundaries.
The graphed decode scorer, pooled cache and rollback code are unchanged.

## Matched 8K profile

Repeat the Phase 12 M4 trace with `--draft-vocab 65536 --warmup 1
--reps 3 --max-tokens 1` and ROCm 7.2.1 AQL and HIP libraries. Sum GPU
dispatch time per generation, in ms:

| Stage | Release runs | Candidate runs |
|---|---|---|
| Scoring | 58.25, 59.82, 60.05 | 34.83, 33.54, 34.96 |
| Selection | 12.84, 13.37, 13.45 | 13.34, 12.86, 13.42 |
| Union | 1.15, 1.21, 1.21 | 1.21, 1.19, 1.21 |
| Consumer | 230.52, 236.23, 237.74 | 224.79, 217.77, 225.77 |

Both changed stages improved in all three traces. The scorer went from
24 to 40 allocated VGPRs. The consumer stayed at 256 with 50,176 bytes
of allocated LDS. Both reported zero scratch. Including all QSA stages,
KV prep, fused KV norm/RoPE and dense flash attention, the middle run
fell from 382.89 to 337.95 ms, missing the 300 ms screen. The profiled
candidate had 2/0/1 timed major faults; use the unprofiled panel below
for throughput.

## Correctness and warm prefill

The `qwen4-kernels` CTest passed (19-row grouped attention: 60.4 dB,
maximum error 6.10e-5). A new test checks 23 rows across the dense cutoff.
Every consumed score exactly matched the graph scorer, and skipped slots
retained the NaN sentinel. The 8K and 16K serial oracles each matched 32/32
greedy tokens with zero top-64 KLD and zero maximum logit difference.
`gungnir-batch-test MODEL --mtp --long --repack mq4` matched both
10-token prefixes, rolled back one pooled block and reported zero AR
KLD for both mixed schedules and zero KLD at depths 0–3.

Run release A and candidate B in ABBA order under `run_gpu.sh --bench`
on `doc_{2000,8000,16000,32000}.txt` with contexts 4,096, 9,216,
17,408 and 34,816. Use `--prompt-file FILE --mode m3 --max-tokens 2
--warmup 2 --reps 3 --memory-stats`.
Process medians in tok/s:

| Tokens | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| 2,167 | 2613.71 | 2448.47 | 2460.70 | 2476.99 |
| 8,143 | 2399.29 | 2427.41 | 2425.41 | 2394.66 |
| 16,576 | 2249.13 | 2292.48 | 2280.11 | 2249.69 |
| 33,370 | 2100.63 | 2164.02 | 2168.98 | 2094.80 |

Median [min–max] over six timed samples per arm:

| Tokens | A tok/s | B tok/s | Change | Median TTFT A → B (ms) |
|---|---:|---:|---:|---:|
| 2,167 | 2613.55 [2443.83–2637.48] | 2454.59 [2128.27–2588.33] | −6.08% | 829.14 → 882.84 |
| 8,143 | 2397.16 [2378.64–2400.92] | 2426.85 [2425.08–2428.91] | +1.24% | 3396.94 → 3355.38 |
| 16,576 | 2249.41 [2244.40–2250.63] | 2285.19 [2270.71–2294.68] | +1.59% | 7369.05 → 7253.68 |
| 33,370 | 2097.72 [2091.66–2110.00] | 2167.55 [2163.68–2174.03] | +3.33% | 15907.80 → 15395.30 |

All 48 timed samples had zero major faults. One 8K B sample read
4,329,472 bytes and incurred 1,010 minor faults (3,356.15 ms TTFT);
it is included. The 32K A arm read 4,096 bytes. All other reads were
zero. Total host full-memory pressure in ms (A/B) was 0.002/0.122 at
2K, 2.76/1.87 at 8K, 0.34/6.59 at 16K and 8.40/1.69 at 32K.

The 2K control varied by 5.2% between legs, so repeat that ABBA with
three warmups and nine timed generations per leg. Process medians were
2428.04, 2422.39, 2422.20 and 2426.09 tok/s. Across 18 samples each,
A reached 2427.07 [2411.17–2495.36] and B 2422.29 [2324.99–2433.51]
tok/s (−0.20%, median TTFT 892.85 → 894.61 ms). No timed major faults;
A/B reads were 0/106,496 bytes and full-memory pressure 0.005/210.61 ms.
The large loss did not repeat, though both pairs still slightly favored A.

**Keep the four-block scorer and paired V staging with metadata prefetch.**
At 8K, 16K and 32K every timed candidate sample beat the fastest control
at the same length, and the saving grew with context. Accept the small
2K repeat loss for that gain. These measurements cover warm prefill;
they do not establish an improvement in decode or cold starts.
