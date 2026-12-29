# Phase 9: split-KV verification parity (GUNG-267/279)

For a query at zero-based position `p`, solo attention assigns `ceil((p+1)/20)`
keys to each full split. Verification used the last query's length to partition
every row. For example, at base 19 with two rows, the first query saw the same
20 causal keys grouped in pairs instead of individually. This changes the
floating-point order of the online softmax and its final reduction.

The device-position kernel now computes the solo interval for each row. Both
endpoints increase monotonically with position, so each block loads from the
first start to the last end and masks each row to its interval. When chunk
sizes agree the load range is unchanged. No extra kernel launches are needed.

## Protocol

Release, gfx1151, ROCm Clang 22.0.0, baseline `7e9c8c18`. The `m4-attention`
test compares finite FP32 outputs before activation quantization using exact
numeric equality, allowing signed zeros. It covers FP16 and Q8 KV, verification
widths 2–4 and bases 17–20 and 317–320 (including a 16-token tile boundary).
The baseline failed all 24 boundary-crossing cases (12 per cache format)
and passed all 24 same-chunk controls. The change passed all 48 cases.

For Qwen4-35B-A3B-UD-Q4_K_XL, freeze baseline M3 with `--dump-oracle`
and compare both M4 builds with `--check-oracle`, depth 3, FP16 KV, no repack,
300 output tokens. Use the default chat template for “Write a detailed 300-word
essay about the history of the printing press.” and `--prompt-tokens 512` for
the synthetic case. KLD and maximum logit difference cover the final prompt
position only. Greedy agreement counts the matching generated prefix.

The 29-token essay prompt produced a byte-identical M3 oracle in two independent
runs. Baseline M4 first diverged on generated token 61 with both draft vocabulary
limits (65,536 and 256). Both synthetic runs matched all 300 tokens. Prompt
top-64 KLD and maximum absolute difference were zero in all four comparisons.
With the fix all four comparisons matched 300/300 with zero prompt KLD and
maximum absolute difference. All 28 CTests passed.

## Warm ABBA

One exclusive `scripts/run_gpu.sh --bench` session, A baseline and B fixed,
`--warmup 1 --reps 1` per arm. Decode tok/s, median [min, max] of two runs:

| Prompt | Draft limit | A | B | Change |
|---|---:|---:|---:|---:|
| Essay | 65,536 | 64.529 [64.475, 64.582] | 60.619 [60.372, 60.865] | −6.06% |
| Essay | 256 | 39.494 [38.786, 40.202] | 40.116 [40.091, 40.141] | +1.57% |
| Synthetic | 65,536 | 106.135 [106.119, 106.151] | 106.148 [106.142, 106.153] | +0.01% |
| Synthetic | 256 | 41.137 [41.135, 41.139] | 41.132 [41.129, 41.134] | −0.01% |

Retain for correctness. Both same-output synthetic controls held throughput
and cycle counts (75 and 259). The 65,536 essay has a real end-to-end cost:
the corrected continuation accepted 148/307 drafts versus 159/301 and took
151 cycles versus 140. Median decode time per cycle, computed from total
time minus TTFT, fell from 33.10 to 32.67 ms. That comparison includes
different generated text and cannot isolate kernel cost. The 256 essay took
273 versus 272 cycles. A baseline rocprofv3 run produced no trace files;
these measurements do not establish a hardware-counter explanation or
performance at longer contexts. Q8 parity was tested at operator level only.
