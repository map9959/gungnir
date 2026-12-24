# GUNG-365: BF16 register-streaming MoE prefill

`001d92b` vs Phase 14 (`d9c0c92`), gfx1151, ROCm Clang 22 Release.
The 128-row tile reuses each weight fragment across up to eight WMMA
fragments. Half-waves exchange K16 fragments in increasing K order.
Dequantization stays FP32 with BF16 round-to-nearest-even, including the
SwiGLU store. Routing and the expert combine are unchanged.

`prefill-wmma` passed, including 38 comparisons with staged BF16 outputs
across Q4_K, Q5_K, Q6_K and Q8_0 (equal except signed zero allowed).
Frozen essay 300/300 and serial16 32/32 both had zero top-k KLD and
zero maximum logit difference. Corrected FP32 replay (`replay13.sh`,
checksummed `plain` inputs) reproduced all three baseline reports byte
for byte: story 690/704, source and ledger each 700/704 forced matches.
The baseline's 438 steps above 0.001 KLD remain.

Qwen4-35B-A3B-UD-Q4_K_XL, M4 depth 3, draft vocabulary 65,536,
`doc_8000.txt` (8,143 tokens), context 9,216, one output token.
`run_gpu.sh --bench` ABBA, one warmup and three timed runs per leg.
No timed major faults or storage reads.

| Arm | Leg medians (ms) | Pooled TTFT min / median / max (ms) | tok/s at median |
| --- | --- | --- | ---: |
| Phase 14 | 3307.99 / 3313.10 | 3263.76 / 3310.22 / 3313.85 | 2460.0 |
| BF16 streaming | 3011.67 / 3012.11 | 2952.85 / 3011.89 / 3013.86 | 2703.6 |

Median TTFT fell 298.33 ms (+9.90% throughput). Separate `rocprofv3`
traces with the profiling runtime (7.2.1), excluding warmup, measured
gate/up 575.86 → 359.88 ms and down 319.50 → 220.23 ms across 160
combined dispatches (895.36 → 580.12 ms). LDS per block fell from
27,904 B to 18,432 / 17,408 B respectively, with zero scratch.

Additional `--bench` ABBA using the same two binaries, context 4096,
one warm-up, three timed runs and one output token. The first prompt
is the printing-press essay; the others use `--prompt-tokens`. Each
cell lists the two leg medians in execution order for that arm.

| Prompt tokens | Phase 14 TTFT (ms) | Streaming TTFT (ms) |
|---:|---:|---:|
| 29 | 74.151 / 74.004 | 65.530 / 65.326 |
| 256 | 168.568 / 168.343 | 145.577 / 145.350 |
| 1,024 | 408.867 / 407.321 | 357.271 / 357.746 |
| 2,048 | 753.661 / 752.132 | 675.673 / 676.152 |
