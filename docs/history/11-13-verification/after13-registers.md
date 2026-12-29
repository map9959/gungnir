# Q4_K gate/up register pressure and load scheduling (GUNG-337)

Control: `58e07fa`, the [32-channel mixed kernel](after13-mixed.md).
Release, ROCm Clang 22, gfx1151. The inner loop processes four 64-value
pairs per Q4_K block. Each pair shares a 16-byte header with the other
three. The control unrolls both planes and halves within a pair but
keeps the pair loop. Test whether reducing the live register count
improves latency hiding, then test the opposite tradeoff: expose more
independent loads to the scheduler.

## Compiled code and counters

Extract the `gungnir-mixed-test` gfx1151 object with
`llvm-objdump --offloading`. Inspect `mixed_gu_detail::project` using
`llvm-readelf -n` and `llvm-objdump -d --demangle`. For synthetic
eight-row calls, use the [counter protocol](after13-mixed.md#reproduction),
filter by grid size 65,536 and average 162 calls including the operator
check. All measured arms launched 2,048 waves. No spills in any variant.

| Version | Metadata VGPRs | Profile VGPRs | VALU instructions | Static WMMA |
|---|---:|---:|---:|---:|
| Control | 101 | 104 | 10.212 M | 4 |
| Request 16 waves/EU (`812f893`) | 52 | 56 | 10.212 M | 4 |
| Unroll two pairs | 103 | — | — | 8 |
| Unroll four pairs (`131836a`) | 151 | 152 | 9.963 M | 16 |

The 16-wave request is a compiler hint. It did not measure achieved
occupancy. It serialized loads: all four matrix instructions in the
inner body follow a `vmcnt(0)` wait, versus only the last in the control.
Full unrolling issues the nine weight vectors (header plus eight payloads)
and twelve activation vectors before the first wait in the block. The
control waits for the header before issuing payload loads. Both execute
16 matrix instructions per block. A 12-wave request left the compiler
count at 101.

## Captured-route replay

Use `gungnir-mixed-test --screen "$ROUTES"` under `scripts/run_gpu.sh
--bench`, same capture and synthetic bank as GUNG-331. Each process
checks operator accuracy and measures four mixed samples interleaved
with integer. First order: control, bound, bound, control. Second order:
control, two, four, four, two, control. Median [range] µs/layer including
grouping, staging, Q4_K gate/up, SwiGLU, quantization and Q6_K down.
Control pools both orders (16 samples vs eight per trial).

| Version | Three rows | Four rows | Eight rows |
|---|---:|---:|---:|
| Control | 189.67 [189.39–197.34] | 235.23 [235.02–235.50] | 351.96 [348.34–372.96] |
| Request 16 | 199.19 [199.03–199.90] | 241.93 [241.80–242.04] | 357.08 [355.62–359.28] |
| Unroll two | 189.27 [189.01–190.64] | 235.43 [235.27–235.64] | 347.58 [344.79–351.00] |
| Unroll four | 181.82 [181.64–183.06] | 219.24 [219.02–221.82] | 311.75 [310.97–313.01] |

## Real-model comparison

`131836a` passed the mixed and kernel CTests and `gungnir-batch-test
"$MODEL" --mtp --four` with depth transitions 0–3, three rejected spans
and zero subsequent AR KL. Compare to the Phase 13 integer release
using the GUNG-331 ABBA then BAAB verification sweep, original Q4_K_XL
and FP16 KV. All 112 warm observations had zero major faults and zero
storage reads. Some showed host memory pressure. Times include drafts
and rollback. Each row reports the median of eight warm observations.

| Rows | Integer → mixed ms/cycle | Commits in 24 cycles | Integer → mixed tok/s |
|---:|---:|---:|---:|
| 1 | 18.597 → 18.707 | 24 → 24 | 53.77 → 53.46 |
| 2 | 23.813 → 23.498 | 42 → 39 | 73.49 → 69.16 |
| 3 | 28.179 → 27.800 | 48 → 47 | 70.97 → 70.44 |
| 4 | 32.396 → 31.785 | 52 → 53 | 66.88 → 69.48 |
| 8 | 42.574 → 42.133 | 167 → 162 | 163.44 → 160.21 |
| 12 | 54.253 → 52.990 | 198 → 201 | 152.07 → 158.05 |
| 16 | 65.685 → 63.252 | 227 → 223 | 144.00 → 146.90 |

Three-row cycle ranges were 28.093–29.706 vs 27.788–28.107 ms;
eight-row ranges 42.275–44.411 vs 42.036–42.261 ms. All commit counts
matched the prior mixed version. The shorter cycles at three and eight
rows did not recover the lost commits relative to integer.

### Longer replay

Repeat both orders with `gungnir-verify-width "$MODEL" 96` to test
sensitivity to acceptance. Same eight measured runs per cell. Median
[range] committed tok/s, retaining all observations:

| Rows | Integer | Mixed | Commits in 96 cycles |
|---|---:|---:|---:|
| 1 | 53.54 [52.84–53.81] | 53.09 [51.53–53.43] | 96 → 96 |
| 2 | 70.84 [65.54–70.90] | 70.42 [69.92–70.62] | 163 → 160 |
| 3 | 72.95 [70.98–73.11] | 74.02 [48.52–74.28] | 198 → 198 |
| 4 | 67.55 [67.32–67.65] | 69.53 [61.85–69.93] | 210 → 213 |
| 8 | 150.63 [150.33–150.88] | 153.51 [151.84–153.97] | 644 → 642 |
| 12 | 140.68 [140.36–141.12] | 152.17 [140.09–152.54] | 764 → 796 |
| 16 | 131.41 [131.11–131.63] | 141.02 [135.33–141.55] | 854 → 873 |

At three rows the ABBA and BAAB medians rose from 72.98/72.58 to
74.07/73.54; at eight, from 150.79/150.58 to 153.74/153.18. Removing
observations with storage reads or major faults gives 72.95 → 74.03
and 150.63 → 153.55. The slow 48.52 result survives that filter.
The longer run recovers the acceptance deficit at three rows and
narrows it at eight. These are fixed prompts; changing arithmetic
changes the generated sequence and routes.

### Native essay

Repeat the Phase 13 printing-press essay, M4 depth three, 65,536 draft
rows, 300 output tokens, one warm-up and three measured generations per
leg. ABBA then BAAB yielded integer leg medians of 69.883, 69.909,
69.674, 69.910 and mixed medians of 72.843, 72.843, 72.932, 72.976
tok/s. Across 12 calls per arm, decode rose from 69.88 [68.47–69.92]
to 72.89 [69.89–72.98] tok/s (+4.31%). Timed calls incurred 15 vs 77
major faults and 60 vs 372 KiB of storage reads. Mixed accepted 152
drafts vs 148, requiring 147 cycles vs 151. This prompt benefited from
both acceptance and cycle latency; the result cannot be attributed to
kernel speed alone.

### Held-out accuracy: reject promotion

Use the [corrected FP32 captures](phase13-quality.md), verify their
SHA-256 manifests, set `GUNGNIR_QWEN4_MIXED_Q4=1` and run
`gungnir-qwen4-reference check-cached IDS F32 MODEL 0.001` for each
workload, 704 forced positions each.

| Workload | Mean KL integer → mixed | p95 KL integer → mixed | Forced matches | Mixed above 0.001 |
|---|---:|---:|---:|---:|
| Story | .00456739 → .00431290 | .02481841 → .02403317 | 690 → 690 | 230 |
| Source | .00163240 → .00141697 | .00644804 → .00575822 | 700 → 701 | 133 |
| Ledger | .00549351 → .00429421 | .01593480 → .01691686 | 700 → 700 | 88 |

Pooled mean KL fell 14.3% and total agreement rose to 2,091/2,112.
Ledger p95 increased 6.2%, failing the per-workload rule. The comparison
measures the different operands of the mixed path relative to integer.
The unrolling itself retains the same operation order and the original
mixed operator SNR (98.32 dB vs rounded operands). No claim of stock
CPU parity or HTTP improvement.

The ledger mean and p95 moved in opposite directions. Of 704 rows, 354
improved, 349 worsened and the initial prompt row was unchanged. The
largest improvement was 0.23043 nats at step 239; the largest increase
was 0.09911 at step 364. Seven rows moved above the integer p95 threshold
and five moved below it. Two forced winners changed even though the
number of matches stayed the same.

### Integer control experiment

Could the same scheduling idea help without changing arithmetic? The
integer helper already unrolls both nibble planes. Instead specialize
the grouped gate/up input to 2,048 columns and expose all four
superblock iterations per wave (`4b07bfd`, operator screen only).
The compiler declined unrolling with the original dynamic loop bound.
The fixed-size trial raised the static dot instruction count from 80 to
304 and compiler VGPRs from 82 to 241 without spills. Both operator
CTests passed. Captured-route replay in integer mode, ABBA, eight
samples per arm, µs/layer:

| Rows | Control median [range] | Unrolled median [range] |
|---|---:|---:|
| 3 | 207.89 [206.75–208.61] | 267.05 [266.50–267.22] |
| 4 | 251.40 [250.93–252.55] | 329.80 [329.65–330.01] |
| 8 | 383.92 [381.74–393.02] | 518.37 [516.35–521.49] |

Reject at the operator screen; reverted in `1508815`. This specialization
assumes complete wave-sized sets of blocks and was never enabled for
production.
