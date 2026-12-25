# Phase 20: Qwen4 projections (GUNG-450)

Control `562beee`, same production code as `cca7ebe`. Use original
UD-Q4_K_XL, FP16 KV, M4 depth three, draft prefix 65,536 and dense
target. Keep the [Phase 19](phase19.md) workload definitions.

## Individual engine comparisons

Each row compares a separate build to `562beee`. The short solo tests
use different output lengths. Compare within each row only.

| Investigation | Change | Paired tok/s |
|---|---|---:|
| [GUNG-451](phase20-451.md) | Fixed GDN input shapes and direct Q8 scale reads | 82.385 → 83.236 |
| [GUNG-452](phase20-452.md) | Adjacent routed Q5_K gate/up rows | 82.603 → 83.638 |
| [GUNG-453](phase20-453.md) | Direct Q6_K and vector Q5_K routed down loads | 82.656 → 82.938 |
| [GUNG-454](phase20-454.md) | One wave per 4,096-column output row | 83.138 → 83.952 |
| [GUNG-455](phase20-455.md) | Pack two Q8 dots into a WMMA at fixed width eight | 202.58 → 204.05 |
| [GUNG-456](phase20-456.md) | Share draft embedding products and join Q5_K projections | 83.229 → 83.555 |

## Projection accounting (GUNG-458)

Run `scripts/qwen4_solo.sql` then `scripts/qwen4_projections.sql`
on the 40-output printing press trace. A separate `FETCH_SIZE` run
matched all 13,816 post-prefill dispatch IDs and names. Both ran
19 cycles (1/3/10/5 at widths 1–4), 20/38 accepted. Raw counter
MB below uses 1,024 bytes per reported KiB, without extrapolating
the streaming calibration to cache hits.

| Target family | Calls/cycle | ms/cycle | Raw fetch MB/cycle |
|---|---:|---:|---:|
| Dense | 80 | 6.510 | 683.63 |
| Routed gate/up | 40 | 4.281 | 413.57 |
| Routed down | 40 | 2.458 | 248.06 |

Dense splits into 3.715 ms GDN input plus controls, 1.858 ms output
and 0.937 ms fused QKV. At width three, mean duration per dispatch
is 122.968, 46.265 and 93.324 µs, respectively. Reading the native
Q8 weights once requires 26.878, 8.913 and 20.054 MB per dispatch
(12,352 × 2,048, 2,048 × 4,096 and 9,216 × 2,048 at 34/32 bytes).
At the [243.5 GB/s streaming rate](phase18.md), that takes 110.4,
36.6 and 82.4 µs. These are traffic estimates, not guaranteed floors.
Prioritize GDN input and output over the already fused QKV grid.

Routed gate/up takes 3.380/4.294/5.175 ms per width 2/3/4 cycle;
down takes 1.868/2.447/2.982. Account for the actual union of experts
in each layer when comparing widths. The short request cannot establish
an end-to-end gain on the longer essay or changing-prompt C4.

## Router and shared gate/up (GUNG-459)

At width three the BF16 router and Q8 shared projections average
16.553 and 17.238 µs. Their mean overlap is 15.555 µs. The pair
spans 18.237 µs including routing and quantization, so timing just
one branch can exaggerate the opportunity. Compare graph replay with
both branches active. Test moving the last-arrival work to a combined
epilogue, reducing wave shuffle costs and changing workgroup size.
Saving 1 µs per pair would give 40 µs per target pass.

Replay graphs with 32 independent sets of native weights and activations
(seed 459). Check logits, shared gate, IDs, routing weights, grouped
expert membership, SiLU outputs, Q8 codes and scales, and all counters
before timing. Alternate forward and reverse order with two warmups
and 20 samples. Median µs per router and shared gate/up pair:

| Variant | Width 2 | Width 3 | Width 4 |
|---|---:|---:|---:|
| Existing two-stream fork | 20.470 | 21.166 | 21.723 |
| Parallel projections, combined route + quantize dispatch | 26.043 | 26.730 | 27.073 |
| Sequential projections, same combined epilogue | 26.107 | 26.664 | 27.037 |
| Ordered DPP router sums | 20.425 | 21.148 | 21.636 |
| Ordered DPP shared sums and maximum | 20.336 | 20.971 | 21.475 |
| Shared DPP, eight waves per block | 20.273 | 20.873 | 21.354 |
| Both DPP, original grids | 20.335 | 20.923 | 21.343 |
| Both DPP, shared K unroll two | 21.530 | 22.113 | 22.633 |

The extra epilogue removes both global arrival counters but serializes
the routing tail. At width three, the router and shared projections
use 39 and 40 VGPRs with either reduction. Unrolling raises the latter
to 58. Graph timings include the fork and join and differ from the
device timestamps above.

At width three, varying shared block size from 64 through 1,024 threads
gave 21.037/20.942/20.829/20.738/22.437 µs against 21.244 control.
At 1,024 threads a complete quantization group fits in LDS and avoids
global counters, but only 16 blocks remain (21.896 µs). Splitting
off just the routing tail to overlap shared gate/up also lost:
24.376 µs against 21.215.

The strongest schedule puts 129 BF16 router blocks and 64 eight-wave
Q8 blocks into one dispatch. Preserve separate arrival counters so
the last router block can select and group experts while shared blocks
finish. No grid barrier or inter-block wait. With router blocks first,
widths 2/3/4 took 18.483/18.875/19.509 µs versus 22.359/22.030/22.082
for the two-stream control. At width three, reversing the order took
22.079 µs; interleaving and sandwiching shared blocks between router
blocks took 21.829–21.931. Block order is a scheduling hint only.

The joined grid passed `qwen4-kernels` and the 300-token frozen essay
with zero reported KL and maximum error. Solo ABBA (160 outputs, one
warmup, three repetitions per leg) yielded 83.305 / 83.298 / 83.091 /
82.767 tok/s, +0.19% with overlapping ranges and one flat pair. Mean
verification time per cycle was 20.821 / 20.745 / 20.781 / 20.870 ms.
Both pairs improved at each depth, with 85 cycles and 74/162 accepted.

### Shared down and routed combine

For the separate 512-column shared down projection, rotate 32 weight
and activation sets, including routed outputs, and alternate measurement
order for 20 samples. All variants matched the control's FP32 output.
Reading the Q8 scale in each lane and using ordered DPP sums reduced
width 2/3/4 medians from 9.221/10.305/10.935 to 8.550/9.232/9.957 µs.
At width three direct loads alone took 9.551 µs; moving the routed
sum earlier took 9.482, and skipping LDS with scattered writes took
9.362–10.184. Sixteen waves with the earlier sum took 9.212 µs.
Test the simpler eight-wave change in the engine with the existing
combine order and launch geometry.

**Keep both changes.** Rebuilt `qwen4-kernels` including the combined
router and shared regression passed, as did 300/300 frozen tokens with
zero KL and maximum error. Against `562beee`, the same 160-output ABBA
gave 82.775 / 83.173 / 83.208 / 82.694 tok/s (+0.55%), 85 cycles and
74/162 accepted throughout. The ranges still overlap; the comparison
measures the pair of changes together.
