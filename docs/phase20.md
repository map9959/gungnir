# Phase 20: Qwen4 projections (GUNG-450)

Control `562beee`, same production code as `cca7ebe`. Use original
UD-Q4_K_XL, FP16 KV, M4 depth three, draft prefix 65,536 and dense
target. Keep the [Phase 19](phase19.md) workload definitions.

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
