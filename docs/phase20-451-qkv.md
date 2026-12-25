# GUNG-451 follow-up: QKV input

Control `b571e61` includes the [GDN specialization](phase20-451.md).
Try the same row helper for the fused 8,192 + 512 + 512 QKV grid.
All three native matrices use K=2,048; each transition lands on a
four-wave workgroup boundary. Output projections remain unchanged.
The Phase 19 trace averaged 93.32 µs across 100 T3 QKV calls.

Eight rotating weight sets, 80 calls per interval, warm both arms then
four ABBA rounds. Exact finite matches against fused QKV at all widths
before timing. Event µs/call, median [min, max]:

| T | Control | Shared helper |
|---|---:|---:|
| 1 | 94.398 [94.320, 94.452] | 91.420 [91.335, 91.633] |
| 2 | 95.785 [95.726, 95.918] | 91.583 [91.238, 91.721] |
| 3 | 97.073 [97.027, 97.247] | 91.770 [91.623, 91.897] |
| 4 | 98.547 [98.248, 99.102] | 92.029 [91.947, 92.696] |

At T3 that projects to 53 µs across ten attention layers per target
pass. Test the incremental change against the GDN-only library.

**Keep, small incremental effect.** Rebuilt `qwen4-kernels` passed
(including the existing comparison to three standalone GEMVs at
T1–4). Frozen oracle: 300/300 greedy, zero top-k KL and max error.
Same 144-output printing-press ABBA protocol as GDN, with `ldd`
confirming GDN-only A and GDN + QKV B. Decode tok/s per leg:

| A1 | B1 | B2 | A2 |
|---|---|---|---|
| 83.526 [82.843, 83.541] | 83.531 [83.108, 83.622] | 83.524 [82.963, 83.690] | 83.241 [82.699, 83.503] |

Six-sample median 83.372 → 83.528 (+0.19%). Median summed verification
time per generation fell from 1,586.80 to 1,583.64 ms (41 µs/cycle).
All legs had 77 cycles and 66/147 accepts. Ranges overlap and the first
pair is effectively tied; check the effect again during integration.
