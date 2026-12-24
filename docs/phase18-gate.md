# Phase 18: isolating routed gate/up cost (GUNG-425)

Start from `fa9b864` with native Q4_K (24 layers) and Q5_K (16 layers).
The [traffic probe](phase18.md#calibration-on-the-same-gpu-and-runtime)
found much lower effective bandwidth for gate/up than for routed down.
The question is which resource to change while keeping the integer
target path and FP32 reductions.

## Fixed-route replay

Use an isolated diagnostic engine. Allocate 40 capture records. Inside
the target graph, immediately after each `run_ffn_decode`, copy
`d_groups`, `n_tokens × 2048` Q8 bytes and `n_tokens × 64` FP32 scales
into that layer's record. After the verification readback, before
acceptance, replay the gate/up kernels on these records with the real
resident gate and up matrices and private outputs. The diagnostic
outputs never feed inference. Keep the production `16 × (8 × width)`
grid of 256-thread blocks. Check that each layer's group population
totals `8 × width`. Group membership, packed slots and input data stay
fixed within a comparison unless explicitly noted.

Use the first three occurrences of each of widths 2, 3 and 4 in the
40-output printing-press essay. The capture run retained 19 cycles
and 20/38 accepted drafts. Replay all layers of a format back to back
under `--bench`; one validation pass, then six HIP event samples per
variant alternating forward and reverse order. Report mean ms for a
format's full set of layers over 18 measurements. Production and exact
alternatives had identical Q8 output bytes and FP32 scale bits on
every capture. Counter runs were separate, one capture per width.
Replaying grouped projections changes intervening cache traffic and
power. Use live engine comparisons for promotion.

## Remove or change one cost

| Replay | Width 2 Q4 / Q5 | Width 3 Q4 / Q5 | Width 4 Q4 / Q5 |
|---|---:|---:|---:|
| Production | 2.304 / 1.745 | 2.616 / 2.438 | 2.730 / 2.721 |
| Same expert weights within layer | 1.140 / 0.849 | 1.224 / 1.106 | 1.349 / 1.274 |
| Same weights throughout format | 0.959 / 0.694 | 1.098 / 0.916 | 1.256 / 1.129 |
| Reserve 16 KiB extra LDS | 2.261 / 1.702 | 2.614 / 2.439 | 2.737 / 2.713 |
| Reserve 32 KiB extra LDS | 3.061 / 2.466 | 2.713 / 2.549 | 2.912 / 2.868 |
| Transpose activations to LDS | 2.370 / 2.029 | 2.995 / 2.516 | 3.141 / 2.747 |
| Four-row register reuse | 2.057 / 1.946 | 2.611 / 2.443 | 2.738 / 2.722 |
| Row-at-a-time dot products | 2.303 / 1.744 | 3.002 / 2.359 | 3.390 / 2.704 |
| Synthetic register activations | — | 2.587 / 2.476 | 2.698 / 2.748 |
| Simplified scale/min decoding | — | 2.553 / 2.404 | 2.692 / 2.684 |
| Bypass plane extraction | — | 2.604 / 2.484 | 2.726 / 2.718 |
| Unroll K loop twice | — | 2.842 / 3.218 | 3.128 / 3.809 |
| Serialize row loop | — | 2.907 / 2.485 | 3.045 / 2.702 |

Weight reuse controls set the expert stride to zero, then additionally
reuse the first layer's pair of matrices for the entire format. They
preserve group count and arithmetic structure but change weight values
and locality. The activation control replaces loads, scales and sums
with lane/index-derived operands. The scale control retains metadata
reads but substitutes masked XORs for group scale and minimum selection.
The plane control uses raw packed words, XORing the high bits for Q5_K.
All five controls are intentionally invalid for inference.

At width three the first locality change saves 2.724 ms of 5.054 ms.
Synthetic activations save nothing in aggregate. Simplifying scale and
minimum selection saves 0.097 ms, even though the first captured
width-three `SQ_INSTS_VALU / SQ_WAVES` falls from about 1,799 to 1,274
for Q4_K and 2,072 to 1,569 for Q5_K. Bypassing plane extraction loses
0.034 ms. Arithmetic instruction count alone is a poor predictor.

Register pressure matters at the extremes. Unrolling twice raises Q4_K
from 152 to 232 VGPRs and Q5_K from 176 to 256 with 124 bytes of
reported scratch for Q5_K. Serializing rows reduces registers to
112/120 without improving width three. Reserving 16 KiB of otherwise
unused LDS barely changes those results; 32 KiB slows both formats.
The data favor retaining independent row loads without increasing
the number of K iterations in flight.

## Separate address order from fragment loads

Repeat with a second probe library. Change the group IDs to consecutive
experts in one diagnostic arm, leaving the number of distinct experts
unchanged. For the exact variants, use the original IDs and stream
four rows through registers. The native K block starts with four header
words. Normally four lanes read one each and broadcast all four via
shuffles. The vector variant lets every lane request the same 16 bytes.
The second switch loads the two quant words in adjacent order per lane
and then shuffles them back to the original dot-product order. No
repacking, scale changes, different expert selection or new buffers
in the exact variants.

| Width, format | Production | Consecutive IDs | Stream | Header | Paired quant words | Both |
|---|---:|---:|---:|---:|---:|---:|
| 2 Q4_K | 2.306 | 2.292 | 2.056 | 1.818 | 2.396 | **1.645** |
| 2 Q5_K | **1.745** | 1.735 | 1.944 | 1.748 | 2.048 | 1.940 |
| 3 Q4_K | 2.616 | 2.596 | 2.609 | 2.455 | 2.985 | **2.214** |
| 3 Q5_K | 2.448 | 2.428 | 2.448 | **2.198** | 2.625 | 2.437 |
| 4 Q4_K | 2.734 | 2.722 | 2.737 | 2.514 | 3.128 | **2.374** |
| 4 Q5_K | 2.716 | 2.698 | 2.723 | **2.401** | 2.916 | 2.705 |

The exact variants matched the production outputs in every replay.
Consecutive IDs save less than 1% at every width. The useful change
is **how lanes load each block**, with a strong interaction between the
header and payload. Pairing alone regresses Q4_K; pairing with the new
header wins all three captures at every width. Q5_K prefers only the
header at widths three and four. Keep width-two Q5_K on its current
row-at-a-time kernel. Switching only width-two Q4_K to the existing
streaming path reduced live width-two verification by 0.13 ms, but
the essay ABBA split pairs (82.154/82.354/82.161/82.184 tok/s).

The first width-three profile showed Q4_K changing from 152 to 224
VGPRs for both switches with no scratch. VALU instructions per wave
were nearly flat, 1,799 → 1,790. Q5_K header-only used 168 versus 176
VGPRs and 2,031 versus 2,072 VALU instructions per wave. The timings
isolate a useful change to the weight load schedule. They cannot
separate individual cache misses from issue stalls or compiler scheduling.

## Integrated result

Use fixed-size `memcpy` to preserve the existing word alignment contract.
The scratch probe used aligned vector loads. `llvm-objdump` shows that
Clang emits narrower header loads in the integrated build, so the probe's
register counts and timings do not transfer directly. The new operator
test compares header, low and high words across 16 blocks with offsets
0 and 4 bytes. Both `qwen4-kernels` and `m4-quant` passed.

For each arm, match `FETCH_SIZE` to a separate 40-output kernel trace
by ID and name (14,432 matches each). Times are device ms per cycle;
estimated read MB use the [streaming calibration](phase18.md#calibration-on-the-same-gpu-and-runtime).

| Width | Q4_K ms | Q5_K ms | Combined estimated read MB |
|---:|---:|---:|---:|
| 2 | 2.695 → 2.264 | 1.653 → 1.651 | 602.3 → 603.7 |
| 3 | 2.997 → 2.774 | 2.426 → 2.099 | 855.4 → 810.4 |
| 4 | 3.480 → 3.299 | 2.851 → 2.504 | 1033.2 → 982.8 |

Width-two Q4_K reaches 146.5 versus 122.6 GB/s at nearly unchanged
traffic. At width three both traffic and time fall, with estimated
throughput rising to 161.2/173.1 GB/s. The integrated streamed kernels
use 240/200 VGPRs and zero scratch. Width-two Q5_K stays at 96 VGPRs.

Unprofiled `--bench` ABBA, ROCm Clang 22 Release, same dense-head
essay as [the baseline](phase18.md), one warmup and three measured
requests per leg. Verification times are means per width.

| Leg | Median tok/s [range] | Width 2 ms | Width 3 ms | Width 4 ms |
|---|---:|---:|---:|---:|
| A1 | 82.206 [82.182–82.431] | 20.111 | 22.492 | 24.537 |
| B1 | 83.829 [83.792–84.040] | 19.807 | 21.963 | 24.004 |
| B2 | 83.763 [83.567–83.960] | 19.836 | 21.998 | 24.031 |
| A2 | 82.106 [81.902–82.255] | 20.163 | 22.543 | 24.588 |

Mean of leg medians: **82.156 → 83.796 tok/s (+2.00%)**, equivalent
to 0.478 ms saved per cycle. Both arms used 24.007 GiB, 149 cycles and
150/301 accepted drafts per request. All five frozen fixtures matched
716/716 greedy tokens with zero prompt-final top-k KL and maximum error.
Wide and long MTP passed with zero maximum AR KL, including four sparse
block rollbacks. These comparisons test preservation of the baseline.
The story, source and ledger FP32 reports were byte-identical to the
corrected controls. The existing 438/2,112 positions above 0.001 nats
remain unresolved.

The two-slot mixed-width replay used 32 cycles per repetition, one
warmup and two timed repetitions per ABBA leg. Commit counts matched
at each step. No measured major faults or storage reads. Mean ms/cycle:

| Width | A | B | Time saved |
|---:|---:|---:|---:|
| 5 | 29.174 | 28.550 | 2.14% |
| 6 | 29.478 | 28.972 | 1.72% |
| 7 | 33.295 | 32.725 | 1.71% |

Keep the new schedule at widths 2–7 for Q4_K and 3–7 for Q5_K.
Width one and the staged path at widths eight and above are unchanged.

With `GUNGNIR_EXPERIMENTAL_TARGET_SCREEN=compact` in both arms, the
same native essay ABBA produced 84.138 / 86.034 / 86.041 / 84.120
tok/s (**84.129 → 86.038, +2.27%**). Each leg retained 149 cycles,
150 accepts and 24.275 GiB. The candidate matched 300/300 essay tokens
with zero prompt-final KL and maximum error. Compact remains opt-in;
this test covers only one prompt and adds 0.268 GiB over dense.
