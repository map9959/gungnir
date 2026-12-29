# Recent tokens and verified stops

[Qwen4 history](../README.md) · [DFlash2 proposals and MTP fallback](../proposals.md)

## Recover recent IDs during sequential MTP fallback

After the [forced handoff](switching.md#measured-cost-of-switching-predictors-after-48-blocks),
17 of the interval tree's last 392 IDs were outside the compact
vocabulary. Eleven had occurred earlier in the output. The priority
queue had four such repeats. The [earlier shadow comparison](../../history/22-23-fusion/phase22-482.md#same-input-shadow-proposals)
recovered 12 hits from history without displacing any. In the
[matched trace](draft-network.md#measured-cost-of-ring-overflow), 366 compact MTP
heads averaged 375 µs and a 16-row Q6_K gather averaged 4.2 µs.

Collect up to 64 distinct excluded IDs from the anchor and the last
512 committed prompt or output tokens. Append their Q6_K scores to
the Q4_0 online softmax, with zero mass for padding. The 65,812
compact rows use 515 partial maxima. Use entries 515–578 of the
three reduction buffers, each allocated for at least eight rows
of partials with DFlash2. Upload IDs before the first step on the
generation stream. Each sequential step synchronizes before the
next decision. The upload finishes before its host array expires
and before verification can reuse the buffers.

Only sequential fallback with at least two requested proposals uses
this extension. Adaptive DFlash2 requires a zero explicit probability
floor and a 65,536-ID prefix. Dense and sparse step graphs have
separate slots, depth one uses a fixed chain and paired budgeting
requires DFlash2 to be disabled.

Against `0738177`, the trial passed 43/43 CTests including history,
padding, probability and gathered-score checks. Both prefix modes
and all six paired prefill bounds passed. All 716 frozen tokens
matched with zero top-k KL and maximum error, along with 73 finite
logit rows and 1,168 continuation IDs. All four native legs matched
8,192 saved IDs each.

| Native tok/s | A1 | B1 | B2 | A2 | Pooled A / B |
|---|---:|---:|---:|---:|---:|
| Original code | 131.253 | 131.657 | 131.710 | 131.281 | 131.267 / 131.683 |
| Additional code | 149.552 | 149.455 | 149.485 | 149.454 | 149.503 / 149.470 |
| Original tables | 193.270 | 193.129 | 193.114 | 192.991 | 193.130 / 193.122 |
| Additional tables | 228.283 | 228.225 | 228.261 | 228.037 | 228.160 / 228.243 |
| All 16 | 164.666 | 164.804 | 164.837 | 164.570 | 164.618 / 164.821 |

The interval tree switched after 48 DFlash2 blocks in every leg.
Its total passes fell from 195 to 192 in both pairs, saving 36 and
63 ms. The priority queue saved 15 ms on average with unchanged
paired pass counts (189 and 190). The other 14 requests together
lost 3 ms on average. Only three prompts improved in both pairs.
Check the full 56-request HTTP panel because the +0.12% native
result covers few sustained fallback requests.

### Initial HTTP comparison of recent IDs

Against `0738177`, all 224 requests matched the frozen content
deltas with 512 outputs, no cache hits and no retries. Each leg
had 3,489 inputs and 28,672 outputs. The two pairs saved 55 and
53 passes on the original 50. Sixteen prompts took fewer passes
twice, one took more twice. The C++ interval tree repeated the
native 195→192 change; the priority queue used 189 passes and
494→492 proposals in both pairs. All eight tables had unchanged
pass and proposal counts.

| Verification passes | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Original code | 800 | 797 | 797 | 800 |
| Original tables | 472 | 472 | 472 | 472 |
| European and Korean prose plus language pairs | 2,544 | 2,504 | 2,509 | 2,548 |
| Original 50 | 10,027 | 9,972 | 9,977 | 10,030 |
| All 56 | 10,643 | 10,588 | 10,593 | 10,646 |

The two language groups accounted for 79 of the 108 saved passes,
including ten per leg on the English/Japanese guide. The separate
non-Latin prose group had 1,381 passes in every leg.

**Exclude timing.** A1 read 44.00 MB during prefill and 708.03 MB
during decode. The other legs read nothing during prefill and
11.82, 1.88 and 0.37 MB during decode. No major faults. Repeat
all four legs after one full warmup panel per build and record
the switch positions to isolate changes after handoff.

### Warmed HTTP comparison of recent IDs

Repeat against `0738177` after two untimed 56-request panels, one
per build. All 224 timed responses reproduced the frozen text,
usage and accounting. No major faults or prefill reads. Decode
reads were 1.14 / 0.31 / 0 / 0 MB in ABBA order.

| HTTP tok/s | A1 | B1 | B2 | A2 | Pooled A / B | Change |
|---|---:|---:|---:|---:|---:|---:|
| Original code | 131.383 | 131.893 | 131.912 | 131.458 | 131.421 / 131.903 | +0.37% |
| Original tables | 192.771 | 192.711 | 192.806 | 192.781 | 192.776 / 192.759 | −0.01% |
| Original 50 | 110.532 | 110.986 | 111.042 | 110.613 | 110.572 / 111.014 | +0.40% |
| All 56 | 115.313 | 115.756 | 115.807 | 115.391 | 115.352 / 115.782 | +0.37% |

Each pair saved 52 passes (10,030→9,978 on the original 50).
The two language groups contributed 39, and the interval tree
saved three after the same 48-block handoff, finishing 64 and
62 ms sooner. One request changed handoff by one block and was
also the only one with over 1 MB of reads. Excluding it, the
other 49 improved 0.39% and saved 49 passes per leg. Of those,
24 advanced fewer than 510 positions using DFlash2. They gained
0.72%, with 17 faster twice and five slower twice. The other 25
had unchanged pass counts and lost 0.02%.

**Keep recent IDs** (`be36481`, integrated at `15f2974`). The
original 50 saved 946 and 893 ms, including a mean 866 ms in
verification. This compares two Gungnir builds. Check the
combined changes separately against Loom.

### Frozen answers with recent-ID recovery

At `15f2974`, all 200 natural responses matched the frozen Gungnir
text, stop and usage (87,513 prompt and 8,282 output tokens). The
[integrated checks](../comparison/matched-answers.md#fixed-work-warmup-failure-at-15f2974)
used the same build. At 8,192 context, startup allocation was
25.33 GiB. There were no major faults or prefill reads and 380,928
bytes of decode reads across ten requests.

Compared with the archived `187e2b8` counts, passes fell from
2,456 to 2,453, proposals from 8,089 to 8,086 and acceptances rose
from 5,699 to 5,702. Request 47 saved two passes and 188 saved
one. Request 191 made two more proposals at unchanged pass count.
All three were outside the 138 identical answers, which reproduced
the per-request counts exactly (512 passes, 2,678 proposals, 2,257
accepted). This single run checks correctness only.

## Skip unused predictor fills at a verified stop

In the matched prefix of the [ring trace](draft-network.md#measured-cost-of-ring-overflow),
95 deferred commits had five DFlash2 stores and a complete MTP
fill immediately afterwards. The 24 draft encoder kernels averaged
225 µs in total, then the 14 MTP operations averaged 197 µs. On the
67 one-pass natural responses in the first `73fea66` run, avoiding
these updates at a verified stop could save about 28 ms of the
1,639 ms spent decoding. Keep target commits and the final stream
wait. Single-slot generation resets on the next request, prefix
checkpoints are saved before decode and the public batching API
requires at least two slots. Do not change any batch update.

The trial against `b69babb` passed 43/43 CTests, prefix replay
with and without DFlash2, six paired bounds and 716 frozen tokens
with zero top-k KL and maximum error. All 73 logit rows and 1,168
continuation IDs matched. Prefix replay includes a two-output cap
with cancellation on the verified bonus, then a retry on the same
session. Check only the accepted prefix and the bonus for EOG;
later rows belong to a rejected branch. Ignore EOG when requested.

HTTP ABBA, 67 one-pass natural answers. All 268 responses matched
the frozen content, usage and stop. Each leg used 29,968 input and
246 output tokens, 67 passes and 128 acceptances from 133 proposals.

| Sum over 67 requests | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Prefill ms | 12,503.4 | 12,387.3 | 12,372.2 | 12,412.9 |
| Decode ms | 1,835.25 | 1,752.41 | 1,753.00 | 1,786.08 |
| Client seconds | 14.4795 | 14.2832 | 14.2666 | 14.3432 |

**Exclude this timing run.** A1 read 54.61 MB during prefill and
3.89 MB during decode; the other three legs read zero. No major
faults were recorded. In the clean second pair, decode saved
33.08 ms; of the 76.6 ms client difference, 40.7 ms came from
prefill, which finishes before the change can take effect.
Repeat after a full warmup panel.

**Keep the change.** Warm both the model and the 67 requests with
one untimed control panel, then repeat all four legs. All 268
measured responses matched the frozen answers, stops and usage.
Input, output, passes, acceptances and proposals matched per
request across both experiments. No storage reads or major faults
in measured prefill or decode.

| Sum over 67 requests | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Prefill ms | 12,393.5 | 12,375.8 | 12,406.4 | 12,388.8 |
| Decode ms | 1,779.88 | 1,750.29 | 1,730.08 | 1,775.35 |
| Client seconds | 14.3170 | 14.2688 | 14.2787 | 14.3077 |

Mean decode fell 2.11% (37.43 ms, or 0.56 ms per answer), with
62 of 67 faster twice and all 67 faster by mean. Client completion
fell 0.27% (38.6 ms), with 40 faster twice and 56 faster by mean.
This subset isolates the final fill; it does not measure how often
longer answers finish before switching to MTP.

### Integrated terminal fill suppression (`729399f`)

All 43 CTests, both prefix replays, six paired bounds and the
four eager/cold handoff comparisons passed. All 716 oracle tokens
matched with zero top-k KL and maximum error, as did 73 finite
logit rows and 1,168 continuation IDs. The scheduler passed
stalled-reader, cancellation and reuse checks. Three 196-cycle
width-eight runs reproduced all reference IDs and 784 per-slot
counts per run, with 1,315 commits each.

---

[Previous: Predictor switching and verification cost](switching.md) · [All chapters](../proposals.md) · [Next: Sequential MTP and third-step confidence](confidence.md)
