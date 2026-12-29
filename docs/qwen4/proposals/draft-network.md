# Verification depth and draft network traffic

[Qwen4 history](../README.md) · [DFlash2 proposals and MTP fallback](../proposals.md)

## Reserve GDN ring space before wide verification

The [sensor trace](../../history/34-43-serving/phase43.md#profile-a-sustained-wide-request) had
66 commits at 60–80 µs each. Its 1,950 wide recurrences cost
0.737 ms per eight-row block. After a partial acceptance the next
commit can overflow the eight-row deferred ring, requiring 120
blocks to read and rewrite 60 MiB of base state.

Replay the ten [teacher histories](../../history/27-33-drafting/phase28.md#method) with assisted
selection and no MTP fallback. Of 1,893 passes, 284 were wide and
85 overflowed the ring. Flush before verification at five pending
entries as usual, or earlier when the proposed block could overflow.
This avoids all 85 overflows but adds 226 ordinary state writes
(692→918) and 487 replayed rows (7,093→7,580). At 220 GB/s an
ordinary write takes about 0.29 ms. Each avoided overflow must
save at least 0.76 ms before charging replay.

Compare against `04a775c` on the [16 native prompts](../../history/34-43-serving/phase43.md#native-screen).
The trial passed 43/43 CTests including mixed commit counts and
300 oracle tokens with zero top-k KL and maximum error. All 8,192
IDs per leg matched.

| Native tok/s | A1 | B1 | B2 | A2 | Pooled A / B |
|---|---:|---:|---:|---:|---:|
| Code | 135.532 | 135.228 | 135.707 | 135.562 | 135.547 / 135.467 |
| Tables | 202.341 | 202.269 | 201.489 | 201.837 | 202.088 / 201.878 |
| Both | 162.331 | 162.090 | 162.182 | 162.190 | 162.261 / 162.136 |

**Reject the reservation.** The priority queue request used 66,
110, 111 and 111 DFlash2 blocks respectively. On the other 15
requests, draft intervals (including deferred commits) fell by
202 ms across two legs, but throughput fell 0.07%. Moving work
from commit into verification did not save elapsed time.

### Measured cost of ring overflow

On `0325986`, profile the native Rust CSV parser and conversion
table requests with a kernel trace and a separate `FETCH_SIZE` run.
The first 172,807 dispatch IDs, symbols and grids matched. At
172,808 the runs took different predictor paths, so exclude the
remaining dispatches. Separate the 225 fused GDN commits in the
common prefix by the gap in raw fetch counts (4,488 to 39,643 KiB).

| Commit | Calls | Mean µs | Raw MB/call |
|---|---:|---:|---:|
| Ordinary | 217 | 60.97 | 3.09 |
| Overflow | 8 | 833.53 | 42.55 |

Even replacing every overflow with an ordinary commit for free
would save just 6.18 ms across these passes, or 0.0275 ms/pass.
The 44 eight-row passes spent 14.23 ms/pass on routed gate/up
and down projections alone, with 1,379 raw MB fetched per pass.
Prioritize reducing that work. Raw fetch includes cache effects.

## Value the target bonus when choosing verification depth

Each accepted proposal advances the target bonus by one position.
Test giving it more value if the next token looks hard to predict.
For mask `i`, multiply the joint probability through `i` by
`6 + 3(0.7 − p[i+1])` ms, using 6 ms for the final mask. Sum
through each available depth (1, 2, 3 or 7) and subtract the
[historical cost](../../history/27-33-drafting/phase31-544.md). Choose the largest net saving.

In [assisted replay](../../history/34-43-serving/phase41.md#verification-cost-gung-564), excluding MTP
fallback, estimated throughput improved 0.18% on the first six
histories and 1.47% on the last four. All four improved, using
621 passes instead of 650, including 174 wide instead of 128.

Compare against `2819403` on the [16 native prompts](../../history/34-43-serving/phase43.md#native-screen).
The trial passed 43/43 CTests and the 300-token oracle with zero
top-k KL and maximum error. All 8,192 IDs matched in each leg.
Pass counts below are per leg; rates pool both legs per build.

| Work | Passes A / B | Eight-row passes A / B | tok/s A / B | B faster in both pairs |
|---|---:|---:|---:|---:|
| Original code | 801 / 787 | 186 / 227 | 129.398 / 128.599 | 1/5 |
| Additional code | 394 / 389 | 167 / 186 | 147.363 / 145.523 | 0/3 |
| Original tables | 472 / 460 | 300 / 319 | 189.629 / 191.713 | 3/5 |
| Additional tables | 222 / 222 | 198 / 197 | 225.806 / 225.940 | 2/3 |
| All | 1,889 / 1,858 | 851 / 929 | 162.188 / 161.855 | 6/16 |

**Reject the rule.** Coding added 60 wide passes to save 19 passes
overall. Its throughput fell in both pairs (135.171→133.865 and
136.027→135.067 tok/s). Tables saved about 151 ms per leg, including
55 ms on Fibonacci, which never reached the smaller vocabulary
filter. The three additional tables gained only 0.06%. Across all
16 requests the candidate saved 94 ms drafting but took 104 ms
longer to decode. Keep the 1.5 tail threshold.

## DFlash2 historical keys

The [sensor trace](../../history/34-43-serving/phase43.md#profile-a-sustained-wide-request)
has 330 draft attention calls at 32 VGPRs, 8,256 bytes LDS and zero
scratch. Mean time rises from 23.66 µs over the first 50 calls to
96.22 µs over the last 30. Raw fetch rises from 0.103 to 0.337 MB.
Five layers average 0.293 ms per pass. After [grouping value reads](../../history/27-33-drafting/phase27-532.md),
try scoring four independent historical positions per wave iteration.
Keep each dot and the value sum in their original FP32 order. A
third off attention would save about 0.10 ms per pass.

The trial on `73fea66` passed 43/43 CTests and the 300-token
oracle with zero top-k KL and maximum error. At positions 13, 24,
25, 32, 511, 2,040, 2,053 and 4,107, grouped attention matched the
original kernel exactly. Minimum SNR against the CPU reference
was 123.67 dB, maximum error 1.89 × 10⁻⁶.

Repeat the [16-request native screen](../../history/34-43-serving/phase43.md#native-screen)
against `f692274`. The intervening natural-stop change is inactive
when ignoring EOS. All 8,192 IDs matched the reference per leg.

| Native | A1 | B1 | B2 | A2 | Pooled change |
|---|---:|---:|---:|---:|---:|
| Code tok/s | 134.19 | 136.39 | 136.27 | 135.76 | +1.01% |
| Tables tok/s | 199.00 | 203.49 | 203.35 | 202.15 | +1.43% |
| All 16 tok/s | 160.29 | 163.32 | 163.19 | 162.43 | +1.18% |
| Draft ms | 6,324 | 6,086 | 6,090 | 6,323 | −3.72% |

Fifteen requests improved in both pairs. The priority queue used
189 passes on A1 and 190 otherwise. All legs used 851 depth-seven
blocks, with 1,658–1,660 total DFlash2 blocks. Mean draft time
fell 235 ms per panel (about 142 µs per DFlash2 block), while
total decode time fell 589 ms. The first control was 672 ms slower
than the last despite similar draft times. Check the HTTP result
separately before attributing any additional saving.

**Keep `000c114`.** Repeat over HTTP against `73fea66` in ABBA
order, fresh servers, context 4,096, automatic DFlash2 and 512
outputs. All 64 requests matched the earlier Gungnir fixed-work
responses and prompt lengths. Every leg used 1,889 passes, with
8,297 proposals except for one extra on B2's priority queue.
No major decode faults. Pool the 511 tokens after first text
per request over client decode time.

| HTTP tok/s | A1 | B1 | B2 | A2 | Pooled A / B | B faster in both pairs |
|---|---:|---:|---:|---:|---:|---:|
| Original code | 130.415 | 130.316 | 130.676 | 129.829 | 130.122 / 130.496 | 2/5 |
| Additional code | 147.537 | 148.389 | 148.332 | 147.451 | 147.494 / 148.361 | 3/3 |
| Original tables | 190.839 | 191.471 | 191.772 | 190.393 | 190.616 / 191.621 | 4/5 |
| Additional tables | 225.785 | 226.953 | 226.828 | 225.635 | 225.710 / 226.891 | 3/3 |
| All | 162.999 | 163.403 | 163.623 | 162.577 | 162.788 / 163.513 | 12/16 |

Throughput rose 0.45% overall, 0.39% on all code and 0.53% on
all tables. Drafting saved 229 ms per panel while verification
took 7 ms longer. The first original-code pair lost 0.08%;
on the seven code requests with unchanged counts, both pairs
improved (+0.48% pooled). This comparison measures the change
within Gungnir. Parity with Loom still needs a matched run.

The integrated build `f6b5b01` passed 43/43 CTests, prefix replay
with and without DFlash2, and six two-slot prefill bounds checks.
All 716 frozen tokens matched with zero top-k KL and maximum error.
All 73 full logit rows (26 short and 47 boundary cases) were finite
and matched the reference, as did all 1,168 continuation IDs.

## Eight-row Q8 projections in the draft network

In the [sensor trace](../../history/34-43-serving/phase43.md#profile-a-sustained-wide-request),
the five draft FFNs cost 0.669 ms for gate/up and 0.347 ms for down
per pass (67.15 and 33.63 raw MB). The regular eight-row grid uses
80 VGPRs, 8 KiB LDS and no scratch. Its 200.54 MB of logical FFN
weights cost about 0.91 ms at 220 GB/s. Use the target's fixed
eight-row reader to pack two independent integer dots per WMMA,
preserving their FP32 order. Include the smaller Q8 projections
in the mask network. Recovering half the FFN gap would save about
0.05 ms per block before any smaller projection savings.

The trial on `2abf4a7` passed 43/43 CTests and 300/300 frozen
tokens with zero top-k KL and maximum error. Check all new matrix
shapes against single-row projections with finite outputs and
unchanged guards. In the [native screen](../../history/34-43-serving/phase43.md#native-screen),
all four legs matched the saved 8,192 IDs.

| Native | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Code tok/s | 127.19 | 130.93 | 134.07 | 130.49 |
| Tables tok/s | 191.50 | 198.80 | 198.03 | 198.08 |
| All 16 tok/s | 152.85 | 157.88 | 159.89 | 157.33 |
| Code passes | 1,233 | 1,230 | 1,195 | 1,233 |
| Table passes | 694 | 694 | 694 | 694 |
| Draft ms | 6,319 | 6,128 | 6,132 | 6,281 |

Pooled rates rose 128.82→132.48 on code and 194.73→198.41 on
tables. The second table pair was effectively tied. The Rust
parser used 140 DFlash2 blocks in B2, versus 50–53 otherwise, as
the automatic fallback changed. The priority queue also switched
at different times. Across the other six code requests combined,
draft intervals fell 5.771→5.604 s over both legs. Tables took
693 DFlash2 blocks per leg; draft intervals fell 4.861→4.623 s.
Use fresh HTTP pairs to check repeatability.

**Keep `f918367`.** Repeat the 16-prompt HTTP comparison above
against `2abf4a7`. All 64 responses matched the fixed-work
references, with 1,889 passes per leg. B1 used two more proposals
on the priority queue (497 vs 495). There were no other changes
in proposal counts and no major decode faults.

| HTTP tok/s | A1 | B1 | B2 | A2 | Pooled A / B | B faster in both pairs |
|---|---:|---:|---:|---:|---:|---:|
| Original code | 129.549 | 130.497 | 130.409 | 130.322 | 129.934 / 130.453 | 3/5 |
| Additional code | 147.491 | 148.394 | 148.425 | 147.406 | 147.449 / 148.409 | 3/3 |
| Original tables | 190.032 | 191.512 | 191.457 | 190.662 | 190.346 / 191.484 | 4/5 |
| Additional tables | 225.721 | 227.012 | 226.878 | 225.606 | 225.664 / 226.945 | 3/3 |
| All | 162.374 | 163.508 | 163.446 | 162.866 | 162.620 / 163.477 | 13/16 |

Both pairs improved for each group. Drafting saved 262 ms per
panel and verification saved 6 ms. Pooled throughput improved
0.53% overall and 0.55% on the 15 requests with unchanged counts.
The two draft changes used separate controls. Measure the combined
effect directly before drawing a comparison with Loom.

### Combined draft network comparison

Compare the two changes together (same source and tests as `187e2b8`)
against `2819403` in the [native screen](../../history/34-43-serving/phase43.md#native-screen).
The combined build passed 43/43 CTests, both prefix replay modes,
six paired prefill bounds checks and all 716 frozen tokens with
zero top-k KL and maximum error. All 73 finite logit rows and 1,168
continuation IDs matched. Each timed leg reproduced 8,192 saved IDs.

| Native tok/s | A1 | B1 | B2 | A2 | Pooled A / B |
|---|---:|---:|---:|---:|---:|
| Original code | 129.76 | 130.70 | 130.81 | 129.64 | 129.70 / 130.75 |
| Original tables | 190.41 | 192.48 | 192.67 | 190.47 | 190.44 / 192.57 |
| Additional code | 147.52 | 149.41 | 149.41 | 147.49 | 147.51 / 149.41 |
| Additional tables | 225.86 | 228.49 | 228.38 | 225.78 | 225.82 / 228.44 |
| All 16 | 162.58 | 164.20 | 164.29 | 162.53 | 162.56 / 164.24 |

Pooled throughput rose **1.04%**. Fifteen of 16 prompts improved
twice; the interval tree changed direction. Each leg used 1,889
passes including 851 depth-seven passes. The priority queue stayed
on DFlash2 for 117 instead of 111 passes. Excluding that request
gives a 1.09% gain. Mean draft time fell 6.323 → 5.829 seconds
per panel. Both sides used Gungnir; the matched HTTP comparison
with Loom measures a different workload.

---

[Previous: Numeric forecasts from completed rows](numeric-rows.md) · [All chapters](../proposals.md) · [Next: Six-bit drafting and frozen answers](six-bit.md)
