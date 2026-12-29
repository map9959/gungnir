# Six-bit drafting and frozen answers

[Qwen4 history](../README.md) · [DFlash2 proposals and MTP fallback](../proposals.md)

## Six-bit weights for the DFlash2 feed-forward layers

In 96 aligned draft passes before the [eight-row reader](draft-network.md#eight-row-q8-projections-in-the-draft-network),
the 15 FFN projections averaged 1.006 ms per pass. The previous
[four-bit experiment](../../history/27-33-drafting/phase32-548.md) saved 0.32 ms but added three
verification passes on C++. Try six-bit precision on these matrices
only. Keep the Q8_0 checkpoint on disk and the original target
weights and verification. Draft decisions can change.

During upload, round each signed Q8 code to `4 × round(31 × q / 127)`
and rescale its multiplier by `127 / 124`. Pack 32 codes and one
FP16 scale in 26 bytes, grouped into 416-byte tiles for 16 output
rows. Reuse draft logits to pack half a matrix at a time in place.
This reduces the logical weight payload per pass from 200.54 to
153.35 MB (0.214 ms at 220 GB/s). The allocation stays the same.

The first build failed the packing test. The strengthened check
found 1,494 scale mismatches and zero code mismatches on the first
matrix. The compiler fused the multiply and narrow, changing
rounding near FP16 ties. Forcing FP32 rounding before narrowing
removed all mismatches across both shapes (786,432 scales and
25,165,824 codes). Outputs matched the independently rounded Q8
reference with intact guards. Against the original Q8 projections,
SNR was 35.89 dB for gate/up and 35.99 dB for down.

The corrected trial against `bef330f` passed all 43 CTests and
300 oracle tokens with zero top-k KL and maximum error. All four
legs of the [native screen](../../history/34-43-serving/phase43.md#native-screen) matched the
8,192 saved output IDs with automatic handoff:

| Native tok/s | A1 | B1 | B2 | A2 | Pooled change | Faster twice |
|---|---:|---:|---:|---:|---:|---:|
| Original code | 130.146 | 133.879 | 134.565 | 131.390 | +2.64% | 4/5 |
| Original tables | 191.397 | 195.844 | 195.828 | 193.199 | +1.84% | 5/5 |
| Additional code | 148.202 | 150.112 | 150.682 | 149.579 | +1.01% | 2/3 |
| Additional tables | 227.157 | 229.344 | 230.327 | 228.254 | +0.94% | 3/3 |
| All 16 | 163.280 | 166.765 | 167.322 | 164.721 | +1.86% | 14/16 |

Both candidate legs used 1,871 passes vs 1,889 and 1,888.
Original code saved 17 and 16 passes, original tables saved two
in each pair, additional code needed one more, and additional
tables were unchanged. Mean draft time fell 5.834→5.377 s even
as DFlash2 blocks increased from 1,668 and 1,685 to 1,720. On
the 12 prompts with unchanged block counts, throughput rose 1.25%.
Block counts alone do not establish identical proposals. The
priority queue accounted for the entire original coding pass
reduction (190 / 173 / 173 / 189). The interval tree stayed at
195 passes and changed direction on timing.

### Warmed HTTP comparison of six-bit draft FFNs

Compare `bef330f` (A) and `9bc3f0d` (B) with the same instrumented
HTTP server, automatic handoff and 4,096 context. Warm each build
on the whole panel, then run A/B/B/A. All 224 timed replies matched
the frozen text deltas and prompt lengths. Every request accounted
for 511 tokens after the first as passes plus accepted proposals.

| Decode tok/s | A1 | B1 | B2 | A2 | Pooled change | Faster twice |
|---|---:|---:|---:|---:|---:|---:|
| Original code | 131.421 | 134.532 | 134.579 | 131.444 | +2.38% | 5/5 |
| Original tables | 192.768 | 195.420 | 195.399 | 192.750 | +1.38% | 5/5 |
| Additional code | 149.202 | 150.386 | 150.402 | 149.239 | +0.79% | 2/3 |
| Additional tables | 227.670 | 229.609 | 229.682 | 227.665 | +0.87% | 3/3 |
| Original 50 | 110.588 | 111.561 | 111.569 | 110.605 | +0.88% | 47/50 |
| All 56 | 115.365 | 116.376 | 116.385 | 115.384 | +0.87% | 52/56 |

The priority queue advanced 510 tokens with DFlash2 instead of
355, saving 16 passes and 294/296 ms. The other four original
coding prompts stayed at 611 passes and gained 1.05% together.
The interval tree saved 10/12 ms. One additional coding prompt
needed another pass and lost 5/6 ms. Across all eight code prompts
the rate rose 137.58→140.09 tok/s; all eight tables improved,
204.52→206.98 tok/s, with 694→692 passes per leg.

The original 50 used 10,030 / 9,984 / 9,985 / 10,030 passes.
All 27 with unchanged DFlash2 block and advance counts improved
in both pairs (107.69→108.32 tok/s). Their combined draft time
fell by 742 ms per leg on average, with 2,735 DFlash2 blocks and
5,643 verification passes each. Neither build incurred major faults. Only B read
from storage during decode: 1.565 MB on request 18 in B1 and
0.123 MB on request 6 in B2. Excluding both requests from all
legs gave +0.87% across 48 prompts. Keep all 50 for the target.

These are isolated comparisons against Q8 drafting. Check the
frozen natural answers and the combined build with recent-ID
recovery before drawing conclusions about parity with Loom.

### Frozen answers with six-bit draft FFNs

Apply the same five-file change to `647b5ef`, which has the engine
and tests of `1b1c573`. This build predates recent-ID recovery and
shared packed FFN inputs. It passed 43 CTests, both prefix replays,
six prefill bounds, the eager/deferred handoff checks and the
oracle and continuation checks. All three width-eight repetitions
matched 1,315 commits and 784 counts. The scheduler passed stalled
reader, cancellation and reuse tests.

At 8,192 context all 200 natural HTTP answers matched the frozen
Gungnir text, stop and usage exactly (87,513 input and 8,282 output
tokens). This preserves the original grades on the same samples.
The server reported 25.33 GiB allocated, no major faults and
35.88 MB of reads. Exclude the single leg from timing comparisons.

| Natural requests | Q8 reference / six-bit passes | Proposals | Accepted | Requests with changed counts |
|---|---:|---:|---:|---:|
| All 200 | 2,456 / 2,449 | 8,089 / 8,167 | 5,699 / 5,706 | 32 |
| 138 identical across engines | 512 / 514 | 2,678 / 2,699 | 2,257 / 2,258 | 10 |
| 50 C++ | 781 / 771 | 4,180 / 4,238 | 3,407 / 3,415 | 7 |

Relative to the archived Q8 counts at `187e2b8`, six answers
changed pass count. Request 47 alone saved 12 passes. The two
changes on identical answers each cost a pass: request 10 (C++)
and 144 (Vietnamese). Compare `ee52fac` and `93561b5` directly on
the identical streaming answers to check completion and first text.

### Six-bit drafting with recent-ID recovery and packed prefill

`93561b5` passed 43 CTests, the 300-token oracle with zero top-k KL
and maximum error, 47 exact sweep rows, both prefix replays, six
multi-prefill bounds, scheduler cancellation and reuse, and three
196-cycle width-eight checks. All 200 frozen natural answers matched
the text, stop and usage (87,513 input and 8,282 output tokens).
The server recorded no major faults and 284.64 MB read. Use this
single leg for correctness only.

The 200 answers took 2,455 passes, accepting 5,703 of 8,121 proposals.
Relative to the earlier six-bit trial, request 47 took seven extra
passes and 188 saved one. Request 191 changed only its proposal count.
The 138 answers shared with Loom reproduced the earlier six-bit counts
per request. These comparisons span builds and the automatic handoff
depends on timing.

For a direct comparison, warm each build on all 138 requests and
then run `ee52fac` (A) and `93561b5` (B) in A/B/B/A order. All
552 timed streams matched the frozen content, stop, `[DONE]` and
usage. Each build repeated its own counts in both timed legs and
warmup. Both allocated 25.33 GiB. No storage reads or major faults
occurred during any request.

| Summed HTTP seconds | A1 | B1 | B2 | A2 | Mean change | B faster twice |
|---|---:|---:|---:|---:|---:|---:|
| First text | 31.7875 | 31.7837 | 31.7824 | 31.7816 | −0.005% | 45/138 |
| After first text | 14.6613 | 14.5890 | 14.5889 | 14.6438 | −0.43% | 125/138 |
| Complete | 46.4487 | 46.3727 | 46.3714 | 46.4254 | −0.14% | 86/138 |
| C++ complete | 13.7137 | 13.6470 | 13.6497 | 13.7023 | −0.44% | 28/33 |

**Completion improved by 76 and 54 ms.** First text split the pairs.
Mean server draft time fell 131 ms while verification took 66 ms
longer. The 128 answers with unchanged counts saved 123 ms on average;
the other ten lost 58 ms. Two needed an extra pass. Request 10
(82 C++ tokens) took 20 and 21 ms longer. Request 144 (three
Vietnamese tokens) went from one pass to two, increasing mean
completion from 87.5 to 107.8 ms. The 25 multilingual answers
together took 0.30% longer. The streamed answers do not establish
fixed-work coding or table parity with Loom.

### Frozen answers through the formatted forecasts

Check the integrated builds against the same 200 natural stops.
All three reproduced the text, stop reason and token usage of
`93561b5` (87,513 inputs and 8,282 outputs). At 8,192 context each
server allocated 25.33 GiB. Each build passed 43 CTests, all 300
oracle tokens with zero top-k KL and maximum error, the 47 exact
sweeps, 104 prefill seeds, both prefix replays, six bounds and the
scheduler checks. The three width-eight repeats per build reproduced
all 1,315 IDs and 784 counts.

| Build | Passes | Proposals | Accepted | Passes on request 47 |
|---|---:|---:|---:|---:|
| `93561b5` six-bit FFNs | 2,455 | 8,121 | 5,703 | 122 |
| `f15bd14` third-step confidence | 2,472 | 8,012 | 5,683 | 126 |
| `ee9a762` full-ring encoder | 2,472 | 8,012 | 5,683 | 126 |
| `e99f041` formatted forecasts | 2,473 | 8,015 | 5,682 | 127 |

Every one of the 138 identical cross-engine answers kept its counts
(514 passes, 2,258 accepted of 2,699 proposals). Among the last
20 requests, 17 changed counts with third-step confidence. Together
the 20 took 13 more passes with 94 fewer proposals. Only C++ request
47 changed elsewhere. Its automatic handoff varies across runs; the
extra pass on `e99f041` cannot be attributed to formatted forecasting
from these observations. Request 150 had two major decode faults on
`f15bd14`. Use these runs for correctness and work counts only. The
138-answer timing panel misses all 18 changes, so check completion
across the full 200 as well.

---

[Previous: Verification depth and draft network traffic](draft-network.md) · [All chapters](../proposals.md) · [Next: Predictor switching and verification cost](switching.md)
