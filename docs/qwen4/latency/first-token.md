# Greedy selection and early streaming

[Qwen4 history](../README.md) · [Qwen4 time to first text](../latency.md)

## Prompt-final greedy selection

The 53- and 97-row traces each spend 1.84 ms reading the entire
417 MB Q6_K output head for the first token. With 211 MB raw fetch
in the 97-row trace, this is close to the bandwidth ceiling. For
greedy generation with no need for full logits, test the exact
three-bit screen used for verification. Saving 0.7 ms per prompt
would save 97 ms summed over the streaming panel. Preserve dense
exports, contextual proposals and reusable checkpoints.

Against `0325986`, the initial trial passed 43/43 CTests and the
300-token oracle, with zero top-k KL and maximum error. All 26
exported dense rows and 416 continuation IDs matched in every leg.
The short shelf-record probe gave these mean warm prefill times
in milliseconds:

| Input rows | A1 | B1 | B2 | A2 | Faster in both pairs |
|---|---:|---:|---:|---:|---:|
| 5 | 41.33 | 41.63 | 41.65 | 41.27 | 0/3 |
| 16–64 | 66.99 | 66.03 | 66.03 | 66.86 | 30/30 |
| 65–128 | 100.51 | 99.47 | 99.30 | 100.24 | 15/15 |
| 129–512 | 150.07 | 149.03 | 148.72 | 149.71 | 29/30 |

Leave inputs shorter than 16 on the original dense path. Screening
cost depends on the number of candidate rows requiring exact rescoring.

**Keep the guarded screen.** `cba2c81` passed all 43 CTests,
prefix replay, paired bounds with and without MTP and 716 frozen
oracle tokens with zero top-k KL and maximum error. Compare the
first callback with the dense winner at 4, 5, 15, 16, 17, 53, 97,
255 and 256 rows. All 52 short and packed-boundary dense rows were
finite and matched, along with 832 continuation IDs.

Repeat the streaming ABBA against `0325986`. All 552 streams
matched the frozen text, natural stop and usage. Each leg used
83,408 input and 2,872 output tokens, with 512 passes and 3,135
proposals. Counts matched per request. No major decode faults.

| Summed HTTP seconds | A1 | B1 | B2 | A2 | B faster in both pairs |
|---|---:|---:|---:|---:|---:|
| First text | 34.884 | 34.800 | 34.829 | 34.975 | 103/138 |
| Completion | 50.149 | 50.041 | 50.118 | 50.316 | 103/138 |

Mean time to first text fell 34.929→34.814 s (−0.33%). The 73
prompts through 64 tokens contributed 69.5 ms of the 115.3 ms
saving. All 73 improved by mean and 65 improved in both pairs.
Mean completion fell 50.232→50.080 s. This comparison changes only
the prompt head; it keeps predictor setup before the callback.

After integrating the prompt screen with the batched encoder,
`04a775c` passed 43/43 CTests, prefix replay with and without
DFlash2, and all six paired prefill bounds checks. The 716 oracle
tokens matched with zero top-k KL and maximum error. The 26 short,
26 packed and 21 merged-boundary checks matched all 73 finite
logit rows and 1,168 continuation IDs.

## Publish the first verified ID while preparing speculation

In the 5,436-token trace, the first chunk's 14 MTP cache kernels
took 22.17 ms with 1.477 raw GB of fetches. The retained draft
window also needs about 17 ms of Q8 projections. Neither affects
the target's first greedy ID. For streaming generation, copy that
ID to pinned memory before filling the last chunk's MTP and draft
caches. Keep both fills in the same stream ahead of every proposal.
Check first text and completion separately: this moves work into
the interval after first text and saves no projection traffic.
At 4,096 rows, the expected first-text saving is about 40 ms.

**Keep early callback delivery.** Compare against `f692274` before
batching the draft encoder or screening the prompt winner. Read the
last trunk row from its saved copy so the first row stays intact
for MTP. Use the cold estimate for the first budget observation:
the first draft interval can include unfinished setup. Keep exact
checkpoint creation and restoration synchronous. The final stream
wait covers cancellation, early stops and single-token responses.

The trial passed 43/43 CTests, prefix replay, paired bounds with
and without MTP, and 716 oracle tokens with zero top-k KL and max
error. All 52 short and packed-boundary logit rows were finite and
matched, along with 832 continuation IDs. Compare cancellation at
the first callback and a subsequent 32-token generation with the
synchronous reference at 4, 5, 97, 2,049, 4,100 and 4,101 inputs.

All 552 streams matched content, natural stop and usage (83,408
input and 2,872 output tokens per leg). Proposal and pass counts
agreed per request, totaling 3,135 proposals and 512 passes per leg.
No major decode faults. Times are summed HTTP seconds.

| Input tokens | n | First text A1 | B1 | B2 | A2 | B faster in both pairs | Mean completion A / B |
|---|---:|---:|---:|---:|---:|---:|---:|
| Through 64 | 73 | 5.654 | 5.554 | 5.573 | 5.664 | 64 | 9.218 / 9.181 |
| 65–128 | 43 | 5.095 | 4.993 | 4.994 | 5.104 | 42 | 15.314 / 15.296 |
| 129–2,047 | 2 | 0.279 | 0.274 | 0.274 | 0.280 | 2 | 0.768 / 0.767 |
| Retrieval | 20 | 23.317 | 22.369 | 22.380 | 23.331 | 20 | 24.379 / 24.390 |
| All | 138 | 34.345 | 33.190 | 33.221 | 34.380 | 128 | 49.678 / 49.633 |

First text improved on all 138 by mean, saving 1.157 s (−3.37%).
The draft interval grew from 1.908 to 3.041 s. Full completion
changed by only −0.09%, improving in both pairs on 59 requests.
Retrieval saved 0.949 s to first text but took 0.011 s longer
to finish. Measure the combined result directly: faster predictor
setup reduces the amount of work moved past the callback.

## Integrated streaming checks (`2819403`)

With encoder batching, prompt screening and early delivery together,
43/43 CTests passed. Prefix replay passed with and without DFlash2,
as did the six paired prefill bounds checks at 1,024, 2,048 and
4,096 rows with and without MTP. All 716 oracle IDs matched with
zero top-k KL and maximum error. The 26 short, 26 packed and 21
merged-boundary checks reproduced 73 finite logit rows and 1,168
continuation IDs. The four-slot smoke test used fixed tables.

Exclude the incomplete G/L/L/G comparison. The first Loom warmup
returned an empty HTTP reply before any measured Loom request.
Peak sampled VRAM plus GTT was 28.68 GiB. Restart all four legs in
L/G/G/L order with the same 29,184 MiB budget, preset, warmup and
138 frozen requests.

### Matched first text in reverse order

Run the [same streaming protocol](short-prefill.md#matched-streaming-comparison)
with 15 seconds between Loom reporting ready and its warmup. All
552 streams reproduced the frozen text, natural stop and usage:
83,408 input tokens and 2,872 output tokens per leg. Peak sampled
Loom VRAM plus GTT was 28.98 GiB. Each Gungnir leg took 512 passes,
2,678 proposals and 2,257 acceptances. These counts matched per
request, with zero major decode faults and zero storage bytes read.

| Summed HTTP seconds | Loom 1 | Gungnir 1 | Gungnir 2 | Loom 2 |
|---|---:|---:|---:|---:|
| First text | 32.6683 | 32.4941 | 32.5449 | 32.6605 |
| Complete | 46.9187 | 47.8123 | 47.9229 | 46.9335 |

**Gungnir delivered first text sooner in both pairs**, by 174 and
116 ms across the panel (0.44% by mean). Compare the mean of the
two summed times per engine and count individual prompt wins:

| Input tokens | n | First text G / L, s | G wins by mean / twice | Complete G / L, s | G wins by mean / twice |
|---|---:|---:|---:|---:|---:|
| Up to 64 | 73 | 5.494 / 5.710 | 73 / 73 | 8.615 / 9.034 | 62 / 60 |
| 65–128 | 43 | 4.571 / 4.529 | 10 / 6 | 14.657 / 14.063 | 5 / 5 |
| 129–2,047 | 2 | 0.272 / 0.244 | 0 / 0 | 0.753 / 0.714 | 0 / 0 |
| Retrieval | 20 | 22.182 / 22.181 | 12 / 10 | 23.842 / 23.115 | 1 / 1 |
| All | 138 | 32.519 / 32.664 | 95 / 89 | 47.868 / 46.926 | 68 / 66 |

The shortest prompts saved 216 ms to first text, covering the
71 ms deficit elsewhere. Retrieval was within 1.3 ms in aggregate
but took 727 ms longer to finish. Overall completion was 942 ms
slower (+2.01%). This comparison covers only the identical answers.

### First-text confirmation in original order

Repeat `2819403` in G/L/L/G order with the same readiness delay.
All 552 streams matched the frozen text, natural stop and usage.
Input, output, pass and proposal counts matched the reverse run
per request. Peak sampled Loom VRAM plus GTT was 29.33 GiB.

| Summed HTTP seconds | Gungnir 1 | Loom 1 | Loom 2 | Gungnir 2 |
|---|---:|---:|---:|---:|
| First text | 32.5394 | 32.8026 | 32.7755 | 32.5566 |
| Complete | 47.8330 | 47.3612 | 47.2167 | 48.0338 |

| Input tokens | n | First text G / L, s | G wins by mean / twice | Complete G / L, s | G wins by mean / twice |
|---|---:|---:|---:|---:|---:|
| Up to 64 | 73 | 5.491 / 5.759 | 73 / 73 | 8.617 / 9.152 | 63 / 61 |
| 65–128 | 43 | 4.580 / 4.569 | 22 / 12 | 14.686 / 14.243 | 10 / 8 |
| 129–2,047 | 2 | 0.272 / 0.245 | 0 / 0 | 0.752 / 0.719 | 0 / 0 |
| Retrieval | 20 | 22.205 / 22.217 | 13 / 11 | 23.878 / 23.176 | 2 / 1 |
| All | 138 | 32.548 / 32.789 | 108 / 96 | 47.933 / 47.289 | 75 / 70 |

Gungnir saved 263 and 219 ms to first text (0.74% by mean).
Neither leg had major faults. Gungnir 1 recorded zero storage
reads; Gungnir 2 read 1.37 MB during prefill and 2.78 MB during
decode. On the 23 requests with no Gungnir reads in either leg,
first text also improved in both pairs (13.028 vs 13.107 s and
13.021 vs 13.134 s).

**GUNG-571 complete.** Across both orders, first text averaged
32.534 vs 32.727 s per panel (−0.59%). Gungnir led on 102 of 138
prompts by mean and on 87 in every pair. Completion averaged
47.901 vs 47.108 s (+1.68%). The four pairs repeat the same 138
answers; the [200-answer comparison](../comparison.md) measures
natural responses separately.

---

[Previous: Draft encoder batching and Q8 precision](draft-encoder.md) · [All chapters](../latency.md) · [Next: Deferred MTP work and packed activations](packed-state.md)
