# Phase 14 qualification log

## Outcome

The integration branch retains all seven Tier 1 changes, the GDN race
fix, the [compact draft head](phase14-draft-head.md) and the reduced
sparse attention change. Target verification still covers all 248,320
rows. Short decode reached the 78 tok/s milestone. Four-stream and
prefill targets remain open.

### Same-hardware HTTP results

Rates in tok/s. Phase 13 uses the [longer repeats](../11-13-verification/phase13.md) for
short and four-stream decode. Loom 0.3.0 (`da364845`) is the previously
measured control on the same machine and model. These were separate
server sessions, so differences include runtime and scheduling effects.

| Workload | Phase 13 | Phase 14 | Milestone | Loom |
|---|---:|---:|---:|---:|
| Short | 69.57–70.01 | 78.01 | 78 | 98.00 |
| 2K | 69.12 | 81.30 | — | 101.28 |
| 32K | 70.20 | 71.18 | — | 92.11 |
| Four streams, steady | 129.25–130.11 | 146.60 | 155 | 218.77 |
| 1K prefill | 2,315 | 2,349 | — | 3,262 |
| 2K prefill | 2,540 | 2,578 | — | 3,125 |
| 8K prefill | 2,440 | 2,464 | 2,700 | 3,463 |
| 16K prefill | 2,289 | 2,301 | — | 3,397 |
| 32K prefill | 2,166 | 2,173 | 2,350 | 3,080 |

The complete panel ran on `b3dd39f`. Rows at 8K and above use the
repeated measurements on `710785d`, which adds the sparse prefill
change. Before that change, 8K/16K/32K prefill measured
2,462/2,295/2,163 and 32K decode measured 71.38. The final 32K
session recorded 15.35/15.26/15.27 s to first text, zero process major
faults and 27.9 MiB read. The first decode was slower (59.08 tok/s).
See [residency experiments](phase14-ple.md) for unrelated prompts.
Four-stream steady decode had three valid passes, one major fault and
329.5 MiB read. Median sampled power was about 85 W on these decode rows.

All 344 timed burst and multi-turn requests completed. At 1/2/4/8/16
clients Qwen4 delivered 62.99/99.57/150.79/187.44/245.65 tok/s and
245.99 over three turns. Qwen3.6 delivered 80.92/93.18/144.19/181.71/
235.17 and 234.59 over three turns. Burst rates include prefill.
Separate MQ4 short/C4/8K results were 82.22/160.27/1,988. Hybrid short
decode measured 76.96. Neither control contributes to the primary table.

`710785d` passed 38/38 CTests, all 29 frozen comparisons (4,188/4,188
tokens), ten pooled rollbacks, mixed wide contexts and all three
byte-identical FP32 replays. Remote source, test, benchmark and top-level
CMake file hashes matched the local checkout.

## Paired Phase 13 comparison

On `gfx1151`, Release, original Q4_K_XL with FP16 KV, depth three,
65,536 draft rows plus special tokens and the full Q6_K target head,
compare Phase 13 `1989120` with `b3dd39f` (GDN fix included, before
the sparse prefill change). Each ABBA/BAAB leg used one warm-up and
three timed runs. Values are medians of four leg medians with their ranges.

| Native workload | Phase 13 tok/s | Phase 14 tok/s | Change |
|---|---:|---:|---:|
| 300-token essay | 69.992 (69.984–70.008) | 78.192 (78.137–78.205) | +11.7% |
| 8K prefill | 2,431.95 (2,428.20–2,434.94) | 2,453.53 (2,452.16–2,454.78) | +0.89% |

Essay acceptance rose from 148/307 (48.21%) to 150/301 (49.83%);
cycles fell from 151 to 149. Separate AR, hybrid and Q8 KV controls
measured 56.67, 77.14 and 77.29 tok/s respectively.

`b3dd39f` passed 38 CTests, 29 frozen comparisons (4,188 tokens, zero
reported prompt top-k KL), ten pooled sparse rollbacks, wide mixed
context, and stalled-reader, cancellation and slot reuse on both models.
All three corrected FP32 traces matched Phase 12 byte for byte.

**Open accuracy issues:** The independent cached CPU checks still
exceeded 0.001 nats at 51/64 prose, 20/64 code and 1/4 long positions.
The cross-chunk greedy diagnostics remain 0/9 on Qwen4 A and 4/5 on
Qwen3.6 B. See [reference protocol](../11-13-verification/phase13-quality.md). No equivalent
forced-ID Loom full-logit traces were available for an accuracy ranking.

## Integration checkpoints

The seven Tier 1 changes together (`229690e`) passed 38/38 CTests and
matched the frozen essay on 300/300 tokens (zero reported top-k KL and
maximum absolute difference). The wide batch test passed with 136.44 dB
SNR and maximum absolute error 4.77e-6. The original-path A diagnostic
remained 0/9. These checks cover different paths.

The preliminary warm native essay median was 76.325 tok/s (76.264–76.375,
151 cycles, 148 accepted). The 24-cycle width sweep's third repetition
measured 189.63, 177.61 and 168.57 committed tok/s at widths 8, 12 and 16.
These are native measurements; HTTP concurrency remains to be measured.

`c5b3f5d` adds the compact draft head. Its isolated 78.38 tok/s essay
result used a different build. The combination passed the initial 38 tests
and frozen essay but failed sustained replay at width 8, slot 3, token 144.

### Deferred GDN synchronization (`b3dd39f`)

Late waves could read an updated ring count and append at a different
offset or skip a fold. Delaying seven waves reproduced a Q8 mismatch at
step 1. Synchronizing count reads in commit, recurrence and flush restored
zero ULP error in that test. Two 96-cycle runs on the equivalent fix
`b4ca8dd` passed all 42 rows with identical acceptance counts across runs.

| Width | Committed per 96 cycles | Median native tok/s (four warm samples) |
|---:|---:|---:|
| 1 | 96 | 56.14 |
| 2 | 163 | 77.07 |
| 3 | 193 | 78.56 |
| 4 | 202 | 72.41 |
| 8 | 645 | 176.37 |
| 12 | 756 | 163.70 |
| 16 | 841 | 152.64 |

All warm samples had zero major faults. Width eight remains the fastest
four-stream setting on this panel. Compare like cycle counts: acceptance
changes as generation progresses.

## Experiments excluded from integration

Compare mean KL, p95 KL and forced top-1 matches independently for each
[held-out workload](../11-13-verification/phase13-quality.md). Any regression disqualifies
changed arithmetic. Each set has 704 positions.

| Trial | Story mean / p95 / matches | Source mean / p95 / matches | Ledger mean / p95 / matches |
|---|---|---|---|
| Phase 12 | .004567 / .024818 / 690 | .001632 / .006448 / 700 | .005494 / .015935 / 700 |
| GUNG-351 routed WMMA | .003938 / .020751 / 688 | .001596 / .005128 / 698 | .004398 / .016445 / 699 |
| GUNG-352 dense WMMA | .003094 / .016565 / 692 | .001254 / .004921 / 701 | .004419 / .014618 / 699 |
| GUNG-354 BF16 prefill | .005424 / .027509 / 691 | .001559 / .007450 / 701 | .004183 / .017703 / 701 |
| GUNG-356 prefill MoE | .004844 / .025612 / 687 | .001656 / .005367 / 702 | .005212 / .015074 / 699 |

- **GUNG-351:** Width-eight median cycle time fell from 37.154 to
  31.770 ms in the earlier 24-cycle screen. A fresh build of `0bd2417`
  reproduced the quality table above. On the same binary, setting
  `GUNGNIR_QWEN4_MOE_WMMA=0` reproduced every Phase 12 trace and `=1`
  reproduced every earlier candidate trace. Fixture hashes passed.
  Mean KL fell on all three sets. Ledger p95 increased. Across 2,112
  positions, the candidate gained 8 forced matches and lost 13; two
  other predictions changed while both paths disagreed with the reference.
  The source greedy prefix shortened from 367 to 164. This cached
  single-token test exercises a different kernel from wide verification.
- **GUNG-352:** All six KL metrics improved and overall forced matches
  rose from 2,090 to 2,092. Ledger lost one net match. The two new
  misses picked the FP32 runner-up at the fifth- and sixth-smallest
  margins. Exploratory ABBA showed +3.3% essay and +6.2% width-eight
  throughput with acceptance changes and some major faults. See
  `docs/GUNG-352.md` on `p14-352` (`ddf6ba9`).
- **GDN fix cross-check:** Applying `b4ca8dd` independently to both
  WMMA branches reproduced the frozen essay prefixes: 31/300 routed,
  48/300 dense, 300/300 with each selector disabled. These are lengths
  before the first mismatch. The oracle's top-k KL measures only the
  prompt's final logits. All four configurations passed wide rollback
  with zero post-rollback AR KL.
- **GUNG-354:** The first essay token changed from 760 to 332 before
  speculative decoding. Zeroing or poisoning scratch had no effect.
  An independent HC calculation reproduced the logits. BF16 rounding
  alone exceeded the KL threshold. The FP32-only 2,048-row workspace
  passed the frozen and held-out checks and saved 0.282 GiB, but lost
  all four 8K pairs (median TTFT 3,357 to 3,517 ms). See `94bcf0c` on
  `p14-354` for the isolation results.
- **GUNG-355:** Isolating four-query attention, WMMA scoring, C32 GDN
  and fused C32 GDN gave frozen 16K prefixes of 12, 5, 5 and 5 out of 32
  respectively. Both controls matched all 32.
- **GUNG-356:** Median native TTFT fell from 3,353 to 3,003 ms at 8K
  and 15,344 to 13,801 ms at 32K. Story regressed on all three metrics,
  source mean KL rose and ledger lost one match. The frozen essay
  matched 48/300. Detailed ABBA/BAAB results are in
  `docs/phase14-prefill-moe.md` on `p14-356` (`d5bc765`).

## Reduced sparse attention candidate (GUNG-355)

`6f9981c` preserves scoring, 16-query reduction order and GDN. It packs
union masks in LDS where they fit, stores scaled FP16 queries directly
and removes an unused gate copy. The isolated branch matched the essay,
16K fixture and all three FP32 traces. The 8K ABBA result was mixed
(+0.35% overall). For 33,370 input tokens, one warm-up and one timed
sample per leg, all four pairs favored the candidate without major faults
or disk reads. Control and candidate rates in tok/s:

| Order | Control | Candidate |
|---|---|---|
| ABBA | 2187.177, 2187.854 | 2197.763, 2193.959 |
| BAAB | 2192.548, 2187.700 | 2202.948, 2195.446 |
