# Phase 14 qualification log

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
[held-out workload](phase13-quality.md). Any regression disqualifies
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
