# Sequential MTP and third-step confidence

[Qwen4 history](../README.md) · [DFlash2 proposals and MTP fallback](../proposals.md)

## Replay sequential MTP after the automatic handoff

Sequential MTP uses the same joint probability threshold (0.4)
to launch another predictor step and to keep a proposal already
computed. At 9 ms per commit, a 2 ms marginal verification row
breaks even at 0.22 extra hits. Test whether keeping more of the
computed proposals can save passes without launching extra steps.

In an isolated probe on `994c5a0`, save the target hidden state
for each committed position after switching predictors. Replay
three MTP steps from each suffix position in reverse order so
that writes affect only the current and later cache entries.
At starts visited during generation, check every recorded proposal
ID and probability for exact agreement. Unvisited starts use the
original cache prefix, which could differ on a new trajectory.

Use one-based [panel](../../benchmarks/prompts/phase36-prompts.txt) requests 3, 8, 10, 11,
13, 18, 19 and 20 for development. Reserve 21, 23, 25, 28, 29,
30, 33, 38, 39, 40, 43, 48, 49 and 50 for confirmation of only
the rule selected on development. Keep the handoff unchanged.

| Capture | Requests | Total passes | DFlash2 passes | After handoff |
|---|---:|---:|---:|---:|
| Development | 8 | 1,977 | 505 | 1,472 |
| Confirmation | 14 | 3,522 | 991 | 2,530 |

All 43 CTests passed and 300 oracle tokens matched with zero
top-k KL and maximum error. All 22 saved continuations matched.
Prompt 38 stayed on DFlash2 for 315 passes and finished with a
single target-only pass. This accounts for the one remaining
pass in the confirmation group. The probe replayed 8,101 suffix
positions. It reproduced all 4,002 visited starts after handoff
and 9,777 recorded probabilities. Optimized and sanitizer builds
of the CPU replay agreed.

Estimate time from the development medians for each number of
steps computed and proposals verified. For zero through three,
drafting took 0.0002 / 0.874 / 1.652 / 2.446 ms and verification
took 17.242 / 17.705 / 19.380 / 21.054 ms. Compare launch and
retention thresholds on the eight development requests only:

| Launch / keep second / keep third | Passes | Computed | Verified | Estimated extra ms |
|---|---:|---:|---:|---:|
| 0.4 / 0.4 / 0.4 | 1,472 | 3,581 | 2,836 | 0 |
| 0.4 / 0.3 / 0.3 | 1,459 | 3,545 | 3,061 | 139 |
| 0.4 / 0.25 / 0.25 | 1,453 | 3,528 | 3,177 | 222 |
| 0.4 / 0.2 / 0.2 | 1,451 | 3,526 | 3,302 | 398 |
| 0.4 / 0.3 / 0.2 | 1,456 | 3,541 | 3,180 | 286 |
| 0.4 / 0.2 / 0.3 | 1,454 | 3,530 | 3,183 | 251 |
| 0.5 / 0.25 / 0.25 | 1,464 | 3,311 | 3,064 | 39 |
| 0.6 / 0.25 / 0.25 | 1,491 | 3,071 | 2,899 | 20 |

**Keep the 0.4 threshold.** No alternative improved estimated
time on development. Only the control ran on the reserved set.
These estimates do not replace a paired hardware measurement.

### Charge for the third predictor step separately

On the eight development requests, 598 of the 857 third steps
started with joint probability below 0.9 for the first two
proposals. Only 294 reached verification and 70 were accepted.
Of the other 259, 216 reached verification and 121 were accepted.
Test raising the thresholds to **compute** another proposal while
keeping the 0.4 floor for verification. Use the same captures and
timing model as above. The optimized and sanitized replays agreed.

| Development: launch second / third | Passes | Computed | Verified | Estimated ms saved |
|---|---:|---:|---:|---:|
| 0.4 / 0.4 | 1,472 | 3,581 | 2,836 | 0 |
| 0.4 / 0.7 | 1,489 | 3,224 | 2,709 | 222 |
| 0.4 / 0.9 | 1,505 | 3,049 | 2,596 | 292 |
| 0.6 / 0.4 | 1,495 | 3,278 | 2,734 | 28 |
| 0.6 / 0.7 | 1,509 | 2,994 | 2,628 | 205 |
| 0.6 / 0.9 | 1,525 | 2,823 | 2,520 | 264 |

Compare only 0.4 / 0.9 with the control on the 14 reserved
requests. Estimated fallback time fell from 54,053 to 53,611 ms
(0.57% of full request time saved), improving ten, worsening
three and leaving one unchanged. Computing 881 fewer proposals
and verifying 425 fewer cost 60 extra passes. The interval tree
lost 21 ms. The captures predate recent-ID recovery. Check live
dense fallback with that change in both arms before deciding.

### Third-step launch threshold with recent-ID recovery

Compare `15f2974` and `402c26b` with the same 22 prompts as the
replay. Require joint confidence of 0.9 to launch step three only
in dense sequential fallback from adaptive DFlash2. Keep the 0.4
verification threshold. Both builds include recent-ID recovery.
43 CTests, both prefix replays, six bounds checks, oracle and
continuation checks, scheduler and width-eight parity passed.
After one untimed set per build, each ABBA leg matched all 11,264
reference IDs and 22 decoded texts. Timed legs had zero major faults
and zero input blocks.

| Native decode | A / B tok/s | Change | B faster twice | Passes A / B | Saved ms per pair |
|---|---:|---:|---:|---:|---:|
| Development | 95.73 / 96.72 | +1.03% | 7/8 | 1,962 / 1,984 | 435 / 440 |
| Reserved | 94.59 / 95.11 | +0.55% | 10/14 | 3,455 / 3,509 | 420 / 403 |
| All | 95.00 / 95.69 | +0.72% | 17/22 | 5,417 / 5,493 | 854 / 843 |
| Unchanged handoff | 94.41 / 95.07 | +0.70% | 16/21 | 5,212 / 5,289 | 803 / 779 |

Draft time fell by 1,027 and 1,030 ms. Verification took 176 and
184 ms longer. Only the recipe-card plan switched predictors at a
different point: B2 left DFlash2 after 158 blocks and 405 advances,
versus 163 and 416 elsewhere. Excluding it left a 0.50% improvement
on the other 13 reserved requests. The YAML and Korean requests
reached 510 advances on DFlash2, leaving no third step to suppress.

The two coding prompts together lost 0.04%. The priority queue
needed two extra passes and lost 13 and 11 ms. The interval tree
needed five extra passes but saved 11 and 8 ms. The largest other
losses were the theater design review (22 ms in each pair) and
the desert narrative (14 and 11 ms). Check the warmed HTTP panel
and the unaffected predictor modes before integration.

### Warmed HTTP comparison of third-step confidence

**Keep `402c26b`, integrated at `8c5f4a2`.** Against `15f2974`,
warm each build with all 56 prompts, then run ABBA. The 224 timed
responses matched the frozen text deltas, prompt counts and 511
decode tokens per request. All timed legs had zero storage reads
and zero major faults.

| HTTP decode | A / B tok/s | Change | Faster twice | Saved ms per pair |
|---|---:|---:|---:|---:|
| Development | 95.793 / 96.787 | +1.04% | 7/8 | 458 / 418 |
| Reserved | 94.575 / 95.088 | +0.54% | 10/14 | 456 / 361 |
| Five explanations outside the replay | 110.047 / 110.525 | +0.43% | 5/5 | 109 / 92 |
| Original 25 with MTP fallback | 98.344 / 99.062 | +0.73% | 22/25 | 1,007 / 876 |
| Original code | 131.993 / 131.917 | −0.06% | 1/5 | 0 / −23 |
| Original tables | 192.872 / 192.881 | +0.005% | 0/5 | 15 / −14 |
| Original 50 | 111.099 / 111.556 | +0.41% | 22/50 | 1,089 / 792 |
| All 56 | 115.868 / 116.309 | +0.38% | 23/56 | 1,101 / 771 |

On the original 50 the candidate spent 1,211 ms less drafting
and 264 ms more verifying on average. Passes rose from 9,978 to
10,073. Only the priority queue changed handoff: B2 switched
one block earlier, after 353 instead of 355 advances. The other
24 fallback prompts improved 0.77%. The three fallback losses
were the priority queue (12/17 ms), theater review (20/25 ms)
and desert narrative (11/22 ms). The interval tree saved 10/6 ms.
All 31 requests reaching 510 or 511 advances on DFlash2 kept
their pass, proposal and acceptance counts.

For each build, generate 96 tokens on two requests in four modes:
standalone sequential MTP, paired MTP, explicit 0.4 probability
floor and adaptive DFlash2 with a 2,052-token prompt. Both sparse
requests switched to MTP, after four and seven draft blocks.
All 768 IDs per build and all per-depth cycle, acceptance, rejection
and draft-block counts matched. The gain supports overall throughput;
coding parity still needs a matched comparison.

---

[Previous: Recent tokens and verified stops](recent-tokens.md) · [All chapters](../proposals.md) · [Next: Full-vocabulary fallback and timing sensitivity](full-vocabulary.md)
