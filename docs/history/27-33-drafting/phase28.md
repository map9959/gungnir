# Phase 28: DFlash2 proposal selection (GUNG-534)

**Decision: keep the Phase 27 selector.** Equal weighting with MTP
improved C++ by 3.2% but slowed scheduling by 1.7%. The original
six-prompt panel gained 0.01% overall. No inference changes retained.

Start from `1d6b043`. [Phase 27](phase27.md#first-rejection-in-each-full-depth-block)
found the target token on the shortlist at 189 of 247 first rejections
on two requests. That count omitted successful proposals that a ranking
change might lose. It also measured only the starts reached by one policy.

## Method

Use the same original Q4_K_XL target, FP16 KV, Q8_0 DFlash2 weights
and seven mask rows. Generate one target token at a time, filling both
histories from committed rows. At every start retain the 16 unary
shortlist scores per mask, IDs, and the rank-256 interaction term for
each possible predecessor on the preceding shortlist. Row one always
uses the known anchor. Keep the actual selected IDs for a replay check.

Evaluate against the six [Phase 26 prompts](../24-26-accuracy/phase26.md) and separately
on four fresh requests: a C++ CSV reader, a round-robin tournament,
a Python calendar and a book exchange. Never supply future output IDs
to a ranking rule. Compare changes on reachable positions only: after
a miss, subsequent drafts in the block have the wrong context.

Walk each policy from its own starts. Advance by one plus its accepted
prefix. Cap proposals to leave room for the target token. Compare fixed
and adaptive depth; the latter uses joint confidence .32 for positions
two and three and expected additional yield 1.5 for a full block.
Offline estimates omit fallback to MTP and any extra ranking cost.
Single-row history can differ from a live multi-row fill. Require live
checks before promoting an inferred gain.

Captured 511 starts per request (the last token is the final label).
Replaying unary score plus predecessor adjustment, lower ID on ties,
reproduced **35,770/35,770** selector picks. All 3,072 original target
IDs matched. Full-depth replay took 134/144/259/223/281/200 blocks on
the six originals, reproducing the Phase 27 block counts.

## Single-position ranking (GUNG-535)

Among 2,053 reachable C++ and 1,850 scheduling decisions across all
starts, the current selector changed the unary winner 277 and 289
times. On those original paths the unary winner would correct 25/34
mistakes but displace 136/142 correct picks. Those are isolated
substitutions. Stopping each comparison at the first miss by **either**
policy leaves 49 recovered versus 182 lost across the two prompts.
Thus the apparent opportunity from examining only rejected proposals
overstates the case for removing the adjustment.

Separate the two focus prompts, the four other originals, and the four
new prompts. Each cell below gives recovered/lost hits before the first
miss by either policy, then the modeled change in aggregate adaptive
throughput when walking independent starts. Estimated cycle costs at
depths 0–7: 17.2, 22, 23.6, 25.3, 29.8, 31.8, 33.2, 32.2 ms, based on
[Phase 27 timing](phase27.md#initial-screen). Use these to decide what
to measure, not as engine speedups. The scale sweep evaluated all ten
prompts, so the four new prompts are additional checks, not a blind
test for a scale selected after this sweep.

| Score change | C++ and scheduling | Other originals | New prompts |
|---|---:|---:|---:|
| Remove predecessor | 49/182, −1.99% | 124/245, −2.12% | 166/381, −3.80% |
| Half predecessor | 40/61, +1.65% | 90/102, +0.15% | 129/128, +0.57% |
| 0.75 × predecessor | 27/25, +1.46% | 63/50, −0.09% | 79/56, +0.25% |
| 1.25 × predecessor | 24/46, −3.77% | 35/81, −2.25% | 41/112, −2.96% |
| Clamp predecessor to ±3 | 23/75, −0.57% | 37/72, −0.99% | 66/192, −0.73% |
| Add 0.25 to unary winner | 21/27, +2.01% | 38/31, −0.69% | 69/52, +0.39% |
| Subtract 0.5 × log of one-based unary rank | 35/39, +2.09% | 73/73, −1.79% | 100/85, +0.17% |
| Multiply complete score by 1.25 | 0/0, +1.14% | 0/0, −1.20% | 0/0, +0.38% |

Scaling the complete score affects confidence alone. Its mixed results
illustrate why a modeled throughput gain need not indicate a better
pick. At fixed depth, 0.75 × predecessor saved 2/3/7 passes by group;
the 0.25 unary bonus saved 4/2/10. Take those two to the engine.

### Live selector screen

Build both rules in one scratch library. Run the two selector/depth
tests and the 300-token essay oracle for each rule (zero top-k KL
and max error). Use the Phase 27 native driver with 4,096 context,
one new engine per leg, statistics enabled and a reset before each
512-token request. Compare the ten token lines against the single-row
capture. Exclude the leading allocation count: enabling the exact
screen changes it from 26,257,229,056 to 26,465,818,112 bytes.
All 5,120 tokens matched for each rule.

| First pass, seconds | Focus | Other originals | New prompts |
|---|---:|---:|---:|
| Unchanged | 8.152 | 23.695 | 16.865 |
| 0.75 × predecessor | 8.132 | 23.782 | 16.547 |
| +0.25 unary winner | 8.066 | 23.700 | 16.529 |

The reduced predecessor weight took 142 C++ and 185 scheduling passes
versus 144 and 185 originally. The unary bonus took 139 and 185.
The two candidates had almost identical timings on the new prompts,
even when the pass and proposal counts were unchanged.

In reverse order the bonus took 8.074 / 23.705 / 16.524 seconds and
the control 8.120 / 23.691 / 16.518. The apparent new-prompt benefit
disappeared. C++ did repeat (131.15 twice vs 128.95 and 129.00 tok/s),
but scheduling changed sign and the four other originals lost 0.04%
in aggregate. Across the six originals the bonus gained just 0.18%.
These runs were separated by other locked jobs. Skip both changes:
the reduced weight failed to improve the original panel, and the
bonus has little evidence beyond one C++ request.

## Context alternatives

* [GUNG-536](phase28-536.md) tested 160 history biases across five
  families. Penalizing candidates in the last four tokens by 0.5
  recovered 20 hits for eight lost on the original prompts. On the
  four new prompts it recovered 11 and lost 39. All six finalists
  regressed before charging for history access.
* [GUNG-537](phase28-537.md) tested six multi-position rules, including
  maximizing expected prefix length and using evidence from later
  positions. Subtracting one eighth of the interaction with the prior
  unary winner saved six fixed-depth passes on the originals and three
  on the new prompts. At adaptive depth it saved one and lost one,
  respectively, before up to 96 additional 256-element dots per block.
  Keep greedy selection over these alternatives.

## First proposal scored by both predictors

Run one MTP step from the committed hidden row and the anchor. Gather
only the 16 Q6_K scores at the first mask's candidate IDs. Restore the
hidden row before the next committed fill. The second recording matched
the entire 41,391,000-byte DFlash2 capture. This makes it possible to
blend scores for the first proposal without supplying target labels.
Use the resulting winner as the predecessor for the second proposal
and compute confidence from the blended scores.

| MTP weight | Focus recovered/lost | Other originals | New prompts | Fixed passes saved by group |
|---|---:|---:|---:|---:|
| 0.25 | 40/7 | 129/13 | 64/17 | 11 / 54 / 14 |
| 0.50 | 57/17 | 199/47 | 114/47 | 9 / 69 / 21 |
| 0.75 | 72/29 | 232/79 | 133/72 | 13 / 66 / 19 |
| 1.00 | 82/39 | 246/111 | 144/100 | 16 / 57 / 19 |

Equal weights recovered 370 hits for 111 lost across all possible
starts. Without fallback, modeled adaptive gains were 5.21%, 5.15%
and 2.90% before paying for the additional predictor. With the live
fallback rule in replay, scheduling went from four accepts in the
first four blocks to eleven. This kept DFlash2 active for 159 blocks
instead of four. Three of the four new requests switched to sequential
MTP after four blocks under both policies. Consequently the all-start
counts are a poor predictor of deployed speed.

### Live equal-weight blend

Use a captured HIP graph for one dense MTP step, preserving the prior
hidden state and letting the committed fill overwrite the provisional
KV row. Gather the 16 scores into existing draft scratch. Test only
adaptive DFlash2 in the dense attention range. On gfx1151 with ROCm
Clang 22.0.0, both targeted CTests and the 300-token essay oracle
passed (zero top-k KL and max error). All four locked native legs
matched all 5,120 capture IDs each. Same driver as the selector screen.
A = adaptive DFlash2, B = equal blend. Order A1 B1 B2 A2.

| Metric | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| C++ tok/s | 128.94 | 133.73 | 132.44 | 128.89 |
| Scheduling tok/s | 122.64 | 120.64 | 119.86 | 122.10 |
| Focus seconds | 8.130 | 8.057 | 8.122 | 8.149 |
| Other originals seconds | 23.724 | 23.820 | 23.730 | 23.732 |
| New prompts seconds | 16.579 | 16.517 | 16.501 | 16.540 |

C++ took 144 → 138 passes and 566 → 552 verified proposals.
Scheduling took 185 → 159 passes but 500 → 522 proposals and spent
much longer in the more expensive hybrid path. Both pairs slowed on
scheduling. Summing decode seconds at equal output lengths gives
+0.62% on the focus pair, −0.20% on the other originals, +0.31% on
new prompts and +0.11% on all ten. Reject the blend at this stage.
The native result did not justify HTTP qualification or a new Loom
comparison. Revisit if the hybrid can reuse predictor work or if
fallback can account for measured cost per committed token.

### How much can the first position change?

As a diagnostic only, choose the verified token when present on the
shortlist for the first N masks, then resume the normal selector using
the resulting predecessor. Walk fixed depth seven from each policy's
own starts. This uses future labels and cannot run at inference time.

| Perfect picks when listed | C++ passes | Scheduling passes |
|---|---:|---:|
| None | 134 | 144 |
| First | 121 | 127 |
| First two | 109 | 110 |
| First three | 101 | 103 |
| All seven | 83 | 88 |

Even perfect first-position ranking saved only 30 of the 107 passes
saved by perfect ranking throughout these two walks. These are
greedy walks, not global minima over all possible block boundaries.
