# Independent DFlash2 histories and the row budget

[Qwen4 history](../README.md) · [Four simultaneous essay streams](../concurrency.md)

## Four independent DFlash2 histories under a sixteen-row cap

The [previous assessment](../../history/optimization-history.md#what-would-justify-concurrent-dflash2)
called for an advancing replay on structured requests. The
[six-bit captures](../proposals/extensions.md#six-bit-replay-of-numeric-extensions)
now cover all 16 prompts in the four fixed HTTP groups, in the same
order within each group. Replay the first 400 tokens, including the
seed. Stop when the first slot reaches 400, clipping the final
advances to the output cap. Keep all four anchors. Test:

* **Equal:** give each slot one, two or three proposals.
* **Ranked:** allocate the next row to the highest product of
  probabilities through that proposal, up to seven per slot.
* **Pairs:** start at one proposal each and allocate four pairs by
  the sum of their two products. Cap each slot at five proposals.
  This limits verification to 19 layouts, fitting the engine's 32
  graph entries in isolation.

Check both allocations against exhaustive enumeration at every
visited start. Optimized and sanitized runs agreed. With 16 rows:

| Fixed group | Equal commits / cycles | Ranked commits / cycles | Pairs commits / cycles | Ranked / pairs layouts |
|---|---:|---:|---:|---:|
| Tables | 1,463 / 102 | 978 / 65 | 1,162 / 78 | 43 / 13 |
| Code | 1,479 / 137 | 1,324 / 111 | 1,355 / 120 | 77 / 19 |
| Additional tables | 1,488 / 100 | 1,058 / 67 | 1,196 / 77 | 42 / 9 |
| Additional code | 1,528 / 125 | 1,428 / 108 | 1,464 / 113 | 97 / 19 |

Estimate verification cost from the [fixed essay timings](verification-width.md#measured-width-costs-and-advancing-replay)
minus 0.972 ms per replaced MTP round: 28.056, 37.069 and 38.853 ms
at 8, 12 and 16 rows. Divide commits per cycle by each group's
[measured HTTP rate](verification-width.md#changing-http-essays-with-the-larger-vocabulary)
to estimate how much time remains for drafting and extra work.
Compare that allowance with the sum of four solo draft costs, using
the median per vocabulary range after the first 16 positions.

| Group | Ranked budget at 8 / 12 rows (ms) | Budget at 16, equal / ranked / pairs (ms) | Four serial drafts at 16, pairs (ms) |
|---|---:|---:|---:|
| Tables | 0.48 / 4.40 | 12.47 / 14.99 / 14.45 | 11.41 |
| Code | 5.92 / 8.55 | 9.26 / 14.30 / 11.47 | 11.72 |
| Additional tables | −2.10 / 1.63 | 9.43 / 12.39 / 11.55 | 11.27 |
| Additional code | 3.47 / 7.58 | 10.46 / 14.49 / 13.41 | 11.68 |

These are cost estimates. Ranked allocation gives the fastest slot
more opportunities, shortening the overlap window substantially.
It also exceeds the graph cache on every group. Both unequal rules
need changes to the four-output span interface, graph keys and
rollback. All rules need independent draft rings, verified hidden
states and predictor catch-up. The capture includes MTP assistance
and forces DFlash2 throughout. It does not measure any of these
multi-slot costs. Check the same allocations on fixed essay
histories before considering a native implementation.

### DFlash2 on the two fixed essays

Capture the eight independent 512-token continuations with the same
six-bit draft and FP16 target KV. All 3,208 prefix IDs matched the
earlier essay fixtures. Verify the 4,088 proposal records against
the reference IDs and reconstruct all 1,824 visited starts. Apply
the same three rules and width costs as above, now setting the
required rate to 230 tok/s. Optimized and ASan/UBSan runs agreed.

| Essay | Rule | Draft budget at 8 / 12 / 16 rows (ms) | Commits / cycles at 16 | Layouts at 16 |
|---|---|---:|---:|---:|
| Printing press | Equal | 1.76 / −0.40 / 1.13 | 1,499 / 163 | 1 |
| Printing press | Ranked | 2.62 / 1.21 / 2.88 | 1,507 / 157 | 82 |
| Printing press | Pairs | — / — / 2.51 | 1,503 / 158 | 18 |
| Lighthouse | Equal | 0.58 / −3.60 / −3.40 | 1,525 / 187 | 1 |
| Lighthouse | Ranked | 1.67 / −2.72 / −2.56 | 1,486 / 178 | 85 |
| Lighthouse | Pairs | — / — / −2.59 | 1,493 / 179 | 18 |

At 16 rows with pairs, four serial drafts cost an estimated 11.73
and 11.74 ms. Even charging only the slowest of four solo drafts
(2.98 and 3.05 ms) gives 227.38 and 199.07 tok/s. On lighthouse
the estimated target time alone exceeds the budget at both wider
widths for every rule tested. The best eight-row allowance there
is 1.67 ms against 3.05 ms for the slowest solo draft.

Keep four-slot MTP for essays. The structured groups may justify
another look if an independent workload needs them. These are
replays of fixed histories, with no live multi-slot draft timing.

### One DFlash2 call on the least confident stream

Keep four anchors and four proposal rows. After the shared MTP
round, consider one DFlash2 call for the slot with the lowest first
probability `p`. Charge the median solo draft time at positions
16–398: 2.853 ms with 98,304 IDs (1,325 samples), 3.490 ms with
the full head (100 samples). At 230 tok/s a call costs 0.656 or
0.803 commits. For selective calls require `1 − p` to exceed that
cost. This is the expected headroom for replacing one prediction
if `p` is calibrated. Also test calling every cycle.

Match all eight 401-ID prefixes between the MTP and six-bit captures.
Use the [measured eight-row costs](verification-width.md#measured-width-costs-and-advancing-replay)
and stop when the first slot reaches 399, clipping that final step.
Ignore confidence readback, KV maintenance and graph changes. The
allocation rule tests all eight subsets of the other three proposals
and gives the remaining rows to the DFlash2 prefix, maximizing the
sum of predicted survival probabilities. The last rule uses hindsight
to switch only when the first DFlash2 choice is correct. Optimized
and sanitized C++ agreed.

| Rule | Selective calls, press / lighthouse | Selective tok/s | Every cycle tok/s |
|---|---:|---:|---:|
| MTP alone | 0 / 0 | 229.67 / 224.85 | — |
| Higher first probability | 37 / 61 | 227.61 / 219.68 | 212.92 / 204.06 |
| Replace first choice | 37 / 65 | 227.61 / 219.65 | 212.57 / 205.83 |
| Reallocate proposal rows | 37 / 63 | 227.94 / 219.69 | 213.49 / 207.34 |
| Hindsight first choice | 37 / 65 | 228.19 / 220.07 | 215.09 / 209.60 |

The selective replacement recovered seven and twelve hits but
displaced three and two. Even with free drafts the selective
allocation projects just 225.42 tok/s on lighthouse. Keep the shared
MTP predictor and skip a live trial.

---

[Previous: Vocabulary coverage and verification width](verification-width.md) · [All chapters](../concurrency.md) · [Next: Integrated HTTP throughput and the cost of extra predictions](overlap.md)
