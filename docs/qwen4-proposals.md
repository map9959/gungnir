# Reusing DFlash2 predictions after a rejection (GUNG-559, GUNG-560)

**Reject this approach on the archived traces.** A rejected proposal
sometimes has the verified replacement among its 16 candidates.
The selector can then recompute the next three choices using that
replacement, without another draft network pass. Even when those
choices are accurate, spending a four-row verification on them can
displace a more productive eight-row pass.

## CPU replay

Use the [all-position histories](phase28.md#method), the assisted
selector and [historical cycle costs](phase41.md#verification-cost).
At a rejection at mask `r` (one-based), require `r + 3` to fit the
available mask limit and locate the corrected anchor in mask `r`.
Starting with its index, select each of the next three candidates by
`unary + delta[predecessor]`, breaking ties by smaller ID. Use the
product of their three top-16 softmax probabilities for admission.
Only the corrected anchor is known at admission. Score subsequent IDs
against the reference after this decision.

On admission, verify all three proposals, advance by one plus the
accepted prefix, then resume normal drafting. Never chain two reused
blocks. Charge 25.645 ms less 3.75 ms per reused block, approximating
the [table drafting interval](phase43.md#http-decision) of 3.54 s
across 944 passes. Charge nothing for storing or reranking the
candidates. Exclude MTP fallback as in the original cost replay.

| Minimum probability | First six: modeled tok/s change | Last four: reused blocks | Accepted proposals | Total passes | Modeled tok/s change |
|---:|---:|---:|---:|---:|---:|
| Control | — | 0 | — | 650 | — |
| 0 | −3.57% | 198 | 211 | 713 | −5.01% |
| 0.25 | −1.45% | 108 | 172 | 696 | −3.68% |
| 0.50 | −0.32% | 46 | 100 | 673 | −1.72% |
| 0.75 | −0.34% | 20 | 47 | 659 | −0.48% |
| 0.90 | −0.19% | 9 | 20 | 655 | −0.41% |
| 0.95 | −0.18% | 5 | 11 | 652 | −0.14% |
| 0.99 | −0.17% | 0 | 0 | 650 | 0% |

The best break-even saving among rules that actually reused a block
on the last four prompts was 7.85 ms per reuse (threshold 0.75).
These are C++ CSV, tournament, Python calendar and book exchange
histories. The estimates do not establish live code or table throughput.

## Confidence before the MTP vote

The [sensor trace](phase43.md#profile-a-sustained-wide-request) spent
0.353 ms per pass in the 27 dispatches immediately before selector
execution, including the MTP vote. Replay the same histories using
the unassisted first mask when its top-16 probability exceeds a
threshold. Otherwise average both logits as usual. Recompute every
following mask from the resulting predecessor and advance by the
accepted prefix plus one. Deduct 0.345 ms per omitted vote and charge
0.040 ms per pass for a preliminary decision and readback. Keep KV
updates in both cases. These are estimates, excluding MTP fallback.

| Threshold | First six: change | Last four: votes skipped | Last four: passes | Last four: change |
|---|---:|---:|---:|---:|
| Always assist | — | 0 | 650 | — |
| 0.99 | +0.08% | 161 | 650 | +0.18% |
| 0.95 | +0.20% | 239 | 649 | +0.42% |
| 0.90 | +0.06% | 285 | 649 | +0.49% |
| 0.80 | −0.02% | 345 | 649 | +0.58% |
| 0.50 | −1.21% | 516 | 659 | −0.49% |
| Never assist | −3.74% | 672 | 674 | −1.66% |

In the last row the simulation still charges the preliminary check
and skips it only for the voting count at depth zero. The best
threshold on the first six changed two decisions on the last four.
The limited potential gain depends on an unmeasured extra host
synchronization. Keep assistance enabled on the existing dense path.
