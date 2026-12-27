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
