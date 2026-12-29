# Phase 16: component comparisons and repeated decode costs

Baseline: [post-Phase-15 audit](phase15-audit.md), `95e2c5c`, original
Qwen4-35B-A3B UD-Q4_K_XL, FP16 KV on `gfx1151`. Compare the installed
Loom 0.3.0 card on the same system. Use the 65,536 draft prefix and
default zero confidence floor unless a control explicitly changes them.

**Retained:** register reuse in routed Q4_K and Q5_K gate/up at verification
widths three and four, plus the scheduler and Qwen3.6 fixes. The selective
candidate raised warm native essay throughput from 78.17 to 78.88 tok/s
(+0.90%, mean of ABBA leg medians) with 149 cycles and 150 accepted drafts
in every leg. This comparison isolates the kernel change against `95e2c5c`.
The full HTTP panel was not repeated for the combined branch.

## Component assessments (GUNG-373)

Paired component figures below list Gungnir first and Loom second. The
profiles use different capture tools and workloads; see each report for
the comparable operations and the limits of each estimate.

| Ticket | Question |
|---|---|
| [GUNG-374](phase16-draft.md) | Solo MTP proposal: 0.871 vs 0.901 ms/round. Both banks contain the same 65,812 IDs. |
| [GUNG-375](phase16-shared.md) | Shared expert and combine: 1.005 vs 0.895 ms at narrow widths. The larger gap is 8K gate/up: 87.2 vs 50.4 ms. |
| [GUNG-376](phase16-ple.md) | Solo PLE projections: 0.189 vs 0.202 ms. The 32K trace shows 1.43 s between layer 0 and publication across chunks. |
| [GUNG-377](phase16-graphs.md) | Target launches cost 20–27 µs. No graph instantiations in warm solo or the first 200 steady C4 cycles. |
| [GUNG-378](phase16-scratch.md) | The 578 MiB prefill arena is shared. Width 16 writes 38.12 MiB of captures. Target transfers before reducing the reservation. |

## Experiments and correctness (GUNG-379)

| Ticket | Focus |
|---|---|
| [GUNG-380](phase16-routed.md) | Restricting register reuse to widths three and four cut their latency by 0.66% and 1.80%, avoiding the broad trial's 0.99% width-two regression. |
| [GUNG-381](phase16-hc.md) | Removing one barrier gained 0.063% in warm ABBA, within variation. Reverted. |
| [GUNG-382](phase16-qsa.md) | Eight-block scoring and KV grid reordering moved prefill throughput by at most 0.07% at 8K and 32K. Kept baseline. |
| [GUNG-383](phase16-spec.md) | Recent-hit drafting raised tokens per stream call 10.1% but required 11.8% more verified rows. C4 171.22 → 170.37 tok/s. Reverted. |
| [GUNG-384](phase16-gdn.md) | FP32 restored agreement at the 64-row boundary at a 5.4–13.6% latency cost. Tiny tails diverge before recurrence. Defaults unchanged. |
| [GUNG-385](phase16-bugs.md) | Fixed cancelled queue entries, Qwen3.6 validation and unnecessary prefill storage and readbacks. |

The [scheduling diagnostic](phase16-spec.md) matched 256/256 four-stream
tokens between arms. Both first diverged from solo at token 34 on the
rain lesson. Its cause remains open. Keep the [per-workload numerical
criteria](../11-13-verification/phase13-quality.md) for future arithmetic changes.

## Integration checks

Release build `27d9335` (engine `6104f7a`) passed all 42 CTests, including
the new cancelled-queue regression. Both models passed six-slot/four-row
prefill, stalled readers, cancellation and reuse. Qwen3.6 passed cooperative
rejection and retry. Qwen4 passed mixed QSA contexts, four sparse rollbacks
and eight predictors with 16 verification rows. Five frozen controls matched
716/716 greedy tokens (300, 128, 128, 128, 32), with zero prompt-final
top-k KL and max error. The separate Qwen4 A original-path diagnostic still
reported 0/9. See [GDN boundaries](phase16-gdn.md).

The separately built `gungnir-verify-width` matched the audit's verified
row totals and per-cycle commit counts for all 96-cycle replays. All three
corrected FP32 reports were byte-identical to the frozen reports. Story,
source and ledger retained 690, 700 and 700 forced matches out of 704 each.
438 of 2,112 predictions still exceed 0.001 nats.

After integrating selective routed dispatch (`6ed5b4a`), the combined build
again passed 42/42 CTests, mixed QSA, four sparse rollbacks, wide MTP and
716/716 frozen tokens. The 96-cycle replay counts and all three FP32 reports
again matched their respective controls. Source and test hashes matched the
integration branch.
