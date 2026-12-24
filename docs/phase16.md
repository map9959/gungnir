# Phase 16: component comparisons and repeated decode costs

Baseline: [post-Phase-15 audit](phase15-audit.md), `95e2c5c`, original
Qwen4-35B-A3B UD-Q4_K_XL, FP16 KV on `gfx1151`. Compare the installed
Loom 0.3.0 card on the same system. Use the 65,536 draft prefix and
default zero confidence floor unless a control explicitly changes them.

## Measurement questions (GUNG-373)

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
| [GUNG-380](phase16-routed.md) | The blanket narrow trial improved essay throughput 0.56% but increased width-two latency 0.99%. Rejected. |
| [GUNG-381](phase16-hc.md) | Removing one barrier gained 0.063% in warm ABBA, within variation. Reverted. |
| GUNG-382 | Sparse scoring and KV reuse at 8K and 32K |
| GUNG-383 | Verification scheduling with measured draft widths |
| [GUNG-384](phase16-gdn.md) | FP32 restored agreement at the 64-row boundary at a 5.4–13.6% latency cost. Tiny tails diverge before recurrence. Defaults unchanged. |
| [GUNG-385](phase16-bugs.md) | Fixed cancelled queue entries, Qwen3.6 validation and unnecessary prefill storage and readbacks. |

Use isolated branches for candidates. Report profiled dispatch time separately
from unprofiled generation. For scheduling, keep the changing-prompt four-stream
window distinct from fixed-width native replay. Gate correctness before timing;
apply the [per-workload numerical criteria](phase13-quality.md) to arithmetic
changes. Recheck combined results before attributing an end-to-end speedup.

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
