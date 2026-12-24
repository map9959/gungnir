# Phase 16: component comparisons and repeated decode costs

Baseline: [post-Phase-15 audit](phase15-audit.md), `95e2c5c`, original
Qwen4-35B-A3B UD-Q4_K_XL, FP16 KV on `gfx1151`. Compare the installed
Loom 0.3.0 card on the same system. Use the 65,536 draft prefix and
default zero confidence floor unless a control explicitly changes them.

## Measurement questions (GUNG-373)

| Ticket | Question |
|---|---|
| GUNG-374 | How much does MTP proposal cost per round, including the head and KV catch-up? |
| GUNG-375 | What is the cost of the shared expert after separating fused router and combine work? |
| GUNG-376 | How much PLE work is exposed to decode on warm and changing prompts? |
| GUNG-377 | How much wall time is spent submitting graphs, waiting for results and handling new shapes? |
| GUNG-378 | Which scratch buffers are simultaneously live, and how large is the working set? |

## Experiments and correctness (GUNG-379)

| Ticket | Focus |
|---|---|
| GUNG-380 | Routed decode reuse and register streaming |
| GUNG-381 | Hyperconnection traffic and synchronization with FP32 residuals |
| GUNG-382 | Sparse scoring and KV reuse at 8K and 32K |
| GUNG-383 | Verification scheduling with measured draft widths |
| GUNG-384 | GDN recurrence, width transitions and tiny tails |
| GUNG-385 | Forensic review of transfers, synchronization, dispatch and bounds |

Use isolated branches for candidates. Report profiled dispatch time separately
from unprofiled generation. For scheduling, keep the changing-prompt four-stream
window distinct from fixed-width native replay. Gate correctness before timing;
apply the [per-workload numerical criteria](phase13-quality.md) to arithmetic
changes. Recheck combined results before attributing an end-to-end speedup.
