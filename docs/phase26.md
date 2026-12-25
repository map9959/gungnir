# Phase 26: numerical fidelity and workload coverage (GUNG-525)

Baseline `20256b6` ([Phase 25](phase25.md)), original Qwen4-35B-A3B-UD-Q4_K_XL
on gfx1151. Keep FP16 KV, depth three, 65,536 draft rows, exact target
verification and the 32 GiB cap with 2 GiB reserve.

| Ticket | Question |
|---|---|
| GUNG-526 | Which errors explain the corrected FP32 divergence across positions? |
| GUNG-527 | Can solo drafting improve sustained yield across prompt types? |
| GUNG-528 | Can changing-prompt C4 exceed 230 tok/s without hurting fairness? |
| GUNG-529 | How do the engines compare beyond the printing press and lighthouse prompts? |

Keep the frozen IDs and 0.001-nat limit. Compare mean and p95 KL and
forced top-1 separately for each corrected reference. The baseline
exceeds the limit at 438 of 2,112 positions. Throughput measurements
cannot establish output quality or rank Loom's logits.

## Additional HTTP comparison

Use the [diverse client](continuous-batching.md#loom-p4-and-c4-decode-workloads)
once per fresh server in Gungnir / Loom / Loom / Gungnir order.
Use the Phase 25 solo settings, 4,096 positions on Gungnir and the
full-capacity Loom 0.3.0 preset. A separate 300-token essay warms each
process. The six measured prompts request up to 512 tokens apiece at
temperature zero with thinking disabled. Compare the two rates per
engine on each prompt, using their arithmetic mean. Record completion
counts and retries; exclude incomplete panels. Different templates
and generated sequences can affect throughput. The fixed prompt order
controls for placement between engines but does not isolate order effects.
