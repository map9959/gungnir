# Phase 26: numerical fidelity and workload coverage (GUNG-525)

**Result:** Default aggregate decode throughput trailed Loom by 5.43%
on six varied prompts. The largest gaps were C++ and scheduling.
`GUNGNIR_BUDGET_DRAFT=2` gained 3.76% against the default in a
separate paired test. It remains optional. No change to default
inference, numerical thresholds or concurrent scheduling.

Baseline `20256b6` ([Phase 25](phase25.md)), original Qwen4-35B-A3B-UD-Q4_K_XL
on gfx1151. Keep FP16 KV, depth three, 65,536 draft rows, exact target
verification and the 32 GiB cap with 2 GiB reserve.

| Ticket | Question |
|---|---|
| [GUNG-526](phase26-526.md) | Matching reference expert membership cut mean KL 81–95% on 34 sampled positions. Both GDN buffers carried routing differences forward. |
| [GUNG-527](phase26-527.md) | Reject the conditional floor and predictor KV refresh. Eight varied short and 2K prompts improved, but repeated short and 32K essays regressed. |
| [GUNG-528](phase26-528.md) | No change. Seven extra accepts in 880 proposals failed to cover the larger draft head. Fixed replay fell 0.05%; 230 tok/s sustained remains open. |
| GUNG-529 | How do the engines compare beyond the printing press and lighthouse prompts? |

Keep the frozen IDs and 0.001-nat limit. Compare mean and p95 KL and
forced top-1 separately for each corrected reference. The baseline
exceeds the limit at 438 of 2,112 positions. Throughput measurements
cannot establish output quality or rank Loom's logits.

The expert intervention requires external data. The originating
activation discrepancy remains unresolved. Bypassing head input
quantization with a scalar reference raised story p95 by 3.05% and
increased overall threshold failures to 439. Reject that change.

## Additional HTTP comparison

Use the [diverse client](../../architecture/continuous-batching.md#loom-p4-and-c4-decode-workloads)
once per fresh server in Gungnir / Loom / Loom / Gungnir order.
Use the Phase 25 solo settings, 4,096 positions on Gungnir and the
full-capacity Loom 0.3.0 preset. A separate 300-token essay warms each
process. The six measured prompts request up to 512 tokens apiece at
temperature zero with thinking disabled. Compare the two rates per
engine on each prompt, using their arithmetic mean. Record completion
counts and retries; exclude incomplete panels. Different templates
and generated sequences can affect throughput. The fixed prompt order
controls for placement between engines but does not isolate order effects.

### Phase 25 engine, client `0e82fb1`

Client SHA-256 `4419ee0acce1ce9338271438e0714d0cab1607a54101d60245984cd82b6c9f00`.
All 24 samples reported usage and 512 completions on the first attempt.
Loom reported zero cached tokens; Gungnir did not report cache counts.
Loom's template added 11 prompt tokens on every request. Rates below
exclude first text and use usage counts, not event counts.

| Sample | Gungnir tok/s | Loom auto tok/s | Relative |
|---|---:|---:|---:|
| 0 C++ cache | 120.11 / 121.10 | 138.45 / 141.53 | −13.85% |
| 1 Museum scheduling | 117.95 / 117.53 | 162.36 / 164.30 | −27.91% |
| 2 Fiction | 87.32 / 87.21 | 87.32 / 88.56 | −0.77% |
| 3 French | 87.14 / 87.29 | 88.66 / 90.15 | −2.45% |
| 4 Chinese | 60.14 / 60.10 | 58.03 / 58.95 | +2.78% |
| 5 JSON | 104.82 / 104.65 | 106.68 / 106.31 | −1.65% |

The six requests took 33.671 versus 31.841 seconds of decode on
average, **5.43% lower aggregate throughput** for Gungnir. Peak
sampled VRAM plus GTT was 25.412 versus 28.819 GiB. The earlier
[Phase 25](phase25.md) results do not establish a general lead.

Both Loom legs added 3,365 decode tokens, 1,610 traversals and 1,762
accepted inputs from 3,552 proposed, including the warmup. Under the
[prior accounting](../../audits/loom-audit-spec.md), that leaves 1,603 decode passes
and seven prefills. Loom sent 153 and 123 nonempty events for C++ and
scheduling respectively. At one event per pass plus first text, the
latter would require 511 / 122 = 4.19 tokens per pass, above the
four-token maximum of depth-three MTP. Treat event-based estimates
as diagnostics; batching of events and different outputs can affect them.

### Loom drafter diagnostic

The first forced-MTP launch returned an empty HTTP reply during smoke
testing. A second stopped at the initial residency guard before launch.
Allow five seconds for memory release under the benchmark lock and
keep the guard. Use 4,096 context, 1,024 prefill capacity and a 28 GiB
budget for this diagnostic. The full-capacity automatic runs above
remain the main comparison.

Forced MTP at depth three and minimum probability 0.85 delivered
125.17 / 134.47 / 87.76 / 87.93 / 57.33 / 108.87 tok/s in sample
order. All six requests reached 512 tokens with zero reported cache
hits. Including warmup, the counters added 1,711 traversals and
1,661 accepted inputs from 3,130 proposed, for 3,365 decode tokens.

At identical capacities and budget, automatic drafting with depth
limit seven delivered 138.47 / 162.49 / 87.23 / 89.58 / 58.97 /
107.35 tok/s. All event counts and aggregate counter deltas matched
the full-capacity automatic runs. Automatic drafting gained **10.63%
on C++ and 20.84% on scheduling** against forced MTP. It earned 101
extra accepts from 422 additional proposals across the seven requests,
saving 101 traversals. This single comparison changes both drafter
selection and depth. It supports testing deeper speculation on
high-acceptance spans, without attributing the entire cross-engine
gap to either change or assuming equivalent generated text.

### Confidence on varied short prompts

Repeat the panel with `--request-stats` in ABBA order using the
[Phase 25 length-gate experiment](phase25-524.md). A disables confidence,
B uses sequential confidence with joint floor 0.4. Counts were identical
in both legs of each policy. Timers change execution cost, so compare
within this run only.

| Request | Cycles A → B | Accepted / verified A → B | Mean tok/s A → B |
|---|---:|---:|---:|
| C++ | 187 → 176 | 324/479 → 335/476 | 123.81 → 128.86 |
| Scheduling | 194 → 183 | 317/481 → 328/495 | 121.07 → 123.66 |
| Fiction | 279 → 258 | 232/528 → 253/512 | 89.95 → 93.36 |
| French | 282 → 260 | 229/524 → 251/540 | 89.30 → 92.38 |
| Chinese | 482 → 444 | 29/138 → 67/286 | 61.50 → 62.69 |
| JSON | 230 → 219 | 281/474 → 292/470 | 107.35 → 108.89 |

Decode time fell from 32.821 to 31.950 s (+2.73% throughput). On
Chinese the extra 38 accepts cost 148 additional verified proposals.
The same floor [lost 1.18%](phase25-524.md) on the repeated native
essay. Keep short-prompt defaults unchanged.

**Retain `GUNGNIR_BUDGET_DRAFT=2` as an opt-in.** This selects the
existing sequential path at any eligible prompt length. The depth
unit test, `qwen4-kernels` and the 300-ID oracle passed (zero
prompt-final KL and maximum error). A separate native replay of all
six prompts matched all 3,072 output IDs with confidence off and on.

Uninstrumented HTTP, rebuilt library in both arms, fresh servers,
B = `2`, A = unset. All 24 requests reached 512 tokens. Compare means
within this run; even the control ran faster than in the earlier
cross-engine test.

| Prompt | B1 | A1 | A2 | B2 | Change |
|---|---:|---:|---:|---:|---:|
| C++ | 129.55 | 122.89 | 122.70 | 129.94 | +5.66% |
| Scheduling | 124.68 | 121.56 | 120.38 | 124.66 | +3.06% |
| Fiction | 94.17 | 89.89 | 89.92 | 94.21 | +4.77% |
| French | 93.16 | 89.76 | 89.74 | 93.19 | +3.81% |
| Chinese | 63.28 | 61.12 | 61.49 | 63.27 | +3.21% |
| JSON | 109.89 | 107.15 | 107.40 | 109.90 | +2.44% |

Total decode seconds were 31.679 / 32.868 / 32.855 / 31.666.
Aggregate throughput improved **3.76%**. This is a within-engine
comparison; it does not establish a lead over Loom.
