# Qwen4 single-stream DFlash2 fallback

**Decision: keep the [Phase 9 policy](phase9-hybrid-int.md).** The
experimental minimum throughput check did not demonstrate a repeatable
gain before EOS across the tested workloads. The check and its opt-in
setting were removed.

## Experiment

Use an external estimate of achievable MTP throughput as the minimum
rate for `--mode m4 --dflash2`. The test floor of 80 tok/s lies between
Phase 9's prose and counting MTP rates (69 and 100 tok/s).

Each request sums accepted drafts plus one verified target token per
block and divides by elapsed time. Use nonoverlapping windows of twelve
full-width warm cycles. Switch to adaptive MTP for the rest of the request
if aggregate throughput is below the floor and no block was accepted
in full. A full block is evidence that the request can use all seven
positions despite a difficult opening. Exclude graph construction and
shortened tails. The timer runs from draft through commit submission;
deferred GPU work may spill into the next cycle. No extra fence is needed.

The Phase 9 acceptance and 8192-position cutoffs still apply. Every
switch follows full-vocabulary target verification, rollback if needed,
and the same committed-prefix updates to both draft caches. The rate
test never changes which tokens are accepted. A high floor can abandon
a profitable drafter, especially on a transient slowdown or when MTP
has a restrictive vocabulary. The threshold is a workload estimate;
the policy does not run a second predictor to measure it online.

## Test setup

Release build from `ade98dc` with the experimental policy, gfx1151, ROCm Clang 22.0.0,
Qwen4-35B-A3B-UD-Q4_K_XL, original weights and FP16 KV. All 36 CTests
passed. A temporary C++ driver used the benchmark oracle reader and
`Engine::generate_m4` at depth seven, Q8_0 drafter, 65536 MTP rows,
8448 context, per-depth stats enabled. It compared every generated ID
to the frozen greedy sequence, including timed runs. The 2048-position
boundary case (96 outputs) and printing-press essay (29 prompt tokens,
300 outputs) matched with zero prompt top-64 KLD and max logit error.

In addition to the [Phase 9 prompts](phase9-hybrid-int.md), use these
ChatML user messages with thinking off:

* Python: `Write a Python function that merges two sorted lists, with type hints and three unit tests. Return only code.`
* JSON: `Return only a JSON array of 12 cities from different countries with city, country, currency, and timezone fields.`

The initial version applied the 80 tok/s floor immediately after four
warm cycles. In two ABBA blocks the tool-call median rose from 61.75
to 72.04 tok/s but Python fell from 101.16 to 92.59. Python accepted
only 8 drafts in the opening four blocks, then 94 in the next 19
full-width blocks on the control. A counting warmup also switched
despite accepting 25/28 drafts during a transient slowdown. These
results motivated a longer window. An eight-cycle variant still bailed
out on Python after 18 accepted drafts and dropped from 104.81 to
88.61 tok/s. The cities prompt also triggered a two-cycle early exit
after a perfect 28/28 start. Drop the early exit and protect windows
with any full block.

## Twelve-cycle results

One model load per panel under `--bench`, one candidate warmup per
prompt, then ABBA twice (A: floor zero, B: 80). Every run checked
against M3, zero prompt top-64 KLD and maximum logit difference.
Verified decode tokens/ms exclude the first token. Values are medians
[min, max] across four samples. The last column counts full-width cycles.

| Prompt (input/output) | A | B | A → B |
|---|---:|---:|---:|
| Tool (34/96) | .05975 [.04926, .06218] | .06764 [.06677, .06771] | 28 → 12 |
| Python (34/128) | .10543 [.10532, .10548] | .09924 [.06621, .10542] | 23 → 23 |
| Cities (36/128) | .13611 [.13285, .13618] | .13615 [.13609, .13619] | 18 → 18 |
| Prose (23/256) | .06840 [.06808, .06854] | .06758 [.05570, .06851] | 7 → 7 |
| Counting (30/256) | .15342 [.15164, .15354] | .15336 [.15328, .15351] | 32 → 32 |

Tool throughput improved in both blocks. The 96-token test ignores
EOS, however. The actual JSON tool call ended before the switch at 36
decoded tokens. The measured gain was on the subsequent continuation.
Python and prose had large timing outliers with identical decisions;
in particular, Python's 23 full blocks accepted 102 drafts in both arms.

One more warm ABBA on Python gave A .10570 [.10551, .10589] and B
.10617 [.10569, .10665]. Prose remained noisy: A .06528 [.06188, .06868],
B .06062 [.05288, .06836]. The 300-token essay gave A .05977
[.05935, .06019], B .05658 [.05273, .06044]. Both arms used ten
full-width cycles on the essay and seven on prose, reaching the original
fallback before the twelve-cycle check. The timing variance prevents a
claim of equal performance on those cases.

One final ABBA used `In 200 words explain how a CPU cache works and why memory access patterns matter. Use a concrete example.`
(36/128). A .06455 [.06435, .06475], B .06478 [.06474, .06481].
Both switched after four blocks with seven accepted drafts. All eight
distinct prompts matched M3 (1,388 greedy tokens, zero prompt KLD and
maximum logit error). Future tests should measure time to EOS on short
tool calls and include prompts with a difficult opening followed by a
predictable continuation.
