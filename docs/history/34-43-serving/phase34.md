# Phase 34: what explains the scheduling gap? (GUNG-552)

Baseline `1c10a5d`, Qwen4-35B-A3B-UD-Q4_K_XL with Q8_0 DFlash2 on
gfx1151. Keep the Phase 33 production defaults. All forced continuations
and policy interventions use isolated diagnostic builds.

## Fixed continuations (GUNG-553)

Use the eight [Phase 33](../27-33-drafting/phase33.md) scheduling responses and eight
additional Loom 0.3.0 responses. Reuse five changing prompts (C++,
fiction, French, Chinese, JSON) and add Japanese, a repetitive Markdown
inventory and Rust. The first new server returned an empty reply on
its health-check question. Retry in a fresh server under the same
memory guard. All eight measured requests then completed on attempt
one, each with 512 tokens and zero reported cache hits. The [prompt
file](../../benchmarks/prompts/phase34-prompts.txt) contains one user message per line in run
order (1–8 scheduling, 9–16 other). Use greedy decoding, thinking
off, and reset between requests. The captures and scratch binaries
are outside the repository; fresh captures may change the answers.

Use the [museum replay procedure](../../benchmarks/museum-replay.md) with reconstructed
effort-off prompts. Re-encode each continuation with special markers
disabled. Require byte-exact decoding and a 512-ID sequence. Each
Gungnir policy advances according to its own accepted prefix plus
one recorded token. Feed no future label to the predictor. Verify
that every replay returns exactly the supplied sequence and that
passes plus accepts equal 511. Count Gungnir target disagreements
at the recorded prefixes before substituting the continuation. This
is agreement with a particular completion, not a measure of quality.

Loom traversal and acceptance counts are from per-request metric
deltas. Text streams cannot prove the underlying token IDs or internal
draft decisions. In particular, the Chinese request reported 429
decode traversals but only 425 nonempty text events including the seed.
Do not infer pass counts from streaming events.

### Scheduling

Each row uses the same recorded Loom continuation under both replay
policies. **Auto** uses the current fallback. **Stay** disables only
that time check. Both retain compact scoring, MTP assistance, depth
trimming and the normal position cutoff. The Loom column is the live
traversal count for the source response. Disagreements count different
greedy next IDs on the 511 recorded prefixes, excluding the seed.

| Answer | Loom passes | Auto passes | Stay passes | Disagreements |
|---|---:|---:|---:|---:|
| Museum | 122 | 153 | 114 | 14 |
| Museum + reasoning instruction | 112 | 154 | 109 | 6 |
| Galleries | 162 | 181 | 150 | 13 |
| Factory | 182 | 172 | 137 | 16 |
| Five rooms | 134 | 167 | 131 | 8 |
| Python enumeration | 144 | 177 | 144 | 9 |
| Round robin | 182 | 180 | 145 | 14 |
| Book exchange | 127 | 163 | 118 | 13 |
| **Total** | **1,165** | **1,347** | **1,048** | **93** |

Auto fell back after three DFlash2 blocks in every case. Stay used
22.2% fewer passes than Auto. The target disagreed on the same number
of labels under both policies on every request. Even a small share
of disagreements (93/4,088) can change the entire continuation during
free generation. These counts cannot establish a throughput win.

### Other workloads

| Answer | Loom passes | Auto passes | Stay passes | Disagreements |
|---|---:|---:|---:|---:|
| C++ LRU cache | 152 | 139 | 139 | 8 |
| Fiction | 280 | 274 | 266 | 58 |
| French | 273 | 264 | 216 | 27 |
| Chinese | 429 | 291 | 291 | 28 |
| JSON | 204 | 200 | 187 | 22 |
| Japanese submarine cables | 375 | 311 | 311 | 37 |
| Markdown inventory | 131 | 154 | 120 | 6 |
| Rust merge sort | 142 | 132 | 132 | 18 |
| **Total** | **1,986** | **1,765** | **1,662** | **204** |

Stay saved 5.8% of passes here. French and inventory accounted for
82 of the 103 saved passes. Auto already retained DFlash2 through
the last proposal on C++, Chinese, Japanese and Rust. In particular,
the large difference from Loom on Chinese cannot be explained by
changing Gungnir's fallback on this continuation.

### Comparing predictions at the same reconstructed positions

In a separate diagnostic, score a trimmed DFlash2 proposal at the
start of each recorded text event after the seed. Count consecutive
matches against the remaining answer plus one bonus position, then
advance by the recorded event width regardless of the score. This
keeps the next starting position fixed even on a miss. A final
one-token step with no room to draft counts as equal.

Require matching prompt length, a one-token seed, one event per
reported pass after the seed, byte coverage, token-aligned event
boundaries and widths of one to eight. Galleries and C++ failed
boundary alignment; Chinese failed event count. On the remaining
13 responses, predicted advances were longer than the observed
event 585 times, equal 1,656 times and shorter 167 times.

On museum, 106 of 122 first proposals matched. The predicted advance
was longer 17 times, equal 98 times and shorter seven times. These
results support testing when to keep drafting. They cannot identify
Loom's internal pass boundaries or predictor. Matches can extend
into later events, so summing them would double-count output.

## Chat template (GUNG-554)

The [CPU audit](phase34-554.md) found that all three tokenizer sources
agree on the tested strings. The difference enters earlier, when
messages are rendered. Gungnir omits the Qwen4 effort turn and formats
both the assistant prompt and chat history differently. This persists
even when both clients explicitly disable thinking.

The model author's encoder is the appropriate reference for a Qwen4
renderer. It encodes message content separately from control markers.
For example, `<|im_end|>` inside user text should be six ordinary
tokens in the tested encoder. Gungnir's current whole-string encoding
can instead make it a single turn delimiter. A renderer change should
cover this case, multi-turn history, and both thinking modes before
rebaselining any prompt-dependent throughput or output fixtures.

### Free generation with the effort-off format

Use Gungnir's native engine with a 4,096-token capacity, depth seven
and the reconstructed single-turn effort-off format. Generate freely
for 512 tokens per prompt. Only the fallback changes between Auto
and Stay. Neither policy receives any recorded continuation.

| Prompt | Phase 33 Gungnir passes | Auto passes | Stay passes | Shared initial bytes with Loom |
|---|---:|---:|---:|---:|
| Museum | 183 | 168 | 132 | 40 |
| Museum + reasoning instruction | 169 | 178 | 136 | 369 |
| Galleries | 191 | 182 | 157 | 56 |
| Factory | 187 | 180 | 136 | 2 |
| Five rooms | 189 | 171 | 133 | 327 |
| Python enumeration | 164 | 180 | 146 | 2 |
| Round robin | 186 | 190 | 168 | 109 |
| Book exchange | 209 | 114 | 114 | 132 |
| **Total** | **1,478** | **1,363** | **1,122** | |

The first two columns compare different answers across runs. Book
exchange alone accounts for 95 of the 115 fewer passes. Auto stayed
on DFlash2 there and exited after three blocks on the other seven.
No answer reproduced the full Loom text.

**Live ABBA timing.** Run the eight prompts in order in a fresh
process per leg. Each policy passed the 300-token frozen oracle
with zero top-k KL and max error. All four legs returned identical
decoded bytes per prompt and repeated the pass counts above. Pool
511 timed tokens per request by native decode time, excluding prefill.

| Decode tok/s | Auto 1 | Stay 1 | Stay 2 | Auto 2 | Pooled Auto → Stay |
|---|---:|---:|---:|---:|---:|
| Museum | 131.58 | 143.52 | 142.61 | 133.92 | 132.74 → 143.06 (+7.78%) |
| All eight | 128.40 | 136.66 | 136.36 | 131.24 | 129.80 → 136.51 (+5.17%) |

Museum improved in both orders. Galleries and round robin reversed
between pairs. Even book exchange, where the policy did identical
work, varied by over 2% across legs. These two pairs support a
longer initial DFlash2 trial on the new format. They do not establish
a universal win or a direct comparison with Loom's HTTP rates.

**Museum answer check.** Both engines gave six routes with distinct
ordered starts. Gungnir's first table had A–D visit counts of 5/5/5/3;
Loom's had 6/4/5/3. Neither achieved the optimal spread of one within
the 512-token capture. For example, `ABC ACD BAD BCA DBC CDA` gives
5/4/5/4; equal counts are impossible because 18 is indivisible by four.
Gungnir recognized the imbalance before truncation. Its older Phase 33
answer was still describing the construction at the same token limit.

## Live drafter recovery (GUNG-555)

The [early retry experiments](phase34-555.md) kept the DFlash2 state
current for four MTP cycles after the initial fallback. On museum,
those cycles produced 12 commits. That triggered a retry, which
still took 183 total passes in both runs. The retry ended by commit
50. The experiment does not address later restarts.

Removing the trigger cost 0.57% elapsed time across three unseen
prompts. Chess saved up to six passes, yet both pairs took longer.
Fiction cost 54–58 ms extra. Maintaining the ring for four cycles
took about 1 ms. Keep the current policy. Evaluate future recovery
rules on elapsed time and require them to beat the cost of continuing
MTP on the same span.

## Reliability (GUNG-556)

The [single-server test](phase34-556.md) completed 17 measured
requests. All 11 repeats matched their first response byte for byte,
five after a deliberate disconnect. Both 2,304-token CSV requests
crossed position 2,051. The code, JSON and arithmetic examples passed
their checks. Four of six tasks hit their length limit. The Japanese
sample mixed languages. Stable output is only one quality check.

GPU usage stabilized after the first long request. Host RSS increased
58.7 MiB overall and was flat over the last four requests. This short
single-client run does not bound long-term growth or concurrent load.

The JSON counter discrepancy reproduced at a fixed 384-token limit.
The last block included two positions beyond the stop token. Counters
measure verified work before publication, so using cycles plus accepts
to infer output length would overcount. The natural stop delivered no
extra text. See the [native check](phase34-556.md#native-stop-boundary-check).
