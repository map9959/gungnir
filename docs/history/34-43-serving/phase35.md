# Phase 35: Qwen4 chat, delayed fallback and serving checks

## Chat contract

`Tokenizer::encode_chat` uses `general.architecture=qwen4exp` from the
model, including when a separate tokenizer JSON is supplied. The HTTP
server, CLI chat benchmark, verification-width benchmark and batch
integration test now share this path. Qwen3.6 keeps its existing
format. `gungnir-bench --raw` bypasses chat formatting.

The [model contract](phase34-554.md) supplies the effort turn, assistant
prefix and history format. Gungnir keeps thinking off when no controls
are supplied, whereas the author encoder defaults to high. An explicit
`enable_thinking: true` selects high unless the caller provides a
different active effort. The server reads `enable_thinking`,
`reasoning_effort` and `preserve_thinking` at the top level or under
`chat_template_kwargs`. Conflicting controls are errors.

Only framing strings are encoded with special tokens enabled. A developer
turn becomes a separate system turn. Historical assistant reasoning
uses `reasoning_content` before `reasoning`, defaults to empty and can
be cleared before the last user message. Assistant text and reasoning
are trimmed of ASCII whitespace. User and system whitespace is preserved.
This implementation covers text messages, including tool response text.
Structured tool calls, multimodal messages and separate reasoning output
fields are outside this test.

All six fixtures in the [CPU probe](phase34-554.md#reproduce) matched
the manually transcribed reference IDs with the actual GGUF. In order
(user only, system and user, multi-turn; thinking on then off), lengths
were 23/24, 31/32 and 38/39. The synthetic GGUF test also covers literal
turn markers, history clearing, invalid controls and legacy framing.

## HTTP comparison

Radeon 8060S, gfx1151, 100 W PPT, original Qwen4-35B-A3B-UD-Q4_K_XL,
Q8_0 DFlash2, FP16 KV. Fresh servers, greedy generation, thinking off.
Gungnir used one slot with 4,096 context, automatic depth seven, compact
drafting, assisted selection and relative fallback. Loom 0.3.0 used the
full automatic preset. The configurations have different context budgets.

The [Phase 34 replay](phase34.md) suggested the first three blocks can
underestimate later acceptance on tables. In an isolated build, accumulate
the same cost and acceptance statistics from block one but suppress the
time-based switch until block 48. Keep the position 8,192 cutoff.
Compare automatic (A) and delayed (B) in ABBA order. Both builds passed
43/43 CTests and a 300-token frozen oracle with zero top-k KL and maximum
error. This checks internal consistency; independent numerical parity
remains open.

Use the [p4 warmup data](../../architecture/continuous-batching.md#loom-p4-and-c4-decode-workloads)
and run once per server:

```sh
build/gungnir-concurrent panel 1 --url "$ENDPOINT" \
  --loom diverse "$DATA" --prompt-file docs/benchmarks/prompts/phase34-prompts.txt
```

The measurement client additionally saved streaming bodies and Loom
metrics. Each leg starts with a 300-token essay warmup. Pool the tokens
after first text over elapsed decode time. The first eight requests
are deliberately related scheduling problems; the remainder cover
code, prose, languages and structured output. The pooled result depends
on this mix.

### Delayed handoff

| HTTP decode tok/s | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Museum | 131.40 | 141.78 | 142.92 | 134.33 |
| Eight scheduling prompts | 126.43 | 136.01 | 137.52 | 131.39 |
| Eight other prompts | 96.09 | 100.49 | 101.37 | 100.62 |
| All 16 | 109.19 | 115.59 | 116.71 | 113.96 |

All 64 requests completed on the first attempt. Decoded responses
matched byte for byte across all four legs on every prompt. Delaying
fallback improved pooled throughput by 4.14%, with both pairs positive.
The two automatic runs differed appreciably. Book exchange took
159 then 114 passes and Japanese took 409 then 304. In the delayed
runs these counts were stable at 114 and 304. The second pair alone
gained 2.41% overall and 0.74% outside scheduling.

On museum, delaying fallback took 132 passes instead of 168. Draft
time increased from 389 ms to 576–577 ms. Verification fell from
3,410–3,496 ms to 2,983–3,010 ms, more than paying for the extra
draft work. Pooled decode rose 7.15%. Some responses gained little
or regressed, particularly fiction and JSON.

### Where the longer trial applies

Run a second ABBA with [eight additional prompts](../../benchmarks/prompts/phase35-held.txt)
outside the main panel. Warm with a 128-token printing-press essay.
Use non-streaming requests and sum server decode time (total minus
prefill) over both runs of each policy. All four legs produced
byte-identical text for each prompt.

| Output limit | Tasks | A ms | B ms | Change in time |
|---|---|---:|---:|---:|
| 512 | English essay, German memory explanation, nurse rota, Go | 40,440 | 39,074 | −3.38% |
| 128 | Fiction, dunes, French, JSON | 10,241 | 10,562 | +3.13% |

The short French request cost 6.77% more despite identical pass counts.
Keep the existing short trial below a requested limit of 512. At 512
or above, extend relative fallback to 48 blocks only if the entire
trial can fit before sparse attention (384 positions left through
position 2,051). The engine continues collecting cost data from the
first block. Legacy modes retain their previous behavior. No new
flag is needed.

These are conservative eligibility rules, not measured crossover
points. The two groups contain different tasks, and the requested
limit can overestimate actual output when the model stops early.
The 48-block floor is tested at the eligibility boundaries in
`qwen4-depth`. The earlier [recovery experiment](phase34-555.md)
tested restarting after fallback; this change delays that decision.

### Final build versus Loom 0.3.0

Two successful runs per engine. Loom ran before and after the policy
experiments, then the integrated Gungnir build ran twice. Some attempted
Loom launches were refused by the initial memory guard while the previous
server's allocations were still visible. Retry after release with the
same guard. No failed startup contributed samples. Peak sampled VRAM
plus GTT through the timed panel was 25.99 GiB for Gungnir and 28.82
GiB for Loom, excluding subsequent longer quality probes.

Each timed request generated 512 tokens on the first attempt. The
engines reported matching prompt lengths throughout. This does not
prove identical internal IDs. Repeated text matched within each engine;
all integrated Gungnir responses also matched the original policy.
The final build passed 43/43 CTests and matched all 300 oracle tokens
with zero top-k KL and maximum error.

| HTTP decode | Gungnir tok/s | Loom tok/s | Relative to Loom |
|---|---:|---:|---:|
| Museum | 142.97 | 164.11 | −12.88% |
| Museum + reasoning instruction | 138.85 | 175.58 | −20.92% |
| Galleries | 125.12 | 133.72 | −6.43% |
| Factory | 137.77 | 126.14 | +9.22% |
| Five rooms | 140.51 | 152.92 | −8.11% |
| Python enumeration | 132.18 | 145.51 | −9.16% |
| Round robin | 119.12 | 127.03 | −6.23% |
| Book exchange | 159.90 | 160.91 | −0.62% |
| C++ | 144.43 | 139.02 | +3.89% |
| Fiction | 86.29 | 88.24 | −2.22% |
| French | 93.97 | 89.51 | +4.98% |
| Chinese | 74.19 | 58.63 | +26.53% |
| JSON | 111.89 | 107.12 | +4.46% |
| Japanese | 68.68 | 64.80 | +5.98% |
| Inventory | 162.58 | 155.55 | +4.52% |
| Rust | 133.22 | 148.30 | −10.17% |
| Scheduling (1–8) | 136.11 | 146.27 | −6.95% |
| Other (9–16) | 100.26 | 94.46 | +6.14% |
| All 16 | 115.47 | 114.79 | +0.59% |
| Original six (1, 9–13) | 102.45 | 96.49 | +6.17% |

Gungnir's two pooled rates were 114.44 and 116.51; Loom's were
114.32 and 115.26. The ranges overlap. Removing Chinese gives 119.92
versus 122.62 (−2.20%). The six-prompt subset was extracted from the
longer runs and differs in prompt order from Phase 32.

## Reliability and output checks

One server with the corrected template and original fallback, 8,448
context, one slot. Repeat the five short
[Phase 34 tasks](phase34-556.md) four times, with a 5,120-token CSV
request after each of rounds one and two. Disconnect a streaming CSV
client after 100 lines of SSE after rounds two and four. Then repeat
JSON, test chat options and repeat C++. Exclude the initial 64-token
warmup from the counts.

* All 24 ordinary requests succeeded. All 18 repeat comparisons matched
  their first response byte for byte. Both disconnected generations
  stopped at 62 tokens. The final health check succeeded.
* Three more multi-turn requests with developer instructions, assistant
  history and `preserve_thinking: false` returned the same text. They
  recalled “orchid” but ignored the one-word constraint. Thinking on/off
  for `Hi` gave 23/24 input tokens. A literal `<|im_end|>` yielded 29
  (six ordinary body tokens). Two conflicting option requests and an
  invalid role returned HTTP 400.
* All five JSON responses parsed and contained exactly the twelve
  expected integers, squares and evenness flags. Train arithmetic reached
  11:35 and 240 km before the 384-token limit. The Japanese and Spanish
  responses also hit that limit. All repeated task outputs were valid UTF-8.
* The C++ answer violated the no-fences instruction. After removing only
  those fences the generated function compiled and passed the 48 checks
  against `std::lower_bound` from the previous phase.
* Both CSV responses contained the header and 444 correct complete rows,
  then only `445` before truncation. They did not finish all 500 rows.
  On the separate 512-token inventory prompt, both engines produced
  14 complete rows with correct line totals.
* After warmup, process RSS grew from 416,108 to 472,044 KiB (+54.6 MiB).
  Sampled VRAM plus GTT grew by 0.38 MiB from warmup to the final sample.
  This bounded run cannot rule out longer-term growth or test concurrency.

Repeated the same sequence on the integrated build. All 24 ordinary
responses matched the original run byte for byte. Both disconnects
again stopped at 62 tokens, the invalid requests still returned 400
and both CSV generations reached 5,120 tokens. RSS grew from 416,096
to 472,052 KiB after warmup. The longer museum and book responses
below also matched across the two policies.

### Longer answers

Raise the limit to 3,072 on the museum and book exchange prompts.
Check the actual routes independently. For museum, choose six of
the twelve ordered first pairs and one of the two remaining rooms
for each pair. The set of pairs already removes tour ordering.
An exhaustive C++ count over these 59,136 candidates finds 19,008
with each room visited four or five times.

Gungnir stopped at 1,925 tokens on museum. It corrected its initial
unbalanced schedule to `ABC ACD BAD BDC CDA DAB`, with distinct
starts and visit counts 5/4/4/5. Its final enumeration counted all
59,136 candidates and omitted the balance filter. Book exchange
stopped at 1,018 tokens and gave the correct cyclic-shift construction.

Loom also corrected its museum schedule. Its last table was `ABC ACD BAC
BCD CAD DAB`, with counts 5/4/5/4. It reached the 3,072-token cap while
trying to divide the already unordered count by 6!. Its book exchange
answer stopped at 1,274 tokens. Both engines covered all 20 directed
book exchanges once without self-transfers. These checks illustrate
how the 512-token speed runs can cut off corrections. They are too few
to establish a general quality ranking.
