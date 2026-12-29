# Qwen4 optimization history through Phase 36

**Decision:** Fix the Qwen4 tokenizer discrepancy first. For performance,
measure how much prefill repeated conversations could avoid. Leave
multi-stream DFlash2, tree verification and additional speculation thresholds
deferred until there is evidence that they pay for their extra work.

Scope: Gungnir on gfx1151 through `0830c93`, focused on the original
Qwen4-35B-A3B-UD-Q4_K_XL weights, FP16 KV and greedy verification. I searched
the phase reports, prior audits, local Git history across refs, current
implementation and titles of 556 GUNG tickets. This is a decision record
by hypothesis. An absent result means I found no recorded trial; private
scratch experiments may be missing. The ticket list ends at GUNG-556;
use the reports for Phases 35 and 36. No new GPU timings were collected.

## What changed since the early audits

- [Early multi-slot work](qwen4-scaling-plan.md) implemented shared MTP
  verification and snapshots. [Phase 9](09-10-baselines/phase9-dflash2.md) added single-slot
  DFlash2. Multiple positions in one draft, multiple MTP slots and multiple
  DFlash2 requests are three different capabilities.
- [Phases 14](14-16-kernels/phase14-qualification.md) and [15](14-16-kernels/phase15.md) changed PLE
  residency, reads, draft cost, GDN commit and routed work. [Phase 18](17-18-decode/phase18-428.md)
  found little evidence that adding cache capacity would fix warm throughput.
  Cold storage behavior needs its own measurement.
- [Phase 17](17-18-decode/phase17.md) recorded 36 experiments. Hyperconnections,
  projections, fusion and wide verification continued to improve through
  [19](19-21-projections/phase19.md), [20](19-21-projections/phase20.md), [21](19-21-projections/phase21.md), [22](22-23-fusion/phase22.md)
  and [23](22-23-fusion/phase23.md). Four-stream throughput moved from roughly 127
  in Phase 12 to over 200 tok/s. [Phase 25](24-26-accuracy/phase25.md) measured 8K/32K
  HTTP prefill within 0.4% of Loom on those workloads. Old gap estimates
  from the [Loom audit](../audits/loom-audit-summary.md) need a fresh baseline.
- [Phase 30](27-33-drafting/phase30.md) separated proposal cost from accepted yield.
  [Phase 32](27-33-drafting/phase32.md) investigated **all six** priorities listed in
  Phase 31. [Phase 33](27-33-drafting/phase33.md) made compact draft scoring and relative
  fallback automatic where eligible. [Phase 35](34-43-serving/phase35.md) changed chat
  framing and the eligible long-request fallback window. Earlier timings
  used different inputs or policies.
- [Phase 35](34-43-serving/phase35.md) led by 0.59% on a scheduling-heavy 16-prompt
  panel. [Phase 36](34-43-serving/phase36.md) trailed by 1.07% on 50 different prompts,
  one run per engine. Four-stream overlap favored Gungnir by 2.04% with
  overlapping ranges. These samples establish neither a general lead nor
  a trend. Five table prompts all favored Loom; this localizes a workload
  gap but does not identify its cause.

## Decision register

“Retire” applies to the specific variant tested. Reopen it only when the
cost, workload or correctness assumption in the last column has changed.

| Hypothesis | Strongest evidence | Decision and reopening condition |
|---|---|---|
| Always verify more rows at four clients | [Phase 12](11-13-verification/phase12-schedule.md) widened MTP and lost both pairs. [Phase 24](24-26-accuracy/phase24-506.md) also found removing rows could cost time. [Phase 26](24-26-accuracy/phase26-528.md) records later fixed widths 12/16 trailing eight by 13/16%. | Retire fixed widening and blind pruning. Require higher committed tokens per **elapsed** cycle including extra predictor rounds. |
| Multi-stream DFlash2 beats four-stream MTP | [Loom controls](../audits/loom-audit-spec.md) measured 214.30 automatic vs 218.66 forced MTP on essays. [Phase 36](34-43-serving/phase36.md) sized Gungnir state and row limits. Neither is a native Gungnir multi-stream DFlash2 run. | Defer. Require structured four-stream evidence and a cost budget below. |
| More predictors always help | [Phase 36](34-43-serving/phase36.md): eight vs four at eight clients gained 18.46% on science lessons, 4.43% on mixed requests, lost 2.37% on short ones and delayed first text. | Keep four by default. Eight is available explicitly. Test dynamic admission only with interleaved long and short arrivals, queue delay and tail-latency limits. |
| More draft depth or a larger vocabulary fixes misses | [Phase 23](22-23-fusion/phase23-497.md) priced vocabulary coverage. [Phase 27](27-33-drafting/phase27.md) found the correct ID already shortlisted at 189/247 first misses; recursive MTP lost on C++. | Retire global expansion. Measure out-of-set misses on the specific new workload before paying for more rows. |
| History, alternative ranking or lookahead improves selection | [History](27-33-drafting/phase28-536.md), [multi-position](27-33-drafting/phase28-537.md) and [masks two and three](27-33-drafting/phase32-547.md) tested offline. Local recoveries cost existing hits or extra proposals. [Assistance](27-33-drafting/phase29.md) became useful with cost-aware fallback. | Keep assisted selection. Require an advancing replay on held-out requests that charges displaced hits, changed boundaries and selection cost. |
| Fork a second speculative path | [Phase 24](24-26-accuracy/phase24-504.md) and [Phase 31](27-33-drafting/phase31.md) modeled forks. Full two-path scheduling reached 129 passes under a free traversal assumption. Adding a single alternative on short blocks saved only 18 ms in the scheduling model before bookkeeping. | Defer a native tree. A viable design must budget branch-specific GDN, PLE, attention and rollback, including discarded rows. |
| Delay, restart or widen after success | [Restart](34-43-serving/phase34-555.md) failed; [delayed fallback](34-43-serving/phase35.md) cut held-out 512-token time 3.38% but raised 128-token time 3.13%. [Phase 36](34-43-serving/phase36.md) widening gained 0.13% held out. | Keep the conditional 48-block policy. Retire unconditional retries, universal delay and the tested 1.0 tail threshold. |
| Speed up the draft network | [GUNG-548](27-33-drafting/phase32-548.md) cut mask time 19.5% but C++ needed three extra passes. [Six-bit draft FFNs](../qwen4/proposals/six-bit.md#six-bit-weights-for-the-dflash2-feed-forward-layers) improved warmed coding and table throughput and streamed completion. | Keep the Q8_0 checkpoint and pack only the draft FFNs to six bits at load time. Check changed proposal counts as well as target answers. |
| Repeat width-four/eight projection tuning | [GUNG-549](27-33-drafting/phase32-549.md) missed promotion. [GUNG-550](27-33-drafting/phase32-550.md) reduced VGPRs from 223 to 161 but slowed the width-eight cycle 1.03%. [Phase 36](34-43-serving/phase36.md) profiled mostly MTP after three DFlash2 cycles. | Retire those layouts. A hot kernel in that short trace does not explain 512-token table performance. Require a measured change in traffic or work on the relevant shape. |
| More sparse KV reuse | [GUNG-551](27-33-drafting/phase32-551.md) gained 0.76% at 32K, lost 0.69% at 8K with mixed pairs. | Defer the common path. Separate late sparse spans from early spans before considering length-specific dispatch. |
| Repair independent KL by changing only the output head | [Phase 25](24-26-accuracy/phase25.md) improved one substituted row; [Phase 26](24-26-accuracy/phase26-526.md) increased total failures from 438 to 439. [Phase 36](34-43-serving/phase36.md) still found 438/2,112 failures, 417 with matching greedy IDs. | Retire the scalar-head fix. Investigate upstream arithmetic with matched incoming state. |
| Larger PLE cache or generic launch overlap | [Residency](17-18-decode/phase18-428.md), [overlap](22-23-fusion/phase23-489.md) and [predictor catch-up](24-26-accuracy/phase25-521.md) separated storage waits, cache hits and submission costs. | Keep measured changes. Reopen only with cold/mixed traces showing exposed stalls and enough time to recover. |

## What would justify concurrent DFlash2?

The [server](../../src/engine/server.cpp) and [engine](../../src/qwen4/qwen4_engine.hip)
both require one slot. [Phase 12](11-13-verification/phase12-schedule.md) explicitly deferred
the multi-stream implementation. Its negative native result was wider
**MTP**. The old Loom comparison used essays; it cannot settle structured
workloads on the current Gungnir engine.

Four anchors plus three proposals per slot fill all 16 rows. Seven each
would require 32. Four independent draft rings add 30 MiB over one;
that estimate excludes any extra scratch and rollback. The first question
is how many tokens the scheduler can commit for the added time.

At 230 aggregate tok/s, a cycle taking `t` ms must commit `0.230 × t`
tokens across all slots. Using [Phase 30](27-33-drafting/phase30.md) summed target
dispatch times as a **screening estimate**:

| Rows | Target device ms | Commits needed at that time |
|---:|---:|---:|
| 8 | 23.907 | 5.50 |
| 12 | 32.075 | 7.38 |
| 16 | 36.517 | 8.40 |

Device sums can overlap and omit draft, host, rollback and catch-up.
Every additional exposed millisecond costs another 0.23 commits at
that goal. For scale, the historical Loom automatic trace averaged
7.78 commits/pass; its kernels and policy differ. Before implementing
shared state, replay four independent structured continuations under
the 16-row cap, then measure a current width-matched cycle. Stop if
even optimistic yield misses the budget. Compare live against native
MTP on the same workload before claiming any gain.

The [six-bit replay](../qwen4/concurrency/draft-histories.md#four-independent-dflash2-histories-under-a-sixteen-row-cap)
found room for drafting on structured groups at 16 rows. On both
[fixed essays](../qwen4/concurrency/draft-histories.md#dflash2-on-the-two-fixed-essays)
even the optimistic estimate missed 230 tok/s. Defer implementation
for that goal.

## New CPU evidence: the Hindi discrepancy

The [Phase 34 check](34-43-serving/phase34-554.md) exercised framing on short English
fixtures. [Phase 36](34-43-serving/phase36.md) found 114 vs 87 reported prompt tokens
on Hindi. The GGUF identifies `tokenizer.ggml.pre=qwen4`, but
[`synthesize_tokenizer_json`](../../src/gguf/gguf.cpp) uses an earlier
split expression. The author and card regexes include Unicode marks
(`\p{M}`) in the letter run and exclude them from the punctuation run.
Both JSON files use a null normalizer.

I tested the Phase 36 build on CPU with the same GGUF, `toks` library,
thinking-off template and literal UTF-8 lines. A temporary JSON changed
only `pre_tokenizer.pretokenizers[0].pattern.Regex` in the synthesized
JSON to the value from the author's compatibility tokenizer.

| Tokenizer | Hindi chat IDs (count) | Prompts differing from author by any ID |
|---|---:|---:|
| Current embedded GGUF | 114 | 1/50 |
| Synthesized with only the regex replaced | 87 | 0/50 |
| Author compatibility JSON | 87 | 0/50 |
| Loom card JSON loaded through Gungnir | 87 | 0/50 |

Raw Hindi content fell from 91 to 64 IDs. Both chat sequences decoded
to identical text. The other 49 prompts retained every ID. This isolates
the local discrepancy and reproduces Loom's reported length; Loom's
internal IDs and any throughput change remain unverified.

To reproduce with the [Phase 34 artifacts](34-43-serving/phase34-554.md), serialize
`GGUFFile::synthesize_tokenizer_json()` and make the temporary variant:

```sh
jq -c --slurpfile author "$AUTHOR_JSON" \
  '.pre_tokenizer.pretokenizers[0].pattern.Regex =
   $author[0].pre_tokenizer.pretokenizers[0].pattern.Regex' \
  synthesized.json > changed.json
```

Load `Tokenizer::from_gguf(file)` and `Tokenizer::from_file(path, &file)`
for each JSON. For each [panel](../benchmarks/prompts/phase36-prompts.txt) line compare
`encode_chat({{"user", line}})` vectors, `encode(line, false)` and
`decode(chat_ids)`. The Hindi prompt is line 44, zero-based index 43.

**First proposed change:** select the model-specific split rule for
`qwen4` metadata. Add combining-mark, punctuation, literal special-token
and legacy-model tests. Check embedded vs author IDs on the panel and
keep existing frozen ID fixtures unchanged. Rerun affected live requests
separately; the old rates belong to the old tokenization. This audit
leaves the production code untouched.

## Other open work, in order

1. **Correctness: isolate the first expert split.** [Phase 18](17-18-decode/phase18-438.md)
   shows that nine shared rows cannot meet both external KL limits
   simultaneously. Report CPU and corrected FP32 separately. [Phase 24](24-26-accuracy/phase24-509.md)
   and [Phase 26](24-26-accuracy/phase26-526.md) already traced routing and transplanted
   history. Fix the *incoming* state for both paths before the first split
   and vary projection rounding, HC and FFN arithmetic one at a time.
   Require a native improvement on held-out traces without injected
   scores. The 300-token internal oracle alone cannot establish this.
2. **Serving: measure repeated-prefix opportunity.** I found no native
   cross-request prompt-state reuse trial. [Batch admission](../../src/engine/batch.cpp)
   resets a slot at cursor zero; the [solo path](../../src/qwen4/qwen4_engine.hip)
   resets before prefill. PLE row caching and within-request KV reuse
   solve different problems. First log common **token** prefix lengths
   and prefill time on consented or synthetic multi-turn conversations.
   Bound savings after checkpoint copy time and memory. Only if material,
   test one session-local checkpoint at an exact chunk boundary, with
   isolation, cancellation, eviction and cold-replay checks. [Chunk
   sensitivity](24-26-accuracy/phase24-510.md) makes KV-only restoration insufficient.
   Measure first-text latency separately from uncached benchmarks.
3. **Quality: score completed answers.** [Phase 35](34-43-serving/phase35.md) manually
   checked several outputs. Phase 36's 512-token protocol deliberately
   truncates many tasks. I found no permanent executable answer checks
   across that panel. Use a separate natural-stop subset with independently
   computed checks for CSV totals, date arithmetic and roster coverage.
   Report valid answers, truncations and elapsed time separately. Do not
   execute generated code as part of these checks.

For any new performance claim, record the previous experiment, changed
assumption, predicted work saved and a rejection criterion before coding.
Use the [existing qualification loop](../PLAN.md): correctness first, then
paired ABBA with held-out work and per-request results. Keep forced replay,
native generation, HTTP overlap, cold first text and answer quality separate.
