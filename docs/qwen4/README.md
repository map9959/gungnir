# Qwen4 experiments after Phase 43

[Experiment history](../history/README.md) · [Current tasks](../PLAN.md#3-current-qwen4-tasks) · [Benchmark summary](../../README.md#qwen4-benchmarks)

**Reports by topic:** [Loom comparisons](comparison.md) · [Latency](latency.md) · [Speculative decoding](proposals.md) · [Four streams](concurrency.md) · [Reference checks](reference.md)

At the [end of Phase 43](../history/34-43-serving/phase43.md#final-natural-answer-comparison),
Gungnir decoded the original 50 prompts faster than Loom but took **8.54%
longer** to complete 138 identical answers. Coding and table throughput
also trailed. Starting with `d15c8bc`, the project tracked each of these
questions separately under GUNG-557.

The following work took the engine from `ec14d85` to the integration at
`96b9a24`. The measurements use `bc68b54`, which had the same code and
tests. Later four-stream experiments through `a551cd2` are recorded below.

## First text and complete answers

**GUNG-571.** In the [initial streaming comparison](latency.md), 3.14 of
the 4.12 extra seconds elapsed before the first visible text. Gungnir
started skipping draft cache entries that would be overwritten and
[batching draft prefill](latency/draft-encoder.md#batch-complete-groups-in-the-draft-encoder).
It also began [sending the first verified token](latency/first-token.md#publish-the-first-verified-id-while-preparing-speculation)
while preparing the next proposals. In isolation, that last change saved
1.157 seconds to first text across 138 requests. Completion improved only
0.09% because the server still had to finish the same preparation.

Later changes [shared packed inputs across feed-forward projections](latency/matched-streams.md#one-packed-input-for-all-ffn-projections)
and [skipped predictor updates at a verified stop](proposals/recent-tokens.md#skip-unused-predictor-fills-at-a-verified-stop).
The integrated build finished the 138 identical answers sooner in all
four pairs. Times below are sums across requests, averaged over four runs
per engine on the same Strix Halo system.

| HTTP time, 138 identical answers | Gungnir | Loom 0.3.0 |
| :--- | ---: | ---: |
| [First text, streaming](latency/matched-streams.md#streaming-in-both-orders-at-bc68b54) | 31.835 s | 32.776 s |
| [Completion, streaming](latency/matched-streams.md#streaming-in-both-orders-at-bc68b54) | 46.485 s | 47.255 s |
| [Completion, non-streaming](comparison/integrated.md#non-streaming-completion-in-both-orders-at-bc68b54) | 46.273 s | 47.112 s |

The 33 identical C++ answers still took **2.44% longer** in both modes.
On the full 200-prompt panel Gungnir generated 568 fewer tokens, so the
identical answers provide the cleaner comparison.

## Coding, tables and automatic fallback

**GUNG-559 and GUNG-560.** [Reusing proposals after a rejection](proposals/selection.md#cpu-replay)
increased the modeled number of verification passes. The retained changes
instead reduced drafting cost and extended predictions where the output
had a recognizable pattern:

- [Six-bit feed-forward weights](proposals/six-bit.md#six-bit-drafting-with-recent-id-recovery-and-packed-prefill)
  reduced work in the DFlash2 drafter. The target kept its original
  Q4_K_XL weights and verified every proposal.
- [Numeric forecasts](proposals/extensions.md#focused-table-confirmation-of-neural-extensions)
  cut verification passes from 621 to 602 on eight table prompts.
  [Repeated code fragments](repeat-tail.md) saved
  [seven passes on eight coding prompts](proposals/extensions.md#repeated-fragments-with-automatic-fallback).
- When the compact vocabulary frequently missed committed tokens,
  [switching to full-vocabulary MTP](proposals/inactive-ranges.md#http-confirmation-of-full-fallback-with-wider-forecasts)
  improved throughput by 4.32% on the six affected requests in a
  direct comparison between Gungnir builds.

The [integrated fixed-work comparison](comparison/integrated.md#fixed-work-in-gllg-order-at-bc68b54)
used 512 output tokens per request and timed the last 511. Gungnir
averaged **113.586 vs 105.992 tokens/s** on the original 50 prompts.
Tables won all four pairs. Coding won three of four in the mixed panel
and [all four after warmup](comparison/integrated.md#warm-coding-in-both-orders-at-bc68b54).
Only two of the five original coding prompts were individually faster
after warmup.

## Qualification and numerical limits

**GUNG-557 and GUNG-558.** The [combined build](comparison/integrated.md#combined-forecast-and-fallback-checks-at-bc68b54)
passed 43 CTests, matched 716 frozen greedy tokens and passed cancellation,
rollback and slot reuse checks. Both engines reproduced their
[graded answers](../history/34-43-serving/phase41.md#natural-answers-gung-563):
158/200 for Gungnir and 151/200 for Loom with thinking off.
The [independent FP32 comparison](../history/34-43-serving/phase40.md)
remains open: 438 positions exceeded the KL limit and 22 selected a
different top token.

## Four concurrent streams

**GUNG-562.** Reserving [only the current verification span](concurrency/span-reservation.md#reserve-only-the-current-span-in-the-gdn-ring)
raised changing-essay throughput from 219.61 to 220.78 tokens/s, with
small losses on both table groups. The [integrated build](concurrency/overlap.md#four-stream-http-with-the-combined-solo-forecasts-bc68b54)
kept four compact MTP predictors and averaged **221.786 tokens/s** over
ten changing essay windows. Reaching 230 at the same token yield would
require saving about 1.07 ms per step.

Three later experiments explain why the four-stream configuration stayed
unchanged:

- A [two-bit shortlist](concurrency/shortlist.md#changing-http-essays-at-c423c9f)
  gained 1.57% on essays but lost 2.31% on additional code and had one
  essay event discrepancy. [Conditional selection](concurrency/conditional-shortlist.md#changing-http-essays-at-8fc38e2)
  won one HTTP pair and lost the other.
- [Wider verification](concurrency/late-cycles.md#measure-the-combined-width-costs-at-6f58c51)
  cut twelve-row cycles from 38.71 to 35.60 ms on the lighthouse essay.
  Eight rows still gave higher throughput.
- [Staggering expert weight addresses](concurrency/late-cycles.md#stagger-gate-and-up-weight-addresses)
  saved 0.069 ms in operator replay, below the 0.250 ms threshold for
  changing the layout. The experiment stopped before HTTP timing.
