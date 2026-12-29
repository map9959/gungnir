# Four simultaneous essay streams (GUNG-562)

[Qwen4 experiment history](README.md) · [Current tasks](../PLAN.md#3-current-qwen4-tasks)

The [integrated four-stream test](concurrency/overlap.md) averaged 221.786
tokens/s over ten changing essay windows. The goal remains 230 tokens/s.
Use the [HTTP workload guide](../architecture/continuous-batching.md#loom-p4-and-c4-decode-workloads)
to reproduce the overlap measurement. The later [shortlist trials](concurrency/shortlist.md)
and [expert timing studies](concurrency/late-cycles.md) explain why the
engine kept its compact predictors and contiguous weight layout.

## [Verification waits and recurrent state reservations](concurrency/span-reservation.md)

- <a name="cpu-waiting-during-verification"></a>[CPU waiting during verification](concurrency/span-reservation.md#cpu-waiting-during-verification)
- <a name="can-an-eight-row-verifier-skip-expert-work-on-uncertain-proposals"></a>[Can an eight-row verifier skip expert work on uncertain proposals?](concurrency/span-reservation.md#can-an-eight-row-verifier-skip-expert-work-on-uncertain-proposals)
- <a name="cache-policy-for-streamed-gateup"></a>[Cache policy for streamed gate/up](concurrency/span-reservation.md#cache-policy-for-streamed-gateup)
- <a name="supply-q5_k-activation-sums-from-the-joined-router"></a>[Supply Q5_K activation sums from the joined router](concurrency/span-reservation.md#supply-q5_k-activation-sums-from-the-joined-router)
- <a name="reserve-only-the-current-span-in-the-gdn-ring"></a>[Reserve only the current span in the GDN ring](concurrency/span-reservation.md#reserve-only-the-current-span-in-the-gdn-ring)
  - <a name="integrated-span-reservation-bef330f"></a>[Integrated span reservation (`bef330f`)](concurrency/span-reservation.md#integrated-span-reservation-bef330f)

## [Expert bandwidth and predictor state costs](concurrency/expert-traffic.md)

- <a name="reduce-three-or-four-expert-consumers-together"></a>[Reduce three or four expert consumers together](concurrency/expert-traffic.md#reduce-three-or-four-expert-consumers-together)
- <a name="dense-input-bandwidth-at-eight-rows"></a>[Dense input bandwidth at eight rows](concurrency/expert-traffic.md#dense-input-bandwidth-at-eight-rows)
  - <a name="could-lossless-code-compression-remove-enough-reads"></a>[Could lossless code compression remove enough reads?](concurrency/expert-traffic.md#could-lossless-code-compression-remove-enough-reads)
- <a name="rescore-compact-mtp-candidates-at-width-eight"></a>[Rescore compact MTP candidates at width eight](concurrency/expert-traffic.md#rescore-compact-mtp-candidates-at-width-eight)
- <a name="joint-mtp-hidden-normalization-on-identical-histories"></a>[Joint MTP hidden normalization on identical histories](concurrency/expert-traffic.md#joint-mtp-hidden-normalization-on-identical-histories)
- <a name="cost-of-predictor-catch-up-and-state-commit"></a>[Cost of predictor catch-up and state commit](concurrency/expert-traffic.md#cost-of-predictor-catch-up-and-state-commit)

## [Projection fusion and short-context attention](concurrency/short-context.md)

- <a name="fuse-width-eight-hc-postprocessing-into-the-down-projection"></a>[Fuse width-eight HC postprocessing into the down projection](concurrency/short-context.md#fuse-width-eight-hc-postprocessing-into-the-down-projection)
- <a name="move-q6_k-centering-to-the-activation"></a>[Move Q6_K centering to the activation](concurrency/short-context.md#move-q6_k-centering-to-the-activation)
- <a name="read-the-normalized-residual-before-the-wide-hc-barrier"></a>[Read the normalized residual before the wide HC barrier](concurrency/short-context.md#read-the-normalized-residual-before-the-wide-hc-barrier)
- <a name="schedule-heavily-shared-experts-first"></a>[Schedule heavily shared experts first](concurrency/short-context.md#schedule-heavily-shared-experts-first)
- <a name="skip-sparse-index-work-when-context-capacity-rules-out-qsa"></a>[Skip sparse index work when context capacity rules out QSA](concurrency/short-context.md#skip-sparse-index-work-when-context-capacity-rules-out-qsa)
  - <a name="short-context-checkpoint-restores"></a>[Short-context checkpoint restores](concurrency/short-context.md#short-context-checkpoint-restores)
  - <a name="four-stream-http-at-dense-capacities"></a>[Four-stream HTTP at dense capacities](concurrency/short-context.md#four-stream-http-at-dense-capacities)
  - <a name="reverse-order-check-of-dense-only-capacities"></a>[Reverse-order check of dense-only capacities](concurrency/short-context.md#reverse-order-check-of-dense-only-capacities)

## [Proposal reuse, reranking and paired recurrence](concurrency/proposal-reuse.md)

- <a name="reusing-predictions-after-an-mtp-miss"></a>[Reusing predictions after an MTP miss](concurrency/proposal-reuse.md#reusing-predictions-after-an-mtp-miss)
- <a name="rerank-mtp-proposals-with-the-previous-target-scores"></a>[Rerank MTP proposals with the previous target scores](concurrency/proposal-reuse.md#rerank-mtp-proposals-with-the-previous-target-scores)
- <a name="convolve-paired-spans-inside-the-gdn-recurrence"></a>[Convolve paired spans inside the GDN recurrence](concurrency/proposal-reuse.md#convolve-paired-spans-inside-the-gdn-recurrence)
  - <a name="paired-gdn-confirmation"></a>[Paired GDN confirmation](concurrency/proposal-reuse.md#paired-gdn-confirmation)
- <a name="transfer-a-proposal-row-to-a-sibling-without-another-mtp-round"></a>[Transfer a proposal row to a sibling without another MTP round](concurrency/proposal-reuse.md#transfer-a-proposal-row-to-a-sibling-without-another-mtp-round)
- <a name="adjust-mtp-scores-from-previous-prediction-errors"></a>[Adjust MTP scores from previous prediction errors](concurrency/proposal-reuse.md#adjust-mtp-scores-from-previous-prediction-errors)

## [Vocabulary coverage and verification width](concurrency/verification-width.md)

- <a name="scan-a-larger-draft-vocabulary-at-four-slots"></a>[Scan a larger draft vocabulary at four slots](concurrency/verification-width.md#scan-a-larger-draft-vocabulary-at-four-slots)
  - <a name="changing-http-essays-with-the-larger-vocabulary"></a>[Changing HTTP essays with the larger vocabulary](concurrency/verification-width.md#changing-http-essays-with-the-larger-vocabulary)
  - <a name="combined-four-slot-http-check-at-746376c"></a>[Combined four-slot HTTP check at `746376c`](concurrency/verification-width.md#combined-four-slot-http-check-at-746376c)
- <a name="select-a-common-width-from-the-four-current-proposals"></a>[Select a common width from the four current proposals](concurrency/verification-width.md#select-a-common-width-from-the-four-current-proposals)
  - <a name="measured-width-costs-and-advancing-replay"></a>[Measured width costs and advancing replay](concurrency/verification-width.md#measured-width-costs-and-advancing-replay)
  - <a name="cost-of-routing-and-screening-at-four-slots"></a>[Cost of routing and screening at four slots](concurrency/verification-width.md#cost-of-routing-and-screening-at-four-slots)
  - <a name="reassign-the-same-eight-rows-on-advancing-histories"></a>[Reassign the same eight rows on advancing histories](concurrency/verification-width.md#reassign-the-same-eight-rows-on-advancing-histories)
  - <a name="redistribute-rows-when-choosing-between-eight-and-twelve"></a>[Redistribute rows when choosing between eight and twelve](concurrency/verification-width.md#redistribute-rows-when-choosing-between-eight-and-twelve)

## [Independent DFlash2 histories and the row budget](concurrency/draft-histories.md)

- <a name="four-independent-dflash2-histories-under-a-sixteen-row-cap"></a>[Four independent DFlash2 histories under a sixteen-row cap](concurrency/draft-histories.md#four-independent-dflash2-histories-under-a-sixteen-row-cap)
  - <a name="dflash2-on-the-two-fixed-essays"></a>[DFlash2 on the two fixed essays](concurrency/draft-histories.md#dflash2-on-the-two-fixed-essays)
  - <a name="one-dflash2-call-on-the-least-confident-stream"></a>[One DFlash2 call on the least confident stream](concurrency/draft-histories.md#one-dflash2-call-on-the-least-confident-stream)

## [Integrated HTTP throughput and the cost of extra predictions](concurrency/overlap.md)

- <a name="four-stream-http-with-the-combined-solo-forecasts-bc68b54"></a>[Four-stream HTTP with the combined solo forecasts (`bc68b54`)](concurrency/overlap.md#four-stream-http-with-the-combined-solo-forecasts-bc68b54)
  - <a name="release-the-cpu-during-the-middle-of-verification"></a>[Release the CPU during the middle of verification](concurrency/overlap.md#release-the-cpu-during-the-middle-of-verification)
  - <a name="estimate-the-value-of-partially-filled-verification-tiles"></a>[Estimate the value of partially filled verification tiles](concurrency/overlap.md#estimate-the-value-of-partially-filled-verification-tiles)
  - <a name="predict-the-value-of-another-draft-round"></a>[Predict the value of another draft round](concurrency/overlap.md#predict-the-value-of-another-draft-round)
  - <a name="does-an-extra-hit-save-a-later-pass"></a>[Does an extra hit save a later pass?](concurrency/overlap.md#does-an-extra-hit-save-a-later-pass)

## [Expert scheduling and adjacent Q4_K loads](concurrency/expert-layout.md)

- <a name="width-eight-expert-projections-at-bc68b54"></a>[Width-eight expert projections at `bc68b54`](concurrency/expert-layout.md#width-eight-expert-projections-at-bc68b54)
  - <a name="interleave-expert-groups"></a>[Interleave expert groups](concurrency/expert-layout.md#interleave-expert-groups)
  - <a name="exchange-one-q4_k-word-with-a-neighboring-lane"></a>[Exchange one Q4_K word with a neighboring lane](concurrency/expert-layout.md#exchange-one-q4_k-word-with-a-neighboring-lane)
  - <a name="paired-http-prefixes-at-777cc09"></a>[Paired HTTP prefixes at `777cc09`](concurrency/expert-layout.md#paired-http-prefixes-at-777cc09)
  - <a name="independently-changing-http-prompts-at-777cc09"></a>[Independently changing HTTP prompts at `777cc09`](concurrency/expert-layout.md#independently-changing-http-prompts-at-777cc09)

## [Two-bit shortlisting and early rejection](concurrency/shortlist.md)

- <a name="two-bit-shortlisting-for-four-dense-mtp-proposals"></a>[Two-bit shortlisting for four dense MTP proposals](concurrency/shortlist.md#two-bit-shortlisting-for-four-dense-mtp-proposals)
  - <a name="native-comparison-at-c423c9f"></a>[Native comparison at `c423c9f`](concurrency/shortlist.md#native-comparison-at-c423c9f)
  - <a name="changing-http-essays-at-c423c9f"></a>[Changing HTTP essays at `c423c9f`](concurrency/shortlist.md#changing-http-essays-at-c423c9f)
  - <a name="how-much-routed-work-could-early-rejection-save"></a>[How much routed work could early rejection save?](concurrency/shortlist.md#how-much-routed-work-could-early-rejection-save)
  - <a name="test-intermediate-scores-on-the-two-bit-shortlist"></a>[Test intermediate scores on the two-bit shortlist](concurrency/shortlist.md#test-intermediate-scores-on-the-two-bit-shortlist)
  - <a name="a-second-proposal-from-the-same-stream-without-a-second-mtp-round"></a>[A second proposal from the same stream without a second MTP round](concurrency/shortlist.md#a-second-proposal-from-the-same-stream-without-a-second-mtp-round)

## [Coding regressions and conditional shortlisting](concurrency/conditional-shortlist.md)

- <a name="why-additional-code-lost-wide-passes"></a>[Why additional code lost wide passes](concurrency/conditional-shortlist.md#why-additional-code-lost-wide-passes)
- <a name="conditional-shortlist-at-8fc38e2"></a>[Conditional shortlist at `8fc38e2`](concurrency/conditional-shortlist.md#conditional-shortlist-at-8fc38e2)
- <a name="changing-http-essays-at-8fc38e2"></a>[Changing HTTP essays at `8fc38e2`](concurrency/conditional-shortlist.md#changing-http-essays-at-8fc38e2)
- <a name="use-earlier-target-and-draft-score-differences"></a>[Use earlier target and draft score differences](concurrency/conditional-shortlist.md#use-earlier-target-and-draft-score-differences)

## [Late-cycle costs, adaptive width and weight placement](concurrency/late-cycles.md)

- <a name="why-the-later-lighthouse-cycles-take-longer"></a>[Why the later lighthouse cycles take longer](concurrency/late-cycles.md#why-the-later-lighthouse-cycles-take-longer)
  - <a name="how-much-do-second-expert-groups-cost"></a>[How much do second expert groups cost?](concurrency/late-cycles.md#how-much-do-second-expert-groups-cost)
- <a name="use-the-wider-shortlist-for-all-three-draft-rounds"></a>[Use the wider shortlist for all three draft rounds](concurrency/late-cycles.md#use-the-wider-shortlist-for-all-three-draft-rounds)
  - <a name="measure-the-combined-width-costs-at-6f58c51"></a>[Measure the combined width costs at `6f58c51`](concurrency/late-cycles.md#measure-the-combined-width-costs-at-6f58c51)
  - <a name="reprice-automatic-widening"></a>[Reprice automatic widening](concurrency/late-cycles.md#reprice-automatic-widening)
- <a name="stagger-gate-and-up-weight-addresses"></a>[Stagger gate and up weight addresses](concurrency/late-cycles.md#stagger-gate-and-up-weight-addresses)
