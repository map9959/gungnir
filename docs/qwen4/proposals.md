# DFlash2 proposals and MTP fallback (GUNG-559, GUNG-560)

[Qwen4 experiment history](README.md) · [Current tasks](../PLAN.md#3-current-qwen4-tasks)

With `--dflash2`, single-stream Qwen4 uses a separate drafter to propose
tokens and the target model to verify them. The [integrated checks](comparison/integrated.md) cover
[full-vocabulary fallback](proposals/inactive-ranges.md#http-confirmation-of-full-fallback-with-wider-forecasts),
[numeric forecasts](proposals/wide-verification.md) and
[repeated fragments](repeat-tail.md). The chapters also include rejected
approaches and interrupted runs. For multiple streams, see the separate
[four-stream experiments](concurrency.md).

## [Proposal reuse, filtering and natural stops](proposals/selection.md)

- <a name="reusing-dflash2-predictions-after-a-rejection-gung-559-gung-560"></a>[Reusing DFlash2 predictions after a rejection (GUNG-559, GUNG-560)](proposals/selection.md)
- <a name="cpu-replay"></a>[CPU replay](proposals/selection.md#cpu-replay)
- <a name="confidence-before-the-mtp-vote"></a>[Confidence before the MTP vote](proposals/selection.md#confidence-before-the-mtp-vote)
- <a name="size-the-draft-filter-to-the-recent-vocabulary"></a>[Size the draft filter to the recent vocabulary](proposals/selection.md#size-the-draft-filter-to-the-recent-vocabulary)
  - <a name="http-comparison"></a>[HTTP comparison](proposals/selection.md#http-comparison)
- <a name="mtp-cache-updates-during-assisted-decoding"></a>[MTP cache updates during assisted decoding](proposals/selection.md#mtp-cache-updates-during-assisted-decoding)
- <a name="stop-proposals-on-natural-answers"></a>[Stop proposals on natural answers](proposals/selection.md#stop-proposals-on-natural-answers)
- <a name="compact-q6_k-rescoring-after-vocabulary-filtering"></a>[Compact Q6_K rescoring after vocabulary filtering](proposals/selection.md#compact-q6_k-rescoring-after-vocabulary-filtering)
- <a name="voting-with-the-previous-block"></a>[Voting with the previous block](proposals/selection.md#voting-with-the-previous-block)

## [Numeric forecasts from completed rows](proposals/numeric-rows.md)

- <a name="numeric-continuation-from-completed-lines"></a>[Numeric continuation from completed lines](proposals/numeric-rows.md#numeric-continuation-from-completed-lines)
  - <a name="allow-variable-length-fields-and-one-line-break"></a>[Allow variable-length fields and one line break](proposals/numeric-rows.md#allow-variable-length-fields-and-one-line-break)
  - <a name="native-trial-and-stricter-forecast"></a>[Native trial and stricter forecast](proposals/numeric-rows.md#native-trial-and-stricter-forecast)
  - <a name="stricter-forecast-on-live-proposals"></a>[Stricter forecast on live proposals](proposals/numeric-rows.md#stricter-forecast-on-live-proposals)
  - <a name="warmed-http-comparison-of-row-forecasts"></a>[Warmed HTTP comparison of row forecasts](proposals/numeric-rows.md#warmed-http-comparison-of-row-forecasts)
  - <a name="strict-forecasts-with-six-bit-drafting-over-http"></a>[Strict forecasts with six-bit drafting over HTTP](proposals/numeric-rows.md#strict-forecasts-with-six-bit-drafting-over-http)
  - <a name="formatted-numbers-in-a-repeated-row"></a>[Formatted numbers in a repeated row](proposals/numeric-rows.md#formatted-numbers-in-a-repeated-row)

## [Verification depth and draft network traffic](proposals/draft-network.md)

- <a name="reserve-gdn-ring-space-before-wide-verification"></a>[Reserve GDN ring space before wide verification](proposals/draft-network.md#reserve-gdn-ring-space-before-wide-verification)
  - <a name="measured-cost-of-ring-overflow"></a>[Measured cost of ring overflow](proposals/draft-network.md#measured-cost-of-ring-overflow)
- <a name="value-the-target-bonus-when-choosing-verification-depth"></a>[Value the target bonus when choosing verification depth](proposals/draft-network.md#value-the-target-bonus-when-choosing-verification-depth)
- <a name="dflash2-historical-keys"></a>[DFlash2 historical keys](proposals/draft-network.md#dflash2-historical-keys)
- <a name="eight-row-q8-projections-in-the-draft-network"></a>[Eight-row Q8 projections in the draft network](proposals/draft-network.md#eight-row-q8-projections-in-the-draft-network)
  - <a name="combined-draft-network-comparison"></a>[Combined draft network comparison](proposals/draft-network.md#combined-draft-network-comparison)

## [Six-bit drafting and frozen answers](proposals/six-bit.md)

- <a name="six-bit-weights-for-the-dflash2-feed-forward-layers"></a>[Six-bit weights for the DFlash2 feed-forward layers](proposals/six-bit.md#six-bit-weights-for-the-dflash2-feed-forward-layers)
  - <a name="warmed-http-comparison-of-six-bit-draft-ffns"></a>[Warmed HTTP comparison of six-bit draft FFNs](proposals/six-bit.md#warmed-http-comparison-of-six-bit-draft-ffns)
  - <a name="frozen-answers-with-six-bit-draft-ffns"></a>[Frozen answers with six-bit draft FFNs](proposals/six-bit.md#frozen-answers-with-six-bit-draft-ffns)
  - <a name="six-bit-drafting-with-recent-id-recovery-and-packed-prefill"></a>[Six-bit drafting with recent-ID recovery and packed prefill](proposals/six-bit.md#six-bit-drafting-with-recent-id-recovery-and-packed-prefill)
  - <a name="frozen-answers-through-the-formatted-forecasts"></a>[Frozen answers through the formatted forecasts](proposals/six-bit.md#frozen-answers-through-the-formatted-forecasts)

## [Predictor switching and verification cost](proposals/switching.md)

- <a name="measured-cost-of-switching-predictors-after-48-blocks"></a>[Measured cost of switching predictors after 48 blocks](proposals/switching.md#measured-cost-of-switching-predictors-after-48-blocks)
- <a name="overlap-solo-verification-with-ple-reads"></a>[Overlap solo verification with PLE reads](proposals/switching.md#overlap-solo-verification-with-ple-reads)
  - <a name="integration-through-0738177"></a>[Integration through `0738177`](proposals/switching.md#integration-through-0738177)
- <a name="verify-five-proposals-on-the-eight-row-graph"></a>[Verify five proposals on the eight-row graph](proposals/switching.md#verify-five-proposals-on-the-eight-row-graph)
- <a name="do-other-masks-help-rank-the-current-candidate"></a>[Do other masks help rank the current candidate?](proposals/switching.md#do-other-masks-help-rank-the-current-candidate)
- <a name="potential-saving-from-tighter-target-bounds"></a>[Potential saving from tighter target bounds](proposals/switching.md#potential-saving-from-tighter-target-bounds)
- <a name="credit-verified-proposals-beyond-the-mtp-horizon"></a>[Credit verified proposals beyond the MTP horizon](proposals/switching.md#credit-verified-proposals-beyond-the-mtp-horizon)
  - <a name="first-full-panel-trial-of-the-extra-budget"></a>[First full-panel trial of the extra budget](proposals/switching.md#first-full-panel-trial-of-the-extra-budget)
  - <a name="warmed-comparison-of-the-extra-budget"></a>[Warmed comparison of the extra budget](proposals/switching.md#warmed-comparison-of-the-extra-budget)

## [Recent tokens and verified stops](proposals/recent-tokens.md)

- <a name="recover-recent-ids-during-sequential-mtp-fallback"></a>[Recover recent IDs during sequential MTP fallback](proposals/recent-tokens.md#recover-recent-ids-during-sequential-mtp-fallback)
  - <a name="initial-http-comparison-of-recent-ids"></a>[Initial HTTP comparison of recent IDs](proposals/recent-tokens.md#initial-http-comparison-of-recent-ids)
  - <a name="warmed-http-comparison-of-recent-ids"></a>[Warmed HTTP comparison of recent IDs](proposals/recent-tokens.md#warmed-http-comparison-of-recent-ids)
  - <a name="frozen-answers-with-recent-id-recovery"></a>[Frozen answers with recent-ID recovery](proposals/recent-tokens.md#frozen-answers-with-recent-id-recovery)
- <a name="skip-unused-predictor-fills-at-a-verified-stop"></a>[Skip unused predictor fills at a verified stop](proposals/recent-tokens.md#skip-unused-predictor-fills-at-a-verified-stop)
  - <a name="integrated-terminal-fill-suppression-729399f"></a>[Integrated terminal fill suppression (`729399f`)](proposals/recent-tokens.md#integrated-terminal-fill-suppression-729399f)

## [Sequential MTP and third-step confidence](proposals/confidence.md)

- <a name="replay-sequential-mtp-after-the-automatic-handoff"></a>[Replay sequential MTP after the automatic handoff](proposals/confidence.md#replay-sequential-mtp-after-the-automatic-handoff)
  - <a name="charge-for-the-third-predictor-step-separately"></a>[Charge for the third predictor step separately](proposals/confidence.md#charge-for-the-third-predictor-step-separately)
  - <a name="third-step-launch-threshold-with-recent-id-recovery"></a>[Third-step launch threshold with recent-ID recovery](proposals/confidence.md#third-step-launch-threshold-with-recent-id-recovery)
  - <a name="warmed-http-comparison-of-third-step-confidence"></a>[Warmed HTTP comparison of third-step confidence](proposals/confidence.md#warmed-http-comparison-of-third-step-confidence)

## [Full-vocabulary fallback and timing sensitivity](proposals/full-vocabulary.md)

- <a name="full-vocabulary-for-sequential-mtp-after-frequent-exclusions"></a>[Full vocabulary for sequential MTP after frequent exclusions](proposals/full-vocabulary.md#full-vocabulary-for-sequential-mtp-after-frequent-exclusions)
  - <a name="warmed-full-vocabulary-mtp-6a1f48e"></a>[Warmed full-vocabulary MTP (`6a1f48e`)](proposals/full-vocabulary.md#warmed-full-vocabulary-mtp-6a1f48e)
  - <a name="warmed-http-comparison-of-full-vocabulary-fallback"></a>[Warmed HTTP comparison of full-vocabulary fallback](proposals/full-vocabulary.md#warmed-http-comparison-of-full-vocabulary-fallback)
  - <a name="full-fallback-with-six-bit-drafting"></a>[Full fallback with six-bit drafting](proposals/full-vocabulary.md#full-fallback-with-six-bit-drafting)
  - <a name="completion-with-the-compact-third-step-confidence-check"></a>[Completion with the compact third-step confidence check](proposals/full-vocabulary.md#completion-with-the-compact-third-step-confidence-check)
  - <a name="warmed-http-fallback-with-six-bit-drafting"></a>[Warmed HTTP fallback with six-bit drafting](proposals/full-vocabulary.md#warmed-http-fallback-with-six-bit-drafting)
  - <a name="interrupted-compact-confidence-warmup"></a>[Interrupted compact-confidence warmup](proposals/full-vocabulary.md#interrupted-compact-confidence-warmup)

## [Inactive MTP ranges and fallback with wider forecasts](proposals/inactive-ranges.md)

- <a name="inactive-id-ranges-after-the-switch"></a>[Inactive ID ranges after the switch](proposals/inactive-ranges.md#inactive-id-ranges-after-the-switch)
- <a name="native-comparison-of-inactive-mtp-ranges"></a>[Native comparison of inactive MTP ranges](proposals/inactive-ranges.md#native-comparison-of-inactive-mtp-ranges)
- <a name="combined-native-comparison-of-inactive-mtp-ranges"></a>[Combined native comparison of inactive MTP ranges](proposals/inactive-ranges.md#combined-native-comparison-of-inactive-mtp-ranges)
- <a name="warmed-http-comparison-of-inactive-mtp-ranges"></a>[Warmed HTTP comparison of inactive MTP ranges](proposals/inactive-ranges.md#warmed-http-comparison-of-inactive-mtp-ranges)
- <a name="inactive-mtp-ranges-with-six-bit-drafting-over-http"></a>[Inactive MTP ranges with six-bit drafting over HTTP](proposals/inactive-ranges.md#inactive-mtp-ranges-with-six-bit-drafting-over-http)
- <a name="net-effect-of-full-fallback-with-wider-forecasts"></a>[Net effect of full fallback with wider forecasts](proposals/inactive-ranges.md#net-effect-of-full-fallback-with-wider-forecasts)
- <a name="http-confirmation-of-full-fallback-with-wider-forecasts"></a>[HTTP confirmation of full fallback with wider forecasts](proposals/inactive-ranges.md#http-confirmation-of-full-fallback-with-wider-forecasts)

## [DFlash2 vocabulary coverage and final verification depth](proposals/draft-coverage.md)

- <a name="skip-an-inactive-vocabulary-range-in-dflash2"></a>[Skip an inactive vocabulary range in DFlash2](proposals/draft-coverage.md#skip-an-inactive-vocabulary-range-in-dflash2)
  - <a name="interrupted-cpu-load-during-the-vocabulary-comparison"></a>[Interrupted CPU load during the vocabulary comparison](proposals/draft-coverage.md#interrupted-cpu-load-during-the-vocabulary-comparison)
- <a name="read-bf16-index-keys-directly-on-short-fills"></a>[Read BF16 index keys directly on short fills](proposals/draft-coverage.md#read-bf16-index-keys-directly-on-short-fills)
- <a name="replay-verification-depth-on-the-fixed-code-and-table-continuations"></a>[Replay verification depth on the fixed code and table continuations](proposals/draft-coverage.md#replay-verification-depth-on-the-fixed-code-and-table-continuations)
  - <a name="widen-when-the-first-three-masks-are-nearly-certain"></a>[Widen when the first three masks are nearly certain](proposals/draft-coverage.md#widen-when-the-first-three-masks-are-nearly-certain)
  - <a name="finish-a-short-remainder-in-one-verification-pass"></a>[Finish a short remainder in one verification pass](proposals/draft-coverage.md#finish-a-short-remainder-in-one-verification-pass)
  - <a name="results-on-all-16-fixed-histories"></a>[Results on all 16 fixed histories](proposals/draft-coverage.md#results-on-all-16-fixed-histories)

## [Formatted numbers and forecasts across lines](proposals/formatted-numbers.md)

- <a name="advancing-replay-of-formatted-numbers"></a>[Advancing replay of formatted numbers](proposals/formatted-numbers.md#advancing-replay-of-formatted-numbers)
- <a name="continue-a-formatted-prediction-onto-the-next-line"></a>[Continue a formatted prediction onto the next line](proposals/formatted-numbers.md#continue-a-formatted-prediction-onto-the-next-line)
- <a name="native-results-for-grouped-integers-and-rounded-decimals"></a>[Native results for grouped integers and rounded decimals](proposals/formatted-numbers.md#native-results-for-grouped-integers-and-rounded-decimals)
- <a name="warmed-http-results-for-grouped-integers-and-rounded-decimals"></a>[Warmed HTTP results for grouped integers and rounded decimals](proposals/formatted-numbers.md#warmed-http-results-for-grouped-integers-and-rounded-decimals)
- <a name="native-results-for-forecasts-across-a-newline"></a>[Native results for forecasts across a newline](proposals/formatted-numbers.md#native-results-for-forecasts-across-a-newline)
- <a name="warmed-http-results-for-forecasts-across-a-newline"></a>[Warmed HTTP results for forecasts across a newline](proposals/formatted-numbers.md#warmed-http-results-for-forecasts-across-a-newline)

## [Twelve- and sixteen-row verification](proposals/wide-verification.md)

- <a name="verify-longer-forecasts-in-a-single-pass"></a>[Verify longer forecasts in a single pass](proposals/wide-verification.md#verify-longer-forecasts-in-a-single-pass)
- <a name="native-timing-of-12--and-16-row-forecasts"></a>[Native timing of 12- and 16-row forecasts](proposals/wide-verification.md#native-timing-of-12--and-16-row-forecasts)
- <a name="http-timing-of-12--and-16-row-forecasts"></a>[HTTP timing of 12- and 16-row forecasts](proposals/wide-verification.md#http-timing-of-12--and-16-row-forecasts)
- <a name="integrated-wider-verification"></a>[Integrated wider verification](proposals/wide-verification.md#integrated-wider-verification)
- <a name="stream-routed-projections-at-twelve-rows"></a>[Stream routed projections at twelve rows](proposals/wide-verification.md#stream-routed-projections-at-twelve-rows)
- <a name="two-isolated-follow-ups-for-wider-verification"></a>[Two isolated follow-ups for wider verification](proposals/wide-verification.md#two-isolated-follow-ups-for-wider-verification)

## [Numeric extensions, repeated fragments and final blocks](proposals/extensions.md)

- <a name="extend-neural-drafts-after-three-matching-predictions"></a>[Extend neural drafts after three matching predictions](proposals/extensions.md#extend-neural-drafts-after-three-matching-predictions)
- <a name="six-bit-replay-of-numeric-extensions"></a>[Six-bit replay of numeric extensions](proposals/extensions.md#six-bit-replay-of-numeric-extensions)
- <a name="focused-table-confirmation-of-neural-extensions"></a>[Focused table confirmation of neural extensions](proposals/extensions.md#focused-table-confirmation-of-neural-extensions)
- <a name="extend-a-repeated-fragment-after-a-confident-neural-draft"></a>[Extend a repeated fragment after a confident neural draft](proposals/extensions.md#extend-a-repeated-fragment-after-a-confident-neural-draft)
- <a name="repeated-fragments-with-automatic-fallback"></a>[Repeated fragments with automatic fallback](proposals/extensions.md#repeated-fragments-with-automatic-fallback)
- <a name="short-final-blocks-after-numeric-forecasting"></a>[Short final blocks after numeric forecasting](proposals/extensions.md#short-final-blocks-after-numeric-forecasting)
- <a name="warmed-http-comparison-of-short-final-blocks"></a>[Warmed HTTP comparison of short final blocks](proposals/extensions.md#warmed-http-comparison-of-short-final-blocks)
