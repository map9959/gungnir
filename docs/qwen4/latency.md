# Qwen4 time to first text (GUNG-571)

[Qwen4 experiment history](README.md) · [Current tasks](../PLAN.md#3-current-qwen4-tasks)

Baseline `ec14d85`, original Q4_K_XL and Q8_0 DFlash2, FP16 KV,
automatic drafting and greedy verification. On the [138 matched
answers](../history/34-43-serving/phase43.md#where-identical-answers-take-longer), 3.14 of
the 4.12 extra seconds occurred before the first visible text.
The ten longest prompts contributed 1.70 seconds of that difference.

On the [integrated streaming runs](latency/matched-streams.md#streaming-in-both-orders-at-bc68b54),
Gungnir reached first text 2.87% sooner and finished 1.63% sooner than
Loom across 138 identical answers. The [early delivery experiment](latency/first-token.md#publish-the-first-verified-id-while-preparing-speculation)
explains why these two times can move independently.

## [Draft cache and short prompt projections](latency/short-prefill.md)

- <a name="avoid-overwritten-dflash2-ring-entries"></a>[Avoid overwritten DFlash2 ring entries](latency/short-prefill.md#avoid-overwritten-dflash2-ring-entries)
- <a name="packed-projections-for-the-second-chunk"></a>[Packed projections for the second chunk](latency/short-prefill.md#packed-projections-for-the-second-chunk)
- <a name="short-expert-tiles"></a>[Short expert tiles](latency/short-prefill.md#short-expert-tiles)
- <a name="short-q8-projections"></a>[Short Q8 projections](latency/short-prefill.md#short-q8-projections)
- <a name="matched-streaming-comparison"></a>[Matched streaming comparison](latency/short-prefill.md#matched-streaming-comparison)

## [Merged prefill and medium prompts](latency/merged-prefill.md)

- <a name="one-cold-prefill-for-medium-remainders"></a>[One cold prefill for medium remainders](latency/merged-prefill.md#one-cold-prefill-for-medium-remainders)
- <a name="medium-prompts-narrow-hc-and-router-grids"></a>[Medium prompts: narrow HC and router grids](latency/merged-prefill.md#medium-prompts-narrow-hc-and-router-grids)
- <a name="packed-projection-schedule-on-merged-requests"></a>[Packed projection schedule on merged requests](latency/merged-prefill.md#packed-projection-schedule-on-merged-requests)
- <a name="matched-streaming-after-the-packed-reader-a47bc0f"></a>[Matched streaming after the packed reader (`a47bc0f`)](latency/merged-prefill.md#matched-streaming-after-the-packed-reader-a47bc0f)

## [Draft encoder batching and Q8 precision](latency/draft-encoder.md)

- <a name="batch-complete-groups-in-the-draft-encoder"></a>[Batch complete groups in the draft encoder](latency/draft-encoder.md#batch-complete-groups-in-the-draft-encoder)
  - <a name="full-q8-dots-for-dflash2-prompt-history"></a>[Full Q8 dots for DFlash2 prompt history](latency/draft-encoder.md#full-q8-dots-for-dflash2-prompt-history)
  - <a name="streaming-with-full-q8-dots"></a>[Streaming with full Q8 dots](latency/draft-encoder.md#streaming-with-full-q8-dots)
  - <a name="full-q8-dots-during-a-complete-ring-refresh"></a>[Full Q8 dots during a complete ring refresh](latency/draft-encoder.md#full-q8-dots-during-a-complete-ring-refresh)
  - <a name="reverse-order-retrieval-with-full-ring-encoding"></a>[Reverse-order retrieval with full-ring encoding](latency/draft-encoder.md#reverse-order-retrieval-with-full-ring-encoding)

## [Greedy selection and early streaming](latency/first-token.md)

- <a name="prompt-final-greedy-selection"></a>[Prompt-final greedy selection](latency/first-token.md#prompt-final-greedy-selection)
- <a name="publish-the-first-verified-id-while-preparing-speculation"></a>[Publish the first verified ID while preparing speculation](latency/first-token.md#publish-the-first-verified-id-while-preparing-speculation)
- <a name="integrated-streaming-checks-2819403"></a>[Integrated streaming checks (`2819403`)](latency/first-token.md#integrated-streaming-checks-2819403)
  - <a name="matched-first-text-in-reverse-order"></a>[Matched first text in reverse order](latency/first-token.md#matched-first-text-in-reverse-order)
  - <a name="first-text-confirmation-in-original-order"></a>[First-text confirmation in original order](latency/first-token.md#first-text-confirmation-in-original-order)

## [Deferred MTP work and packed activations](latency/packed-state.md)

- <a name="internal-gdn-state-layout"></a>[Internal GDN state layout](latency/packed-state.md#internal-gdn-state-layout)
- <a name="defer-mtp-prompt-projections-beyond-the-dense-attention-window"></a>[Defer MTP prompt projections beyond the dense attention window](latency/packed-state.md#defer-mtp-prompt-projections-beyond-the-dense-attention-window)
  - <a name="integration-with-the-draft-network-7becb28"></a>[Integration with the draft network (`7becb28`)](latency/packed-state.md#integration-with-the-draft-network-7becb28)
  - <a name="keep-deferred-mtp-prompt-rows-in-place"></a>[Keep deferred MTP prompt rows in place](latency/packed-state.md#keep-deferred-mtp-prompt-rows-in-place)
- <a name="keep-packed-hc-output-on-layers-without-draft-taps"></a>[Keep packed HC output on layers without draft taps](latency/packed-state.md#keep-packed-hc-output-on-layers-without-draft-taps)
- <a name="reuse-packed-activations-for-the-router-and-shared-expert"></a>[Reuse packed activations for the router and shared expert](latency/packed-state.md#reuse-packed-activations-for-the-router-and-shared-expert)
  - <a name="combined-streaming-comparison-at-b69babb"></a>[Combined streaming comparison at `b69babb`](latency/packed-state.md#combined-streaming-comparison-at-b69babb)

## [Attention layout and routed prefill](latency/attention.md)

- <a name="dense-attention-value-transpose"></a>[Dense attention value transpose](latency/attention.md#dense-attention-value-transpose)
  - <a name="retrieval-with-xor-indexing"></a>[Retrieval with XOR indexing](latency/attention.md#retrieval-with-xor-indexing)
  - <a name="retrieval-with-padding"></a>[Retrieval with padding](latency/attention.md#retrieval-with-padding)
- <a name="contiguous-stores-for-routed-down-projections"></a>[Contiguous stores for routed down projections](latency/attention.md#contiguous-stores-for-routed-down-projections)
- <a name="q6_k-scale-loads-in-routed-prefill"></a>[Q6_K scale loads in routed prefill](latency/attention.md#q6_k-scale-loads-in-routed-prefill)

## [Short Q8, expert and GDN kernels](latency/short-kernels.md)

- <a name="short-q8-projections-with-2048-input-channels"></a>[Short Q8 projections with 2,048 input channels](latency/short-kernels.md#short-q8-projections-with-2048-input-channels)
  - <a name="warmed-streaming-with-2048-input-channels"></a>[Warmed streaming with 2,048 input channels](latency/short-kernels.md#warmed-streaming-with-2048-input-channels)
- <a name="gdn-beta-and-alpha-on-medium-prompts"></a>[GDN beta and alpha on medium prompts](latency/short-kernels.md#gdn-beta-and-alpha-on-medium-prompts)
- <a name="reuse-the-long-gateup-decoder-on-short-expert-tiles"></a>[Reuse the long gate/up decoder on short expert tiles](latency/short-kernels.md#reuse-the-long-gateup-decoder-on-short-expert-tiles)
  - <a name="integrated-short-expert-decoder-f35a302"></a>[Integrated short expert decoder (`f35a302`)](latency/short-kernels.md#integrated-short-expert-decoder-f35a302)
- <a name="short-fp32-gdn-scan"></a>[Short FP32 GDN scan](latency/short-kernels.md#short-fp32-gdn-scan)
  - <a name="integrated-short-scan-2095fea"></a>[Integrated short scan (`2095fea`)](latency/short-kernels.md#integrated-short-scan-2095fea)

## [Shared feed-forward inputs and matched streaming](latency/matched-streams.md)

- <a name="matched-streaming-at-bef330f"></a>[Matched streaming at `bef330f`](latency/matched-streams.md#matched-streaming-at-bef330f)
  - <a name="reverse-order-streaming-at-bef330f"></a>[Reverse-order streaming at `bef330f`](latency/matched-streams.md#reverse-order-streaming-at-bef330f)
  - <a name="interrupted-natural-panel"></a>[Interrupted natural panel](latency/matched-streams.md#interrupted-natural-panel)
- <a name="one-packed-input-for-all-ffn-projections"></a>[One packed input for all FFN projections](latency/matched-streams.md#one-packed-input-for-all-ffn-projections)
- <a name="interrupted-streaming-comparison-at-1b1c573"></a>[Interrupted streaming comparison at `1b1c573`](latency/matched-streams.md#interrupted-streaming-comparison-at-1b1c573)
- <a name="matched-streaming-at-ee52fac"></a>[Matched streaming at `ee52fac`](latency/matched-streams.md#matched-streaming-at-ee52fac)
- <a name="streaming-in-lggl-order-at-bc68b54"></a>[Streaming in L/G/G/L order at `bc68b54`](latency/matched-streams.md#streaming-in-lggl-order-at-bc68b54)
- <a name="streaming-in-both-orders-at-bc68b54"></a>[Streaming in both orders at `bc68b54`](latency/matched-streams.md#streaming-in-both-orders-at-bc68b54)
