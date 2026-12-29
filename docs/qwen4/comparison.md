# Matched Qwen4 comparisons with Loom

[Qwen4 experiment history](README.md) · [Current tasks](../PLAN.md#3-current-qwen4-tasks)

Start with the [integrated comparison](comparison/integrated.md) for the
qualified build. The earlier comparisons show how draft precision, prefill
and predictor selection affected each workload.

- [Fixed-length decoding](comparison/integrated.md#fixed-work-in-gllg-order-at-bc68b54) measures throughput even when the engines generate different answers.
- [Non-streaming completion](comparison/integrated.md#non-streaming-completion-in-both-orders-at-bc68b54) separates the 138 identical answers from the full 200.
- [Warmed coding](comparison/integrated.md#warm-coding-in-both-orders-at-bc68b54) repeats the same prompts after a full warmup.
- [Streaming latency](latency/matched-streams.md#streaming-in-both-orders-at-bc68b54) measures first text and completion separately.

## [Short prefill, merged chunks and natural stops](comparison/early-prefill.md)

- <a name="short-prefill-adaptive-draft-filter-and-mtp-updates-0325986"></a>[Short prefill, adaptive draft filter and MTP updates (`0325986`)](comparison/early-prefill.md#short-prefill-adaptive-draft-filter-and-mtp-updates-0325986)
  - <a name="complete-answers"></a>[Complete answers](comparison/early-prefill.md#complete-answers)
  - <a name="fixed-work"></a>[Fixed work](comparison/early-prefill.md#fixed-work)
  - <a name="where-the-fixed-work-gaps-come-from"></a>[Where the fixed-work gaps come from](comparison/early-prefill.md#where-the-fixed-work-gaps-come-from)
- <a name="cold-chunk-merge-and-natural-stops-73fea66"></a>[Cold chunk merge and natural stops (`73fea66`)](comparison/early-prefill.md#cold-chunk-merge-and-natural-stops-73fea66)

## [Draft network and dense verification](comparison/draft-network.md)

- <a name="combined-draft-network-changes-187e2b8"></a>[Combined draft network changes (`187e2b8`)](comparison/draft-network.md#combined-draft-network-changes-187e2b8)
  - <a name="interrupted-natural-answer-run-at-187e2b8"></a>[Interrupted natural-answer run at `187e2b8`](comparison/draft-network.md#interrupted-natural-answer-run-at-187e2b8)
  - <a name="complete-answers-at-187e2b8"></a>[Complete answers at `187e2b8`](comparison/draft-network.md#complete-answers-at-187e2b8)
- <a name="dense-verification-overlap-0738177"></a>[Dense verification overlap (`0738177`)](comparison/draft-network.md#dense-verification-overlap-0738177)

## [Identical answers and fixed continuations](comparison/matched-answers.md)

- <a name="complete-answers-at-bef330f"></a>[Complete answers at `bef330f`](comparison/matched-answers.md#complete-answers-at-bef330f)
  - <a name="non-streaming-completion-in-both-orders"></a>[Non-streaming completion in both orders](comparison/matched-answers.md#non-streaming-completion-in-both-orders)
- <a name="fixed-continuation-capture-at-cad2f6c"></a>[Fixed continuation capture at `cad2f6c`](comparison/matched-answers.md#fixed-continuation-capture-at-cad2f6c)
  - <a name="same-token-count-different-text"></a>[Same token count, different text](comparison/matched-answers.md#same-token-count-different-text)
  - <a name="fixed-work-warmup-failure-at-15f2974"></a>[Fixed-work warmup failure at `15f2974`](comparison/matched-answers.md#fixed-work-warmup-failure-at-15f2974)

## [Six-bit drafting and compact confidence](comparison/draft-precision.md)

- <a name="reverse-order-fixed-work-at-ee52fac"></a>[Reverse-order fixed work at `ee52fac`](comparison/draft-precision.md#reverse-order-fixed-work-at-ee52fac)
- <a name="fixed-work-with-six-bit-drafting-at-93561b5"></a>[Fixed work with six-bit drafting at `93561b5`](comparison/draft-precision.md#fixed-work-with-six-bit-drafting-at-93561b5)
- <a name="isolate-compact-third-step-confidence-at-8c5f4a2"></a>[Isolate compact third-step confidence at `8c5f4a2`](comparison/draft-precision.md#isolate-compact-third-step-confidence-at-8c5f4a2)
- <a name="non-streaming-completion-at-746376c"></a>[Non-streaming completion at `746376c`](comparison/draft-precision.md#non-streaming-completion-at-746376c)

## [Integrated checks, throughput and completion times](comparison/integrated.md)

- <a name="combined-forecast-and-fallback-checks-at-bc68b54"></a>[Combined forecast and fallback checks at `bc68b54`](comparison/integrated.md#combined-forecast-and-fallback-checks-at-bc68b54)
  - <a name="fixed-work-in-lggl-order"></a>[Fixed work in L/G/G/L order](comparison/integrated.md#fixed-work-in-lggl-order)
  - <a name="interrupted-natural-answer-comparison-at-bc68b54"></a>[Interrupted natural-answer comparison at `bc68b54`](comparison/integrated.md#interrupted-natural-answer-comparison-at-bc68b54)
  - <a name="interrupted-fixed-work-comparison-at-bc68b54"></a>[Interrupted fixed-work comparison at `bc68b54`](comparison/integrated.md#interrupted-fixed-work-comparison-at-bc68b54)
  - <a name="non-streaming-completion-in-lggl-order-at-bc68b54"></a>[Non-streaming completion in L/G/G/L order at `bc68b54`](comparison/integrated.md#non-streaming-completion-in-lggl-order-at-bc68b54)
  - <a name="fixed-work-in-gllg-order-at-bc68b54"></a>[Fixed work in G/L/L/G order at `bc68b54`](comparison/integrated.md#fixed-work-in-gllg-order-at-bc68b54)
  - <a name="sensitivity-of-the-priority-queue-to-predictor-cost"></a>[Sensitivity of the priority queue to predictor cost](comparison/integrated.md#sensitivity-of-the-priority-queue-to-predictor-cost)
  - <a name="non-streaming-completion-in-both-orders-at-bc68b54"></a>[Non-streaming completion in both orders at `bc68b54`](comparison/integrated.md#non-streaming-completion-in-both-orders-at-bc68b54)
  - <a name="warm-coding-comparison-at-bc68b54"></a>[Warm coding comparison at `bc68b54`](comparison/integrated.md#warm-coding-comparison-at-bc68b54)
  - <a name="warm-coding-in-both-orders-at-bc68b54"></a>[Warm coding in both orders at `bc68b54`](comparison/integrated.md#warm-coding-in-both-orders-at-bc68b54)
