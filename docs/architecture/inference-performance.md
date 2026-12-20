# Learning inference performance with M3

Start with the [M3 quickstart](../../README.md). Measure prompt processing
(prefill), time to first token, and subsequent decode separately. A faster
decoder can still lose a complete request if its prefill or speculative catchup
is expensive. Load, warmup, reset and output stopping policy must also be recorded.

## Why prefill and decode need different kernels

Prefill processes many prompt rows together: matrix–matrix operations reuse a
weight tile across rows, increasing arithmetic intensity (operations per byte).
Single-sequence decode processes one new row: matrix–vector operations often
spend more time moving compressed weights than doing arithmetic. A model with
35B total parameters and roughly 3B activated per token does not read all 35B
each step. This model routes to eight of 256 experts per layer, alongside shared
and dense projections and the output head. More concurrent rows can reuse an
expert only when their routes overlap.

Bits per value include quantization scales and metadata: Q8_0 is 8.5, not 8;
hipfire's installed MQ4 group is 136 bytes per 256 values, or 4.25 bits/value.
A rough single-pass payload is `dense + shared + head + 8/256 × expert bytes`.
Dividing bytes by sustainable bandwidth gives an optimistic time scale, not an
exact prediction. Cache hits, repeated transactions, KV reads, activation traffic
and dequantization all matter. Summing logical tensor bytes is not a measurement
of DRAM traffic.

## Share repeated metadata before changing precision

The [Q4_K integration](../comparisons/performance/m3-metadata-integration.md)
keeps the original 144-byte blocks and exact dot arithmetic. A wave32 owns a
row; each half-wave addresses one block. Lanes 0 and 16 independently load its
four metadata words and broadcast them within their own 16-lane subgroup.
Gate and up retain different pointers. Packed quant loads remain lane-varying.

The private qualification measured about **4–5% more full-engine decode
throughput** with exact full-logit and hidden-state trajectories. This is fewer
redundant metadata loads/unpacks and different compiler scheduling, not model
compression or proof of a 4–5% reduction in DRAM bytes. The production integration
checks the generated kernel bytes and measures a fresh pinned-stock comparison;
its result is distinct from the private candidate's improvement over old M3.

## What actually makes the installed hipfire faster?

The [runtime profile](../comparisons/performance/hipfire-runtime-profile.md) found:

* **Different precision:** MQ4 dense/shared/head matrices use 4.25 bits/value
  versus canonical Q8_0's 8.5. Even routing weights change from F32 to MQ4.
  The directory-based logical payload estimate is **1.566 GB/token**, versus
  about **2.747 GB** from the canonical major-weight table. The complete
  **2.751452 GB** directory estimate additionally includes small tensors, one
  embedding row and output norm; see the [accounting reconciliation](../comparisons/quantization/lower-bit-gguf-candidates.md).
  These are logical inventories, not distinct measured bandwidths.
* **Matrix kernels dominate:** roughly 81% of short-context device time in its
  HIP diagnostic is dense/shared/router, routed expert and head work. Packed
  layouts, coalesced readers and useful fusions matter more than file size alone.
* **PM4 replay:** about **11–12%** more throughput than hipfire's own HIP control
  with matching output IDs. This includes replay waits/cache policy; it is not
  an isolated CPU launch-overhead measurement or the explanation of the entire gap.
* **Smaller state:** effective Q8 K/V and Q8 DeltaNet state, versus our FP16 KV
  and F32 recurrent state. This is another numerical tradeoff, not lossless packing.

Historically, installed hipfire measured about **110 tok/s short and 102 at 8K** versus our
roughly **61/59**. Conversely native M3 prefill is around **2K tok/s** versus
hipfire around **1K** on long prompts. These studies are not paired identical
tokenization/precision/quality comparisons. Hipfire token segmentation differed,
and earlier quality failures remain recorded. Do not interpret the speed ratio
as a free, quality-equivalent improvement.

## A useful experiment sequence

1. Run M3, retain the read-only bundle manifest and `/health`, and time prefill
   and decode on fixed prompts and output budgets. Use the canonical chat API
   for functional tasks; a raw text prefix tests a different task.
2. Profile the actual matrix kernels in a separate isolated run. Instrumented
   times are diagnostic, not production throughput. Synchronization overlaps GPU
   execution and must not be added to kernel time.
3. Change one operator. Pair identical weights, inputs and state; verify outputs
   before timing. A new storage layout needs a kernel that consumes it efficiently.
4. Only then consider new weight mixtures, with the unchanged ≤1% relative-PPL
   gate **and no functional regression**, plus full memory accounting.

Two [lossless repacking prototypes](../prefill/canonical-weight-layout.md) and
the [HIP-graph alternatives](../comparisons/performance/native-submission-overhead.md) regressed;
the [Q6 candidate](../studies/quantization/targeted-precision.md) passed development quality screens but its operator achieved
only **0.58–0.70×** its control. Compression alone is not a speedup. Follow the
[performance ledger](../comparisons/performance/performance-ledger.md) and
[qualified comparison](../comparisons/engine/qualified-engine-comparison.md) to the
retained studies instead of repeating those failed assumptions.

M3 is the simple non-MTP baseline. M4 adds draft/verify/replay and prompt catchup;
acceptance rate alone cannot establish a complete-request speedup.
