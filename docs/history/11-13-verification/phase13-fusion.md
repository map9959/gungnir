# Phase 13: grouped feed-forward dispatches (GUNG-327)

## What can be saved?

The [Phase 12](phase12.md) essay kernel statistics include warm-up and
generation. The 12,000 `group_experts` calls averaged 1.73 µs each;
12,000 `qwen4_ffn_combine_decode_kernel` calls averaged 2.02 µs each.
At 40 calls per grouped pass those are about 69 and 81 µs of kernel
work. A fusion may also remove dispatch latency, but the gap under
profiling includes instrumentation overhead.

## Top-eight selection and grouping

Trial `eac2c7d` puts one wave per token in a single block for two to eight
rows. Share selected IDs in LDS, keep the original softmax and tie order,
and preserve every (token, rank) destination. The GPU test checked all
seven widths against separate selection, including repeated experts that
need multiple groups. The essay oracle matched 300/300 tokens with zero
prompt top-64 KL and maximum error. The 12-cycle verification sweep
passed at widths 1/2/3/4/8/12/16.

Capture 40 identical selection/grouping pairs or 40 fused calls in a HIP
graph on the router test inputs. Time 100 graph replays per leg with HIP
events. After one warm-up per arm use ABBA then BAAB. Microseconds for
40 layers, median over four legs:

| Rows | Two launches per layer | Fused | Saved |
|---:|---:|---:|---:|
| 2 | 352.89 | 223.30 | 129.59 |
| 3 | 352.79 | 222.74 | 130.05 |
| 4 | 353.54 | 222.21 | 131.33 |
| 8 | 353.95 | 225.55 | 128.40 |

These repeated synthetic inputs isolate graph overhead and kernel work.
The estimated 0.13 ms would be less than 0.5% of a 28 ms essay cycle.

Warm [native essay](phase12.md#integrated-qualification-gung-318), three timed
generations per leg. Phase 12 A versus trial B, 151 cycles in each leg.

| Order | A leg medians (tok/s) | B leg medians (tok/s) | A pooled | B pooled |
|---|---|---|---:|---:|
| ABBA | 68.947, 69.444 | 69.782, 69.744 | 69.433 | 69.752 |
| BAAB | 69.407, 68.678 | 69.746, 69.759 | 69.395 | 69.749 |

Across 12 generations per arm the median rose from 69.408 to 69.749
tok/s (+0.49%). Ranges were 66.614–69.474 and 68.617–69.789. A1's
first timed generation had eight major faults and 1,777,664 bytes read.
Removing it leaves A at 69.409. Every B leg median beat every A leg
median. The change reuses the original selection and grouping routines.

The four-predictor test passed 16 verification rows, two rejected spans
and subsequent AR replay with zero KL. A separate essay trace included
both warm-up and measured generation (302 cycles total). Phase 12 issued
12,694 selection and 12,000 grouping calls, totaling 126.53 ms. The trial
issued 12,000 combined calls and 694 solo selections, totaling 89.61 ms.
That removes 12,000 dispatches and saves 0.122 ms of summed GPU time per
cycle, consistent with the graph microbenchmark.

The router-only build `83c26e4` passed the full 29 frozen checks
(4,188/4,188 greedy tokens, zero top-64 KL) and mixed-slot rollback.
Its 2,112 cached FP32-reference score logs matched Phase 12 byte for
byte. Cached replay uses one row, so the multi-row operator and MTP
checks above are essential.

HTTP C4, three valid trials per fresh server, steady tok/s by leg:

| Order | A: Phase 12 | B: fused router |
|---|---|---|
| ABBA | 126.32, 125.45 | 125.84, 126.83 |
| BAAB | 124.93, 107.86 | 129.77, 129.90 |

The median of leg medians rose from 125.19 to 128.30. Every session
read 1.52–1.86 GB including warm-up. The slow A4 and paging make the
effect size uncertain. Keep the fusion for its repeatable essay gain.

## Combined fixed-prompt comparison

Compare Phase 12 with `c4480aa` (router + GDN) via `gungnir-verify-width
"$MODEL" 24`, ABBA then BAAB. Each leg runs a warm-up and two timed
repetitions per width. All 112 timed observations had zero major faults
and zero storage reads. The commit sequence at each width was identical
across both builds. Medians include proposal, verification and rollback.

| Rows | Phase 12 ms/cycle | Phase 13 ms/cycle | Commits per 24 cycles | Phase 13 tok/s |
|---:|---:|---:|---:|---:|
| 1 | 18.622 | 18.586 | 24 | 53.80 |
| 2 | 24.042 | 23.801 | 42 | 73.53 |
| 3 | 28.385 | 28.170 | 48 | 71.00 |
| 4 | 32.554 | 32.340 | 52 | 67.00 |
| 8 | 42.758 | 42.345 | 167 | 164.33 |
| 12 | 54.446 | 54.094 | 198 | 152.51 |
| 16 | 65.840 | 65.528 | 227 | 144.34 |

Eight rows improved by 0.97% in cycle time and still led the wider
policies in committed tokens per second. Keep four predictors with the
existing draft cap. Fixed-prompt throughput excludes HTTP, initial
prefill and first-token delivery; the C4 milestone uses HTTP only.

## Down projection and weighted combine

Single-row decode already accumulates in rank order. Extending that
kernel by giving each token its own blocks would lose weight reuse.
At width eight, the [captured routes](phase12-controls.md#route-replay)
average 32.21 four-entry groups for 64 assignments. The grouped path
writes and rereads 64 × 2,048 FP32 outputs, or 1 MiB per layer. Each
Q5_K down matrix is 2,048 × 512 × 176 / 256 = 720,896 bytes.
Processing 31.79 additional matrices would add about 21.9 MiB of logical
weight loads per layer, even before considering Q6_K. Cache hits affect
physical traffic in both directions.

Keep grouped down separate unless a proposed tile can retain reuse and
produce every rank needed by a deterministic reduction. A token-private
extension of the single-row kernel fails this screen.
