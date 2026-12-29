# Phase 10.11: four concurrent Qwen4 requests

## Packed GDN experiment

Base `ade98dc`, gfx1151, ROCm clang 22.0.0. The trial passes a table of
live state pointers, rollback slices, row offsets and widths by value to
the two GDN kernels. The second grid dimension selects an independent
sequence. Four spans increase the recurrence grid from 32 to 128 blocks
and the convolution grid from 64 to 256. Across 30 layers that replaces
240 GDN dispatches with 60. Token order within each span, snapshot writes,
solo verification and AR are unchanged.

Baseline `rocprofv3 --kernel-trace --stats` (ROCm 7.2.1 profiling runtime):
four simultaneous `BatchScheduler::generate` calls, each with 50 input
tokens (distinct fixed prefixes and the C4 lighthouse prompt), 16 outputs,
context 1,024, depth three and shortlist 65,536. From the first shortlist
projection through the eighth wide target head, 10,270 dispatches summed
to 397.99 ms. Grouped expert gate/up and down accounted for 201.73 ms
(50.7%), the target heads 23.59 ms and the 1,920 GDN launches 20.51 ms
(5.2%). Each recurrence grid had 32 blocks of 512 threads, 64 VGPRs,
8,704 bytes LDS per block and no scratch. At most 32 of 40 CUs could
participate in one grid. These are dispatch metadata and kernel durations;
they exclude launch gaps and do not measure achieved occupancy. Profiling
more than doubled end-to-end time, so use unprofiled runs for throughput.

Five CTests matching `qwen4|concurrent` passed. Original UD-Q4_K_XL weights,
`gungnir-batch-test MODEL --mtp` with these additional flags:

| Model | Flags | Result |
| --- | --- | --- |
| Qwen4 | `--four` | 16 verification rows, two rejected spans, subsequent AR max KLD 0 |
| Qwen4 | `--long` | QSA transition KLD 0, three and seven rejected spans, four sparse pooled block rollbacks, AR max KLD 0 |
| Qwen4 | `--scheduler` | Stalled reader, cancellation and reuse passed (121 drafted, 45 accepted) |
| Qwen3.6 | `--four` | Six rejected spans, AR max KLD 0, transition greedy match, worst transition KLD 0.0001341 |

These compare against isolated execution at matching precision and chunking.
The separate Qwen4 original-path diagnostic still gave 0/9 on short prompt
A, as in [Phase 9](phase9-batch.md). B/C/D matched 5/5, 5/5 and 3/3; both
long-test prompts matched 10/10.

### Four-stream proxy

Under one `scripts/run_gpu.sh --bench` lock, restart the server in A/B/B/A
order with the Phase 9 release as A. Use `--mode m4 --depth 3 --parallel 4
--speculative-slots 4 --max-batch-rows 16 --ctx 1024 --draft-vocab 65536
--repack none --batch-stats` and `gungnir-concurrent local 3 --clients 4
--raw` (33 prompt tokens, 64 outputs). A temporary host timer around
`Qwen4Engine::batch_speculate_multi` records width, accepted drafts and
elapsed time through synchronous commit in both arms. No extra GPU fences.
Rates below are per-process medians over three bursts after the built-in
two-client warmup. Cycle means exclude the first four-client burst, use
only four width-two spans and exclude inter-burst gaps from host timings.

| Arm | Burst tok/s | Steady tok/s | TTFT p95 ms | Gap p95 ms | Warm cycle ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 117.06 | 136.52 | 264.5 | 55.6 | 48.83 |
| Packed GDN | 120.59 | 140.01 | 259.2 | 49.4 | 47.99 |
| Packed GDN | 121.41 | 140.81 | 258.4 | 49.6 | 48.02 |
| A | 119.86 | 139.18 | 259.6 | 52.5 | 48.54 |

Median process steady rate rose from 137.85 to 140.41 tok/s (+1.9%).
The 137 warm eight-row calls per arm averaged about 48.69 vs 48.00 ms,
with 70–72% draft acceptance. Between consecutive calls within those
bursts, the owner spent about 12–14 µs outside the engine, including
logging and publication. This bounds the opportunity for optimizing the
host scheduler in steady decode; the engine time includes GPU work,
dispatch, readbacks and synchronization.

### Full C4

Repeat A/B/B/A with `a70bf42` as B, no host timer and the
[standard C4 client](../../architecture/continuous-batching.md#loom-p4-and-c4-decode-workloads):
`gungnir-concurrent local 1 --loom c4 DIR`. Each server completed three
full warmups and one timed pass. All 16 timed streams returned 400 tokens
with zero cancellations or errors.

| Arm | Steady tok/s | Accepted / drafted | Max server TTFT ms |
| --- | ---: | ---: | ---: |
| A | 117.25 | 630 / 973 | 305.5 |
| Packed GDN | 116.54 | 626 / 981 | 298.0 |
| Packed GDN | 120.48 | 642 / 959 | 314.5 |
| A | 117.81 | 633 / 974 | 312.6 |

Median steady rate was 117.53 vs 118.51 tok/s (+0.8%). The ranges
overlap, and acceptance varied with timestamped prompts. The first B
warmup ran at just 45.81 tok/s for an unknown reason; the next two
reached 108.00 and 111.56. **Exclude packed GDN from integration.**
The shorter proxy cycles did not translate into a clear C4 win.
`a70bf42` remains available on the experiment branch.

### Separate striped expert-down comparison

Build `13c3afb` in isolation and repeat the four-stream proxy against the
same unmodified release. Neither arm includes packed GDN. Before timing,
the stripe build passed the same five CTests and four model-backed checks
above, with identical greedy diagnostics and KLD results. This change
assigns 16 output rows per expert entry per block on Q5_K and Q6_K down
projections.

| Arm | Burst tok/s | Steady tok/s | TTFT p95 ms | Gap p95 ms | Warm cycle ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 116.08 | 132.76 | 257.0 | 55.5 | 49.59 |
| Stripe | 114.15 | 142.70 | 400.4 | 107.3 | 45.99 |
| Stripe | 114.65 | 135.53 | 712.9 | 47.8 | 47.69 |
| A | 117.14 | 139.27 | 1,600.2 | 50.2 | 48.40 |

The median of process means for warm eight-row verification fell from
48.99 to 46.84 ms (−4.4%). The median of steady rates rose from 136.02
to 139.11 tok/s (+2.3%), while burst throughput fell from 116.61 to
114.40 tok/s (−1.9%). All 48 measured streams finished. The first burst
of each process was slowest, ranging from 62.59 to 100.08 tok/s across
both arms. Even the second burst on the first stripe process had a
400 ms maximum TTFT. The shorter warm cycles support a verification
benefit, but the noisy burst results cannot establish a latency win.
This proxy does not measure full C4 or the two optimizations together.

## What fits in one verification pass

With four ready predictors, the scheduler reserves four anchor rows. Its
one-draft limit then uses four more rows and four rollback snapshots. The
16-row trunk and 12-snapshot pool could hold four spans of width four, but
that would triple draft work and snapshot writes. At 63.09375 MiB per
snapshot, the extra eight writes alone cost 504.75 MiB per round. Deeper
drafts only pay off when the target accepts enough consecutive tokens.
Measure committed tokens per second, including corrections and rollback.
For example, at 65% first-draft acceptance, adding a second draft for
every slot at the same conditional acceptance would increase expected
commits per slot from 1.65 to 2.0725. That permits at most 25.6% extra
round time before losing throughput. The second depth also needs another
predictor pass and four additional expert routes of eight assignments
per layer. Conditional acceptance is unmeasured here; retain the depth
cap and existing adaptive allocation for smaller ready sets.

The scheduler already rotates the first decoder, admits waiting requests in
order, and checks output space before allocating speculative rows. The GPU
owner waits for commit before it publishes results or recycles a slot.
Keep those boundaries for cancellation and stalled readers. In particular,
an empty output queue on another stream does not authorize extra writes to
a blocked stream.

## Arrivals during decode

There is already a decode turn between bounded prefill batches. With the
default settings a long prompt gets up to 256 tokens per turn. Chunks of
at most 64 tokens can share a prefill pass with a total budget of 1,024.
The first request does not wait for more arrivals. A staggered burst can
therefore pay for a solo prefill and a shared prefill, with a decode turn
between them. Including the first decoder in that second prefill would
change its numerical path: prefill consumes BF16 activations and updates
prompt histories, while speculative decode quantizes activations and may
restore intermediate recurrent state. A fused pass would need separate
history updates, causal bounds and predictor handoff. It would also only
affect the beginning of a synchronized C4 burst, outside most of the
steady overlap window.

## Shared DFlash2

The current block drafter verifies 5–8 rows per sequence. Four minimum
blocks require 20 rows and 16 snapshots. Even the smallest block exceeds
both limits. Two depth-seven blocks fit the row limit but require 14
snapshots. Two depth-six blocks and two ordinary anchors fit exactly.
That last layout could rotate block eligibility, subject to acceptance,
output space and the actual allocated snapshot count.

Sharing immutable draft weights is feasible. Each participating sequence
would need its own 10 MiB feature KV ring, committed cursor and fallback
state. The five trunk taps must scatter only committed rows into the
correct ring. The current multi-slot MTP path assumes at most four rows
per span in its output stride, depth loop and graph key (width eight
cannot fit three bits). Extending it would also require testing mixed
rejection offsets, sparse attention, cancellation, slot reuse and the
fallback to MTP. Keep the single-stream guard until these contracts hold.

### Two width-five hybrid slots plus two width-three MTP slots (analysis only)

This mix fits **exactly**: `5 + 5 + 3 + 3 = 16` target rows, with
`4 + 4 + 2 + 2 = 12` snapshots (757.125 MiB). All four anchors are present.
At context 1,024 the original-weight four-predictor release server reported
24.33 GiB allocated, including 12 snapshots. Assuming serialized drafting
and reuse of scratch, adding a single roughly 401 MiB draft file, 40 MiB
of tap storage, two 10 MiB rings and the loader's 24 MiB scratch allowance
puts the estimate near 24.8 GiB. This leaves room under 32 GiB with a 2 GiB
reserve. This is a sizing estimate; check actual free memory, graph growth
and allocation limits before admission.

* The DFlash2 allocation branch currently forces **seven** snapshots.
  Retain the shared 12-row pool, check the actual capacity, and shorten
  spans under pressure. A width-five span fits the three-bit graph key,
  but exceeds the four-row output stride, request validation and default
  GDN verification width. Use wider storage and kernels before admitting it.
* Route only the two MTP spans through the shared predictor. `propose`
  always writes eight tokens including the anchor, scores seven positions
  with the full head and synchronizes. Use isolated scratch and copy just
  the first five rows per hybrid span. Writing directly into the packed
  tile would overwrite the next span. Two serial proposals still pay for
  14 masked positions to verify eight.
* Warm each hybrid ring from its own prompt and accepted trunk rows,
  maintaining its MTP cache for fallback. Fixed hybrid slots need two
  rings; rotating eligibility across all four would require keeping all
  four histories warm or rebuilding them. Reclaim spare rows when a slot
  falls back, stalls, cancels or reaches its output limit. Compare accepted
  tokens per wall second and per-stream gaps before enabling this mix.
