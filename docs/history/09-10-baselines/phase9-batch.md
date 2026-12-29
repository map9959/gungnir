# Qwen 4 shared drafting and rollback (GUNG-269, GUNG-278)

`--speculative-slots` remains opt-in above four. The server still defaults to
at most four predictors. Keep the Qwen 3.6 scheduler policy and single-request
Qwen 4 graph chain unchanged.

## Why batch the predictor?

Before this change, a packed verification round launched a separate blk.40
chain and waited for its token readback for every drafting slot. A 65,536 ×
2,048 Q6_K shortlist contains 105 MiB of weights. Four single-row projections
therefore visit 420 MiB per draft step. A four-row projection can save 315 MiB
of logical reads, or roughly 1.5 ms at 220 GB/s. This estimate excludes cache
reuse and launch costs.

`draft_spans` keeps token inputs and outputs in verification order on the GPU.
Each depth packs the remaining active slots into one attention, FFN and output
projection batch. Embedding, four-stream EH, and argmax still run per slot.
Each row addresses its own predictor KV and index cache. One readback finishes
all drafts for the CPU PLE lookup. Trunk verification and commit retain their
own synchronization points. A depth-zero span fills predictor KV from the
previous hidden state so that it can resume drafting after a row shortage.

## Capacity and scheduling

Decode scratch must hold **rows**, including speculative positions. With three
slots the previous four-row minimum was insufficient: the baseline scheduler
check failed at `save trunk res_hc: invalid argument`. Scratch now covers the
larger of the AR and speculative widths, bounded by the configured row limit
and retaining four rows for solo calls. Dense verification uses canonical slot
order with three bits per slot for width (zero means absent). This avoids
truncating the first spans of a wide graph key. Results scatter back to caller
order. Sparse dispatch and graph eviction policy are unchanged.

A span of width R uses R−1 snapshots: the final state is already live. Each
snapshot holds 30 GDN states, their convolution histories and optional PLE
history (63.09375 MiB with PLE). After weights, histories and scratch, the
engine checks remaining cap and free memory above reserve. The pool fits up
to `min(3 × predictors, floor(3 × max_batch_rows / 4))` snapshots, with a
three-snapshot minimum for solo verification. Startup reports `snapshot_rows`;
its bytes are included in `other`. Normal admission checks still apply and
later graph allocations can change free memory.

The scheduler reserves an anchor for each ready decoder, then allocates one
draft per eligible slot per pass in rotating order. Snapshot capacity, spare
rows, adaptive depth, output limit and queue space bound allocation. Two or
three predictors may take two passes; four or more take one. At 16 active
clients and a 16-row limit the scheduler uses AR. Direct API calls exceeding
the row or snapshot budget fall back to individual verification.

## Checks

Use the first shard of Qwen4-35B-A3B-UD-Q4_K_XL as `$MODEL`:

```sh
scripts/run_gpu.sh -- ctest --test-dir build -R qwen4 --output-on-failure
scripts/run_gpu.sh -- build/gungnir-batch-test "$MODEL" --mtp
scripts/run_gpu.sh -- build/gungnir-batch-test "$MODEL" --mtp --wide
scripts/run_gpu.sh -- build/gungnir-batch-test "$MODEL" --mtp --long
scripts/run_gpu.sh -- build/gungnir-batch-test "$MODEL" --mtp --scheduler
scripts/run_gpu.sh -- build/gungnir-batch-test "$MODEL" --mtp --repack mq4
```

The Qwen 4 kernel CTest passed. At original precision, the three-slot test
matched isolated greedy tokens and lengths across depths 0–3, including two
rejected spans, a skipped draft followed by renewed speculation, and slot
reuse. Subsequent AR logits had maximum KLD 0. Solo-to-batch transitions
matched greedy tokens with worst KLD 0.00002444. The separate original-path
comparison gave prefix 0/9 on prompt A (73 tokens split into 32/32/9 versus
contiguous prefill); B/C/D matched 5/5, 5/5 and 3/3. The identical-chunk AR
control had zero maximum absolute error and KLD. These checks use the same
engine at matching precision; they do not establish independent model parity.

The native wide test replayed 16 verification rows from eight predictors in
permuted caller order. Mixed MTP matched isolation (two rejected spans,
subsequent AR KLD 0). The separate wide AR test reported maximum KLD
7.58e−13 or less, maximum absolute error 2.87e−6 or less and SNR 138.80 dB.
The three-slot stalled-reader, cancellation and reuse test passed with
121/45 drafts. MQ4 separately matched isolated mixed MTP through six rejected
spans (subsequent AR KLD 0; worst transition KLD 0.00001967). Its contiguous
prefill diagnostic gave 1/9, 5/5, 0/5 and 3/3 respectively.
Both sets of short contiguous diagnostics reproduced on `7e9c8c1`. The native
long run matched isolation across the QSA threshold and after three rejected
spans (maximum KLD 0 for both; contiguous diagnostic 1/5 long, 5/5 short).
MQ4 scheduler cancellation/reuse passed with 103/43 drafts.

## Warm server measurements

`7e9c8c1` (A) versus `759bed7` (B), gfx1151, ROCm clang 22.0.0. Run the
server and client under one `scripts/run_gpu.sh --bench` lock, restarting
the server in A/B/B/A order. Use `--mode m4 --parallel 16 --ctx 512 --depth 3
--draft-vocab 65536 --speculative-slots 8 --repack none --batch-stats` and
`gungnir-concurrent local 1` on the same port. Each server gets a two-client
warmup and one burst at each width in ascending order. Each stream has 33
prompt tokens and 64 outputs. Aggregate output tok/s includes prefill. Values
are medians [min, max] of two bursts per build.

| Clients | Original weights A | Original weights B |
| ---: | ---: | ---: |
| 1 | 46.55 [44.63, 48.48] | 45.17 [44.30, 46.03] |
| 2 | 72.89 [71.91, 73.86] | 76.16 [75.32, 77.00] |
| 4 | 105.40 [101.23, 109.56] | 117.16 [116.78, 117.54] |
| 8 | 56.79 [55.89, 57.68] | 137.77 [131.43, 144.12] |
| 16 | 148.95 [117.90, 180.00] | 109.15 [22.86, 195.43] |

The native four-client gain was 11.2%. At eight clients, the old four-snapshot
limit forced individual verification. Shared drafting plus shared verification
raised throughput by 2.43×. This comparison uses eight predictors on both
builds; it does not show that enabling eight beats the default AR fallback.
The candidate used 12 snapshot rows and 25.46 GiB allocated versus 24.97 GiB
for A. At 16 clients, the first B burst had a 7.37 s maximum gap and the
first A burst had a 2.00 s median first token. The cause is unknown.

A focused native ABBA repeat (`--clients 16`) gave A 189.53 [173.81,
205.24] and B 167.67 [166.76, 168.57] tok/s. The extreme gap did not recur,
but B remained slower. Across all four bursts per build the 16-client medians
were 176.90 and 167.67 tok/s (−5.2%). The final A and B server logs reported
zero drafts at 16 clients; the last B burst spent 849 ms on the large prefill
versus 304 ms for A. The full-width warmup check below revisits this result.
Keep wider speculation opt-in and recheck this width before changing defaults.

Separate MQ4 ABBA with four predictors and `--clients 4`: A 121.77
[118.99, 124.56], B 122.89 [122.83, 122.94] tok/s. The ranges overlap;
there is no clear MQ4 speedup. Keep the default predictor count unchanged.

## Dispatch trace

With ROCm 7.2.1 profiling libraries and CSV export, run `scripts/run_gpu.sh
--profile "$PWD/prof" -- build/gungnir-batch-test "$MODEL" --wide --mtp
--scheduler`. Both runs reported 121/45 drafts on the two completing streams.
Filtering `qwen4_q6k_gemv_kernel` to grid size 2,097,152 isolates the 65,536-row
draft shortlist from full-vocabulary projections. Including cancelled work,
A issued 171 one-row dispatches (104.09 ms total); B issued 139 one-row and
16 two-row dispatches (97.82 ms total), covering the same 171 rows. B collected
`SQ_WAVES` for these kernels: 65,536 waves per dispatch for both sizes, 40/56
VGPRs respectively and no scratch or LDS. The two-row kernel averaged 632 µs
versus 631 µs for one row on B. These are individual traces with different
instrumentation; use the unprofiled ABBA results for throughput.

## Saturated AR: full-width warmup

To separate first use of the 16-row graph from repeated execution, keep the
same native server settings and compare `7e9c8c1` (A) with `759bed7` (B).
Run a separate A/B/B/A sequence per predictor count, one process per letter,
under `scripts/run_gpu.sh --bench`. With each server listening on the client
port, use `gungnir-concurrent local 4 --clients 16 --raw`. Discard the built-in
two-client warmup and **all of burst 1**. Use the raw rows for bursts 2–4;
the client's aggregate summary includes burst 1. Each measured burst has
16 streams × 64 output tokens. Their start time is the same barrier release,
so burst tok/s is `1024 / max(latency_seconds)`. There are six measured
bursts per build per predictor count.

Match the 16 server `--batch-stats` records per burst in completion order
after excluding the first 18 requests. Use the largest queue, prefill and
first-token times in each burst. The interval from last first token to last
completion is approximated by `max(total_ms) − max(ttft_ms)`; request start
times differ slightly. This isolates the shared decode portion better than
the earliest stream's decode rate, which includes other streams' prefill.
Server stages overlap and should not be summed.

| Predictors | Build | Output tok/s [min, max] | Queue ms | Prefill ms | First token ms | Decode interval ms |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 4 | A | 205.77 [198.85, 206.23] | 82.5 | 314.4 | 422.8 | 4554.6 |
| 4 | B | 206.03 [200.38, 206.24] | 82.2 | 314.5 | 423.0 | 4544.0 |
| 8 | A | 206.36 [205.22, 206.92] | 81.9 | 315.9 | 424.2 | 4540.4 |
| 8 | B | 206.26 [203.63, 206.51] | 82.1 | 315.1 | 423.7 | 4539.8 |

All 384 measured streams completed, with zero drafts, cancellations or
errors. Table entries are medians over six bursts. B differed from A by
+0.13% with the default four predictors and −0.05% with eight. The discarded
first 16-client bursts ranged from 165.73 to 206.27 tok/s on A and 159.62
to 206.33 on B. The earlier single-burst comparison mixed variable first-use
costs with steady-state throughput; the cause of the 7.37 s gap remains
unknown. **The 16-client slowdown did not reproduce after full-width warmup.**
Neither prefill nor shared decode showed a consistent penalty, so no runtime
or correctness changes were made.

A allocated 24.96/24.97 GiB at startup (four/eight predictors); B allocated
25.46 GiB in both cases with 12 snapshot rows. The 32 GiB cap and 2 GiB
reserve were unchanged. Device-wide VRAM usage sampled at readiness and
after the bursts stayed below 26.70 GiB; GTT usage stayed at 132.7 MiB and
server process swap was zero at those points. These are endpoint samples,
not a continuous peak measurement.
