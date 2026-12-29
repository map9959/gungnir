# Phase 9: Qwen4 performance experiments

Baseline: `7e9c8c1`, Qwen4-35B-A3B-UD-Q4_K_XL (two shards), `gfx1151`, 100 W.
Keep the 32 GiB allocation cap and 2 GiB reserve. Measure original weights
first. Report lossy MQ4 and Q8 KV separately.

## Workstream decisions

| Phase | Ticket | Decision and evidence |
|---|---|---|
| 9.0 | GUNG-267 | Keep [matched HTTP workloads](#matched-http-workloads), [profiling](#profiling) and [independent checks](../../qwen4/reference.md). External KL remains above threshold. |
| 9.1 | GUNG-268 | Enable [contextual drafting](phase9-head.md) at 16K for eligible heads. Preserve 65K and reject [full-width normalization](phase9-norm.md). |
| 9.2 | GUNG-269 | [Batch MTP drafts](phase9-batch.md) across slots and size verification scratch for all rows. |
| 9.3 | GUNG-270 | Retain existing routed kernels after [prefill](phase9-moe.md) and [decode](phase9-decode-expert.md) trials. |
| 9.4 | GUNG-271 | Keep [4K blocks and upload events](phase9-prefill-batching.md). |
| 9.5 | GUNG-272 | Keep [shared gate fusion](phase9-prefill.md) and [Q8 prefetch](phase9-dense.md) on measured shapes. |
| 9.6 | GUNG-273 | Keep [screening](phase9-head.md) offline; verify against the full target vocabulary. |
| 9.7 | GUNG-274 | Keep [adaptive depth](phase9-depth.md) with [per-query reduction boundaries](phase9-kv-parity.md). |
| 9.8 | GUNG-275 | Keep [per-span sparse routing](phase9-qsa.md); reject sparse graph capture. |
| 9.9 | GUNG-276 | Keep [four-head sharing](phase9-qsa.md); long-context unions grew without exhausting workspace. |
| 9.10 | GUNG-277 | Offer [DFlash2](phase9-dflash2.md) explicitly; [prose slowed](phase9-hybrid-int.md). |
| 9.11 | GUNG-278 | Keep [four predictors by default](phase9-batch.md); wider speculation is optional. |
| 9.12 | GUNG-279 | Report [combined correctness](#combined-correctness-checks) separately from HTTP performance. |

## Release HTTP comparison

`d50ee95` passed 35/35 CTests, all four long rollback configurations
and 716/716 internal oracle tokens (384 cross-model, 32 real 8K, 300 essay)
with zero prompt KLD and maximum logit difference. The server ran at 100 W
with M4 depth 3, FP16 KV and 65,536 draft rows. Use the [client commands](../../architecture/continuous-batching.md#loom-p4-and-c4-decode-workloads)
with a fresh server per row, one slot except C4 (four slots and four
predictors). Loom's published original-weight results use 123 W.
MQ4 is lossy. All rates are tok/s.

| Workload | Timed samples per layout | Original | MQ4 | Loom original |
|---|---:|---:|---:|---:|
| Short decode | 3 | 60.92 | 70.44 | 93.5 |
| 2K decode | 4 prompts | 51.49 | 59.93 | 93.8 |
| 32K decode | 1 | 52.43 | 4.44 | 89.7 |
| C4 steady overlap | 3 passes | 118.02 | 131.61 | 211.2 |
| 1K prefill | 2 | 2,045.01 | 1,642.97 | 3,173 |
| 2K prefill | 2 | 1,991.84 | 2,018.93 | 3,582 |
| 8K prefill | 2 | 2,051.04 | 1,845.73 | 4,067 |
| 16K prefill | 2 | 1,855.58 | 1,614.93 | 4,186 |
| 32K prefill | 2 | 235.25 | 1,226.06 | 4,218 |

All six short requests completed 300 tokens from 29 inputs. Original
rates were 53.66, 60.92 and 60.92 tok/s; MQ4 gave 62.49, 70.44 and
70.45 tok/s. Original-weight C4 reached 55.9% of Loom's rate. The 2K client accepted
all four streams per layout, including an MQ4 response with 212 completion
tokens and 211 text events. The 32K decode requests each returned 128
tokens from 33,389 inputs after 192.34 s (original) and 59.80 s (MQ4)
to first text. The separate 33,409-token prefill panel recorded these
latencies and server `read_bytes` deltas from readiness through all three
requests, including warm-up:

| Layout | Warm-up (s) | Timed 1 (s) | Timed 2 (s) | Storage reads (GB) |
|---|---:|---:|---:|---:|
| Original | 26.69 | 115.29 | 184.88 | 20.91 |
| MQ4 | 178.71 | 35.48 | 22.12 | 25.92 |

These severe slowdowns are included. Process counters alone cannot
attribute the delay to a file or distinguish kernel time from paging.
None of the HTTP comparisons against historical runs are paired ABBA.

### 32K memory pressure follow-up

Repeat `pf32k` with original weights and `32k` with MQ4 on the same
`d50ee95` binaries with `--ctx 33792`. Keep these repeats separate from
the release panel. Snapshot the server's `/proc/PID/stat` field 12 and
`/proc/PID/io` `read_bytes`, plus host `/proc/pressure/memory` `full total`
and `/proc/vmstat` `pswpout`, at readiness and after the client exits.
The deltas cover warm-ups and both timed requests together.

| Workload | Timed TTFT (s) | Timed tok/s | Server major faults | Server reads (GB) | Host full memory stalls (s) | Pages swapped out |
|---|---|---|---:|---:|---:|---:|
| Original prefill | 28.68, 165.34 | 1,164.74, 202.06 | 151,817 | 14.43 | 49.25 | 106,665 |
| MQ4 decode | 28.14, 95.27 | 51.88, 57.42 | 76,481 | 10.49 | 19.85 | 16,575 |

The original prefill warm-up took 23.02 s. The timed median was 683.40
tok/s. Both MQ4 decode requests completed 128 tokens. The earlier 4.44
tok/s MQ4 decode result did not recur, but first-text latency remained
highly variable. The counters confirm host memory pressure during the
repeat. They cannot assign stalls to a particular request, mapping or
kernel, or establish the cause of the earlier 4.44 tok/s result.

## Combined correctness checks

The integration build with DFlash2 (`e69a338`), PLE upload events
(`81ade7b`) and the draft transition correction (`d50ee95`), without
experimental sparse replay, passed 35/35 CTests. The following checks
matched 1,700/1,700 generated tokens. Each prompt's top-64 KLD and maximum
logit difference were zero against its corresponding Gungnir M3 reference.

| Original weights | Check | Greedy tokens |
|---|---|---:|
| Qwen4 and Qwen3.6 | M4, 65,536 draft rows, 512/2,048/4,096 inputs | 384/384 |
| Qwen4 | M3, real 8,143-token input against serialized baseline | 32/32 |
| Qwen4 | M4 essay, 256/16,384/65,536 draft rows | 900/900 |
| Qwen4 | DFlash2 depth 7, numbers/prose/tool/2K boundary | 384/384 |

`--mtp --long` passed both schedules with original and MQ4 weights,
each with FP16 and Q8 KV. All nine pooled block rollbacks across the four
configurations left subsequent AR KLD at zero. Both models passed the
`--mtp --four` invocation. Qwen3.6's transition KL peaked at 0.0001341.
The [independent CPU comparisons](../../qwen4/reference.md#cached-forced-replay)
still fail the 0.001 full-vocabulary KL gate on all three inputs.

## Matched HTTP workloads

Use the [pinned client inputs and commands](../../architecture/continuous-batching.md#loom-p4-and-c4-decode-workloads)
with `--repack none`, M4 depth 3 and `--draft-vocab 65536`. The following
are initial measurements on `7e9c8c1` except for 32K, which requires the
larger KV stride in `7de3cd5`. [Loom's published rates](https://huggingface.co/loom-fun/Qwen4-35B-A3B-UD-Q4_K_XL-loom/blob/main/info.json)
use 123 W; Gungnir ran at 100 W. All rates are tokens per second.

These historical measurements predate the [pinned upload fix](phase9-prefill-batching.md#five-chunk-test).
Any request with more than two queued prefill chunks could reuse a host
buffer prematurely. Treat those rates as observations of the old system;
they cannot establish a speedup on identical output.

| Workload | Prompt tokens | Timed samples | Gungnir original | Loom original |
| --- | ---: | ---: | ---: | ---: |
| Short decode | 29 | 1 | 53.88 | 93.5 |
| 2K decode | 2,005–2,215 | 4 | 52.00 | 93.8 |
| 32K decode | 33,389 | 1 | 48.00 | 89.7 |
| C4 overlap, one predictor | four timestamped prompts | 3 | 103.19 | 211.2 |
| 1K prefill | 1,128 | 2 | 1,928 | 3,173 |
| 2K prefill | 2,205 | 2 | 1,832 | 3,582 |
| 8K prefill | 8,181 | 2 | 1,756 | 4,067 |
| 16K prefill | 16,615 | 2 | 1,595 | 4,186 |
| 32K prefill | 33,409 | 2 | 1,375 | 4,218 |

The short and 32K requests completed 300 and 128 tokens respectively. The
four 2K prompts each completed 256 tokens at 43.77, 52.10, 51.89 and 72.86
tok/s. The untruncated 32K request took 27.09 s to first text. At the same
33,792-position capacity the 4K frozen reference matched 64/64 with zero
top-64 KLD. That reference checks the changed stride at 4K only.

With lossy MQ4, the same 33,389-token request completed 128 tokens in
128 text events at 45.42 tok/s after 68.55 s to first text (`7de3cd5`).
Both 32K decode figures are single samples. Neither first-text time is
a `pf32k` measurement: that workload uses a separate prompt and warm-up.

The stride-fixed MQ4 prefill controls used the same prompt counts as the
original-weight table. Each has one timed request after warm-up. The 32K
row uses the successful retry after an initial timeout.

| MQ4 | 1K | 2K | 8K | 16K | 32K |
|---|---:|---:|---:|---:|---:|
| TTFT (s) | 0.601 | 1.203 | 4.790 | 10.771 | 31.800 |
| Prefill tok/s | 1,877.40 | 1,832.37 | 1,708.10 | 1,542.56 | 1,050.60 |

At 8K the two timed first-text latencies were 4.659 and 4.657 seconds.
The baseline 16K warm-up completed in 12.51 seconds, but the first timed
request timed out. A fresh 16K run with the longer client timeout gave
10.39 and 10.44 s after a 10.38 s warm-up. At 32K the unmodified baseline
returned HTTP 500. The table excludes failed requests.

With the stride fix, the 32K prefill warm-up took 24.31 s. The timed
requests took 23.89 and 24.71 s (1,398.51 and 1,352.28 tok/s). Server
`/proc/PID/io` showed 3.61 GiB of storage reads across the three requests
after readiness. That total cannot identify which request or file caused
the reads. An earlier run timed out before first text at 90 seconds.

An intermediate `bd04ea5` run illustrates why warm and cold samples need
separate reporting. The 33,409-token prefill warm-up took 116.81 s and the
next request took 20.24 s; server storage reads grew by 19.19 GiB across
the pair. The distinct 32K decode request took 98.69 s to first text.
The [PLE page-fault trial](phase9-ple-io.md) did not reproduce that pressure
during ABBA. No change to the memory mapping policy was retained.

The original-weight C4 run used `7de3cd5`, `--parallel 4 --speculative-slots 1`,
five full warm-ups and three timed passes (103.19, 95.17 and 104.10 tok/s).
All twelve timed streams completed 400 tokens. With one predictor and four
live requests, the scheduler uses shared autoregressive decode.

Four concurrent MQ4 requests with `--parallel 4 --speculative-slots 1`
completed 400 tokens each. One timed run after one warm-up measured
1,591 overlapping tokens in 14.466 s (109.98 tok/s). On the original
four-predictor build, the same workload failed during the trunk state copy:
four slots provided scratch for four rows while verification needed eight.
Discard incomplete streams. `f0e81a4` sizes scratch for verification as well
as the number of resident requests. With `gungnir-batch-test "$MODEL"
--mtp --four`, the integrated fix passed both 4×2 and 4×4 verification
and replay on original and MQ4 weights. The mixed schedule exercised two
and six rejected spans respectively, with zero subsequent AR KLD against
isolated execution at the same chunk sizes.

### Four-predictor C4 overlap

The batched draft build with 12 rollback rows completed all 24 timed
streams (400 tokens each) using `--parallel 4 --speculative-slots 4
--ctx 1024 --batch-stats`. Both layouts reached nine verification rows.
These runs used `--warmups 1`, shorter than the default C4 warm-up.

| Weights | GPU GiB | Three timed overlap rates (tok/s) | Median | Accepted / drafted |
| --- | ---: | --- | ---: | ---: |
| Original | 24.63 | 113.54, 116.00, 115.16 | 115.16 | 1,876 / 2,932 |
| MQ4 | 25.82 | 122.41, 125.33, 126.21 | 125.33 | 1,876 / 2,953 |

Original throughput reached 54.5% of Loom's published 211.2 tok/s. The
one-predictor and four-predictor measurements used different warm-ups and
timestamped prompts; their difference is descriptive only.

## Original-weight optimization checks

The [four-head QSA prefill](phase9-qsa.md) also improved original weights.
Comparing `7e9c8c1` (A) with `b4fcc3f` (B), `--mode m3 --prompt-tokens 8192
--max-tokens 8 --warmup 1 --reps 2`, the A/B/B/A process medians were
1,830.77 / 1,894.99 / 1,893.51 / 1,822.34 tok/s. Across four timed samples
per build, median prefill rose from 1,826.49 to 1,894.36 tok/s (+3.7%).
The GPU kernel test passed, all eight greedy tokens matched and both KLD
and maximum absolute logit difference were zero. One B decode sample dropped
to 36.40 tok/s; the other three were 47.96–48.05. These short generations
measure prefill and cannot establish steady decode throughput.

See also the [Q8 register prefetch](phase9-dense.md) and [batching and
fusion](phase9-prefill.md) trials. Their effects overlap; measure the
combined build separately.

### Combined prefill and decode

Compare `7e9c8c1` (A) with `bd04ea5` (B) under `--bench`, original weights,
`--mode m4 --draft-vocab 65536 --prompt-tokens N --max-tokens 64 --warmup 1
--reps 3`. Each entry is a process median in tok/s. Changes compare means
of the two medians per build. The frozen M3 checks matched 192/192 tokens
with zero top-64 KLD and maximum logit difference. GPU allocation fell
from 24.516 to 24.306 GiB. The build passed 34/34 CTests.

| Input | Prefill A/B/B/A | Change | Decode A/B/B/A |
| ---: | --- | ---: | --- |
| 512 | 1805 / 1856 / 1863 / 1809 | +2.9% | 107.20 / 107.05 / 106.91 / 106.80 |
| 2048 | 2042 / 2206 / 2194 / 2052 | +7.5% | 101.55 / 101.78 / 101.77 / 101.75 |
| 4096 | 1962 / 2173 / 2172 / 1962 | +10.7% | 101.39 / 101.47 / 101.39 / 101.18 |

Across all six samples per build, prefill ranges for A → B were 1734–1849
→ 1788–1914, 1836–2132 → 2092–2309 and 1941–1988 → 2171–2211.
All runs accepted every draft. Decode changed by less than 0.2% on these
synthetic inputs. This comparison predates the split-KV correction and
does not establish prose throughput or sparse rollback correctness.

## Release batching regression

The `d50ee95` single-stream science lesson control used `--single` with
three timed runs, one slot and 4,608 context. Each entry gives median
TTFT ms / decode tok/s / total seconds.

| Layout | 33 | 512 | 2,048 | 4,096 |
|---|---:|---:|---:|---:|
| Original M3 | 79 / 50.72 / 1.321 | 276 / 50.46 / 1.525 | 914 / 48.38 / 2.216 | 1,847 / 48.22 / 3.154 |
| Original M4 | 79 / 52.07 / 1.293 | 289 / 66.63 / 1.247 | 933 / 58.71 / 2.007 | 1,894 / 59.93 / 2.945 |
| MQ4 M3 | 78 / 62.68 / 1.086 | 281 / 61.80 / 1.300 | 987 / 58.78 / 2.059 | 1,985 / 58.56 / 3.060 |
| MQ4 M4 | 79 / 65.85 / 1.035 | 293 / 69.76 / 1.194 | 994 / 59.51 / 2.053 | 2,005 / 61.63 / 3.027 |

`d50ee95` used the README's original-weight M4 burst protocol: 16 slots,
512 context each, four predictors, depth three, 65,536 draft rows. Burst
rates are median aggregate tok/s over four repetitions [min, max].
The sustained run used three turns per client. Both models completed
172 timed requests each, including 48 sustained responses. At 16 clients
burst first-text latency (p50/p95) was 413/431 ms for Qwen4 and 350/354 ms
for Qwen3.6. Sustained latencies were 412/423 and 347/349 ms, respectively.

| Model | 1 | 2 | 4 | 8 | 16 | Sustained 16 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 | 48.12 [45.89, 48.49] | 73.54 [73.19, 74.42] | 115.71 [105.12, 116.11] | 155.56 [139.34, 156.08] | 206.33 [181.53, 206.54] | 206.43 |
| Qwen3.6 | 80.69 [80.65, 80.89] | 93.91 [92.42, 94.20] | 142.10 [141.20, 145.49] | 182.23 [180.92, 182.80] | 235.48 [234.95, 235.55] | 235.64 |

Qwen3.6 stayed within 0.8% of the historical README M4 rates. Qwen4
one-client throughput was 4.1% below the earlier 50.2, and four clients
were 3.9% above 111.4. These are separate runs, without interleaving.
The 16-client numbers include queueing and prefill; use C4 for Loom's
four-way steady-state comparison.

## Regression baseline

The [science lesson](../../architecture/continuous-batching.md) control on `bd04ea5` used
`--single`, three timed repetitions per prompt, 64 output tokens, one slot
and 4,608 context. Values are median TTFT in ms / decode tok/s. These
precede the split-KV and pinned upload fixes and are historical controls.

| Layout and mode | 33 | 512 | 2,048 | 4,096 |
|---|---:|---:|---:|---:|
| Original M3 | 79 / 50.88 | 275 / 50.53 | 914 / 48.44 | 1,847 / 48.24 |
| Original M4 | 80 / 52.09 | 291 / 67.41 | 936 / 58.68 | 1,883 / 59.92 |
| MQ4 M3 | 78 / 62.65 | 282 / 61.80 | 987 / 58.73 | 2,020 / 58.52 |
| MQ4 M4 | 80 / 66.40 | 296 / 69.83 | 998 / 59.49 | 2,042 / 61.62 |

On `bd04ea5` (before the split-KV correction), original-weight Qwen3.6 M4
with 16 slots, four predictors, 512 context per slot and 65,536 draft rows
completed the README burst panel. Four repetitions at 1/2/4/8/16 clients
gave medians of 80.82 / 93.90 / 142.67 / 181.14 / 234.45 aggregate tok/s.
At 16 clients, first text was 351/355 ms (p50/p95). One sustained
`--clients 16 --turns 3` run gave 234.81 tok/s. All 172 timed requests
completed 64 outputs from 33 input tokens. All six rates were within
0.4% of the historical README row; these are separate runs, not ABBA.

Original weights, M4 depth 3, 65,536 draft rows, 64 output tokens,
`--prompt-tokens N --warmup 1 --reps 3`. The Qwen3.6 file is from the
**MTP** distribution (`b8efbbec`); the similarly named non-MTP distribution
has a different tensor layout. Qwen4 uses the two shards from `252c8a4e`.

| Model | Input | Prefill tok/s | Decode tok/s | Decode range |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 | 512 | 1813 | 107.23 | 106.72–107.31 |
| Qwen4 | 2048 | 2045 | 101.68 | 101.68–102.84 |
| Qwen4 | 4096 | 1968 | 101.42 | 101.38–101.45 |
| Qwen3.6 | 512 | 2284 | 132.58 | 132.57–132.69 |
| Qwen3.6 | 2048 | 2951 | 128.66 | 128.46–129.12 |
| Qwen3.6 | 4096 | 2869 | 124.90 | 124.60–124.95 |

All six M4 checks matched the M3 reference at 64/64 generated tokens
with zero prompt top-64 KLD. Draft acceptance was 100% on these repetitive
inputs. This tests regression against the engine itself; see the independent
reference procedure below for external comparisons.

The longer printing-press essay exposes a difference that these prompts
miss. With the same 65,536-row draft budget, baseline M4 first disagreed
with M3 at output 61. [Full-width MTP normalization](phase9-norm.md)
did not resolve that difference and lowered observed prose throughput
by 5.91%. We retained per-stream normalization. GNOR's KLD describes
the prompt prediction only; check the greedy prefix separately.

The [split-KV correction](phase9-kv-parity.md) in `5250f55` gives each
query the same reduction boundaries it would use alone. The isolated fix
restored 300/300 M3 tokens for both 256 and 65,536 draft rows. The corrected
65,536-row continuation took 151 cycles instead of 140 and ran 6.06% slower.
Treat earlier prose rates as historical measurements of a different output.

At `f0e81a4`, `gungnir-batch-test "$MODEL" --mtp --wide` and the separate
`--mtp --scheduler` check passed on both original-weight models. With
identical prefill chunks, maximum AR KLD versus isolated execution was
7.58e−13 or less. The streams matched after six rejected spans on Qwen3.6
and two on Qwen4. Both passed stalled-reader, cancellation and reuse checks.
Changing the prompt chunk boundaries still affected greedy output: Qwen3.6
matched 4/5 on B, Qwen4 matched 0/9 on A. See the [batching experiments](phase9-batch.md)
for the separate Qwen4 baseline reproduction and transition tolerances.

## Reproducing the diagnostics

Set `MODEL` to the first GGUF shard. Use the Release build from the README.

```sh
scripts/run_gpu.sh --bench -- build/gungnir-bench \
  --model "$MODEL" --mode m4 --depth 3 --draft-vocab 65536 \
  --prompt 'Write a detailed 300-word essay about the history of the printing press.' \
  --max-tokens 300 --stop-eos --warmup 1 --reps 3 --spec-stats
```

`spec_by_depth` contains one entry per timed repetition and actual draft
depth used by standalone Qwen4 MTP. The first token comes from prefill.
For a fixed-length run without early termination:

* `sum(cycles + accepted)` is output length minus one.
* `sum(depth * cycles)` is total drafts proposed.
* `rejected_cycles` counts cycles with a mismatch, including partial accepts.
  `above_prefix` counts first mismatches where the verified token ID is at
  least the positive `--draft-vocab` limit. For a contiguous prefix, these
  predictions were impossible. A larger shortlist can still mispredict them.
  For the [contextual 16K Q6_K draft](phase9-head.md#context-shortlist-gpu-trial)
  this counter measures IDs above the equivalent contiguous prefix. Some of
  those IDs can be in the draft set, so it cannot measure exclusions there.
* `draft_ms`, `verify_ms`, and `commit_submit_ms` are **totals** in host
  wall time per bucket. The first two include the existing transfers and waits.
  Commit measures submission only; outstanding device work can appear in
  the next draft. No additional synchronization is inserted.

Compare against `--draft-vocab 0` for full-vocabulary drafting. Use
`--prompt-tokens 2048` separately to reproduce the repetitive synthetic
workload. Its acceptance rate is unsuitable for predicting essay throughput.
Use [external reference checks](../../qwen4/reference.md) and an unchanged
baseline's `--dump-oracle` / candidate's `--check-oracle` before comparing
timings. Repeat for Qwen3.6 when touching shared kernels.

### Shortlist coverage on the printing press essay

Using the command above with two timed repetitions on `2fd1349`, the
65,536-row prefix measured 64.72 tok/s versus 56.77 for the full vocabulary.
This is a diagnostic comparison, not an interleaved performance gate. The
last prefix run had 140 verification cycles, 159 accepted drafts, and 81
cycles with a mismatch. In 11 of those 81 the target ID was outside the
prefix. Drafting took 397 ms and verification 4,215 ms. The full-vocabulary
run needed 142 cycles and 891 ms of drafting. Expanding the shortlist
alone did not improve acceptance on this prompt (52.82% versus 51.82%).

## Profiling

```sh
scripts/run_gpu.sh --profile "$OUT/trace" -- build/gungnir-bench \
  --model "$MODEL" --mode m3 --prompt-tokens 2048 --max-tokens 1 --warmup 0 --reps 1
scripts/run_gpu.sh --profile "$OUT/waves" --pmc SQ_WAVES,SQ_INSTS_VALU -- \
  build/gungnir-bench --model "$MODEL" --mode m3 --prompt-tokens 2048 \
  --max-tokens 1 --warmup 0 --reps 1
```

Check that the profiler actually emitted kernel records. Use a ROCm runtime
with profiler registration enabled. Choose counters supported by the installed
SDK and collect incompatible sets in separate passes. Counter collection
can serialize dispatches; time the unprofiled binaries separately in warm
old/new/new/old order with `--bench`.

### Baseline kernel trace

With `--mode m4 --depth 3 --draft-vocab 65536 --prompt-tokens 2048
--max-tokens 24 --reps 1 --warmup 0`, split the trace at the first
`qwen4_argmax_stage2_kernel`. The 1,462 dispatches through that event
accounted for 1,346 ms of kernel time. The subsequent six verification
cycles accepted 17/17 drafts and accounted for 232 ms of kernel time.
These are profiled durations from one synthetic run, unsuitable for
estimating production throughput.

One 382 ms dispatch (#670) dominates the raw dense total of 767.5 ms.
The other 39 dispatches with the same grid took 1.39–1.75 ms each.
Excluding that outlier from both numerator and denominator leaves 964 ms:

| Prefill kernel group | Kernel ms | Share excluding #670 |
| --- | ---: | ---: |
| Q8 dense BF16 WMMA 128×128, epilogue 0 | 385.5 | 40.0% |
| Routed gate/up and down WMMA | 233.4 | 24.2% |
| HC combine/norm and pre-gate | 116.0 | 12.0% |
| GDN scan and gate | 58.3 | 6.0% |
| Flash attention | 41.9 | 4.3% |

The dense kernel used 224 VGPRs, 40 KiB LDS and zero scratch. At 64 KiB
LDS per CU, only one such workgroup fits. Prioritize dense WMMA alongside
the routed expert experiments and validate with unprofiled ABBA.

Repeating with `--max-tokens 1 --warmup 1 --reps 3` confirmed the split:
958–963 ms total kernel time, 385–389 ms dense and 234–240 ms routed per
timed prefill. A separate M3 `--pmc SQ_WAVES,SQ_INSTS_VALU` pass counted
1,241,984 waves and 9,199,690,800 VALU instructions across the 340 dense
Q8 dispatches. Kernel tracing worked with a profiler-enabled HIP/HSA runtime;
counter collection also required a compatible AQL profiling library. Check
both when a trace is empty or counter setup aborts during queue creation.

Repeat the M3 counter command with `--pmc FETCH_SIZE` and `--pmc WRITE_SIZE`
in **separate** output directories. On this GPU requesting both at once
exceeded hardware collection limits (ROCm error 38). Summing the SDK's
KiB values across each pass, including initialization kernels:

| Kernel group | Dispatches per pass | Fetch GiB | Write GiB |
| --- | ---: | ---: | ---: |
| Q8 dense 128×128, epilogue 0 | 340 | 13.42 | 4.67 |
| Routed gate/up and down WMMA | 80 | 13.89 | 1.56 |
| Hyperconnection kernels (`hc_`) | 246 | 7.06 | 4.02 |
| Other | 718 | 8.12 | 3.90 |
| Total | 1,384 | 42.49 | 14.15 |

All dense and routed samples were nonzero. Four HC write records and
42 fetch / 257 write records in the other group reported zero. The table
uses the reported values without imputing missing traffic. These counts
reflect cache effects and exclude host page faults.

### Prose decode profile

On `7de3cd5`, trace the printing press command above with `--max-tokens 96
--warmup 0 --reps 1`. After the first argmax, 51 cycles accepted 44 of 99
drafts. Of 1,708 ms summed kernel time, routed gate/up and down took 576 ms,
Q8 GEMV 385 ms, HC down/up 242 ms and Q6_K heads 191 ms. The raw totals
include one 35.83 ms HC down call and one 9.28 ms head projection. Tracing
increased wall time considerably; use unprofiled rates for comparison.

The three-query Q8 GEMV with 12,288 output rows averaged 126.68 µs across
780 calls, with 40 VGPRs and no scratch. Reading its 12,288 × 2,048 Q8_0
weights once per call implies 211 GB/s of logical weight traffic. This
estimate includes scales and does not measure cache hits or DRAM traffic.
