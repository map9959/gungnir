# Phase 13: cooperative hyperconnections (GUNG-323)

**Reverted.** The cooperative grid slowed warm essay decode in both
orders. Keep the Phase 12 kernels.

The [Phase 12](phase12-hc.md) native Q8 path already folds postprocessing
into collapse. Reprocessing the Phase 12 essay trace gives 3.123 ms of
HC kernels per verification (last 151 passes; 1/33/77/40 passes at widths
1/2/3/4). Of that, 3.015 ms spans 78 eligible combine, down and up triples.
Reaching 2.6 ms requires about 6.7 µs less kernel time per triple.
Dispatch gaps are separate and sensitive to tracing.

## Experiment

Trial `199b4a5` on `c813190`, Release, ROCm Clang 22.0.0, gfx1151
(map9959). `GUNGNIR_HC_GRID=1` selects one cooperative launch for
combined native Q8 down/inject and up at widths 1–4. The engine queries
cooperative support and per-width residency before capture, caps LDS
at 64 KiB/CU and falls back below 64 resident blocks. PLE boundaries,
standalone normalization, wider batches and prefill stay split.

Each block has 256 threads. First, one block per token and stream
updates the residual and publishes inverse RMS, Q8 bytes and scales.
After grid synchronization, each block handles two down rows with the
original four waves per row. A second grid barrier precedes the existing
64-block up epilogue, including ordered normalization replay, injection
and the optional FP32 write for attention and draft taps. This removes
156 dispatches per target pass while retaining global intermediate buffers.

## Correctness

`qwen4-kernels` passed. All four widths used 130 blocks. After 16
consecutive graph replays at each width, the residual, injection,
quantized down inputs and scales, all 260 projected values, finite
FP32 mix and Q8 mix with scales matched the three-launch path exactly.
The existing Q8 up test against CPU measured 65.00–65.23 dB SNR and
maximum error ≤0.00092.

The four-slot MTP test passed isolated greedy parity and transitions
at depths 0–3, with 16 verification rows, two rejected spans and maximum
AR KLD zero. Its separate original-path prefix diagnostic was 0/9, 5/5,
5/5, 3/3 as in Phase 12. Frozen MTP checks matched 716/716 greedy IDs:
essay 300, code/reason/JSON 128 each and the serialized long reference
32 at context 9,216. Initial top-64 KLD and maximum logit difference
were zero on all five. These check engine parity only; the independent
CPU and FP32 comparisons belong to GUNG-320.

## Model timing

Original Qwen4-35B-A3B-UD-Q4_K_XL, FP16 KV, full target head, M4
depth 3, 65,536 draft rows, 8,448 context, 300-token printing-press
essay with `--stop-eos --memory-stats --spec-stats`. Under the exclusive
benchmark lock, use the same binary with the switch unset (A) or enabled
(B), one warm-up and three measured requests per fresh process.

| Leg | Decode tok/s median [min, max] | Mean W |
|---|---:|---:|
| A1 | 69.360 [69.170, 69.373] | 79.8 |
| B1 | 68.336 [60.640, 68.612] | 81.3 |
| B2 | 68.586 [68.577, 68.592] | 82.3 |
| A2 | 69.352 [69.348, 69.364] | 82.0 |
| B3 | 68.549 [67.771, 68.559] | 82.3 |
| A3 | 69.372 [69.342, 69.385] | 81.9 |
| A4 | 69.365 [69.331, 69.366] | 82.0 |
| B4 | 68.543 [67.801, 68.556] | 81.9 |

Means of leg medians fell 1.29% in ABBA and 1.19% in BAAB.
Median untraced verification time per cycle rose from 26.026 to
26.360 ms across the 12 requests per arm, while draft time stayed
near 2.51 ms.
All legs reported 148 accepted of 307 drafted in 151 cycles (0.98
accepted per cycle), 23.847 GiB allocated. Power samples cover the
whole process at 250 ms intervals. B1's middle run had two major
faults and 438,272 bytes read. Its slowest run had neither. Pooled
medians excluding runs with major faults or reads: A 69.364 (12),
B 68.556 (11). Even B's fastest run trailed A's slowest. Given this
regression, stop before broader C4, hybrid and long-context timing.

## Integrated trace

The 130-block grid averaged **2.662 ms HC per target pass**, above
the 2.6 ms screen. The same binary with the switch off measured
3.115 ms. The cooperative launches themselves took 2.559 ms
(78 per pass). The first two profiling attempts with the system runtime
produced no trace. With the GUNG-321 profiling runtime, rocprofv3
wrote CSV and reported tool finalization, then faulted in process
teardown. Treat the trace as diagnostic: both sets of 151 passes were
present, with the expected width counts and 78 grid launches per pass.
Traced inter-kernel gaps per pass differed markedly (26.01 ms split,
2.49 ms cooperative); traced split throughput fell to 33.705 tok/s.
Only the unprofiled runs above determine the decision.

Separate eight-token PMC captures also faulted after profiler
finalization. Their CSVs contain 312 width-three grid launches. Compare
with 312 matching triples from GUNG-321 at the same width. Mean
`OccupancyPercent` was 52.8% for the grid versus 4.3%, 60.2%, 27.2%
for combine, down and up respectively. Mean `FETCH_SIZE` was 2,338 KiB
versus 1,846 KiB summed across the triple. Both figures are well below
the 4,386 KiB of logical Q8 weights. Cache effects and counter
attribution limit interpretation; there is no evidence here of a
fetch reduction or a direct measurement of VMEM stalls.

One future test could prefetch the first down weight tile in blocks
idle during normalization. This work is independent of the residual.
At width three, only 12 of 130 blocks normalize. Check register pressure
and weight fetches first: the higher grid fetch count and limited
residency margin at width four make speculative reads risky.

## Smaller grid screen

Keep the `199b4a5` device code and change only the grid argument in the
operator test. With 65 blocks, block `b` handles row pairs `b` and
`b + 65`, ending at rows 258 and 259. The block barrier after each pair
protects shared partials on reuse. At maximum eligible width four,
16 blocks normalize, all 65 participate in both grid barriers, and
64 collapse. Widths above four never enter this path.

The isolated screen (`b2b806f`, `HC_SCREEN=1` on the operator test)
uses identical synthetic native Q8 weights repeatedly. Graphs contain
16 consecutive updates, with inputs reset outside each event interval.
Run split / 65 / 130 / 130 / 65 / split once to warm and five more
times to measure. Check the final FP32 mix against the split reference
after each graph. This favors cache reuse compared with streaming the
full model.

`qwen4-kernels` passed again with 65 blocks and matched all four
16-epoch outputs. Times are µs per update, median [min, max] over
ten graphs per cell.

| Width | Split | 65 blocks | 130 blocks |
|---|---:|---:|---:|
| 1 | 16.79 [16.74, 16.83] | 19.50 [19.11, 19.56] | 19.82 [19.71, 19.93] |
| 2 | 18.43 [18.39, 18.57] | 20.66 [20.37, 20.93] | 20.93 [20.69, 21.06] |
| 3 | 20.20 [20.15, 20.29] | 21.81 [21.62, 22.01] | 21.77 [21.70, 21.81] |
| 4 | 21.94 [21.89, 21.97] | 23.11 [23.02, 23.20] | 22.79 [22.76, 22.87] |

The 65-block grid lost to split at every width. It reduced idle blocks
during up but halved concurrent down work. No model trial for 65.

HIP reported 20 multiprocessors (40 physical CUs). For widths 1–4,
`hipOccupancyMaxActiveBlocksPerMultiprocessor` returned 8/8/8/7
blocks of 256 threads, hence 160/160/160/140 resident blocks before
the 130-block work cap. HIP function attributes reported 46/60/72/84
registers, 864/1696/2528/3360 bytes of shared memory and zero private
bytes. Even the conservative 64 KiB LDS cap allows 19 blocks at width
four. The trace reported allocated VGPR counts 48/64/72/88, LDS
1024/2048/2560/3584 bytes and zero scratch.
