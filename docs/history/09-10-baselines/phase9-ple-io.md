# Qwen4 host PLE I/O under memory pressure

## Trial scope

Compared `bd04ea5` (A) with the same build plus `MADV_RANDOM` on the
page-aligned range covering the host PLE tensor (B). Both retained the
existing per-row `MADV_WILLNEED` requests. No cache flushes or system tuning.
The benchmark selected the saved A libraries or rebuilt B libraries via
`LD_LIBRARY_PATH` on gfx1151 (ROCm clang 22.0.0, 30 GiB host RAM).

The Qwen4-35B-A3B UD-Q4_K_XL benchmark used a real document via `--prompt`
with default chat formatting, `--ctx 9216 --mode m4 --depth 3 --draft-vocab
65536 --max-tokens 1 --warmup 1 --reps 2`. The one output token isolates
prefill through first token. Scratch instrumentation sampled `getrusage`
minor and major faults and process `read_bytes` around engine construction
and each generation separately. These counts include all process activity.

**Exactly two chunks.** Both builds predate `81ade7b`. The single-request
`run_prefill_all` path splits 8,143 tokens into 4,096 and 4,047 rows. It
uploads once from each pinned bank and synchronizes the stream before
returning. There is no third upload reusing a bank before that sync. This
trial cannot establish behavior for 32K prompts or concurrent clients.

## Baseline diagnosis

Before ABBA, a standalone first prefill took 7,634 ms, with 50,722 minor
faults, 35,421 major faults and 1,961 MiB read. The next two passes took
4,755 and 4,034 ms with zero major faults and 59 and 0.6 MiB read.
Another first pass under rocprofv3 read 4,719 MiB with 10,566 major faults.
The profiler emitted no kernel trace files. The host counters motivated
testing whether demand readahead fetched unnecessary neighboring pages
for sparsely hashed rows. The first pass in each process measures page
residency inherited from earlier runs as well as the access policy.

## Warm ABBA result: reverted

`qwen4-kernels` passed on both builds. B matched the frozen 512, 2,048
and 4,096 token oracles with zero top-k KLD, zero maximum absolute
difference and 64/64 greedy tokens each.

Each row is a fresh process. First-pass counters exclude model load.

| Arm | Load ms | First ms | First minor / major faults | First MiB read | Warm median TTFT ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 1648 | 3929 | 75040 / 1 | 15.320 | 4030 |
| B | 1650 | 3908 | 74212 / 0 | 0.012 | 4098 |
| B | 1644 | 3914 | 74262 / 0 | 0.391 | 4017 |
| A | 1642 | 3917 | 74206 / 0 | 0.004 | 4023 |

Across four timed passes per arm, median generation time was 4,026 ms
(4,020–4,034) for A and 4,020 ms (4,015–4,174) for B. All eight passes
had zero major faults. The paired TTFT differences changed sign, and
the earlier multi-GiB reads did not recur in either arm. This trial
shows no consistent warm benefit and leaves the effect under sustained
memory pressure unresolved. The engine retains its original access policy.
