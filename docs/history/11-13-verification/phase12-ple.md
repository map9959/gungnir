# GUNG-315: bounded PLE residency experiment

**Reverted both candidates.** The device arm had the lowest observed
worst first TTFT, 32.30 s, but missed the 30 s screen. Its slowest
immediate repeat also took 23.03 s versus 16.08 s for release. Warm
essay decode was flat. Retain the Phase 10 policy. The switches and
benchmark option below describe the discarded prototype only.

The Phase 11 first-generation traces attributed over 99.9% of process
reads to PLE staging. One 64-row decode gather took 3.29 s. Test whether
issuing each distinct missing row once per batch and starting host work
while layer zero executes reduces the exposed first-use wait. Separately
measure whether device residency saves enough upload time to pay for
the maps, installation kernel and completion event.

## Controls

The trial used `GUNGNIR_PLE_CACHE=host` or `device` for the two
candidates on 16-head, 128-column IQ4_NL. Both
use 131,072 eight-way FIFO sets with 72 MiB of raw rows, a 4.5 MiB host
directory, identical chunk scratch limits and two pinned banks of at most
5 MiB each at 4,096 tokens. Device payload is allocated after workspace
and draft setup, with both the configured cap and current free memory
checked against the reserve. Keep defaults of 32 GiB and 2 GiB.

Both candidates preserve miss order, coalesce repeated rows (including
across slots), and hint both pages of a straddling row. At 512 distinct
misses and above, a bitmap suppresses repeated page advice. Prefill
submits layer zero before staging. Its final combine leaves no live
next-layer normalization across the PLE boundary. Decode retains the
existing graph boundary and stages before graph replay.

The single submitter resolves hits before invalidating victim tags. A
ninth distinct miss in a set uses chunk scratch only. The host expands
all hits before replacing payloads. The device dequantizes from either
resident slots or compact misses before scattering to unique victims on
the same stream. The next lookup waits for the fill event before publishing
exact tags. Failed batches leave victims invalid. Slot cancellation and
rollback can retain completed immutable model rows. No request data is
used to identify cached payloads. Pinned-bank reuse still waits for DMA.

For N lookups and M distinct misses, host upload is 72N bytes and device
upload is 4N + 76M. Above 89.5% distinct misses device upload costs more.
Neither arm avoids the initial storage read of a missing nonresident page.

## Qualification protocol on gfx1151

Use ROCm clang 22.0.0 and the exclusive GPU and build locks. The trial
starts at `e06bbab`. The benchmark executable is common to all arms.
Load the Phase 11 release libraries (`050f239`, same engine source and
public header) via `LD_LIBRARY_PATH` for the control. Run the full CTest
suite, then frozen M4 essay and multi-chunk M3 greedy/KL checks with
both settings and short and long mixed MTP batch tests.

Use fresh processes, original weights, FP16 KV, default chat formatting,
the [Phase 11 short texts](phase11-ple.md) and the [Phase 10 long
document](../09-10-baselines/phase10-residency.md). For unrelated long text take the first
96,000 bytes of `docs/phase9-*.md` in bytewise order followed by
`docs/phase9.md` at `e06bbab`.
Use 4,096 context and 96 outputs for short, 33,792 and one for long.
Swap prior and target and repeat in both directions. Run release, host,
device, device, host, release for each panel. This gives paired ABBA
comparisons with a shared release control. The short warm decode control
uses the Phase 11 printing press essay, 4,096 context, 300 outputs, one
warm-up and three timed generations.

```sh
scripts/run_gpu.sh --wait 7200 --timeout 2400 --bench -- \
  env GUNGNIR_PLE_CACHE="$ARM" build/gungnir-bench --model "$MODEL" \
  --mode m4 --depth 3 --draft-vocab 65536 --ctx "$CTX" --max-tokens "$OUT" \
  --memory-stats --warmup-file "$PRIOR" --prompt-file "$TARGET" --warmup 1 --reps 2
```

The temporary `--warmup-file` option replaced the prompt only during
warm-up. Read `memory_by_run` in order: empty application cache, unrelated
target, immediate repeat. No page flushes or host tuning. First use here
means the first encounter with a text in the engine. All legs inherit OS
page residency. The long notes SHA-256 was
`4e5b494ac1ca25483edf53bde83d04c05560cfc5c1559a3bb6fa2c492a2bdd19`.

## Correctness

37/37 CTests passed in 21.11 s, including CPU collision, spill, canceled
fill and stale completion tests and mapped GPU F32/BF16 dequantization.
For each arm the M4 essay (300/300), M3 8K (32/32) and M3 16K (32/32)
matched frozen tokens with zero prompt top-64 KL and max absolute
difference. Mixed MTP tests passed transitions at depths 0–3, four
pooled rollbacks and matched-schedule checks with zero reported KL.
Both long and short prefixes in the long test matched 10/10. The separate
short different-boundary diagnostic remained A 0/9, B 5/5, C 5/5, D 3/3.
These checks do not resolve the [independent CPU discrepancies](phase11.md#integrated-qualification).

## Long prompts

TTFT in seconds, both legs per cell in execution order. D is the 33,370
token document and N the 31,980 token notes. With one output, total time
equals TTFT to the displayed precision.

| Order | Arm | Empty | Unrelated | Repeat |
|---|---|---|---|---|
| N → D | Release | 15.99, 24.09 | 39.15, 139.98 | 16.03, 16.08 |
| N → D | Host | 18.67, 18.72 | 108.94, 221.88 | 15.94, 16.00 |
| N → D | Device | 17.58, 18.36 | 16.83, 17.03 | 16.49, 23.03 |
| D → N | Release | 17.52, 19.17 | 15.42, 54.57 | 15.19, 15.19 |
| D → N | Host | 19.44, 19.82 | 15.70, 16.15 | 15.54, 15.27 |
| D → N | Device | 28.63, 17.51 | 32.30, 15.45 | 15.37, 15.21 |

Across the eight first encounters per arm, process reads (decimal GB)
and major faults exclude model loading. Memory full PSI is host-wide.

| Arm | Median s | Above 30 s | GB read | Major faults | Full PSI s | GPU GiB |
|---|---:|---:|---:|---:|---:|---:|
| Release | 21.63 | 3 | 40.92 | 337,600 | 65.72 | 24.462 |
| Host | 19.08 | 2 | 55.58 | 446,377 | 134.97 | 24.462 |
| Device | 17.55 | 1 | 40.40 | 289,897 | 12.81 | 24.532 |

The device arm beat each paired release and host time for D after N.
In reverse order its first unrelated request was slower than both
controls, with 4.95 s full PSI, 4.87 GB read and 14,147 major faults.
The 23.03 s device repeat incurred only one major fault and 0.95 MB of
reads. Its delay cannot be explained from read volume alone. Process
totals and two legs per order cannot isolate the cache effect from
changing memory pressure. No dispatch trace was collected to quantify
layer-zero overlap.

## Short prompts and warm decode

TTFT in ms, D = 2,167 tokens and N = 2,468 tokens.

| Order | Arm | Empty | Unrelated | Repeat |
|---|---|---|---|---|
| N → D | Release | 1090, 983 | 1358, 859 | 966, 909 |
| N → D | Host | 1047, 970 | 849, 850 | 888, 896 |
| N → D | Device | 964, 968 | 850, 843 | 887, 889 |
| D → N | Release | 863, 864 | 972, 977 | 1045, 1027 |
| D → N | Host | 857, 858 | 956, 958 | 1102, 1041 |
| D → N | Device | 857, 852 | 963, 956 | 1006, 1002 |

First-encounter totals ranged from 2.06–2.69 s (release), 2.05–2.38 s
(host) and 2.04–2.30 s (device). Release read 1.34 GB and incurred
7,321 major faults, host 165 MB and 47, device zero and zero. All these
reads occurred in the first two processes, so the apparent short gain
includes a residency advantage. GPU allocation was 23.742 GiB for
release and host and 23.812 GiB for device.

Essay decode leg medians in tok/s were 68.770 and 68.817 for release,
68.738 and 68.777 for host, 68.782 and 68.780 for device. No timed
essay run incurred a major fault. Median device `power1_average` sampled
once per second across all benchmark processes including load and stalls
was 71.5, 35.4 and 85.0 W respectively. Longer stalls contribute more
samples. These are workload observations, not kernel power estimates.
