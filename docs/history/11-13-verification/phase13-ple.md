# GUNG-328: one chunk of PLE lookahead

**Rejected and reverted.** Worst completed long first encounter was
85.72 s with lookahead, plus one process timeout. Three of six recorded
first encounters exceeded 30 s. Unrelated prompt stalls remain unresolved.
The switches below exist only in the trial commits.

## Question

Can a CPU producer gather the next known prompt rows while the GPU works
through the current chunk? The [Phase 11 attribution](phase11-ple.md)
localized over 99.9% of first-generation reads to staging, including
3.29 s for a single 64-row verification gather. Future decode tokens are
unknown. This experiment addresses only the prompt. [Phase 12](phase12-ple.md)
already tried overlapping the current gather with layer zero and expanding
the cache. Even the device arm reached 32.30 s first use and 23.03 s on
a repeat. Its slow repeat had only one major fault.

## Trial and limits

`8a78715` uses the native single-request prefill path. A leaves lookahead
off; B sets `PLE_ASYNC=1`. Both keep the existing row order, hints, workers,
cache eligibility, two DMA banks and GPU arithmetic. At capacity 33,792 the
cache still occupies 38.0625 MiB. B adds at most 4.5 MiB of pageable row
storage (4,096 × 16 × 72 bytes). Both fit the Phase 12 76.5 MiB payload
and directory budget. The bound excludes thread stacks, filesystem cache,
allocator overhead and the common index and miss vectors. No extra device
allocation. At capacity 4,096 neither arm caches rows.

After reset the producer reads immutable prompt history. It stages the first
chunk during workspace setup, then starts one successor after the consumer
has joined the previous job and copied its rows into a DMA bank. The submitter
still checks the bank event before writing. Short prompts have no successor.
Tails of at most four tokens use existing decode. Destruction requests stop
and drains outstanding work. Workers check stop between hints and copies;
an in-flight page fault can delay cancellation. `PLE_CANCEL=1` injects stop
after launch and drains before synchronous fallback. Existing token callbacks
run after prefill; this does not implement mid-prefill HTTP cancellation.

## Protocol

ROCm clang 22.0.0, gfx1151, Release, original Qwen4 shards, FP16 KV,
default chat template. Use the exact [Phase 12 files](phase12-ple.md)
and lengths, including trailing newlines. Each leg starts a fresh engine
with an empty application cache and inherited OS page residency. No eviction
or host tuning. D is the document, N the unrelated notes. Reverse both
texts. For short use 4,096 context and 96 outputs; long 33,792 and one.
Acquire the benchmark locks separately per process.

```sh
scripts/run_gpu.sh --timeout 180 --bench -- build/gungnir-bench \
  --model "$MODEL" --mode m4 --depth 3 --draft-vocab 65536 \
  --ctx "$CTX" --max-tokens "$OUT" --warmup-file "$PRIOR" \
  --prompt-file "$TARGET" --warmup 1 --reps 2 --memory-stats
```

Read `memory_by_run` as prior, first unrelated target, immediate repeat.
Process reads and major faults exclude load. Full memory PSI is host-wide.
Sample card-wide VRAM and GTT together every 200 ms including load. These
samples can miss transient peaks and include other processes.

## Baseline attribution

`16e4539` passed 36/36 CTests, frozen M4 essay 300/300 and M3 16K
32/32, both with zero top-64 KL and maximum absolute difference. For
one additional N → D long leg, `PLE_TRACE=1` bracketed each gather
with process `read_bytes` and `getrusage`. Misses count lookups absent
from the application cache, including duplicates. Read MB and major
faults below are **inside staging / whole generation**.

| Input | Misses / rows | Read MB | Major faults | Full PSI s | TTFT s |
|---|---:|---:|---:|---:|---:|
| N | 295137 / 511680 | 2402.65 / 2403.12 | 13705 / 13707 | 0.297 | 15.546 |
| D | 369746 / 533920 | 10522.11 / 10529.92 | 67765 / 68029 | 2.645 | 26.080 |
| D again | 5481 / 533920 | 13.53 / 13.63 | 0 / 11 | 0.0005 | 15.292 |

Peak sampled VRAM + GTT was 25.86 GiB. On D more than 99.9% of reads
fell in staging intervals. The first chunk alone took 6.832 s with
55,791 misses, 1,227 MB and 19,852 major faults. Lookahead cannot hide
that cost behind a preceding chunk. Subsequent intervals include waiting
for DMA bank reuse and overlap GPU execution: even the last repeat chunk
took 1.944 s for 15 misses, 28 KiB and no major faults. Summing these
intervals would overstate the exposed wait. Process counters include
other threads and do not identify the backing inode.

## Qualification and paired runs

B passed 36/36 CTests, M4 essay 300/300 and M3 16K 32/32. Forced
cancellation and synchronous fallback also matched M3 16K 32/32. All
three checks had zero top-64 KL and maximum absolute difference. These
are frozen engine checks; independent CPU discrepancies remain open.

Both arms used `8a78715` without tracing, ABBA per order. Cells give
**TTFT ms / decimal MB read / major faults / full PSI ms**, rounded.
Short figures include decode in the counters; long has one output.
W is median sampled device power in watts including load and stalls.
The 180 s timeout covers load and all three generations together; killed
processes produced no per-generation JSON. Their missing times cannot
be assigned to a particular request.

| Size, order, leg | Empty | Unrelated | Repeat | W |
|---|---|---|---|---:|
| 2K N→D A1 | 1164/529/1577/0 | 1037/744/1238/11 | 935/14/2/0 | 86.3 |
| 2K N→D B2 | 1086/545/1500/155 | 1003/580/1103/74 | 924/0/0/1 | 86.0 |
| 2K N→D B3 | 1039/581/1456/82 | 1082/1008/1319/224 | 949/21/12/0 | 86.3 |
| 2K N→D A4 | 1528/1394/11005/92 | 2339/1975/1611/413 | 870/4/1/2 | 80.1 |
| 2K D→N A1 | 1000/720/1136/397 | 1066/547/1494/28 | 1050/1/5/0 | 85.8 |
| 2K D→N B2 | 1185/659/1233/311 | 1064/533/1490/17 | 1211/0/0/0 | 85.9 |
| 2K D→N B3 | 1231/696/1125/169 | 2481/677/1449/133 | 1027/0/0/0 | 79.2 |
| 2K D→N A4 | 2717/847/3872/646 | 1059/470/1521/105 | 1034/0/0/5 | 84.6 |
| 32K N→D A1 | process timeout | — | — | 13.7 |
| 32K N→D B2 | process timeout | — | — | 14.0 |
| 32K N→D B3 | 24666/6864/51285/2367 | 85720/11114/94120/42079 | 15359/12/1/1 | 25.7 |
| 32K N→D A4 | process timeout | — | — | 14.1 |
| 32K D→N A1 | 107222/12362/71966/49026 | 15793/6979/5836/671 | 14485/9/0/0 | 20.1 |
| 32K D→N B2 | 70268/8082/66541/26524 | 72612/6070/41279/32043 | 14473/12/2/0 | 15.6 |
| 32K D→N B3 | 27048/13565/79655/3581 | 17240/5731/33645/817 | 18916/9/0/885 | 85.1 |
| 32K D→N A4 | 16279/1360/130/0 | 14716/840/1/0 | 14534/0/1/0 | 84.9 |

Across all short legs, peak sampled VRAM/GTT/combined was
24.95/0.13/25.08 GiB; long 25.73/0.13/25.86 GiB including timeouts.
Reported engine allocations were 23.742 and 24.462 GiB respectively.

Completed long first TTFT median (range) was 16.04 (14.72–107.22) s
for A and 48.66 (17.24–85.72) s for B. Missing N→D controls and changing
host pressure prevent a speedup estimate. For D→N the worst B repeat
took 18.92 s versus 14.53 s for A despite zero major faults on that B
repeat. No long first encounter was fault-free. The 85.72 s B request
overlapped 42.08 s of host full memory pressure. Staging a chunk earlier
still requires the same missing pages; the measured latency fails the
screen even without counting timeouts.
