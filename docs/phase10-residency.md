# Phase 10.1: Qwen4 PLE residency at 32K

## What is resident?

On `gfx1151` (30.96 GiB host RAM, ROCm clang 22.0.0), run the Phase 9
release libraries with Qwen4-35B-A3B UD-Q4_K_XL, original weights, FP16 KV
and default chat formatting. The input is `doc_32000.txt` (SHA-256
`112a2535117f5c9b095eaf9b0eb35a2774eadb123547cbea1f4b4202122938fd`),
including trailing newlines. Use the following arguments for all arms:

```sh
scripts/run_gpu.sh --wait 7200 --bench -- build/gungnir-bench \
  --model "$MODEL" --mode m4 --depth 3 --draft-vocab 65536 \
  --prompt-file doc_32000.txt --ctx 33792 --max-tokens 1 --warmup 1 --reps 2
```

An offline C++ replay of the engine's n-gram hashes counted 533,920
lookups for 33,370 tokens. There were 338,498 distinct 72-byte IQ4_NL
rows (23.24 MiB) spanning 323,280 distinct 4 KiB pages (1.23 GiB),
including straddling rows. Counting duplicates across the nine chunks
but only once within each chunk gives 404,708 rows and 407,470 pages.

For measurement, a scratch build of the benchmark sampled `getrusage`
and `/proc/self/io` `read_bytes` before construction, after tokenization
and after each generation. At the same boundaries, sum `/proc/self/smaps`
RSS, shared + private clean, and shared + private dirty by GGUF shard
and across the remaining VMAs. Read host `/proc/pressure/memory` full
total (µs) and `/proc/vmstat` pswpout. Generation counters exclude load.
RSS measures mapped pages; file cache can outlive mappings. GPU allocation
accounting is separate. Faults and reads are process-wide; PSI and swap
include unrelated activity. No cache flush, shared eviction or tuning.

Standalone release run before ABBA (RSS in MiB, both shards entirely clean):

| Boundary | Weights | PLE | Other | Major faults | Read MiB | Full PSI s | TTFT s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Loaded | 23574 | 0.06 | 274 | 1583 | 1056 | 0.030 | — |
| Warmup | 23572 | 1387 | 242 | 77530 | 4304 | 1.126 | 35.73 |
| Timed 1 | 23563 | 2293 | 236 | 41049 | 3983 | 0.324 | 20.01 |
| Timed 2 | 23563 | 2279 | 202 | 7923 | 653 | 2.276 | 30.53 |

## Rejected: sorted gathers and dropping first-shard page-table entries

The first trial issued `MADV_DONTNEED` on the engine's read-only
`MAP_PRIVATE` first shard after synchronous upload, with PLE on a separate
shard. The hint targets this process's page-table entries only. Measured
first-shard RSS still exceeded 23 GiB after the hint in both launches.
We did not verify the syscall result or establish why the pages remained.

Sort prefill rows by source, merge overlapping or contiguous page ranges
and submit `MADV_WILLNEED` for just the current chunk before acquiring
the pinned bank. The kernel can issue asynchronous readahead; the hints
can still block under pressure. Copy repeated rows from the first output
within each worker's slice. Scatter to the original token/head positions.
Small gathers below 512 rows bypass sorting and advice. Single and packed
prefills use the same staging path. Both bank reuse waits and event records
remain unchanged. This trial added no GPU buffers or persistent row cache.

Each ABBA leg was a fresh process using the same instrumented benchmark
with `LD_LIBRARY_PATH` selecting A (Phase 9 release) or B (changes on
`6b62be2`). Values are per timed request in order; reads use decimal GB.

| Arm | Warmup s | TTFT s | Major faults | Read GB | Full PSI s |
|---|---:|---:|---:|---:|---:|
| A | 142.96 | 94.81, 34.32 | 106075, 0 | 7.57, 0.18 | 24.85, 4.27 |
| B | 264.15 | 123.21, 78.31 | 5867, 4355 | 10.54, 11.57 | 59.53, 25.51 |
| B | 19.62 | 21.44, 182.37 | 6725, 6420 | 8.79, 13.23 | 1.42, 55.78 |
| A | 20.75 | 19.31, 19.31 | 1178, 11050 | 1.71, 1.31 | 0.08, 0.20 |

Warm median TTFT rose from 26.82 s to 100.76 s. Fewer major faults
coincided with 44.14 GB of reads versus 10.76 GB. Sequential access may
trigger larger kernel readahead; the combined trial cannot isolate the
cause. Revert both changes.

## Bounded IQ4_NL row cache

Avoid the mapping entirely on a hit. A lazy per-engine cache stores
524,288 raw 72-byte rows in 16,384 sets of 32. Full row tags distinguish
collisions; each set replaces in insertion order. Total host storage is
38.0625 MiB including tags and cursors, plus at most 256 KiB of miss
indices per standard 4,096-token chunk. Capacity below 16,384 tokens,
gathers below 2,048 rows and other formats bypass the cache. It contains
model data only and persists across requests to the same engine.

Acquire the pinned bank before writing hits. For misses keep original
lookup order, issue `MADV_WILLNEED` within this chunk only, then gather
and join workers before publishing cache entries. The existing DMA and
bank reuse events are unchanged. An offline replay of these set and
chunk boundaries estimated 387,890 misses on the first pass and 886
and 755 on repeats (over 99.8% hits). This does not predict hit rates
for unrelated documents.

### Reuse across prompts (offline, no timing inference)

Replay the same chunked lookup and replacement policy with separately
chat-formatted prompts. Count misses for the **target** only, starting
empty, after one different prompt, then after immediately repeating the
target. Empty-cache runs can still hit rows inserted by earlier chunks.

| Target | Prior prompt | Lookups | Empty misses | Prior prompt misses | Repeat misses |
|---|---|---:|---:|---:|---:|
| Second half, 16,789 tokens | First half, 16,593 tokens | 268624 | 214065 | 172960 | 54 |
| Phase 9 notes, 24,939 tokens | Full 33,370-token document | 399024 | 243905 | 224008 | 2295 |

Use `split -n l/2 doc_32000.txt` for disjoint sections. For a distinct
document, concatenate `docs/phase9-*.md` in bytewise filename order and
then `docs/phase9.md` at `6b62be2`, taking the first 75,000 bytes
(SHA-256 `8eb16c996fee9bb054b85da93037a1413113d0ef08d668d85d1478093f8aabc7`).
The first half reduced second-half misses by 19.2%; the unrelated prior
document reduced misses by 8.2%. Neither approaches immediate replay.
These are row counts, not physical reads or latency estimates.

### Overhead

Ordinary single-stream decode and small verification tiles never reach
2,048 lookups (128 input tokens at 16 heads), so they do no cache
allocation or tag searches. A qualifying prefill pays for initial
allocation and zeroing, lookup and miss insertion. It also waits for its
pinned bank before submitting miss advice, which can reduce overlap.
First-pass timings include inherited OS page residency; they measure
an empty application cache, not a forced cold disk.

Short control: default 23-token prompt and capacity, M4 depth three,
65,536 draft rows, 128 output tokens, one warmup and three timed runs
per launch. ABBA decode medians were 67.784, 67.473, 67.317 and 67.254
tok/s. The mean of leg medians was 67.519 [67.234–67.853] for A versus
67.395 [67.304–67.854] for the cache build (−0.18%; brackets cover all
timed samples). TTFT medians were 72.96, 73.85, 75.17 and 75.27 ms.
Both paired differences changed sign, so there is no consistent short
regression in this small sample. Both builds reported 24.306 GiB GPU.

## Repeated-document ABBA: keep the bounded cache

Fresh comparison, same 33,370-token protocol. B now uses the bounded
cache alone. The first-pass column includes any initial cache setup.
Remaining columns cover only the two timed requests, in order.

| Arm | First pass s | TTFT s | Major faults | Read KiB | Full PSI s |
|---|---:|---:|---:|---:|---:|
| A | 37.62 | 148.28, 42.45 | 99434, 27796 | 9542812, 7219556 | 64.565, 9.963 |
| B | 19.96 | 19.22, 19.27 | 0, 0 | 196, 184 | 0.0004, 0.0067 |
| B | 19.99 | 19.30, 19.35 | 0, 0 | 0, 68 | 0.0136, 0.0291 |
| A | 20.49 | 19.90, 20.30 | 20767, 10617 | 744196, 518480 | 0.199, 0.213 |

Warm median TTFT was 31.38 [19.90–148.28] s for A and 19.29
[19.22–19.35] s for B. Across the four timed requests, 158,614 major
faults fell to zero, reads from 18.46 GB to 448 KiB, full PSI from
74.94 s to 0.050 s and host swap-outs from 35,738 pages to two. Both
arms used 24.969 GiB GPU. After the final timed pass in each leg PLE RSS
was still 2.42–2.61 GiB across arms. The cache avoids revisiting most
pages; it does not evict them.

The first baseline leg dominates the difference. Even the quieter
second pair favored B (19.33 versus 20.10 s mean TTFT), but four
samples cannot establish a general speedup. No first-pass regression
was observed. First-pass reads varied from 1.13 to 10.53 GB for A
and 0.34 to 2.51 GB for B; the comparison cannot isolate initialization
cost or establish performance with cold storage. The benefit measured
here applies to repeating the same prompt in a resident engine.

## Correctness

`qwen4-kernels` passed. Original-weight M4 with draft vocabulary 65536
matched 64/64 tokens at each of 512, 2048 and 4096. M3 with `--ctx 17408`
matched the five-chunk serialized-copy reference for 32/32 tokens under
normal asynchronous copies. All four checks had zero top-64 KLD and zero
maximum absolute difference. These compare to Gungnir's frozen references.
`gungnir-batch-test "$MODEL" --mtp --long` passed both mixed schedules,
all four transition depths and four pooled block rollbacks with zero
reported KLD. Both long and short greedy prefixes matched 10/10.
The 16K oracle exercises the cache across evaluation and generation;
the lower-capacity oracles and mixed schedules exercise the bypass.
