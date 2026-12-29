# Phase 11.4: Qwen4 PLE reads during prefill and decode

## Hypothesis

[Phase 10](../09-10-baselines/phase10-residency.md) avoided most repeated 32K lookups, but
still issued up to 65,536 row hints before consuming the first miss.
At 4K capacity the cache was disabled, and decode tiles copied directly
from the mapping without issuing hints. If pages leave memory between
hint and use, a smaller window should reduce redundant reads. Issuing
the misses of a verification tile together could also overlap storage
latency during decode.

## Trial

Use one 32-way FIFO set per token of configured capacity up to 16,384
sets. This costs 9.52 MiB of host memory at capacity 4,096 and at most
38.0625 MiB per engine. The lazy cache holds exact 72-byte IQ4_NL rows,
including rows gathered for speculative tokens. Their contents depend
only on the model and row index, so rollback requires no invalidation.

Each of up to eight existing workers hints at most 256 misses before
copying that window, in input order within each slice. Include both
pages for straddling rows. The hints are advisory; the bound applies to
the requested rows between copies, not kernel readahead or RSS. The host
still waits for the bank's previous upload before writing, joins workers
before cache insertion and records the event after the asynchronous copy.

## Protocol

Compare `d924222` (A) and the trial (B) on gfx1151 (ROCm clang 22.0.0) with Qwen4-35B-A3B
UD-Q4_K_XL, original weights, FP16 KV and default chat formatting.
Run fresh processes under `scripts/run_gpu.sh --wait 7200 --timeout 2400
--bench` in ABBA order. Preserve trailing newlines. No page eviction or
system tuning. The first generation has an empty application cache but
inherits OS file residency. The second generation repeats the same text.

```sh
build/gungnir-bench --model "$MODEL" --mode m4 --depth 3 --draft-vocab 65536 \
  --memory-stats --prompt-file "$FILE" --ctx "$CTX" --max-tokens "$OUT" \
  --warmup 1 --reps 1
```

At `CTX=4096`, `OUT=96`, use `doc_2000.txt` and the first 6,000 bytes of
`docs/phase10.md` at `d924222` in separate processes. The SHA-256 digests
are `16e1ca259a776264e17360f0d8922314641b6ddef12e9bd4563eb012b7a44786`
and `8114a509c5b31adfbd60563326d228bce2defbb7bc0194a7ac1228a05197b562`.
At `CTX=33792`, `OUT=1`, use the [Phase 10 document](../09-10-baselines/phase10-residency.md).

## Attribution before ABBA

A scratch baseline sampled process `read_bytes`, major faults and wall
time around `stage_ple_rows`, including the pinned-bank wait. Split the
first large gather from the subsequent 43 (notes) or 38 (HTTP document)
verification gathers. Subtract their counts from the generation totals
to get the remainder. Times can overlap GPU work. Counts localize reads
to the staging intervals; they cannot identify the backing inode or
distinguish asynchronous activity on another thread.

| First input | Prefill stage ms / MB / major | Decode stages ms / MB / major | Other MB / major | Total ms |
|---|---:|---:|---:|---:|
| Notes, 2,468 tokens | 485 / 1046 / 365 | 3529 / 464 / 1654 | 1.10 / 8 | 7857 |
| HTTP document, 2,167 tokens | 481 / 535 / 144 | 626 / 487 / 1201 | 0.19 / 1 | 4515 |

Over 99.9% of storage bytes in both first generations occurred inside
staging. One 64-row verification gather took 3,290 ms and incurred
224 MB of reads. On immediate repeats, all decode gathers combined took
under 0.11 ms per request with zero reads and major faults. The notes
repeat still read 25 MB during prefill. These measurements exclude
model loading. They do not explain all elapsed time outside staging.

## Correctness and short-context ABBA

Before timing, `ctest --test-dir build -R 'qwen4|gguf|batch'` passed
5/5 (dflash2-gguf, qwen4-reference, qwen4-kernels, qwen4-depth,
gguf-toks). M4 depth three with a 65,536-row draft vocabulary and
capacity 4,096 matched the frozen essay reference 300/300. M3 at
capacity 17,408 matched the serialized-copy reference 32/32 across
five prefill chunks. Both had zero top-64 KLD and maximum absolute
difference. No profiling code was present in the trial.

Each cell lists all four legs in order. Storage reads are decimal MB
for the whole generation. Both arms used 23.742 GiB GPU.

| Input | First TTFT ms | First total ms | First MB | Repeat TTFT ms | Repeat total ms |
|---|---|---|---|---|---|
| HTTP | 1042, 912, 911, 912 | 2461, 2123, 2122, 2110 | 474, 6.6, 0, 0 | 914, 890, 894, 903 | 2110, 2086, 2088, 2099 |
| Notes | 1109, 1076, 1037, 1041 | 2788, 2401, 2363, 2362 | 437, 0.008, 0, 0 | 1130, 1033, 1031, 1043 | 2458, 2353, 2354, 2362 |

Repeat median TTFT fell from 909 to 892 ms on HTTP and from 1087 to
1032 ms on notes. Both pairs favored B on both texts. All repeats had
zero major faults. Repeat decode stayed close: HTTP 79.45–79.48 vs
79.43–79.53 tok/s; notes 71.51–72.05 vs 71.82–72.02. First-pass
major faults were 1041, 2, 0, 0 and 1399, 0, 0, 0 respectively.
With most reads concentrated in A1 and A2 slightly faster than B2
on first-pass total time, these legs cannot establish a first-use win.

## 32K: reject windowed advice for large gathers

Both arms used 24.462 GiB GPU. PSI is the host-wide memory full delta.

| Arm | First s | Major | Read GB | PSI s | Repeat s | Repeat major | Repeat MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 37.25 | 20820 | 9.86 | 3.40 | 18.519 | 46 | 2.57 |
| B | 47.76 | 76 | 1.14 | 0.64 | 18.740 | 0 | 0.11 |
| B | 18.54 | 315 | 1.84 | 0.14 | 18.971 | 0 | 0.15 |
| A | 20.13 | 62385 | 4.22 | 0.52 | 18.522 | 1 | 0.57 |

First-pass reads fell in both pairs, but median first TTFT rose from
28.69 to 33.15 s and repeat TTFT from 18.52 to 18.86 s. Fewer major
faults do not imply faster service. The worst leg took 47.76 s despite
reading the fewest bytes. These process totals cannot localize that
delay. Keep Phase 10 whole-chunk advice at capacities of at least 16,384
with at least 2,048 lookups. This covers all nine chunks of this input.
The 32K first-use tail remains unresolved.

## Four distinct HTTP requests

After the native 32K comparison, launch a fresh single-slot M4 server
per leg with `--ctx 4096 --depth 3 --draft-vocab 65536 --repack none`.
Run `gungnir-concurrent local 1 --loom 2k "$DATA"` under the benchmark
lock. Each leg includes an essay warm-up followed by four distinct
prompts (2,188, 2,215, 2,005 and 2,140 tokens), 256 outputs each.
All 16 samples were valid. Process reads span readiness through the
last response and include the warm-up.

| Arm | Median decode tok/s [min, max] | TTFT range s | Read MB |
|---|---:|---:|---:|
| A | 56.96 [53.83, 80.48] | 1.003–1.224 | 3943 |
| B | 67.50 [65.18, 91.63] | 0.883–1.027 | 100 |
| B | 69.38 [66.58, 91.89] | 0.885–1.028 | 1.28 |
| A | 69.76 [65.96, 91.50] | 0.896–0.996 | 115 |

Both B legs read less than the paired A leg. The decode improvement
comes from the first pair; A2 slightly exceeded B2. The order and
inherited residency prevent attributing the difference to prefetch
alone. No change to server scheduling or instrumentation was required.

## Final candidate and integration decision

The final prototype used the new window and cache for 72-byte IQ4_NL rows at capacity below
16,384 or gathers below 2,048 rows, including decode. Other formats
retain the original bypass. After restoring large-gather advice, repeat
the five CTests and both oracles (same exact results), then the native
short ABBA. The HTTP and 32K tables above describe the initial trial;
the final build was not retimed at 32K.

| Input | First total ms, ABBA | First read MB, ABBA | Repeat TTFT ms, ABBA | Repeat total ms, ABBA |
|---|---|---|---|---|
| HTTP | 3978, 2143, 2108, 2129 | 489, 20.63, 0.07, 5.13 | 927, 894, 898, 901 | 2115, 2089, 2094, 2096 |
| Notes | 3688, 2363, 2370, 2355 | 489, 0, 0.50, 0 | 1043, 1038, 1039, 1070 | 2357, 2358, 2360, 2390 |

Median repeat TTFT improved 914 → 896 ms and 1056 → 1038 ms, again
in the same direction in both pairs. Median repeat total improved
2105 → 2092 ms and 2374 → 2359 ms. Repeat decode was slightly slower:
79.74 → 79.43 and 72.11 → 71.95 tok/s. All B generations had zero
major faults and all B repeats read zero bytes. GPU allocation stayed
at 23.742 GiB. The repeat TTFT improvement is the clearest result.
First-use and decode latency remain sensitive to inherited residency.

**Excluded from the release.** The short-context trial (`d1cd90d` on
`phase11-ple`) improved repeat total latency by only 0.62–0.63% and
slightly slowed warm decode. It did not demonstrate reliable first-use
improvement. The release keeps Phase 10 cache eligibility and advice.
