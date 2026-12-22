# Phase 10.10: sparse prefill grouping

Baseline `ade98dc`, gfx1151, ROCm Clang 22.0.0, Qwen4-35B-A3B UD-Q4_K_XL,
original weights, M3 and FP16 KV. Document lengths below include the chat
template. Use `--prompt "$(cat doc_8000.txt)" --ctx 9216` and
`--prompt "$(cat doc_16000.txt)" --ctx 17408`.

## What can a smaller group skip?

The union builder orders four-token blocks by position. For each group of 16
queries the consumer computes an online maximum and denominator every eight
blocks. It rounds probabilities to FP16 before PV. Removing one masked block
can move later scores across a maximum update and change that rounding. For
an exact comparison, preserve the eight-block boundaries and lane positions.
A subgroup can omit a whole tile if none of its queries selects any block in
it. The existing per-query causal check still applies inside partial blocks.

For a diagnostic run, copy compacted masks and counts after union construction
and synchronize the stream. Exclude incomplete 16-query groups. For every
aligned width W in {2, 4, 8, 16}, intersect each block mask with the W query
bits of each subgroup. Count nonempty intersections (B) and nonempty runs of
eight **aligned** blocks (T), summed across subgroups. The compact union has
mean size B × W / 16 and masked fraction 1 − Σpopcount(mask) / (B × W),
including the tail as a block. The exact schedule processes W × T query tiles.
These diagnostics are excluded from timings.

One KV head serves eight Q heads. A 64-row CTA holds four heads at W=16
or all eight at W=8. Give W=2 and W=4 the benefit of perfect packing and
no occupancy penalty. This yields 2T KV tile loads per KV head at W=16,
T otherwise. These are logical loads, not measured DRAM traffic.

### Offline adaptive prototype

Replay the 16,576-token run's masks in C++. Each entry below gives mean
union blocks / masked block percentage. Positions are zero-based.

| Positions | Groups | W=2 | W=4 | W=8 | W=16 |
|---|---:|---:|---:|---:|---:|
| 2048–4095 | 2560 | 571 / 10.2% | 624 / 17.8% | 671 / 23.6% | 710 / 27.8% |
| 4096–8191 | 5120 | 640 / 19.9% | 783 / 34.5% | 931 / 44.9% | 1085 / 52.8% |
| 8192–16575 | 10480 | 686 / 25.3% | 906 / 43.4% | 1175 / 56.4% | 1492 / 65.6% |

Relative **query tile work / KV tile loads** with original reductions:

| Positions | W=2 | W=4 | W=8 | W=16 |
|---|---:|---:|---:|---:|
| 2048–4095 | .986 / 3.942 | .994 / 1.988 | .998 / .998 | 1 / 1 |
| 4096–8191 | .946 / 3.785 | .981 / 1.961 | .995 / .995 | 1 / 1 |
| 8192–16575 | .885 / 3.540 | .954 / 1.909 | .989 / .989 | 1 / 1 |

Choose the lowest `W*T + λ*loads` per 16-query group, preferring wider
widths on ties. λ expresses the assumed cost of one KV tile load in query
tile units. Sweep λ = 1, 2, 4, 8 to check sensitivity. For λ ≥ 2, width 8
wins 764, 3000 and 8498 groups respectively; all others stay at 16. At λ=1,
the longest band chooses widths 2/4/8/16 for 20/54/8424/1982 groups and
saves 1.24% of query work with essentially unchanged KV loads. Even the
1.08% saving at λ=4 in the longest band assumes free scheduling and no
extra mask reads. Compacting W=8 independently would appear to save 21.2%
there but changes the reduction boundaries. Keep the existing 16-query GPU
schedule. These comparisons model work; no new GPU selector was timed.

## FP16 grouped consumer

Test staging both halves of K and V together before QK. This removes the
separate global load round during PV. Keep the original causal masks,
per-query softmax and WMMA order. The first implementation used a variable
array index and generated 144 private bytes per thread. Unrolling alone
retained that storage. Indexing directly by the unrolled two-part loop
produced 169 VGPRs, no private storage and no spills. Disassembly shows the
eight 128-bit loads per thread before QK. The Q8 path shares the fixed
loop bounds and keeps its existing dequantization.

### Correctness

With instrumentation removed, `ctest -R '^qwen4-kernels$'` passed; the
19-row grouped case with a partial causal tail gave 60.4 dB SNR and
6.10e−5 maximum error. Both serialized real-document oracles (8,143 and
16,576 prompt tokens) gave zero top-64 KLD, zero maximum logit difference
and 32/32 greedy matches. `gungnir-batch-test MODEL --long --mtp --repack
mq4` passed with FP16 KV and again with `--kv-q8`. Each run rolled back one
pooled block, matched greedy tokens at depths 0–3 and reported zero maximum
subsequent AR KLD in both mixed verification schedules.

### Selection cost

`rocprofv3` with the ROCm 7.2.1 profiling runtime traced the baseline on
the same 16,576 tokens (one warmup, one timed generation, one output).
Pass a byte-identical copy of the shell-expanded prompt via `--prompt-file`.
Each stage launched 80 times per generation. Times are sums of dispatch
durations in milliseconds.

| Generation | Score | Select | Union | Grouped FP16 |
|---|---:|---:|---:|---:|
| Warmup | 238.00 | 41.52 | 4.12 | 1511.08 |
| Timed | 230.69 | 41.31 | 4.15 | 2567.83 |

The timed generation had 54,877 major faults, 7.76 GB of storage reads,
53.1 s of host full-memory pressure and a single 1,197 ms grouped dispatch.
The warmup also faulted (60,487 major faults, 7.00 GB read). Use this trace
only to rank opportunities. Scoring outweighs top-k selection by 5.6×;
the consumer dominates even in the warmup. `FETCH_SIZE` aborted in AQL
queue setup, so no hardware bandwidth estimate is inferred.

### Warm ABBA

Use `scripts/run_gpu.sh --bench` around each sequence of A (baseline) and
B (staged loads) processes. `gungnir-bench --max-tokens 2 --warmup 1
--reps 2 --memory-stats`, same documents and capacities as above. Process
medians in prefill tok/s:

| Tokens | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| 16576 | 1364.32 | 1896.98 | 1898.88 | 1885.97 |
| 8143 | 2008.75 | 2057.18 | 2049.55 | 2048.46 |

At 8K all eight timed samples had zero major faults and zero bytes read
from storage. Median [min, max] across four samples per build was 2048.46
[1968.64, 2048.86] for A and 2057.18 [2041.10, 2057.99] for B (+0.43%).
The ranges overlap. At 16K A1 had 13,343 major faults and 799 MB read;
B1 had no major faults but read 83 MB. Exclude that pair. B2 and A2 both
had zero major faults and zero reads; B2 was 0.68% faster.

Repeat 16K with `--warmup 2 --reps 3`. A1 still incurred 1,464 timed major
faults and 2.12 GB read, so again exclude the first pair (1830.17 versus
1899.70 tok/s). B2 delivered 1897.07 [1894.89, 1897.94] against A2 at
1883.55 [1883.18, 1883.99] tok/s (+0.72%). Median TTFT fell from 8800.42
to 8737.70 ms. Neither process had timed major faults. Timed storage reads
totaled 0 and 4096 bytes respectively and host full-memory pressure stayed
below 1 ms per generation.

**Exclude FP16 staging from integration.** The prototype remains in
`00d8633`. Both usable 16K pairs improved with disjoint ranges, and the
shorter prompt showed a small positive median. All gains were below 1%
and both usable long pairs were B then A, so ordering effects remain possible.
No claim about steady decode speed or a cold-start improvement follows.
