# Qwen 4 QSA: phases 9.8 and 9.9

Baseline `7e9c8c1`, gfx1151, ROCm Clang 22.0.0, Qwen4-35B-A3B UD-Q4_K_XL,
MQ4 repack and FP16 KV. All GPU runs use `scripts/run_gpu.sh`; profiling and
ABBA use the exclusive locks.

## Long-context prefill

At 8,192 deterministic prompt tokens, `rocprofv3` kernel trace (7.2.1
profiling runtime; M3, two output tokens, no warmup) measured 30 sparse
prefill launches per stage. Grouped FP16 attention took 654.78 ms (14.36%
of traced kernel time), index scoring 54.28 ms, radix selection 12.18 ms and
union construction 1.24 ms. The separate SQ counter run aborted in AQL
profiler queue setup, so these are dispatch durations only. The baseline
code object reports 213 VGPRs, 30,336 LDS bytes and zero private bytes for
the grouped FP16 kernel.

The experiment targeted the consumer of the union. Share each 16-query
union's K/V loads across four heads instead of two, retaining the existing
per-query masks, causal tails and reduction order. This halves repeated
K/V loads but fits only one eight-wave workgroup per 64 KiB CU, versus two
four-wave workgroups. The indexer and union builder were left unchanged.

The four-head FP16 kernel uses 50,176 LDS bytes, 213 VGPRs and zero private
bytes. `ctest -R qwen4` passed, including grouped attention with 19 rows and
partial causal blocks. Against a frozen 8,192-token oracle, top-64 KLD and
max absolute difference were zero and all eight greedy tokens matched.
A second oracle at 4,097 tokens with Q8 KV also gave zero KLD, zero max
absolute difference and four of four greedy matches.

**Keep** four-head sharing. Warm `gungnir-bench` ABBA (M3, 8,192 prompt,
two outputs, one warmup then two timed repetitions per process):

| FP16 KV | A1 | B1 | B2 | A2 |
| --- | ---: | ---: | ---: | ---: |
| Prefill tok/s, two-run median | 1823.20 | 1843.65 | 1881.41 | 1821.28 |
| TTFT ms, two-run median | 4493.40 | 4445.80 | 4354.21 | 4497.94 |

Across the four samples per implementation, median prefill increased from
1,821.28 (1,811.05–1,835.35) to 1,881.41 (1,800.36–1,886.95) tok/s (+3.3%).
Both paired medians improved; individual samples overlap. The benchmark also
included the experimental multi-slot changes, which M3 single-stream prefill
does not exercise. Two output tokens cannot establish steady decode speed.

### Real-document union sizes

An instrumented original-weight M3 build of `c3b9864` used `--prompt-file
doc_32000.txt --ctx 33792 --max-tokens 1 --warmup 0 --reps 1`. The chat
prompt contained 33,370 tokens. After each `qsa_group_union_kernel`,
copy `u_cnt[0..n_groups)` to the host on the same stream and synchronize.
Group by the first query's zero-based position and omit incomplete groups
from the averages. The copies and fences invalidate timing comparisons.

| Query positions | Full 16-query groups | Mean union (4-token blocks) | Maximum | Mean / 512 |
| --- | ---: | ---: | ---: | ---: |
| 2,048–8,191 | 3,840 | 960.06 | 1,578 | 1.88× |
| 8,192–16,383 | 5,120 | 1,486.53 | 2,744 | 2.90× |
| 16,384–33,369 | 10,610 | 1,886.28 | 3,813 | 3.68× |

The denominator is the individual query's complete-block budget, excluding
its partial causal tail. All 160 sparse spans used the grouped path.
`n_groups × (2 × max_blks + 1)` peaked at 22.23% of `attn_work_fl`.
Workspace capacity did not trigger a fallback on this document. The larger
unions increase masked attention work even though the selection budget is
fixed.

## Mixed decode and verification

`gungnir-batch-test MODEL --repack mq4 --long --mtp` starts a long request at
2,050 tokens alongside a short request. Nine AR steps cross the dense limit
and another block boundary. A separate run verifies four long rows alongside
two short rows for six cycles, requires rollback over a block boundary, checks
accepted lengths and greedy tokens against isolation, then compares the
full-vocabulary AR logits. The six-row case exposed an invalid trunk copy:
three slots allocated four decode rows. Verification needs workspace for
anchors plus drafts, bounded by the tile width.

The expanded test observed a rollback over one pooled block. Matched-chunk
AR KLD was zero at the boundary and after mixed verification; transitions
through depths 0–3 matched greedy tokens (maximum KLD 1.97e-5). The separate
original-path diagnostic matched 6/10 long and 10/10 short tokens. It uses a
different execution schedule and is not the isolated matched-chunk oracle.

**Revert** AR-only sparse graph capture. A two-slot C++ driver used 2,050 and
59 deterministic prompt tokens, 256-token chunks, 12 warmup steps and three
64-step windows per process. Warm ABBA aggregate throughput (median, min–max)
was 81.33 (81.16–81.70) tok/s eager and 81.17 (77.44–81.42) with replay.

The initial mixed speculative trunk trial combined replay with attention
grouped by verification span. Route an entire crossing span through QSA, matching isolated verification.
Pool committed prefixes outside capture. Device positions govern new blocks;
publish only committed complete blocks after verification. Cache keys include
the ordered slot/width pairs and sparse row mask. Ordinary AR and predictor
attention retain their own pooling paths.

The same two-slot driver with two verification rows per slot, 65,536 draft
vocabulary, 12 warmup cycles and three 32-cycle windows per process measured
57.92 (57.51–58.41) versus 58.94 (58.56–59.89) **anchors/s** in ABBA (+1.8%).
This measures two anchors per call, excluding accepted drafts. Acceptance
histories differ, so it does not establish a replay-only speedup or a gain
in emitted tokens/s. A separate 108-cycle run checked every emitted token
against solo verification. Both builds produced identical isolated references.
The baseline mixed path diverged at the first long-slot output (210 versus
206 tokens). The candidate matched all 206 long and 211 short tokens. The
benchmark and parity drivers used explicit library selection; `ldd` confirmed
the engine and Qwen 4 libraries resolved to their respective builds.

### Integration regression

The original `7e9c8c1` test verified slots sequentially with `batch_speculate`.
It passed `--mtp --long --repack mq4`, but did not exercise the packed call.
The expanded `batch_speculate_multi` schedule failed at `delayed step 1`
with KLD 0.002552 both before and after the 4K prefill change. AR-only
checks passed in all three runs. The failing schedule verifies three rows
starting at position 2,050 alongside two other requests. Isolated verification
selects QSA for all three rows; routing each row separately selects dense
attention for the first row.

Grouping by span restored zero subsequent AR KLD with FP16 KV on both
layouts. To isolate replay, compare eager span dispatch (A) against graph
capture (B), using the same 2,050/59 prompt lengths and 12 + 3×32 cycles
above. Compare all per-slot counts and emitted token IDs, including warm-up,
across A/B/B/A. They matched exactly within each layout. Both variants
emitted 383 timed tokens per process. Median [min–max] over six windows
per variant, counting **all emitted tokens** per second:

| FP16 KV | Eager spans | Captured spans |
| --- | ---: | ---: |
| Original | 105.30 [104.40–106.06] | 105.19 [104.48–106.00] |
| MQ4 | 119.11 [118.67–122.14] | 118.54 [118.00–121.93] |

**Keep span routing, revert sparse replay.** Neither layout showed a
throughput gain from capture alone. Dense graph reuse is unchanged.

### Pinned upload control

With `--mtp --long --repack mq4 --kv-q8`, the build without PLE upload
events failed the contiguous seed check. Adding the events in `81ade7b`
restored 10/10 long and short tokens in two runs. Both then failed the
second delayed speculative cycle. The FP16 control passed both schedules
with zero subsequent AR KLD. These tests used the experimental replay build;
the seed comparison occurs before mixed speculative execution. The 2,050
input tokens require nine 256-row chunks and reuse both host buffers.

### Draft transition

The original-weight Q8 control returned one token starting with ID 62
where isolated execution returned two starting with the same ID. A solo
draft graph selects QSA for the entire chain when its final step crosses
the threshold. Packed drafting previously chose attention per step.
For a cycle containing a crossing chain, run the existing solo draft graphs
before packed target verification. Other cycles keep shared drafting.

On the experimental replay build with upload events, both schedules passed
with original and MQ4 weights, each with FP16 and Q8 KV. All four long
and short prefixes matched 10/10, transition depths 0–3 gave zero KLD,
and the rotating schedule rolled back 4/3/1/1 pooled blocks respectively
(original FP16/Q8, MQ4 FP16/Q8) with zero subsequent AR KLD.
