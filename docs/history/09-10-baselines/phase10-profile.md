# Phase 10.0 — Qwen4 single-stream budget (GUNG-281)

## Measurement boundaries

`6b62be2`, release build (unchanged `src/`, `bench/` and CMake entry
point since `d50ee95`), ROCm Clang 22.0.0, gfx1151, 100 W PPT setting.
Qwen4-35B-A3B-UD-Q4_K_XL, both original shards, FP16 KV, no repacking,
8,448 context capacity, default 32 GiB cap and 2 GiB reserve. Use the
[Q8_0 draft](phase9-dflash2.md#checkpoint-and-precision) only for depths
4–7. All runs use greedy generation and include the full target head.
These are engine measurements; HTTP, multi-client scheduling, cold load
and long-context paging are outside this budget.

```bash
export ROCPROF_OUTPUT_FORMAT=csv
base=(build/gungnir-bench --model "$TARGET" --mode m4 --draft-vocab 65536
      --warmup 1 --spec-stats)
essay='Write a detailed 300-word essay about the history of the printing press.'
args=(--prompt "$essay" --depth 3 --max-tokens 300)
scripts/run_gpu.sh --wait 7200 --bench -- "${base[@]}" --reps 3 "${args[@]}"
args=(--prompt "$essay" --depth 3 --max-tokens 32)
scripts/run_gpu.sh --wait 7200 --profile "$OUT/trace" -- \
  "${base[@]}" --reps 1 "${args[@]}"
for counter in FETCH_SIZE WRITE_SIZE; do
  scripts/run_gpu.sh --wait 7200 --profile "$OUT/$counter" --pmc "$counter" -- \
    "${base[@]}" --reps 1 "${args[@]}"
done
```

Use distinct output directories per workload and profiler-enabled HIP/HSA
and AQL libraries from ROCm 7.2.1. For synthetic prefill substitute
`--prompt-tokens 2048` or `8192`, depth 3, one output. Time the essay
at depth caps 0, 1, 3 and 7 (`--dflash2 "$DRAFT"` for 7). To sample
verification widths independently of essay length, also profile the default
23-token prompt at caps 0, 3, 4, 5, 6, 7 with 8, 24, 10, 10, 10, 24
outputs respectively. Caps are upper bounds: adaptation, fallback and
the remaining output allowance can all shorten a pass.

Discard initialization and the entire warm-up. Start the timed prefill at
the first `embed_init_kernel<true>` of the second prompt and stop at the
first `qwen4_argmax_stage2_kernel`. Count both chunks at 8K. In decode,
the same embedding's grid Y gives the target width W. End verification
after W stage-two argmax dispatches. This excludes proposals, rollback
and cache catch-up from target cost. Sum kernel durations from trace-only
runs. Span minus summed durations bounds the exposed gaps between kernels;
it includes synchronization, copies, host work and tracing, so attributing
all of it to launch latency overstates potential gains. A graph replay
can account for hundreds of GPU dispatches in one host launch.

Sum rocprofv3 KiB × 1,024 / 10⁹ for decimal GB, separately per counter.
Retain reported zeros. Treat fetch plus write as a traffic estimate at the
counter boundary. **Do not convert these totals directly to DRAM bandwidth.**
For the same 417.18 MB Q6_K head, W=3 GEMV reports 211 MB fetched,
whereas W=5 WMMA reports 1,329 MB in about 2.9 ms (over 450 GB/s,
above the 256 GB/s pin limit). Cache effects, request granularity and
counter coverage matter; even a constant correction factor fails this
check. Use [PLAN](../../PLAN.md)'s 210–230 GB/s only on logical payloads under
explicit streaming assumptions. Only unprofiled runs establish throughput.

## Prompt processing

Three warm unprofiled repetitions, median [min, max]: 2K **2,322
[2,201, 2,326] tok/s** (882 ms TTFT), 8K **1,974 [1,899, 2,023] tok/s**
(4,150 ms). Both reported 24.306 GiB allocated. At 4,000 tok/s the
respective wall budgets are 512 and 2,048 ms: save 370 and 2,102 ms.

| 2K group | Dispatches | Kernel ms | Fetch GB | Write GB |
|---|---:|---:|---:|---:|
| Dense BF16 WMMA | 308 | 343.32 | 30.01 | 2.66 |
| Routed gate/up + down | 80 | 234.63 | 14.92 | 1.67 |
| HC including gated prefill | 289 | 128.37 | 7.18 | 4.38 |
| GDN including splits | 150 | 100.00 | 4.38 | 2.75 |
| Attention including RoPE and QSA | 31 | 48.20 | 0.61 | 0.18 |
| Other including head | 174 | 28.48 | 2.33 | 0.51 |
| Total | 1,032 | 882.99 | 59.44 | 12.15 |

| 8K group | Dispatches | Kernel ms | Fetch GB | Write GB |
|---|---:|---:|---:|---:|
| Dense BF16 WMMA | 646 | 1,454.64 | 131.95 | 11.01 |
| Routed gate/up + down | 160 | 803.62 | 26.12 | 6.69 |
| HC including gated prefill | 574 | 518.36 | 28.74 | 17.68 |
| GDN including splits | 300 | 399.43 | 17.59 | 11.05 |
| Attention including RoPE and QSA | 254 | 677.19 | 9.82 | 2.03 |
| Other including head | 343 | 109.62 | 8.68 | 2.07 |
| Total | 2,277 | 3,962.86 | 222.89 | 50.53 |

Zero records: 0 fetch in either case, 191 writes at 2K and 185 at 8K.
At 8K, gaps consumed 40.96 ms of 4,003.82 ms traced. Sparse grouped
attention alone took 533 ms; scoring and top-k selection added 72 ms.
Halving those three saves 302 ms. Even alongside a 2× speedup in dense
and routed kernels, that leaves 2,531 ms of kernel time, 483 ms over
budget. The warm 8K sample cannot explain 32K page stalls.

At 2,048 tokens, 1,032 dispatches occupied 882.99 ms of an 894.13 ms
trace span. Even eliminating every gap saves just 11.14 ms (1.25%).
The kernels alone would need to lose 370.99 ms to fit 4,000 tok/s
(512 ms). Dense BF16 WMMA and routed gate/up and down consumed 343.32
and 234.63 ms. Doubling both saves 288.97 ms, leaving another 82 ms
of kernel work to cut even with zero gaps.

The largest dense variants were Q8 epilogue 0: 120 calls at 224 VGPRs
and 40 KiB LDS took 185.89 ms; 60 at 144 VGPRs and 20 KiB took 118.05 ms.
These permit at most one and three resident workgroups respectively by
LDS alone (64 KiB/CU); their matrix shapes differ. Test overlap of weight
loads, dequantization and WMMA on actual shapes. For routed work, gate/up
accounts for 148.28 ms and down 86.34 ms. The next opportunities are
HC combine/norm (63.21 ms), gated prefill (62.32 ms), GDN scan (53.24 ms)
and avoiding the separate QKV/Z split (26.70 ms).

The routed GEMMs perform `2048 × 40 × 8 × 3 × 2048 × 512 × 2` useful
FLOPs, or 4.12 TF excluding padding, gating and quantization. At 17.6
useful TFLOP/s they reach 31% of the [57.3 TFLOP/s WMMA probe](../../PLAN.md).
Even the 72 ms arithmetic floor assumes perfectly full tiles and free
dequantization. A first target of 25 useful TFLOP/s would save 70 ms.

## What width can reuse

One Q6_K target projection streams `248320 × 8 × 210` = 417.18 MB of
weights for the whole pass. The same bytes buy one row with GEMV at W=1
or eight with WMMA at W=8. The ideal cost at 220 GB/s is 1.90 ms per
pass. Each serial MTP draft adds 110.10 MB for the 65,536-row prefix;
DFlash2 instead performs a separate full projection over seven masks
even when the verifier is narrower. The two full heads alone cost
834.36 MB per block before any trunk or drafter weights.

Routed weights behave differently. Each layer needs eight expert visits
per row, but the kernels already share weights within the union (compact
through W=4, grouped above four). [Prior route counts](phase9-decode-expert.md)
found 18.88 distinct experts per layer at W=4 on prose: 41% fewer than
32 independent visits, still 2.36× the one-row count. These counts are
context for interpreting counters, not a measurement of the current prompts.

### Logical streaming budget

Assume one stream per distinct matrix per target pass, no cross-pass
cache residency. Count the main Q8 projections including shared experts
as `2048 × (30 × 16448 + 10 × 13312 + 40 × 1536) × 34/32` bytes
(1.497 GB). HC adds `8192 × (80 × 516 + 512) × 34/32` (0.364 GB).
With the head this gives 2.278 GB fixed. One active expert per layer
adds `2048 × 512 / 256 × (24 × (2 × 144 + 210) + 16 × 3 × 176)`
bytes (83.56 MB) from the observed Q4_K/Q5_K gate and Q6_K/Q5_K down
mix. Approximate the union as uniform across these layer types.

| W | Assumed mean union | Main GB/pass | Ideal ms at 220 GB/s | Passes/s at 210–230 GB/s |
|---|---:|---:|---:|---:|
| 1 | 8 | 2.947 | 13.39 | 71–78 |
| 2 | 12.30 | 3.306 | 15.03 | 64–70 |
| 3 | 15.78 | 3.597 | 16.35 | 58–64 |
| 4 | 18.88 | 3.856 | 17.53 | 54–60 |
| 8, no sharing among experts | 64 | 7.626 | 34.66 | 28–30 |

These optimistic pass rates omit routing, PLE, KV, activations, recurrent
state, draft and launch time. Multiply by **committed** rows per pass for
tokens/s. The W=8 row is a disjoint-route scenario; more overlap lowers
the payload. At W=4 and two commits, even the 220 GB/s case leaves only
3.9 ms for all omitted work to reach 93.5 tok/s. The actual W=4 prefix
already spends 8.90 ms on the 1.497 GB dense group (~168 logical GB/s);
perfect streaming there would recover only 2.1 ms.

### Warm verification by actual width

Default prompt, target only. Use cap 3 for W=1–4 and cap W−1 for W=5–8;
omit shortened block passes. `Used` is committed/verified rows across
the timed trace. Other columns are means per pass. `Max` is `1000 × W /
kernel ms` in rows/s, assuming all drafts accepted and no other costs;
this is a sensitivity calculation at traced durations. Tiny samples and
different routes make these illustrative, especially W=5–7 where the
same opening block accepted four drafts at each width.

| W | Passes | Used | Dispatches | Kernel ms | Routed ms | Dense ms | Fetch GB | Write GB | Max |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1/1 | 855 | 20.40 | 4.21 | 8.07 | 1.588 | 0.010 | 49 |
| 2 | 1 | 1/2 | 897 | 25.50 | 7.77 | 8.54 | 1.725 | 0.045 | 78 |
| 3 | 5 | 12/15 | 899 | 29.19 | 10.93 | 8.51 | 1.898 | 0.079 | 103 |
| 4 | 4 | 9/16 | 901 | 33.83 | 14.31 | 8.81 | 2.136 | 0.113 | 118 |
| 5 | 1 | 5/5 | 988 | 36.66 | 16.80 | 9.45 | 3.439 | 0.148 | 136 |
| 6 | 1 | 5/6 | 990 | 38.72 | 18.72 | 9.40 | 3.574 | 0.184 | 155 |
| 7 | 1 | 5/7 | 992 | 41.88 | 20.86 | 9.65 | 3.717 | 0.220 | 167 |
| 8 | 6 | 18/48 | 994 | 43.45 | 22.44 | 9.49 | 3.776 | 0.256 | 184 |

Eight rows cost 2.13× one row. Dense Q8 plus shared gate/up fetch stays
at 0.749–0.752 GB (wide WMMA above four), while routed fetch rises from
0.335 to 1.382 GB. Routed work accounts for 18.23 of the 23.05 extra ms.
The W=4→5 fetch jump includes +1.12 GB from the head counter anomaly
alone. The actual head duration grows from 2.50 to 2.92 ms. At W=8
the observed three commits per cycle yield only 69 tok/s before drafts
or overhead, despite the 184 rows/s perfect-acceptance case.
An independent cap-0 check averaged 20.19 kernel ms, 1.588 GB fetch
and 0.010 GB write across seven W=1 steps (855 dispatches each).

## Prose: where the time goes

The printing press prompt has 29 inputs. With 300 outputs, the first
comes from prefill and 299 count toward decode. Rates are warm medians
[min, max] from three repetitions per configuration, measured in separate
processes. This is a baseline survey; overlapping ranges and run order
preclude a deployment decision without paired ABBA.

| Mode | Decode tok/s | Cycles | Accepted/drafted | Committed/verified | GPU GiB |
|---|---:|---:|---:|---:|---:|
| AR | 50.67 [50.48, 50.75] | 299 steps | — | 299/299 | 24.306 |
| MTP cap 1 | 62.06 [62.01, 62.08] | 179 | 120/178 | 299/357 | 24.306 |
| MTP cap 3 | 57.60 [55.12, 61.26] | 151 | 148/307 | 299/458 | 24.306 |
| DFlash2 cap 7 then MTP | 60.56 [60.31, 60.58] | 147 | 152/347 | 299/494 | 25.123 |

The hybrid used just ten W=8 cycles per run (19/70 accepted, 29
committed) before switching to MTP. Those cycles averaged 44.17 ms
verification + 6.35 ms drafting + 0.10 ms commit submission. At 2.9
commits they deliver 57.3 tok/s within the block portion. At the same
cost they need 3.15 commits to beat the cap-1 rate and 4.74 for 93.5.
The fallback and different token positions confound direct comparisons
of drafter quality.

At MTP cap 3 all three
runs took 151 cycles: 148/307 drafts accepted, **1.98 committed per
cycle**. Of 458 target rows, 159 (34.7%) were discarded. Their cost is
less than 34.7% of verification time because rows share weights.

The median-throughput repetition took 5,191 ms after first token:
408 ms draft, 4,782 ms verify and 1.50 ms commit submission (rounded;
asynchronous cleanup can land in the next stage). That is **34.38 ms
per cycle**, of which 31.67 ms is verification. Even free drafting at
unchanged acceptance gives only 62.5 tok/s. At a 93.5 tok/s planning
target, keep the current yield and spend at most 21.18 ms/cycle, or
keep time fixed and commit 3.21 rows/cycle. A combined target is
2.6 commits in 27.8 ms. These are requirements, not forecasts.

For the 32-output prefix all three profiler passes agreed on 15 cycles,
31 proposals and 16 accepted. After first argmax, 14,921 dispatches took
492.09 kernel ms (451.51 target) and 383.52 ms of gaps (359.82 inside
verification). The trace delivered only 35.40 tok/s. **Do not budget
24 ms/cycle of recoverable launch time**: compare 30.10 kernel ms per
target pass with 31.67 ms of unprofiled verification above. The 1.57 ms
difference is a rough residual across different lengths, including
timing variation; the fastest full run averaged just 29.60 ms for
verification. Launch overhead is unresolved at that scale.

| Prefix decode group including drafts | Kernel ms | Fetch GB | Write GB |
|---|---:|---:|---:|
| Routed gate/up and down | 174.38 | 9.92 | 0.05 |
| Q8 GEMV + shared gate/up | 130.37 | 11.26 | 0.04 |
| HC | 71.05 | 3.00 | 0.00 |
| Q6_K projections | 55.80 | 4.89 | 0.03 |
| GDN | 10.95 | 0.58 | 1.10 |
| Other including attention and restore | 49.54 | 2.05 | 0.29 |
| Total | 492.09 | 31.70 | 1.51 |

Target alone accounted for 28.77 GB fetch and 1.22 GB write. Across all
decode dispatches, 10 fetch and 11,827 write records were zero. GDN
dominates reported writes as snapshots grow, yet takes just 2.2% of
kernel time here. A 1.5× routed speedup at this mix saves 3.88 ms per
cycle; even extrapolated to all 151 cycles it gives only about 65 tok/s.

## Next experiments

1. **Prose:** choose depth by measured time per committed token, including
   an early cap-1 comparison. Test a better draft distribution at fixed
   full-target verification. Track commits per cycle and rejected rows;
   the width table shows why a wider block alone is insufficient.
2. **Verification:** reduce routed gate/up and down cost per distinct
   expert, especially single-consumer routes. Compare against existing
   compaction; include GDN snapshot traffic and the W=5 graph boundary.
   Deprioritize argmax fusion and a wholesale dispatch rewrite.
3. **Prefill:** benchmark dense Q8 and routed tiles first, then HC
   intermediate traffic and sparse attention at 8K. Require whole-request
   gains across both prompt sizes; a single doubled kernel family falls
   far short of the 4K tok/s budget.

Profiling only. No kernel, precision or policy changes retained. Before
adoption, gate candidates on operator tests, finite outputs, SNR and
frozen greedy/KL checks, then interleaved warm ABBA including varied real
prompts, memory tracking and a Qwen3.6 control. The [Phase 9 comparison](phase9.md#release-http-comparison)
uses HTTP and different power settings for published external rates.
The 93.5 tok/s figure here sets a budget only.

Release SHA-256:

```text
c268ddfe1d67abc838dc7c4024b2be30e1145771067c8b2d1336aa8a65ee5c66  gungnir-bench
1a54856f212fa00a2e9ae0ac8d4bc603d5d3696b489002bf12636e74321c514c  libgungnir_engine.so
5f3749e9b08b03a3de426dd5bdbc847bb156aaf9b170297aafafcb8bb6a18581  draft.gguf
```
