# Qwen4 M4 verification: routed experts

Baseline `7e9c8c1`, gfx1151, ROCm Clang 22.0.0, Qwen4-35B-A3B
UD-Q4_K_XL with original weights, depth 3 and a 65,536-token draft shortlist.
Scope: multi-token decode verification. Single-token draft, grouped decode and
prefill use separate paths.

## Reuse and baseline cost

The router compacts the top eight IDs per token into a sorted union. Each
entry records a token mask and the original rank for each participating token.
Both gate/up and down already decode each weight fragment once per union
entry and share it across consumers. A second deduplication pass would save
no weight reads.

For a separate 64-output run, temporary instrumentation counted the set bits
in each union mask restricted to the first T positions of full four-token
verification calls. These are prefix statistics on the same routes; adaptive
shorter calls are excluded. Each column is a mean number of experts per
layer. Prose sampled 280 layer calls and synthetic sampled 600.

| Prompt | T | One consumer | Two | Three | Four | Unique |
|---|---:|---:|---:|---:|---:|---:|
| Prose | 2 | 8.61 | 3.70 | 0 | 0 | 12.30 |
| Prose | 3 | 9.91 | 3.50 | 2.36 | 0 | 15.78 |
| Prose | 4 | 11.20 | 3.99 | 1.94 | 1.75 | 18.88 |
| Synthetic | 2 | 8.78 | 3.61 | 0 | 0 | 12.39 |
| Synthetic | 3 | 10.69 | 3.89 | 1.85 | 0 | 16.42 |
| Synthetic | 4 | 11.49 | 4.72 | 1.91 | 1.34 | 19.46 |

At T=4 the union already removes 39–41% of the 32 expert visits.
Singletons still account for 59% of distinct experts on both prompts.

The 2,048-token baseline trace after dispatch 1462 contains 240 multi-token
gate/up and 240 corresponding down dispatches. Means exclude solo draft calls.

| Operation | Dispatches | Mean µs | VGPRs |
|---|---:|---:|---:|
| Q4_K gate/up | 144 | 193.67 | 80 |
| Q5_K gate/up | 96 | 220.47 | 88 |
| Q6_K down | 144 | 145.39 | 48 |
| Q5_K down | 96 | 138.55 | 48 |

## Hypothesis

For a singleton union entry, interleave gate and up using the existing solo
dot product on the selected token's activation slice. This shares activation
loads and integer sums. For down, replace the 320-block grid-stride traversal
with a block per 16-row stripe of one expert. Each wave processes four rows
with a fixed routing entry. Both changes preserve the native K-quant layout,
integer partition, FP32 reduction order and output ranks.

## Isolation and negative result

The combined change passed `qwen4-kernels` and all three oracle checks.
Warm ABBA median decode throughput rose from 64.560 to 66.459 tok/s on
prose and from 101.924 to 105.019 tok/s on synthetic. The per-kernel
trace showed that the gate/up change did not earn its extra registers.

The following rocprofv3 dispatch medians include all samples from the
2,048-token prompt, 24-output trace after dispatch 1462. One candidate
Q5_K gate/up dispatch took 40.44 ms (dispatch 5707), skewing its mean
to 652.34 µs. The median also regressed. No candidate kernel spilled.

| Operation | Baseline µs | Combined µs | VGPRs before → after |
|---|---:|---:|---:|
| Q4_K gate/up | 175.60 | 176.70 | 80 → 88 |
| Q5_K gate/up | 222.94 | 234.86 | 88 → 104 |
| Q6_K down | 142.42 | 111.20 | 48 → 104 |
| Q5_K down | 121.62 | 91.38 | 48 → 80 |

Reverted the paired singleton gate/up path. The narrower scope also leaves
the generic M4 projection untouched.

## End-to-end protocol

Use `gungnir-bench` with M4, `--draft-vocab 65536 --stop-eos`, one warmup
and two timed repetitions per executable per prompt, ordered baseline,
candidate, candidate, baseline under one exclusive benchmark lock. Report
the median and full range over four timed runs per variant.

- Prose: “Write a detailed 300-word essay about the history of the printing
  press.” (29 prompt tokens, 300 generated).
- Synthetic: `--prompt-tokens 2048 --max-tokens 128`.

In both the combined and initial down-only trials, baseline and candidate
reported identical output counts, verification cycles and acceptance:
300 outputs in 140 cycles with 159/301 drafts accepted (52.82%) on prose;
128 outputs in 32 cycles with 95/95 accepted (100%) on synthetic.

## Down-only qualification

`qwen4-kernels` passed. Frozen baseline checks at draft depths 1 and 2
(128 synthetic prompt tokens) matched 32/32 greedy tokens each; depth 3
on prose matched 64/64. All three had zero prompt top-64 KLD and zero
maximum absolute difference.

| Prompt | Baseline tok/s [range] | Down only tok/s [range] | Accepted |
|---|---:|---:|---:|
| Synthetic | 102.029 [101.942, 102.156] | 105.521 [104.861, 105.760] | 95/95 |
| Prose | 64.486 [63.894, 64.833] | 53.036 [50.571, 59.480] | 159/301 |

Synthetic gained 3.42%. The first prose run regressed 17.8%, with unusually
large timing variation even in prefill (9.168–378.771 tok/s on the candidate).
This prompted a separate prose-only ABBA using the same binaries, one
warmup and three timed repetitions per executable invocation.

### Prose-only repeat and decision

| ABBA leg | Median decode tok/s | Min–max |
|---|---:|---:|
| A baseline | 64.527 | 64.048–64.675 |
| B down only | 66.675 | 66.640–66.749 |
| B down only | 66.687 | 66.495–66.702 |
| A baseline | 64.624 | 63.807–64.746 |

Across six timed runs per variant, the repeat improved the median from
64.576 to 66.681 tok/s (+3.26%). All four legs again reported 300 outputs,
140 cycles and 159/301 drafts accepted (52.82%). No change in reported
acceptance or output length explains the reversal.

The initial regression did not recur, but all four candidate measurements
in that trial fell below the slowest baseline measurement. The prefill
outlier suggests timing interference; it cannot explain the decode losses
on its own. With the cause unresolved, retain the original kernels. The
16-row down stripe remains a candidate for future investigation.
