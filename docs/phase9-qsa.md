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
