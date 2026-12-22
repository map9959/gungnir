# Phase 9.4–9.5: Qwen4 prefill

Baseline `7e9c8c1`, gfx1151, ROCm clang 22.0.0, UD-Q4_K_XL. The primary
comparison uses original weights. The 32 GiB cap and 2 GiB reserve are unchanged.

## Evidence and design

The 2,048-token M4 rocprofv3 trace shows 81 HC gate reductions taking 53.0 ms
and 40 expert combines taking 18.6 ms. The Q8_0 dense 128×128 kernel uses
40 KiB LDS, 224 allocated VGPRs and no scratch. A single dense dispatch took
382 ms, so the aggregate dense time is unsuitable for estimating steady state.
The initial local profiler runs returned wall time only; the shared baseline
trace supplied the dispatch measurements. No bandwidth PMC result is claimed.

- Run projections and FFN for up to 4,096 rows, the routing and GDN limit.
  Keep attention spans at 2,048. One 4K attention span would send the dense
  first 2K through sparse attention and double score scratch. An 8K prompt
  uses two outer chunks and four attention spans.
- Reuse three stream-ordered buffers. PLE key/value, HC gates, GDN projection
  then workspace, attention workspace and routed outputs share the largest.
  Two more hold PLE gated/normalized values, GDN split QKV/Z, attention
  projection/query data and FFN activations in their respective phases.
  PLE embeddings, residuals and the attention output across spans stay live.
- For Q8_0 above 64 rows, assign four HC streams or both shared projections
  to the same wave. Preserve the WMMA reduction order, consume FP32 gates in
  registers and round the final result to BF16. At 4K the avoided HC gate
  write/read is 20 GiB (80 projections); shared gate/up saves 1.25 GiB.
  The gated shared down projection overwrites the combine input directly,
  saving another 2.5 GiB of zeroing and reads. These are logical bytes.
  Both fused kernels use 40 KiB LDS, wave32 and zero spills in the compiled
  code object (188 VGPRs for HC and 180 for shared). Repacked matrices keep
  the existing projection kernels.

## Correctness

`prefill-wmma` and `qwen4-kernels` passed. The latter compares both fused
outputs with the unfused path on 133 rows, requiring finite, equal BF16 values
apart from signed zero. Frozen baseline top-64 and greedy checks:

| Prompt | Mode | KLD | Max logit difference | Greedy |
|---:|---|---:|---:|---:|
| 513 | M3 | 0 | 0 | 8/8 |
| 4,097 | M3 | 0 | 0 | 8/8 |
| 8,192 | M4 depth 3, draft vocab 65,536 | 7.03e-6 | 4.7394 | 8/8 |
| 4,096 | M3 MQ4 vs MQ4 | 0 | 0 | 4/4 |

The 8K check passed the 1e-3 KLD gate but showed logit drift. Repeating the
baseline gave zero difference. The scratch and batching changes alone gave
the same KLD and maximum difference as the fused build. These checks
use the benchmark's repeated synthetic prompt and do not establish exact
equivalence on arbitrary prompts.

The [real-text copy controls](phase9-prefill-batching.md) found that the
baseline could record different prompt predictions on its two oracle passes.
Serializing copies restored exact 32-token agreement at both batch sizes.
`81ade7b` records an event after each PLE upload and waits before reusing
that bank. `gungnir-bench` now rejects a GNOR file when its first generated
token does not share the highest stored prompt logit, on both save and load.

## Warm ABBA

`gungnir-bench --mode m3 --max-tokens 2 --reps 1 --warmup 1`, with one
process per observation under `scripts/run_gpu.sh --bench`. Values are median
prefill tokens/s [min, max] across the two observations per build. With this
small sample, treat the Qwen3.6 control as a regression check only.

| Model | Rows | Baseline | Candidate | Change |
|---|---:|---:|---:|---:|
| Qwen4 original | 4,096 | 2,046.5 [2,029.7, 2,063.3] | 2,209.2 [2,207.2, 2,211.2] | +7.9% |
| Qwen4 original | 8,192 | 1,807.5 [1,807.2, 1,807.9] | 1,981.9 [1,981.8, 1,982.0] | +9.6% |
| Qwen3.6 original | 4,096 | 2,972.5 [2,970.6, 2,974.4] | 2,982.9 [2,980.4, 2,985.5] | +0.4% |

Qwen4 reported 24.312 → 24.103 GiB at both lengths. Median TTFT fell from
2,001.6 to 1,854.1 ms at 4K and from 4,532.1 to 4,133.4 ms at 8K.

Separately, MQ4 at 4K moved from 2,009.0 [1,995.7, 2,022.4] to 2,017.9
[2,014.3, 2,021.5] tokens/s (+0.4%). The ranges overlap; there is no clear
throughput gain here. Allocation fell from 25.496 to 25.287 GiB.

A second 4K ABBA held the new scratch layout and batch sizes fixed. The
unfused build reached 2,064.5 [2,047.4, 2,081.6] tokens/s, versus 2,199.4
[2,199.1, 2,199.7] with fusion (+6.5%). This rules out larger batches alone
as the main explanation for the 4K speedup. The comparison measures the
HC, shared gate/up and gated store changes together.
