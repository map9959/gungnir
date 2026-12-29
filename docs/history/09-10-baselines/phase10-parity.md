# Phase 10.2 — Qwen 4 CPU and native logits

## Controlled comparison

Use the [Phase 9 reference](../../qwen4/reference.md) model, tokenizer, CPU build,
F16 KV and raw prose prompt. The first two predictions use input IDs
`760 6511 314 9338 369`, then the same prefix plus `11751`. The second CPU
row is incremental. Compare it with both one native cached step and a fresh
six-token native prefill. All layer, step and token indices below start at zero.

In the standalone CPU driver, set the context evaluation callback before
creating the context. Request FP32 and I32 graph nodes, copying their logical
elements immediately after evaluation, respecting byte strides on views.
Distinguish repeated names by execution order: the first `hc_mixed-0` is
the GDN input and the second is the FFN input. For the unscaled HC projection
select the `MUL_MAT` with source `blk.0.hc_attn_down_inject.weight`.
The callback run's two concatenated FP32 logit rows matched the first
1,986,560 bytes of the frozen CPU trace exactly (SHA-256
`fcb3e46cf5fa8737727ca72a3e1e1f2bebfcc7c08d2c9b7c6b7cc2fc13271e85`).

Native base `6b62be2`, M3, no repack. In a temporary diagnostic build,
copy tensors after their producer on the engine stream, before scratch
reuse. Bypass graph capture for the synchronous decode copies. Expand BF16
to FP32 by left-shifting the bits by 16. Compare all prompt elements and
only the new token for the second prediction. Relative error here means
`||native - CPU||₂ / ||CPU||₂` over the entire named tensor. These
diagnostics do not replace the exact greedy and 0.001-nat per-row gates.

## Replaying the first projection

Read `blk.0.hc_attn_down_inject.weight` from the original GGUF shard.
Each of the 260 rows contains 256 Q8_0 blocks. For each block read one
little-endian FP16 scale followed by 32 signed bytes. Use double sums for
the dot products and cast the result to FP32. Compare against `d_lo_inj`
immediately after `dispatch_dense_bf16` or `dispatch_hc_down_splitk`,
**before** the factor of 1/4 and SiLU. This tests the projection independently
of the gate, stream collapse and all subsequent layers.

* Unrounded control: multiply the CPU `hc_norm` values by the dequantized
  weights.
* Prefill: use the native `d_xn_bf16` and round each dequantized weight to
  BF16 (nearest, ties to even).
* CPU Q8_0: use CPU `hc_norm`. For each 32-element activation block with
  maximum magnitude `m`, replace each `x` by
  `roundEven(x * (127.f / m)) * float(fp16(m / 127.f))`, or zero for
  `m == 0`. Keep the original dequantized weights.

The Q8_0 reconstruction matched the external projection to relative error
`1.24e-7` on the prompt and `1.47e-7` on the added token (maximum absolute
error `4.58e-5` on both). Dropping activation quantization raised the
maximum errors to `0.2500` and `0.1739`. Thus using the same quantized
weight file still leaves a measurable choice of activation precision.

The CPU prompt tensors have SHA-256:

```text
4545776d9e32cfbac1ea3533511804b0a4de1347008b580f03f5477a50c4be9d  hc_norm (5 × 8192)
55a89a837c00561396c211e456961495b424b2465ecc3423b2973a1fb2ad7663  down_inject (5 × 260)
```

## First divergence

The first precision difference is the BF16 store after grouped RMSNorm.
Rounding the external first `hc_norm` to BF16 reproduced every native
prefill element for both prefixes. The native BF16 dot reconstruction above
matched the prompt projection to `2.07e-5` relative error (max `0.00693`),
versus `0.001089` (max `0.2535`) between native and CPU. The precision
choice explains most of this first projection discrepancy. The HC gate
and stream collapse already differ before GDN runs.

| Tensor (layer 0 unless specified) | Prompt | Added token, cached | Added token, prefill |
|---|---:|---:|---:|
| Repeated embedding and separate PLE gather | 0 | 0 | 0 |
| Grouped norm after gamma | 0.001700 | 9.51e-8 | 0.001641 |
| Raw HC down + inject | 0.001089 | 2.32e-5 | 0.001179 |
| HC mixed input to GDN | 0.01088 | 1.03e-7 | 0.01285 |
| QKV + gate projection | 0.01129 | 1.02e-7 | 0.02072 |
| Projected GDN output | 0.01381 | 0.005426 | 0.02011 |
| FFN input | 0.01678 | 0.007585 | 0.01410 |
| Router logits | 0.004860 | 0.000540 | 0.004408 |
| FFN output | 0.02474 | 0.01079 | 0.01152 |
| Residual after FFN | 0.01702 | 0.006486 | 0.01450 |
| Layer 3 attention output | 0.02492 | 0.02541 | 0.02319 |

Cached decode uses blockwise Q8 activations. The added token's first GDN
projections agree closely, but the GDN consumes history computed during
the differing prompt prefills. This comparison cannot separate history
error from recurrent arithmetic or output quantization. Layer 1 PLE gated
values differed by 0.005707 on the prompt, after the layer 0 residual had
already diverged. Neither PLE nor full attention can initiate that difference.

## First change in expert selection

At layer 0, prompt position 2 (ID 314), CPU selected expert 117 over 103
(`-4.70761` vs `-4.71809`). Native reversed them (`-4.73978` vs
`-4.73826`). At position 3 (ID 9338), expert 72 replaced 179. Both sets
retained seven of eight experts. The new token first changed routes in
layer 5 on both paths, replacing 58 with 86.

Sorting each runtime's own 256 scores recovered every captured top-eight
set. For layers 0–3 a double-accumulation router replay using each side's
FFN input and matching weight precision (BF16 in prefill, FP32 otherwise)
gave relative errors below `4.5e-6`. There is no evidence of an incorrect
top-k operation here. The sets differed across runtimes on 98/196 prompt
rows (CPU computes only the final position's last FFN), 9/40 added-token
cached rows and 14/40 added-token prefill rows.

Holding the layer 0 FFN input fixed isolates the router. Rounding the CPU
input and router weights to BF16 retained 117 and 179. Using the native
FFN input with the original FP32 weights still selected 103 and 72. Thus
these two substitutions follow the upstream activations even when the
router dot product uses higher precision.

## Dense gate

Both paths produced greedy IDs `11751 13` and both failed on both rows.
Full-vocabulary KL was `0.03752090529` at the prompt, `0.002726623087`
on the cached step and `0.003880959218` on the recomputed prefix. The
CPU reference self-test passed; it checks the trace machinery only.
The uninstrumented release checker reproduced the cached run's KL and
maximum absolute errors on both rows.

### Substituting CPU intermediates in prefill

Each row below is a separate temporary experiment. Replace the first
`d_mixed_bf16` after HC collapse with rounded CPU `hc_mixed`, or overwrite
`d_router` with CPU `ffn_moe_logits` immediately before native top-k.
The latter changes both expert membership and mixing weights. For the
six-token run concatenate prompt and incremental CPU values; at layer 39
replace only the available final positions. All other operations remain
native. The columns show full-vocabulary KL in nats.

| Substitution | Prompt | Six-token prefill |
|---|---:|---:|
| None | 0.037521 | 0.003881 |
| Layer 0 GDN input | 0.006642 | 0.002124 |
| Layer 0 router scores | 0.008151 | 0.001983 |
| All router scores | 0.002713 | 0.001237 |

Replacing the first HC output alone cut prompt KL by 82%. Replacing all
router scores cut it by 93%, yet both rows still exceeded 0.001. These
effects overlap. The experiments establish sensitivity to early arithmetic
and routing on this prompt; they do not identify a faulty kernel or
establish parity. No runtime changes, external dependencies, new tolerances
or oracle replacements were retained. Isolating the remaining error would
require matching recurrent state and replaying the expert and output
projections with identical inputs. Longer prompts and sparse attention are
outside this trace.
