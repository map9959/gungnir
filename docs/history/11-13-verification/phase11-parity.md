# Phase 11 — Qwen 4 parity beyond routing

**The Q6_K language head alone exceeds the 0.001-nat gate on both prose
rows when given the exact CPU input.** The discrepancy follows the activation
quantizer. Changing only the head to CPU arithmetic still fails on native
hidden states. Both effects matter. Matched-input replay found no semantic
error in the sampled recurrence, expert indexing or projection kernels.

## Controls

Base `d924222`, M3, F16 KV, no repack. Use the [same model and CPU
runtime](../../qwen4/reference.md) and [Phase 10 callback captures](../09-10-baselines/phase10-parity.md)
for IDs `760 6511 314 9338 369`, then `11751`. The external second row is
incremental. All KL values are `KL(CPU || candidate)` over 248,320 logits.
Both unmodified rows must independently pass 0.001 and match greedy IDs
`11751 13`. Tensor errors below are relative L2 unless labeled otherwise.

A temporary engine build synchronized copies at producer boundaries with
graph capture disabled. It split the prompt inside `run_prefill_all`, keeping
token history, positions and cache state across chunks. Widths 1–4 invoke
the decode body, width 5 or more uses BF16 prefill. No diagnostic code or
external runtime is required by the engine.

| Native path | Five-token KL | Six-token KL |
|---|---:|---:|
| Single prefill | 0.03752091 | 0.00388096 |
| Five-token prefill then one cached token | — | 0.00272662 |
| Chunks capped at 1, 3 or 4 | 0.01152650 | 0.00322001 |

All three decode-only chunk sizes yielded byte-identical logits for each
prefix. Every native row matched greedy and failed KL.

## Recurrent state and output projection

Replace `d_qkv_gate` and `d_ba` immediately after projection with CPU
`linear_attn_qkvz` and `beta_alpha` at the corresponding positions. Split
the first 8192 channels from the 4096 gate channels and the first 32 beta
values from the 32 alpha values. Compare layers 0 and 38. The 24,576
convolution history elements matched the last three input rows exactly in
channel-major order. State is `[32,128,128]` in value-head, value, key order.

| Matched input | Layer 0 state | Layer 38 state |
|---|---:|---:|
| Five-token prefill | 3.37e-7 | 1.86e-7 |
| Six-token prefill | 2.85e-7 | 2.00e-7 |
| Five plus cached one | 2.81e-7 | 1.98e-7 |
| Four plus two | 2.82e-7 | 2.52e-7 |
| CPU five-token state plus one ordered step | 2.26e-7 | 8.83e-8 |

The last experiment called `prefill_gdn_ordered` directly with disjoint
buffers, model weights, sigmoid gating and the actual CPU `new_state`
copied over the native five-token state. FP32 gated outputs differed by
1.49e-7 and 1.57e-7. With CPU `final_output` supplied directly to layer 0
`ssm_out`, the Q8_0 projection differed by 0.00752 in prompt prefill and
1.75e-7 for the cached token. Replaying the prefill dot with BF16 operands
and double accumulation matched native to 1.07e-5. The cached projection
uses 32-element activation blocks as does this CPU Q8_0 projection.

For a separate boundary test, repeat the six captured projection rows
cyclically to 129 rows. Compare ordered GDN with one-row calls from zero
state. Chunks capped at 16 or 64 gave zero measured error. At 65 rows the
implementation switches to the 16-row WMMA scan with FP16 intermediates.
For 65+64, maximum relative errors across the two layers were 1.62e-4
in final state and 1.31e-4 in gated output; for one 129-row call they were
2.75e-4 and 1.78e-4. History stayed exact. This synthetic operator test
does not measure long-prompt logit parity.

## Matched experts

Feed the second `hc_mixed` in each layer to the FFN and supply CPU
`ffn_moe_logits` before top-k. At layer 0 all eight ordered IDs matched on
every row. Compare the prompt's 40 selected expert calls in token-major
order. For an independent down projection, replace its input with CPU
`ffn_moe_swiglu`, rounded to BF16. Compare before weighting or shared-expert
addition.

| Layer 0 prompt tensor | Native vs CPU | Scalar replay vs CPU | Scalar replay vs native |
|---|---:|---:|---:|
| Q4_K gate/up through SwiGLU | 0.007735 | 1.32e-7 | 1.33e-4 |
| Q5_K down, matched SwiGLU input | 0.024801 | 1.48e-7 | 5.80e-5 |

For each selected expert, unpack the original GGUF scale, minimum and
codes. Accumulate in double. CPU replay quantizes input in blocks of 256
as below. Native prefill replay rounds inputs, dequantized weights and
stored outputs to BF16, with SwiGLU before the intermediate store.
With only FFN input and routes matched, the combined layer 0 FFN differed
by 0.00915 on the prompt and 0.00926 on the cached token.

## Isolating the language head

Replace the last residual with CPU `l_last-39` before the output HC mixer,
or substitute `result_norm` immediately before quantizing for `output.weight`.
Both experiments produced byte-identical native logits for each prefix.
With the exact CPU `result_norm`, native KL was **0.00103891 / 0.00112101**,
max absolute logit error **0.27693 / 0.22964**.

For an independent replay, unpack the eight Q6_K superblocks in each
2048-wide row. Each weight is the FP16 block scale times a signed scale per
16 elements times `(code - 32)`. Sum in double and cast to FP32. Vary only
the activation representation:

* Native: read the actual signed bytes and scales from `d_mixed_q8` and
  `d_mixed_d`. For both matched inputs they exactly reproduced rounding
  to 32-element blocks with an FP16 scale `max(abs(x))/127`.
* CPU: for each 256-element block use `s = 127.f / max(abs(x))` and
  `roundEven(x*s) * (1.f/s)` with FP32 scale, or zero for a zero block.
  A simultaneous sign flip of the codes and scale leaves products unchanged.

On the matched inputs, replaying native bytes reproduced GPU logits within
1.91e-6 max absolute error; the CPU rule reproduced external logits within
2.90e-6 and KL below 1.6e-12. This isolates the activation representation
from Q6_K weight unpacking.

### Interactions across the trunk

Each substitution below uses CPU values in all applicable layers and
keeps the remaining operations native. The last two columns apply the
256-element head replay to the **same captured final activation**. At
layer 39 use only available CPU FFN positions. These are diagnostic runs,
not qualifying results.

| Substitutions in full prefill | Native head, 5 | Native head, 6 | CPU head rule, 5 | CPU head rule, 6 |
|---|---:|---:|---:|---:|
| None | 0.037521 | 0.003881 | 0.046918 | 0.003225 |
| Router scores | 0.002713 | 0.001237 | 0.005776 | 0.000170 |
| Scores + GDN projected inputs | 0.002121 | 0.002891 | 0.001707 | 0.000154 |
| Scores + FFN inputs | 0.002039 | 0.001058 | 0.000925 | 0.000677 |
| Scores + FFN inputs + routed SwiGLU | 0.001548 | 0.000965 | 0.000754 | 0.000541 |
| Scores + complete FFN outputs | 0.001166 | 0.000491 | 0.000324 | 0.000132 |
| Scores + GDN, attention and FFN block outputs | 0.000985 | 0.000637 | 0.000079 | 0.000120 |

With cached continuation the head change alone reduced KL from 0.002727
to 0.002144. On the prompt it increased KL. Matching router scores left
600/2048 prompt activation codes different under the CPU head rule, down
from 1559/2048 without substitutions. Replacing the block outputs as well
reduced this to 36/2048. With the CPU last residual, the output mixer
matched within 5.32e-8 relative error across both rows and all codes agreed.
The effects are non-additive. A head-only change would not establish
parity, and no evidence here justifies changing the native precision policy
or relaxing the gate. The remaining error after replacing block outputs
includes HC and PLE arithmetic. Coverage is limited to these two prose rows.

### SHA-256, raw FP32 in logical order

```text
fcb3e46cf5fa8737727ca72a3e1e1f2bebfcc7c08d2c9b7c6b7cc2fc13271e85  CPU logits, both rows
168efe56fa7f30bfc9078a180cbaee2b485cba4d5e386aa246786b496409383b  CPU result_norm, prompt
0beac8b6f0d436059838833e24d1373754c29c1884c043d3dbf4c485fc2c16cc  CPU result_norm, added token
f40b7b5cb84f5d4b77695eee05758aa23871ae0e8dfa014639578fe04fa011c2  CPU layer 0 prompt state
b75cea8b047c1d7b90c78e04782bb0bb8c3064c7f7b316042c70edf5fd05fb81  CPU layer 0 prompt expert down
b6b921c2f706bcfc32b30b0ce05bcf3a595cb3179f438e3dc7370e2828a00067  Native head, matched prompt input
0414bd915ff0fbcef2ed73e341503e91744c171bcb2db0bd90e991abf005475b  Native head, matched added-token input
```
