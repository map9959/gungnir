# GUNG-332: Where Loom saves routed verification time

**Test the wave layout first.** On the original Qwen4 UD-Q4_K_XL,
gate/up accounts for 76% of the mean routed gap at three Gungnir rows
and 78% at eight. Q4_K gate/up is the largest single contributor in
both comparisons. Loom assigns **32 independent output channels per
wave**, with up to eight expert uses per accumulator vector. The
[Phase 13 FP16 experiment](phase13-routed.md) assigned 16 channels per
wave, exchanging fragments between half waves. It tested a materially
different matrix mapping. The traces support investigating that
difference; they cannot isolate its speedup.

## What ran

Offline reanalysis of the [pinned card and runtime](../09-10-baselines/phase10-loom.md#inputs-and-storage)
(`da364845`, `hrx-loom` 0.3.0) and [GUNG-321](phase13-profile.md#integrated-traces)
(binary `fae8f02`, analysis `bd68a17`), checking the retained Gungnir
path at `1989120`. The installed
`dispatch/experts.loom` and three `kernel/qwen4_moe_*_0ulp.loom` files
match the card manifest's Git blobs. The [Phase 13 release panel](phase13.md)
provides HTTP results; the per-kernel samples below come from the earlier
instrumented controls.

* **Loom forced MTP, target.** `prepare.loom` selects the narrow recording
  (`dot_packet=3`, up to four rows). All 146 target pairs show
  `q4_route_fused_top10` and `q4_{gate,down}_0ulp_le15_*` in every layer.
  In `dispatch/experts.loom:225–241` this goes directly to `le15`.
  Despite the “0 dedup” comment, `q4_gt0_dedup_le15` and the down
  equivalent check ownership inline and gather matching route slots.
  The Q8 expert kernels in the `is_mtp` branch serve the predictor.
  Counting them as target layers, or selecting `m1` by a one-row live
  count alone, gives the wrong path.
* **Loom C4, auto.** The dominant 200 pairs use multi-stream DFlash2
  proposals and the M16 recording. Each layer shows `q4_route_wmma_small`,
  `route_top10_fast_routes_le16`, `q4_s4_gate_0ulp_*` and
  `q4_s4_down_0ulp_*`. `epoch.loom:384–400` sends packets 4 **and** 5
  through `flash_next_route_cnt_tasks` → `flash_next_experts_tasks`.
  The latter consumes `tasks_in` directly (`dispatch/experts.loom:510–527`).
  There is no separate `q4_fast_routes_le16` here and no live 4/5-row
  switch inside this branch. The threshold applies to the general path.
  `kernel/routing.loom:452–505` selects **eight** despite the `top10`
  name. It groups matching IDs; `s4` handles one, 2–8 and 9–16 uses
  per expert, with two accumulator sets for the last case. The timed
  tail also has 17 `s4` passes in smaller recordings.
* **Gungnir, both.** `src/qwen4/qwen4_engine.hip::run_ffn_decode`
  at `1989120` uses `route_and_group` through eight rows on the grouped
  path, then separate route and group above eight. The profiled release
  still had separate routing and grouping throughout. Both use the
  projection kernels seen in the trace:
  `qwen4_moe_gu_silu_quant_kernel<12|13,2>` and
  `grouped_projection<13|14,true>`. Mode 2 packs up to four assignments
  per group. One row uses mode 0 and fused down/combine. The wide WMMA
  time elsewhere in C4 does not describe these integer projections.

## Device time by format

Independent medians of summed milliseconds per target pass. Parentheses
give calls per pass. Exclude routing, shared FFN, final combine, drafts,
prefill and gaps. Gate/up includes activation and hidden publication.

| Trace | Passes | Q4_K gate/up (24) | Q5_K gate/up (16) | Q5_K down (16) | Q6_K down (24) | Routed |
|---|---:|---:|---:|---:|---:|---:|
| Gungnir MTP 2 | 9 | 2.604 | 1.926 | 1.051 | 1.640 | 7.209 |
| Gungnir MTP 3 | 18 | 3.569 | 2.710 | 1.322 | 2.091 | 9.691 |
| Gungnir MTP 4 | 7 | 4.343 | 3.247 | 1.555 | 2.386 | 11.589 |
| Loom MTP ≤4 | 146 | 2.281 | 1.764 | 1.023 | 1.740 | 6.896 |
| Gungnir C4 8 | 235 | 8.150 | 5.665 | 2.747 | 4.346 | 20.904 |
| Loom C4 M16 | 200 | 5.889 | 4.078 | 2.362 | 3.638 | 15.933 |

Use **means** for additive attribution. In table column order, Gungnir
three-row minus Loom MTP is **1.231, 0.913, 0.296, 0.395 ms** (35%, 34%,
22%, 19% of each Gungnir cost). C4 eight-row minus M16 is **2.375,
1.560, 0.403, 0.726 ms** (29%, 28%, 15%, 17%). Thus gate/up contributes
2.144 of 2.835 ms and 3.935 of 5.064 ms respectively. Per call the MTP
gate/up gaps are 51 and 57 µs: Q4_K leads in aggregate partly because
it occurs more often. There is no Q4_K down in this trunk.

For a second denominator, sum **all** target passes after the final
prompt, including tails, and divide by reported completion tokens
(including the first output, excluding prompt work). This charges
Gungnir's inseparable combine on its single one-row pass in each run.

| Trace | Passes / outputs | Q4_K gate/up | Q5_K gate/up | Q5_K down | Q6_K down | Routed ms/output |
|---|---:|---:|---:|---:|---:|---:|
| Gungnir MTP | 35 / 64 | 1.867 | 1.399 | .709 | 1.104 | 5.078 |
| Loom MTP | 146 / 300 | 1.126 | .864 | .498 | .838 | 3.326 |
| Gungnir C4 | 244 / 1600 | 1.222 | .846 | .409 | .651 | 3.128 |
| Loom C4 | 217 / 1600 | .755 | .535 | .304 | .476 | 2.070 |

The roughly 34% lower routed cost per output includes different numbers
of passes, contexts, acceptance and route overlap. For MTP, dividing
instead by anchors plus proposals gives 325.0 / (35 + 66) = **3.22**
versus 997.9 / (146 + 287) = **2.30 ms per candidate row**. Loom accepted
153 drafts versus Gungnir's 28. The C4 IRPF indirect grids show `0x0x0`;
the counters cover warm-ups too. M16 denotes capacity. Dividing by 16
would invent a live-row count. Neither comparison predicts port speedup.

### Reproduce the cut

Use the [Phase 12 IRPF hashes and decoder](phase12.md#measuring-loom).
`single-full.irpf` and `fine-c4.irpf` contained 384,633 and 1,021,602
events respectively at 99.81 MHz, zero reported drops. Sort by start
tick. Pair prefix/suffix command buffers in order: first 146 of 444
`27/26` pairs before speculation-off; last 200 of 806 `41/40` pairs
after three C4 warm-ups. For the full C4 denominator append four `28/24`
and thirteen `37/36` pairs; stop before the next prompt. These IDs are
local to these files. Require the four format counts above and 40 route
selections per pair. For GUNG-321 use `hip-m4` and `finite-c4` target
intervals from embedding through stage-two argmax, 40 layers each,
grouped by embedding grid Y. Sum end minus start within each family
before taking the median. Different profilers perturb spacing; no wall
rate or memory bandwidth is inferred here.

## Why the mapping matters

In `qwen4_moe_gate_0ulp.loom:350–428`, wave 0 owns gate and wave 1 up.
Channel = `32 * tile + lane`; the activation row is `(lane % 16) / 2`
with unused narrow rows redirected. Both halves read matching activations
from LDS, while lanes 0 and 16 load **different weight rows**. Each lane
feeds its own contiguous K16 fragment to `vector.mma` and extracts its
own result by use index. Up hands FP32 values to gate through LDS.
Down uses `64 * tile + 32 * wave + lane`. The `s4` bodies at lines 690
and 972 of `qwen4_moe_s4_0ulp.loom` retain this channel mapping. For up
to eight uses this spends 32 × 8 result slots on 32 channels, versus
16 × 16 in the rejected prototype. For the same 32 channels and K,
that halves the required matrix operations and avoids explicit
half-wave fragment exchange in the source. It does **not** halve weight
bytes. IRPF supplies no proof of compiler lowering or stalls.

Arithmetic also differs. Loom converts BF16 inputs to FP16, reconstructs
Q4_K/Q5_K with half-rounded scale and negative minimum and FP16 FMA;
Q6_K uses unsigned six-bit codes with scale `d * signed_scale` and
bias `-32 * scale`, each narrowed before FMA. Matrix accumulation is
FP32. SwiGLU rounds to FP16, down to BF16. Gungnir uses Q8 activations
and packed integer dots, requantizes SwiGLU by 32-value maximum and
publishes FP32 grouped down. `0ulp` supplies no cross-engine guarantee.

### Hardware check

The standalone [gfx1151 probe](../../../tests/gpu/qwen4/half_wave_probe.hip)
tested 32 distinct channels, 1–8 uses, K=64 and 33 inputs (one sentinel
and 32 pseudorandom integer-valued FP16 cases). Maximum absolute error
against scalar FP32 was 0.00012207 over 38,016 outputs. The generated
kernel had four `v_wmma_f32_16x16x16_f16` and no `ds_bpermute` instructions.
This confirms the mapping on the tested GPU. Other architectures and
compiler lowerings need separate checks.

```sh
scripts/run_build.sh -- hipcc --offload-arch=gfx1151 -O3 \
  tests/gpu/qwen4/half_wave_probe.hip -o build/half-wave-probe -lamdhip64
scripts/run_gpu.sh -- build/half-wave-probe
```

Next replay real routes for both
gate formats, including the cost of producing compatible down inputs.
Keep a separate check for 9–16 uses. Run numerical and full-model gates
before ABBA. Merely widening groups cannot help at three rows; at eight
the [recorded route replay](phase12-controls.md#route-replay) removes at
most 9.92% of groups. The [previous staged trial](phase13-routed.md)
also shows why a Q4_K-only screen cannot justify replacing all four paths.
