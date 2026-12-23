# GUNG-320: frozen Qwen4 controls

Use the [Phase 9 shards and embedded tokenizer](qwen4-reference.md), raw
UTF-8, no added or parsed special tokens. Tuning uses the three Phase 9
inputs (prose, code and long), 8 incremental predictions each for FP32.
The original CPU controls stay at 64/64/4. Held-out FP32: 704 predictions
each (2,112 total). Inputs below are C++ strings, no implicit trailing LF:

```cpp
run("story", "After the tide withdrew, the lighthouse keeper found a wooden box on the stairs. Inside it was", 704);
run("source", "#include <vector>\n#include <algorithm>\n\n// Merge overlapping closed intervals, ordered by start.\nstruct Interval { int start, end; };\nstd::vector<Interval> merge(std::vector<Interval> intervals) {\n", 704);
std::string ledger;
for (int i = 0; i < 100; ++i)
    ledger += "Entry " + std::to_string(i) + ": the north platform received " + std::to_string((37*i+9)%101) + " crates of pears and returned the empty baskets by rail.\n";
run("ledger", ledger + "Summarize the deliveries, starting with the first ten entries:\n", 704);
```

Fresh state per input; no sampling, EOS stop, template, penalties or drafts.
Use the external greedy ID (lowest ID on ties) to advance every participant.
One prompt prefill followed by single-token steps; use cached M3 with one
active slot, original weights, FP16 KV and full head. Score each workload
separately over all 248,320 logits using double KL(reference || evaluated)
in nats, nearest-rank p95, and forced argmax matches. Changed arithmetic
must have mean and p95 no higher and matches no lower than Phase 12 on
**each** held-out set. Review worst rows and routing separately. Do not
tune on these sets. No automatic promotion: require operator, rollback and
schedule checks in [Phase 13](phase13.md) and explicit review of CPU
failures. CPU still requires every row ≤0.001 and exact forced and free
greedy agreement on both full and cached replays.

## Reference provenance

Archive on map9959: `~/gung-p13-320/` (FP32), `~/gung-p9-ref/` (CPU).
Keep them separate even where case names coincide. Rehashed both original
shards, the three CPU dense traces and the original `libllama.so`; all six
match [Phase 9](qwen4-reference.md). CPU `.f32` denotes the storage format;
the original K-quant projections use Q8_K activations. CPU ID file SHA-256:

```text
30384511b5c86ec244e4baa31eca17617e3e7e001939f3e27f7384b29a3e4b7b  prose.ids
6879532dda2eab31ea1b64f49e11a45bfcba7f0a2ac3bfff55b574a9bb806282  code.ids
6f74e2352160ef3d5340ee26aba3dedcfb6acfa6994ea2aeb427c016e4101b4f  long.ids
```

For the second reference, start with the same external revision
`3d945ca5dfb54a7ba332aece425646ee7706e50d`. In a private source archive,
change the CPU dot traits for Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL and BF16:
set `vec_dot_type` to F32 and replace `vec_dot` with a single-row function
which calls the type's `to_float` into thread-local scratch and then
`ggml_vec_dot_f32` on that row and the unquantized activation. Both dense
and indexed matrix products use those traits. Build Release, GCC 16.2.1
native, `GGML_CPU_REPACK`, `GGML_LLAMAFILE` and `GGML_BLAS` off. Preload
the private CPU backend for external capture only. Check dynamic library
resolution including the base library. No external libraries enter the
Gungnir build.

An independent eight-row prose smoke capture had identical IDs to the
first eight original CPU predictions. Even with prefixes matched exactly,
KL(FP32 || original CPU) averaged 0.0348035 nats, peaked at 0.174252
(step 7), and exceeded 0.001 on seven rows. This measures the combined
change of backend options and arithmetic; it cannot isolate one kernel.

Use the Phase 9 driver protocol (`capture` in `tests/qwen4_reference.hpp`)
with extra buffer types and flash attention disabled, CPU only, 12 threads,
context/batch 4096, microbatch 512. FP32 describes decoded projection
weights, activation operands and dot products. Preserve FP16 KV and model
mask storage. Each `.ids` records the exact prompt and every forced step;
`.f32` is the complete little-endian logit matrix. SHA-256 of external
artifacts and the read-only Phase 12 (`fae8f02`) libraries:

```text
ad0981bd9c404bcfdf7738435889ca7041649322dbf068eaf55837841e1f210e  external/ggml/src/ggml-cpu/ggml-cpu.c
145cb48b06045ada05fd3ad5da2ff44bac42869c24780a9d0b1c120f2ff3763e  private/bin/libggml-cpu.so
90c90fee5f9fc95516f09770cfad22de1323b5a8573a0061e7039f72c6cd5d9c  private/bin/libggml-base.so
61e4ca91895bd0483c0a66a6f3d75053cb2f3d0f219c11423f4c014105524ab0  libggml.so
25cb86e816a6eaf735e3373096ac852b840182a6c2b4f7246823daa9610d0a50  driver.cc
4806f53fe91dcd3bd958ed0887109eb25385a6a249f2adb3859460f21ccca4d8  prompts.inc
0472099786f11233b98379cb7c1e5bb85905a93102828f812d4b7147d024025d  capture-fp32
6ee5a9d56cf7e9fdba99e30ebba8247d70eba92b8ad757a2c01f84318df2d4a7  libgungnir_engine.so
e64fabc1de58526fb32f87f3e46f60bb182c4fd63f792df8aa62f20aeffa74a6  libgungnir_qwen4.so
```

Loom 0.3.0 (`e2c41a7`) remains unscored. The available HTTP captures
include templating and `logprobs:null`. I found no equivalent forced-ID
raw full-logit export in the local server or benchmark options.

## Matched operand audit

Use the [Phase 11](phase11-parity.md) five-token CPU captures at step 0:
layer 0 `final_output`, second `hc_mixed` with all 40 ordered expert
IDs, `ffn_moe_swiglu`, and final `result_norm`. The external audit
`operands.cc` reads original rows, requires FP32 dot operands in the
private backend, compares every decoded weight to
[`weight`](../tests/qwen4_operands.hpp), and compares that backend's
actual FP32 dot to a double sum using the independent scalar decode.
No input rounding here. All results finite; maximum decoded weight
difference **zero** across all five projections.

| Projection | Dots | Relative L2 | SNR dB | Max absolute |
|---|---:|---:|---:|---:|
| Q8_0 SSM out | 10,240 | 1.22e-7 | 138.26 | 5.41e-7 |
| Q4_K gate | 20,480 | 1.07e-7 | 139.39 | 3.62e-7 |
| Q4_K up | 20,480 | 1.15e-7 | 138.76 | 3.43e-7 |
| Q5_K down | 81,920 | 7.91e-8 | 142.03 | 1.33e-7 |
| Q6_K head | 248,320 | 1.27e-7 | 137.90 | 2.67e-6 |

This sample validates these projection formats on matching inputs.
It does not exhaustively test the embeddings, all layers or the
recurrent and attention implementations.

### Frozen projection checks for these inputs

`rounding.cc` independently rounds both decoded operands to FP16 or
nearest-even BF16. Input error below compares double sums before and
after rounding, normalized by the norm **after** rounding. Separately,
compare single-precision `fmaf` in column order with the corresponding
double sum, for unrounded, FP16 and BF16 inputs. Freeze accumulator
limits at twice the largest measured errors across the three paths,
rounded up. SNR floors are rounded down from `-20 log10(relative limit)`.
Apply all three limits to finite, pre-store FP32 projection results
on these captures. For code/scale factorizations, reconstruct the actual
rounded operands and scaling order in double first. These absolute
limits are specific to the captured magnitudes.

| Projection | FP16 input rel / max | BF16 input rel / max | Accumulator rel ≤ | SNR ≥ dB | Max ≤ |
|---|---:|---:|---:|---:|---:|
| SSM out | 2.36e-4 / .00166 | .00164 / .00543 | 2.2e-6 | 113 | 1.3e-5 |
| Gate | 2.54e-4 / .000448 | .00200 / .00322 | 1.6e-6 | 115 | 7e-6 |
| Up | 2.72e-4 / .000361 | .00219 / .00387 | 1.7e-6 | 115 | 9.1e-6 |
| Down | 2.39e-4 / .000336 | .00196 / .00316 | 8.2e-7 | 121 | 2.1e-6 |
| Head | 2.86e-4 / .00475 | .00318 / .04743 | 1.6e-6 | 115 | 5e-5 |

## FP32 trace SHA-256

The [checked-in IDs](../tests/fixtures/phase13/) use the same decimal
tokens, rewrapped without trailing spaces. Hashes below cover the original
external files. All six dense traces passed `freeze` validation (size,
finite rows, ID bounds and per-row argmax). Prompt/prediction lengths:
prose 5/8, code 15/8, long 2464/8, story 20/704, source 48/704 and
ledger 2495/704. The final three total **2,112 held-out rows**.

```text
ca1ee50027390826e1e30d4008eb24724e7f32e31a6f215dd4c4d943858b627b  smoke/prose.ids
4acc7cb7e5965fe9da96dfc8abd28b768e6f5cfd8ff89a8931cb585549750aaf  smoke/prose.f32
b094fac9d43698909f37e69acd92da7a3ea54f7c43e167c3141d817da3a18167  code.ids
48444f61755f00ddac45c2d351ba36bd5bd86ec9be9bdfb443cb286cae9a28e9  code.f32
3f3088bf47165172387332639c1c6577c134d338b72302848afe817a723cb03c  long.ids
6dcfa514749e190e25277a8dc8fa83315a73df3ef2bc8358c7fac436422bbe5a  long.f32
f6176679b0e0255b15f28e2681c324ad2b5a4c81b841c58745b3d9c7b04a63f8  story.ids
a39ff664cc95340a2d8aa3cd5e4918998464b031bdc7a479b1127d54dd8bbfe6  story.f32
6d07f9078cfea7dc6aac15e8e3b65c1a0393579100a5682ba071e1c568c53026  source.ids
460d8017cf2b769ab6505e4426d1046f75abf32b66b10906ab2fe21de572aede  source.f32
df879857c24f0b679591b0a4b8b2eac0d8da1a62dd83cdb5e5603085aa38fef2  ledger.ids
8c0431df1c8438f901527380e0477e68be3e28bdc72cfabed133d3a31d270479  ledger.f32
```
