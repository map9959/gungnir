# GUNG-320: frozen Qwen4 controls

Use the [Phase 9 shards and embedded tokenizer](../../qwen4/reference.md), raw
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

Archive on map9959: `~/gung-p13-320/plain/` (FP32), `~/gung-p9-ref/` (CPU).
Keep them separate even where case names coincide. Rehashed both original
shards, the three CPU dense traces and the original `libllama.so`; all six
match [Phase 9](../../qwen4/reference.md). CPU `.f32` denotes the storage format;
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
`ggml_vec_dot_f32` on that row and the unquantized activation. Disable
both `ggml_compute_forward_mul_mat_tiled` and
`ggml_compute_forward_mul_mat_id_tiled` dispatches so dense and indexed
matrix products use those traits. Build Release, GCC 16.2.1
native, `GGML_CPU_REPACK`, `GGML_LLAMAFILE` and `GGML_BLAS` off. Preload
the private CPU backend for external capture only. Check dynamic library
resolution including the base library. No external libraries enter the
Gungnir build.

**Discard the preliminary traces in the parent directory and IDs in
`08a59f9`.** An initial implementation changed the dot traits but missed
the tiled paths. `tiled.cpp` interprets activation rows as `block_q8_K`
even after changing the traits to F32. Tiling starts at eight rows.
The five-token smoke test missed
the problem; the 15-token code prompt started with 99753 and the held-out
source repeated ID 95988 for 703 steps. All rows were finite and matched
the exported argmax. With flash attention still disabled, switching off
tiling alone restored all eight expected code predictions, starting at
328. The matched operand audit also reproduced after rebuilding.

Use the Phase 9 driver protocol (`capture` in `tests/qwen4_reference.hpp`)
with extra buffer types disabled and flash attention enabled, CPU only, 12 threads,
context/batch 4096, microbatch 512. FP32 describes decoded projection
weights, activation operands and dot products. Preserve FP16 KV and model
mask storage. Each `.ids` records the exact prompt and every forced step;
`.f32` is the complete little-endian logit matrix. SHA-256 of external
artifacts and the read-only Phase 12 (`fae8f02`) libraries:

```text
bf06e7a0d41153bfef3d9a27906c5850d53410f25be9f17bbabc54bfb3426ca9  external/ggml/src/ggml-cpu/ggml-cpu.c
6293bd73c75a0308b0d2117bbbfd8292f7c698679bd636e747db60720793d86c  private/bin/libggml-cpu.so
b81b521b4997ac3b7b6ba2affaa21cf0382c41ad64c0efd0bf24f17733b925d9  flash/capture
c4c45d103d92590ab31194c154e5d5b8107cc237f3d1444e4fce8ff30e9a297a  flash.cc
90c90fee5f9fc95516f09770cfad22de1323b5a8573a0061e7039f72c6cd5d9c  private/bin/libggml-base.so
61e4ca91895bd0483c0a66a6f3d75053cb2f3d0f219c11423f4c014105524ab0  libggml.so
4806f53fe91dcd3bd958ed0887109eb25385a6a249f2adb3859460f21ccca4d8  prompts.inc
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
[`weight`](../../../tests/qwen4_operands.hpp), and compares that backend's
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

## Phase 12 against the original CPU traces

All six checks failed. Both modes use the same free greedy run; counts
for KL >0.001 use each unrounded row. Worst steps are zero-based.

| Case / mode | Mean | p95 | Max (step) | Over | Forced | Free prefix |
|---|---:|---:|---:|---:|---:|---:|
| Prose full | .025785 | .102082 | .154227 (19) | 50 | 60/64 | 34/64 |
| Prose cached | .026727 | .129471 | .165742 (7) | 51 | 60/64 | 34/64 |
| Code full | .001881 | .009996 | .025445 (19) | 18 | 64/64 | 64/64 |
| Code cached | .001364 | .007165 | .017095 (19) | 20 | 64/64 | 64/64 |
| Long full | .000598 | .002388 | .002388 (0) | 1 | 4/4 | 4/4 |
| Long cached | .000598 | .002388 | .002388 (0) | 1 | 4/4 | 4/4 |

## Corrected FP32 trace SHA-256

The [checked-in IDs](../../../tests/fixtures/phase13/) use the same decimal
tokens, rewrapped without trailing spaces. Hashes below cover the original
external files in `plain/`. All six dense traces passed `freeze` validation
(size, finite rows, ID bounds and per-row argmax). Two separate code
captures reproduced byte-for-byte. Prompt/prediction lengths:
prose 5/8, code 15/8, long 2464/8, story 20/704, source 48/704 and
ledger 2495/704. The final three total **2,112 held-out rows**.

```text
ca1ee50027390826e1e30d4008eb24724e7f32e31a6f215dd4c4d943858b627b  prose.ids
e402d9403599f46ea902fab3e960ae6e634bc136ead4149beff50b0efa0f1075  prose.f32
d30b09ffb81392c288fbfc67da61a8f6f2405643ecd04c26ec7022241931141c  code.ids
87f91232a8f22303f637618114a4456c3ffc02861046f4bd1f1c509bfc4be551  code.f32
e5d1d78e49b2c410840513586f5c2cf5a6c39ea3b20d8fff9da1ff288302d9e5  long.ids
12336c7d43ef03e9ee875eb331cbbbd22de3799237ad247194ce5d7b7395ed51  long.f32
163c5064055cf1c90bba0ffcaac01c17a8a357f346b0454b2da61a13d6b630b4  story.ids
8421152d0530914e3bbc8e8390e3101de58d4a9ba3675e2af0e810d822593a25  story.f32
b3775a4f33b32f6d3ac78fd4ad4ea16ac0c296f1b23a31b445d68686e9c5cdc6  source.ids
0b85be27f0c6616d410271c41cdfcb443a615be951f7951af3f7ed3136dea115  source.f32
560edf5c80782dcb198320ceac6b10f9a13b259f61c185f2a17e56e77c08a8f9  ledger.ids
1a19662603a775ca48d82f1dafae80418f47368463d948eb40b87b1a103422df  ledger.f32
```

## Phase 12 against corrected FP32

`check-cached` with one active slot, no drafts. For the last three rows
use the exact mean, p95 and forced count below as the per-workload
baseline. `Over` counts KL >0.001 for diagnosis. Exit 1 here reflects
the absolute checker; the relative rule above is a separate comparison.

| Case | Mean | p95 | Max (step) | Over | Forced | Free prefix |
|---|---:|---:|---:|---:|---:|---:|
| Prose | .016780 | .084826 | .084826 (7) | 7 | 8/8 | 8/8 |
| Code | .001372 | .004664 | .004664 (2) | 3 | 8/8 | 8/8 |
| Long | .000185 | .001466 | .001466 (0) | 1 | 8/8 | 8/8 |
| Story | .0045673871059822646 | .024818406205719137 | .220875 (623) | 226 | 690/704 | 20/704 |
| Source | .0016323968095503566 | .006448043927769799 | .234305 (552) | 120 | 700/704 | 367/704 |
| Ledger | .0054935062191955883 | .01593479679602397 | .330756 (239) | 92 | 700/704 | 242/704 |

Worst story and ledger rows retained IDs 513 and 1118. At source
step 552 the reference preferred 248044 over 464 by 1.58248 logits;
Phase 12 preferred 464 by 0.52612. These are output observations;
the dense replay does not capture router decisions. Inspect routes
separately for arithmetic changes. Full step logs: `plain/*.phase12`.

```sh
REF=$HOME/gung-p13-320/plain
case_name=story  # repeat for source and ledger
(cd "$REF" && sha256sum -c "$case_name.sha256")
scripts/run_gpu.sh -- build/gungnir-qwen4-reference check-cached \
    "$REF/$case_name.ids" "$REF/$case_name.f32" "$MODEL" 0.001
```
