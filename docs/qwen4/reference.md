# Qwen 4 external target validation

The reference comes from an independent implementation of `qwen4exp`.
Three compact external oracles are in `tests/fixtures/`. The CPU suite uses synthetic rows to test
the file format, prefix replay, KLD and GNOR export. A passing CPU suite
does **not** establish model parity.

## Freeze a trace outside Gungnir

Use the same Qwen4-35B-A3B-UD-Q4_K_XL shards and tokenizer on both sides.
Record the external runtime revision, backend, KV precision, model and
tokenizer hashes, prompt source/template, and any numerical options alongside
the trace. Preserve the input IDs including special tokens. Use the target
head with no drafting, penalties, temperature, masking or EOS stopping.

The standalone C++17 header `tests/qwen4_reference.hpp` has no engine
dependencies. Include it and `<fstream>` in the external driver's capture
code. Adapt `external.last_target_logits` to the runtime's forward pass:

```cpp
std::ofstream ids("case.ids"), logits("case.f32", std::ios::binary);
qwen4_reference::capture(prompt_ids, 64, ids, logits,
    [&](const qwen4_reference::Tokens & prefix) {
        return external.last_target_logits(prefix); // std::vector<float>
    });
```

The callback receives the entire prefix. Start from empty state each call
or prefill once and consume only the added token on subsequent calls. A
runtime with its own exporter can write the following files directly:

* `case.ids`: whitespace-separated decimal `P N`, then P prompt IDs and N
  greedy IDs. Both lengths must be positive, P + N ≤ 8448.
* `case.f32`: N consecutive little-endian IEEE FP32 rows of 248320 finite
  raw logits in token ID order, no header. Row i predicts greedy ID i given
  the prompt and greedy IDs `[0,i)`. Lowest ID wins ties. A 64-step trace
  takes about 61 MiB. Text completions and truncated logprobs are insufficient.

Archive the files and their hashes before candidate testing. The tool checks
size, ID bounds and argmax consistency; provenance and matching weights must
be verified separately. Include short prose, code and a prompt over 2051
tokens to exercise sparse attention.

## Replay on the GPU host

From a configured checkout with `MODEL` set to the first Qwen 4 GGUF shard:

```sh
scripts/run_build.sh -- cmake --build build --target gungnir-qwen4-reference gungnir-bench qwen4-reference-test
ctest --test-dir build -R '^qwen4-reference$' --output-on-failure
scripts/run_gpu.sh -- build/gungnir-qwen4-reference check case.ids case.f32 "$MODEL" 1e-3
scripts/run_gpu.sh -- build/gungnir-qwen4-reference check-cached case.ids case.f32 "$MODEL" 1e-3
```

Choose the KLD limit before testing (`1e-3` is an example). Each `check` step
recomputes the full reference prefix via `eval_last_logits`, even after a
greedy mismatch. This measures prefill on fixed inputs and can be slow.
`check-cached` compares the same initial logits, verifies the batch prefill
seed, then feeds one external token at a time through `batch_decode` with
one active slot. It compares the incremental logits at each forced prefix.
Each row must match argmax and satisfy full-vocabulary KL(external || Gungnir)
in nats. Maximum absolute logit error is diagnostic. On a mismatch each
`*_gap` measures how far that runtime's winner outranks the other runtime's
winner in its own logits. `reference_margin` is the difference between
the highest and second-highest external logits, including zero for tied
leaders. `matched_over_limit` counts positions with a correct greedy ID
but KL above the limit. Neither diagnostic changes the pass criteria.
`forced_matches` counts individual correct choices
across all rows, including those after divergence. A separate native M3
generation must match **all** greedy IDs with EOS ignored. This checks
free-running token selection separately from the forced comparisons. Exit
codes: 0 pass, 1 numerical/token mismatch, 2 input or runtime error.

For M4 regression checks, export a GNOR v1 file at zero-based step 0 or
at the first differing step. Use a fresh output path:

```sh
build/gungnir-qwen4-reference freeze case.ids case.f32 0 case.gnor
scripts/run_gpu.sh -- build/gungnir-bench --model "$MODEL" --mode m4 --check-oracle case.gnor --max-kld 1e-3
```

GNOR stores that prefix, the remaining greedy suffix and only the selected
row's top 64 logits. The benchmark renormalizes over those 64 IDs, so its
KLD has different support from the dense check.

## CPU-only self-test without CMake or HIP

```sh
mkdir -p build-cpu
c++ -std=c++17 -O2 -Wall -Wextra tests/cpu/qwen4_reference_test.cpp -o build-cpu/reference-test
build-cpu/reference-test
```

## Phase 9.0 run: Qwen4-35B-A3B-UD-Q4_K_XL

Both runtimes used `unsloth/Qwen4-35B-A3B-GGUF` snapshot
`252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c` with the embedded tokenizer.
SHA-256 in shard order:

1. `df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6`
2. `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`

The external driver used an installed standalone llama.cpp CPU build
(checkout `3d945ca5dfb54a7ba332aece425646ee7706e50d`, `libllama.so` SHA-256
`ea36ce47ace501a2558f91c07f078814d1db1f751f4b250cff550e6630cdacf1`).
No external runtime is linked into Gungnir. On Ryzen AI Max+ 395 the driver
used 12 threads, F16 K/V, context and batch 4096, microbatch 512 and zero
offloaded layers. For each fresh context it tokenized raw UTF-8 with
`add_special=false`, `parse_special=false`, decoded the prompt once, then
decoded one greedy token per step, reading `llama_get_logits_ith(ctx, -1)`
after each decode. The native gfx1151 checks used M3 with F16 KV and no repack.

The GNOR fixtures contain the exact input IDs, greedy suffix and prompt
top 64. Replay them with the existing benchmark; each invocation returns
1 on a numerical or greedy mismatch. For example:

```sh
scripts/run_gpu.sh -- build/gungnir-bench --mode m3 --repack none --model "$MODEL" \
    --check-oracle tests/fixtures/qwen4-prose.gnor --max-kld 1e-3
```

Inputs, with `\n` denoting LF:

* `qwen4-prose.gnor`: `The capital of France is` (5 tokens).
* `qwen4-code.gnor`: `#include <iostream>\n\nint main() {\n    std::cout <<` (15 tokens).
* `qwen4-long.gnor`: 112 repetitions of `The quick brown fox jumps over the lazy dog while computing matrix multiplications on RDNA3.5.\n` (2464 tokens).

Dense FP32 trace SHA-256 values in the same order (dense files excluded):

```text
df7bb865844d1f1eff7ef0526ea4753a7fdb909e77f45b4cb0a53ba090f7b2a2
3f2776143a471dd95ca469cef69562e7a08a8ca176e83de02caf19190a05d8a7
1e08bbd7db73c5565d0b58bdd63da7aedfbbb4542144873c18f569e4ae7268b9
```

### Results

The gate was fixed at 0.001 nats per row and exact greedy agreement.
The engine sources in `14db334` matched the baseline. The dense checker
and the baseline benchmark used separate builds.

| Case | Forced matches | M3 prefix (both builds) | Full KL mean / max | Rows over limit | Max absolute error | Baseline prompt top-64 KL |
|---|---:|---:|---:|---:|---:|---:|
| Prose | 60/64 | 34/64 | 0.025785 / 0.154227 | 50/64 | 3.0313 | 0.036812 |
| Code | 64/64 | 64/64 | 0.001881 / 0.025445 | 18/64 | 5.4874 | 0.000516 |
| Long | 4/4 | 4/4 | 0.000598 / 0.002388 | 1/4 | 4.0871 | 0.002366 |

**All three dense checks failed.** Only code passed the compact baseline
check: it had exact greedy agreement and low prompt KL, but later rows
exceeded the limit. The repetitive long case covers just four predictions
beyond the sparse attention threshold. This run does not validate M4,
repacking, batching or broader long-context behavior.

Prose already differed at prompt prefill (full KLD 0.0375209, same winner
11751). The first forced disagreement was step 8: ID 53347 led 6924 by
0.1212 in the reference; Gungnir preferred 6924 by 0.3777. Free-running
M3 matched the first 34 tokens. Prefilling every prefix and continuing
from cached state can yield different choices even before the first
free-running mismatch. These results do not isolate a particular kernel
or determine which arithmetic path is more accurate.

### Cached forced replay

Running `058ae2e`'s checker on the integration build with `5250f55`
reproduced the full-prefix results above. Switching to `check-cached`
gave the following results against the same CPU traces and 0.001 limit:

| Case | Forced matches | M3 prefix | Full KL mean / max | Rows over limit | Max absolute error |
|---|---:|---:|---:|---:|---:|
| Prose | 60/64 | 34/64 | 0.026727 / 0.165742 | 51/64 | 4.0801 |
| Code | 64/64 | 64/64 | 0.001364 / 0.017095 | 20/64 | 5.3405 |
| Long | 4/4 | 4/4 | 0.000598 / 0.002388 | 1/4 | 4.3812 |

All three still failed. Cached prose missed steps 34, 45, 49 and 50;
full-prefix replay missed 8, 25, 34 and 49 (zero-based). At step 34 the
CPU preferred ID 314 over 25 by 0.10756, and cached Gungnir preferred 25
by 0.05417. The first cached disagreement matches the free-running
divergence. Recomputing every prefix accounts for some differing choices,
but does not explain the external discrepancy.
