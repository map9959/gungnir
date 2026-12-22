# Qwen 4 external target validation

The reference comes from an independent implementation of `qwen4exp`. No
model outputs ship with this test. The CPU suite uses synthetic rows to test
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
```

Choose the KLD limit before testing (`1e-3` is an example). Each step
recomputes the full reference prefix via `eval_last_logits`, even after a
greedy mismatch. This measures prefill on fixed inputs and can be slow.
Each row must match argmax and satisfy full-vocabulary KL(external || Gungnir)
in nats. Maximum absolute logit error is diagnostic. A separate native M3
generation must match **all** greedy IDs with EOS ignored. This checks
incremental token selection; incremental logits are not collected. Exit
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
