# GUNG-294: Qwen4 MQ4 verifier consistency

Compare the same repacked Qwen4-35B-A3B-UD-Q4_K_XL target across M3,
MTP (depth 3) and DFlash2 (depth 7), FP16 KV, 65,536 draft rows for MTP.
The Phase 9 frozen references contain 128 greedy tokens and the top 64
logits at the last prompt position. Zero prompt KL and maximum difference
therefore say nothing about the next 127 decisions.

## Reduction order

Short-context attention already partitions the keys for query `r` using
`ceil((base + r + 1) / 20)` in `split_kv_gqa_pass1_dev`. The enclosing
load interval is shared, but each query uses its own bounds. See the
[split-KV tests](phase9-kv-parity.md).

The difference was in dense projection. For each 32-value MQ4 group,
solo decode accumulates bytes `4h..4h+3` and `16+4h..19+4h` together
as integers for sublane `h = 0..3`. The single-stream four-row path
instead grouped `8h..8h+7`. Both cover all 32 values. Scaling the four
partial dots separately makes their FP32 sums sensitive to this choice.
Subsequent Q8 rounding and expert selection can amplify small differences.

Route four-row Qwen4 MQ4 projections through `project_wide` even for a
single stream. Its fixed-four WMMA specialization pairs the nibble planes
before scaling and retains the existing wave reduction. Wider tiles already
pair the planes. The device-controlled `project` path for other models,
the repacker, and runtime defaults are unchanged.

The `m4-quant` test compares every output with a separate one-row projection
for widths 4–16, including K×N shapes 2048×512, 512×2048 and 4096×2048.
It requires finite, numerically equal FP32 values and intact output guards.
In a negative control, substituting the old four-row `project` call failed
at the first output of 2048×512 (`0x1.2a9872p-2` versus `0x1.2a9868p-2`).

## Frozen references

Release, gfx1151, ROCm Clang 22.0.0, base `1e919e9`. Phase 9 M3 repeated
all three references exactly. Phase 9 MTP reproduced the prefix lengths
77/128 (code), 15/128 (reasoning) and 128/128 (JSON). All six checks had
zero prompt KL and maximum logit difference.
As a control, candidate MTP with original weights matched 384/384 tokens
against the separate original-weight references, also with zero prompt
KL and maximum difference.

With `3281b4f`, MQ4 M3, MTP and DFlash2 each matched **384/384** tokens
with zero prompt KL and maximum difference across all three prompts.
Eight targeted CTests passed: `m4-quant`, both `m4-attention` variants,
`qwen4-kernels`, `qwen4-reference`, `qwen4-depth`, `dflash2-gguf` and
`dflash2-kernels`. This checks short prompts, not long-context QSA or
every generated logit.

## Warm MTP timings

Exclusive `--bench` ABBA, one warmup per process, same prompts and
128 output tokens. Decode tok/s, median [min, max] of two arms per build.
The first comparison uses the Phase 9 release (A) and `3281b4f` (B),
one timed generation per arm.

| Prompt | A | B | Change | Cycles A → B |
|---|---:|---:|---:|---:|
| JSON | 118.238 [117.933, 118.543] | 119.196 [119.185, 119.207] | +0.81% | 32 → 32 |
| Reasoning | 93.905 [93.601, 94.209] | 72.614 [57.378, 87.850] | −22.67% | 43 → 47 |
| Code | 101.754 [101.606, 101.901] | 97.738 [97.415, 98.060] | −3.95% | 39 → 41 |

Only JSON generated identical text (95/95 drafts accepted). Correcting
the continuation changed acceptance from 84/111 to 80/114 on reasoning
and 88/109 to 86/112 on code. Both corrected reasoning runs used 47
cycles despite widely different times. The table retains the slow run.
The release comparison also includes prior storage changes (25.490 vs
25.031 GiB allocated).

### Same-base repeat

The repeat compares unmodified `1e919e9` (A) with `3281b4f` (B).
Both allocated 25.031 GiB. One warmup and three timed generations per
ABBA arm give six observations per build. Each three-run summary supplies
the minimum, median and maximum, so the pooled median and range below
use all six observations (decode tok/s).

| Prompt | A | B | Change | Cycles A → B |
|---|---:|---:|---:|---:|
| JSON | 118.254 [113.786, 118.861] | 118.171 [115.479, 118.867] | −0.07% | 32 → 32 |
| Reasoning | 94.027 [93.679, 94.381] | 87.990 [86.990, 88.251] | −6.42% | 43 → 47 |
| Code | 101.529 [101.402, 101.835] | 97.332 [94.126, 97.675] | −4.13% | 39 → 41 |

The same-output JSON control was effectively flat. The other prompts
incurred a real end-to-end cost with more verification cycles on corrected
text. These timings cannot isolate kernel cost on those two prompts.

### Same-base control provenance

The control archive was created with `git archive HEAD` before committing
the fix. To verify its contents independently of the current branch tip,
I compared the extracted files with `git show 1e919e9:<path>`. All 160
tracked files matched. The four files changed by the fix had these control
SHA-256 values:

```text
c8047cd8ef56698f7cbadccbb4188aba528761225141aa250dd671ce29514e28  src/quantization/m4_quant.hip
3502003ec4517fbc848d52ad68c0bf4892ef36550c5eb829c07fb76b6cca8b7c  src/quantization/m4_wmma.hpp
3897b0f628099416a556a52baa934185bb3e03d0c2f78a09a35dd2f94e8c768f  src/qwen4/qwen4_engine.hip
de422efca305e8c82f214213dd66476c60d3e34f0d33cf83f48e05c79e98547a  tests/gpu/quantization/m4_quant_test.hip
```

For each build, SHA-256 of the `sha256sum` manifest in `git ls-tree -r
--name-only` order matched the corresponding Git contents:

```text
A 1e919e9bc88953cf6afad35558fd117123f0af2a  e90198531ded587707f19061f8a06609495e73dd6ed7bcb06880ef9335b0af29
B 3281b4f2166e9d5d2e754cf8caeafffae9a1c7f4  eae278ed2d002ffe495310facadb78a76884c53a713c655904f17f7495b9e4b5
```
