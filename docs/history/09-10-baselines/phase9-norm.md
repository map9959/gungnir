# Phase 9.1: Qwen4 MTP hidden-state normalization

## Hypothesis

The MTP input projects the current token embedding and the preceding hidden
state together. Computing one inverse RMS over all 8,192 hidden values preserves
the relative magnitudes of the four streams. Better draft predictions could
reduce the number of target verification cycles on prose. This change affects
the drafter only; it cannot explain a discrepancy in M3 target logits.

The upstream `qwen4exp` graph at `3d945ca` creates an 8,192-wide state
(`src/models/qwen4exp.cpp:646–663`, `src/llama-graph.cpp:3085–3097`), applies
`nextn.hnorm` and then reshapes it into four streams (`:693–704`). The older
graph reshapes first (`:477–481`), as does the baseline. Both use an
8,192-element weight, so tensor shape alone cannot settle the reduction axis.
The ordinary HC mixers still normalize each stream separately.

## Experiment

Baseline `7e9c8c1`, ROCm Clang 22.0.0, gfx1151, Qwen4-35B-A3B-UD-Q4_K_XL,
native weights, FP16 KV, M4 depth 3 and draft vocabulary 65,536. The baseline
rocprofv3 trace averaged 0.779 ms for MTP input preparation across four
2,048-token prefills (40 VGPRs, 64 bytes LDS, zero scratch).

The candidate computes the full hidden sum of squares in each stream block
for BF16 prefill and Q8 decode. This repeats reads but retains the launch
geometry. The 2,048-wide embedding RMS and per-element weights are unchanged.
The operator test uses unequal stream amplitudes, both prefill history modes
and dequantized decode output against an FP64 sum-of-squares reference.

## Correctness and decision

**Reverted the candidate and its operator test.** `qwen4-kernels` passed,
and all three frozen high-acceptance cases (512, 2,048 and 4,096 input
tokens) matched 64/64 greedy tokens. On the 29-token chat prompt
“Write a detailed 300-word essay about the history of the printing press.”
the two M4 runs agreed for 153/300 consecutive tokens. At output token 154
the baseline chose ID 81064 and the candidate chose 3988.

Both M4 variants already differed from native M3 at output token 61
(M3: 279, both M4: 2972). All checks had zero top-64 KLD and zero maximum
absolute difference at the initial prediction. GNOR stores only that first
logit row; these metrics say nothing about the divergence later in generation.

Changing the draft can change the verifier batch width. One place to check
is `split_kv_gqa_pass1_dev` in `src/decode/m4_attention.hip`: the split
boundaries depend on `base + Rows`, so a fixed prefix can experience different
reduction order. Compare target logits on identical histories across verifier
widths and rollback paths before retrying the change. The cause of divergence
has not been isolated.

## Diagnostic ABBA

Each leg used one warmup and three timed repetitions under the exclusive
benchmark lock. Values are median decode tokens/s [min–max]. A is the
per-stream baseline, B the full-width candidate. Prose used `--stop-eos`
and a 300-token limit. Both produced 300 tokens, with different suffixes.

| Case | A1 | B1 | B2 | A2 |
| --- | --- | --- | --- | --- |
| 512 input, 64 output | 106.793 [106.644–106.843] | 107.117 [106.672–107.280] | 106.454 [105.947–107.039] | 106.476 [105.793–107.021] |
| Prose | 64.908 [64.755–64.937] | 61.126 [60.900–61.128] | 60.936 [60.810–61.084] | 64.817 [64.656–64.820] |

The synthetic case stayed at 47/47 accepted drafts and 16 cycles. On prose,
acceptance fell from 159/301 (52.82%) to 147/304 (48.36%) and verification
cycles rose from 140 to 152. Averaging each variant's two leg medians gives
64.86 versus 61.03 tokens/s (−5.91%). Median TTFT stayed within 76.58–77.00
ms on prose and 282.36–282.96 ms on the synthetic case. The prose result
measures the observed end-to-end regression; different suffixes prevent
attributing the entire difference to normalization on identical histories.
