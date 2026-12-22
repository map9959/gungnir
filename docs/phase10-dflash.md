# Phase 10.7 — DFlash2 proposal quality and cost

## Checkpoint audit

The [RadixArk config](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8/config.json)
matches the [Phase 9 GGUF](phase9-dflash2.md#checkpoint-and-precision).
The GGUF header lacks the target layer IDs, so the source revision matters.
I compared the implementation with the public SGLang source at
`c23de43b17864701e9e4c458de408bfcf845e9b4`:

* The [inherited capture setter](https://github.com/sgl-project/sglang/blob/c23de43b17864701e9e4c458de408bfcf845e9b4/python/sglang/srt/models/qwen3_vl.py)
  adds one to each source ID. [Qwen4](https://github.com/sgl-project/sglang/blob/c23de43b17864701e9e4c458de408bfcf845e9b4/python/sglang/srt/models/qwen4_exp.py#L2059-L2068)
  captures the result of attention input preparation. Thus taps 20, 24,
  28, 32 and 36 read the HC mix after PLE, in that order, in both trunk
  paths. The encoder concatenates, projects and then applies RMSNorm.
* The [draft model](https://github.com/sgl-project/sglang/blob/c23de43b17864701e9e4c458de408bfcf845e9b4/python/sglang/srt/models/dflash.py)
  uses plain RMSNorm (`eps=1e-6`), per-head Q/K normalization, full NeoX
  rotation (base 10 million), causal 2,048-token GQA and five layers.
  Only committed target features persist across blocks. The anchor and
  seven masks (248077) participate in local attention.
* Each normalized sublayer input generates `[side, tap, group]` deltas.
  Groups of 16 channels share a delta added to the per-channel base. Tap
  zero multiplies the current row, tap one the preceding row within this
  block. Side zero filters the input and side one filters the sublayer
  output before residual addition. The GPU test checks both against CPU
  arithmetic using distinct inputs, including row zero.
* The seven normalized mask rows supply unary logits and rank-256 hidden
  projections. Starting with the anchor, the selector adds the dot product
  of the predecessor code times the projected hidden vector with each
  successor code, walking the top 16 greedily. Every proposal still has to
  match the full target greedy result through that position.

This is a source-level check. The [published evaluations](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
use thinking, an NVFP4 target, BF16 draft and BF16 draft KV. They do not
provide reference logits for this Q8_0 draft, FP16 ring and GGUF target.
No tap, norm or selector adjustment was justified by the comparison.

## Reading position counts

`--spec-stats` adds `dflash_cycles` and `dflash_accepted_by_position`
to each depth with block proposals. For a fixed depth, divide the first
count by block cycles and each later count by the preceding count to get
conditional acceptance. A zero denominator means there were no trials.
The sum of counts gives accepted block drafts. MTP fallback contributes
to the usual aggregate statistics only. After the first rejection later
rows have the wrong prefix for a comparison with the actual continuation.

Full depth-seven cycles only, one `--warmup 0 --reps 1 --spec-stats` run:

| Input / output length | Blocks | Surviving counts, positions 1–7 | Accepted / proposed |
|---|---:|---|---:|
| Numbers / 256 | 32 | 32, 32, 32, 32, 31, 31, 31 | 221/224 |
| Prose / 256 | 7 | 3, 3, 2, 2, 1, 1, 0 | 12/49 |
| Tool / 96 | 28 | 21, 15, 11, 7, 4, 2, 0 | 60/196 |
| Printing press / 300 | 10 | 8, 2, 2, 2, 2, 2, 1 | 19/70 |

Prose missed the first proposal four times. The essay lost six of eight
surviving blocks at the second proposal. Both switched to MTP. Tool never
completed a full block but averaged 2.14 accepted drafts, enough to stay
on DFlash2. Numbers missed just once, at position five. These short
prefixes are censored by fallback and cannot predict whole-request
acceptance with fallback disabled.

## Measurement protocol

Release, ROCm Clang 22.0.0, gfx1151. The comparison uses the Phase 9
release binary and a candidate based on `ade98dc`. Both run
`--mode m4 --repack none --depth 7 --draft-vocab 65536 --dflash2 "$DRAFT"`
with the original Qwen4-35B-A3B-UD-Q4_K_XL shards and FP16 KV. The prefix
limit applies only to MTP. Prompts follow the [integration checks](phase9-hybrid-int.md)
with the default chat template and fixed generation lengths.

One warm baseline Numbers run with `--spec-stats` spent 200.09 ms drafting
and 1,498.08 ms verifying across 32 full blocks (6.25 and 46.82 ms/block).
The draft interval includes deferred cache work. The shared Q6_K head
alone reads 417 MB per full draft, about 1.9 ms at 220 GB/s. The experiment
captures the fixed eight-row proposal as one HIP graph, passes the live
position with the anchor and masks, unrolls historical value reads and
keeps each thread's eight top-k input scores across reduction rounds.
The verifier and both cache commit paths stay unchanged.

## Results for `4a52484`

`dflash2-gguf`, `qwen4-kernels` and `dflash2-kernels` passed. Attention
at positions 13 and 2,053 measured 141.27 and 123.67 dB SNR, maximum
absolute error 2.75e-7 and 1.89e-6. Greedy agreement with frozen M3 was
256/256 each on Numbers and Prose, 96/96 each on Tool and the 2,048-token
boundary, and 300/300 on the printing press essay. Each last-prompt
top-64 KLD and maximum logit difference was zero.

The default runtime produced no trace. A profiler-enabled HIP/HSA runtime
with `--profile` and `--pmc SQ_WAVES,SQ_INSTS_VALU` on both operator
tests gave the following single-dispatch observations. All used 32 VGPRs
and zero scratch. Counter collection affects timings.

| Kernel | Waves each | VALU instructions A → B | µs A → B |
|---|---:|---:|---:|
| Attention, 13 | 1,024 | 332,864 → 320,832 | 31 → 26 |
| Attention, 2,053 | 1,024 | 27,225,088 → 25,264,640 | 1,496 → 841 |
| Top 16 partitions | 7,168 | 19,208,448 → 11,929,400 | 1,031 → 404 |
| Top 16 merge | 56 | 150,360 → 92,855 | 48 → 58 |

Warm ABBA under `scripts/run_gpu.sh --bench`, 256 outputs, one warmup,
two measured runs per invocation, statistics disabled. A is Phase 9 and
B is the candidate. Cells are decode tok/s median [min–max].

| Input | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Numbers | 153.96 [153.89–154.03] | 132.14 [108.43–155.86] | 155.71 [155.09–156.34] | 154.55 [153.78–155.33] |
| Prose | 62.92 [57.14–68.71] | 68.60 [68.60–68.60] | 68.55 [68.54–68.56] | 68.48 [68.45–68.50] |

Both arms used 25.123 GiB and accepted 222/225 on Numbers and 148/270
on Prose including MTP. Pooled four-sample medians were 154.0 → 155.5
and 68.48 → 68.58 tok/s. One slow sample per prompt skews the means of
process medians in opposite directions. Treat Prose as flat.

To check the slow Numbers sample, a second warm ABBA used three timed
runs per invocation. A1 154.289 [153.580–154.782], B1 155.145
[154.754–156.732], B2 154.915 [154.752–156.235], A2 154.114
[153.661–155.381] tok/s. Means of process medians improved **0.54%**
(154.20 → 155.03); total time fell from 1,731.31 to 1,721.61 ms.
Both arms again accepted 222/225. This small gain on predictable text
does not establish an improvement across workloads. The position
diagnostics are available separately in `9c09774` for builds retaining
the Phase 9 execution path.
