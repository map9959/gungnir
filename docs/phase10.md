# Phase 10: Qwen4 on Strix Halo

GUNG-280 starts at `6b62be2`, with the [Phase 9 HTTP results](phase9.md#release-http-comparison)
as historical controls. Use 100 W, native wave32, a 32 GiB allocation cap
and 2 GiB reserve. Report the original target first and MQ4 separately.
Validate changes with matched outputs and interleaved measurements against
the same build without the candidate. Report failed and inconclusive trials.

## Decisions

The gains below are separate warm trials. They cannot be added together.
The original-weight target still evaluates the full vocabulary.

| GUNG | Investigation | Integration decision |
|---|---|---|
| 282 | [PLE residency](phase10-residency.md) | Keep bounded host cache. Median repeated-document 32K TTFT fell from 31.38 to 19.29 s. Cold storage remains a risk. |
| 283 | [Independent numerical comparison](phase10-parity.md) | Unresolved. Layer 0 precision changes routing. Even forced CPU router scores left prompt KL above 0.001. |
| 284 | [Dense prefill](phase10-dense.md) | Keep packed HC activations and 96×96 Q8 WMMA. Prefill gained 3.2–9.1%. |
| 285 | [Routed prefill](phase10-moe.md) | Reject grouped 32/64/96-row tiles. Gate/up losses canceled down savings. |
| 286 | [Expert reuse](phase10-verify.md) | Keep packed routing and 16-row down projection stripes. Decode gained 4.3–7.6%. |
| 287 | [Decode fusion](phase10-megakernel.md) | Keep 1–4 row Q8 HC fusion. Decode gained 3.2–4.6%. Cross-layer persistence remains unproven. |
| 288 | [DFlash2](phase10-dflash.md) | Keep position counters and optional HTTP support. Reject execution changes after a 0.54% counting gain and flat prose. |
| 289 | [Hybrid selection](phase10-speculation.md) | Keep the existing policy. Early exits hurt Python; the conservative variant only helped after EOS. |
| 290 | [Vocabulary head](phase10-head.md) | Keep direct Q6_K loads and batched argmax. Decode gained 1.9–4.5%. |
| 291 | [Sparse attention](phase10-qsa.md) | Keep 16-query groups. Reject staging gains below 1% with ordering bias. |
| 292 | [Continuous batching](phase10-batching.md) | Reject packed GDN. C4 gained 0.8% with overlapping ranges. |
| 293 | [Workspace](phase10-memory.md) | Share prefill scratch with decode and rollback. Saved 0.459–0.705 GiB in the single-slot trials. |
| 294 | [MQ4 correctness](phase10-mq4.md) | Match solo integer dot grouping before scaling. Corrected MQ4 output cost 6.42% on reasoning and 4.13% on code. |
| 295 | [Local Loom](phase10-loom.md) | Use the same machine and client. Stock settings exceeded the budget. Report modified presets, template and cache differences. |

## Integrated correctness (GUNG-294)

Release `412fdec` passed 36/36 CTests. The following 28 comparisons
matched 3,888/3,888 generated tokens against each configuration's frozen
Gungnir reference, with zero top-64 KL and maximum absolute logit difference
at the prompt. The count includes repeated prompts under different modes.
MQ4 references use the same lossy weights on both sides.

| Inputs | Configuration | Tokens |
|---|---|---:|
| 512, 2K, 4K synthetic | Qwen4 and Qwen3.6 MTP | 384 |
| 8K and 16K real documents | Qwen4 MTP vs serialized references | 64 |
| Printing press essay | MTP with 256, 16,384 and 65,536 draft rows; hybrid | 1,200 |
| Binary search, train reasoning, JSON | Original and MQ4, each with MTP and hybrid | 1,536 |
| Counting, prose, tool request, 2K boundary | Hybrid | 704 |

Both models passed matched-schedule isolated and mixed checks. Qwen4
passed four predictors with 16 verification rows. Qwen3.6 transition KL
peaked at 0.0001341. `--mtp --long` covered original and MQ4 × FP16
and Q8 KV, with nine pooled block rollbacks and zero subsequent AR KL.
The separate [different chunk boundary diagnostic](phase9-batch.md)
still matched 0/9 on Qwen4 A and 4/5 on Qwen3.6 B.

**Independent parity still fails.** The [external cached replay](qwen4-reference.md#cached-forced-replay)
reproduced the Phase 9 discrepancies on all three inputs. The threshold
remains full-vocabulary KL ≤ 0.001 at every step.

| Input | Forced matches | Free greedy prefix | Steps over limit | Max KL |
|---|---:|---:|---:|---:|
| Prose | 60/64 | 34/64 | 51 | 0.165742 |
| Code | 64/64 | 64/64 | 20 | 0.017095 |
| Long | 4/4 | 4/4 | 1 | 0.002388 |

Release binary SHA-256 values:

```text
c160f6e2c2e11d0eabb57ea5083588eef52b1870579052d1d9592c46a5e52488  gungnir-serve
a78452ca25e6e5f35832d174f808d5bcab0967d6ce7a113167721d482191e3ba  gungnir-bench
adfbbde837823c066cfbdcacb0777cbc49d191568de405803290e83eb4dfc412  gungnir-concurrent
066f62a8fdf52fa0276e30ab2b4cb45609471ec3ffc25c712b6fd8db9da388ac  libgungnir_qwen4.so
```

## Public comparison (GUNG-281)

The [published package](https://huggingface.co/loom-fun/Qwen4-35B-A3B-UD-Q4_K_XL-loom/blob/da3648458a5fd85b7e354a98f38bb69aec30bc90/model.json)
names Unsloth revision `400b9113`. Both [GGUF shard SHA-256 values](https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF/revision/400b9113d44de8dfb8541a690aebbeaf8f597d3b?blobs=true)
match [the local test inputs](qwen4-reference.md) from revision `252c8a4e`.
The DFlash2 revision also matches. These checks establish common source
weights. Runtime conversion, draft selection and arithmetic can still differ.

The [December 12 session](https://huggingface.co/loom-fun/Qwen4-35B-A3B-UD-Q4_K_XL-loom/blob/da3648458a5fd85b7e354a98f38bb69aec30bc90/info.json)
reports 123 W, three decode/prefill runs, four 2K samples per run and nine
four-stream passes. Use the unsuffixed metrics for greedy comparisons and
the [pinned workload protocol](continuous-batching.md#loom-p4-and-c4-decode-workloads).
The published roofline uses depth seven and reports 4.591, 5.480 and
5.046 tokens per pass on short, 2K and 32K. Even perfect depth-three
acceptance yields at most four tokens per verification. Compare time per
pass as well as tokens per pass; the session lists no launch commands.

The package credits compact and sketched draft heads, a screened Q6_K
head, stage-dependent launch elimination and butterfly HC mixing. Its
[PLE layout](https://huggingface.co/loom-fun/Qwen4-35B-A3B-UD-Q4_K_XL-loom/blob/da3648458a5fd85b7e354a98f38bb69aec30bc90/program/ple_cache_layout.loom)
separates a device directory, resident 72-byte rows and per-token spill.
These provide hypotheses to test. The [Phase 9 screening failure](phase9-head.md)
requires keeping full target verification unless equivalence is demonstrated.

## Measuring memory pressure

```sh
scripts/run_gpu.sh --bench -- build/gungnir-bench --model "$MODEL" \
  --mode m4 --draft-vocab 65536 --ctx 33792 --prompt-file "$DOCUMENT" \
  --warmup 1 --reps 2 --max-tokens 128 --memory-stats --spec-stats
```

`memory_by_run` records each warm-up and timed generation in order, with
zero-based `rep` restarting for the timed set. Faults and storage read
bytes cover the process. `host_memory_full_us` is the system-wide delta
of the Linux memory PSI `full` total, in microseconds. Missing or regressing
counters yield JSON `null`. Sampling surrounds generation and excludes
loading and tokenization. It does not identify the affected file, isolate
GPU time or separate prefill faults from decode faults. Run one output
token to measure prefill alone. This native document probe uses different
prompt formatting from the HTTP panel.

## Single-stream hybrid HTTP comparison

Use the same Qwen4 target, template, context, draft vocabulary and client
for both servers. Run one server at a time under the benchmark lock:

```sh
build/gungnir-serve --model "$MODEL" --mode m4 --parallel 1 --ctx 4096 \
  --draft-vocab 65536 --depth 3 --port 18476
build/gungnir-serve --model "$MODEL" --mode m4 --parallel 1 --ctx 4096 \
  --draft-vocab 65536 --depth 7 --dflash2 "$DRAFT" --port 18476
```

After readiness, run `build/gungnir-concurrent local 3 --loom short "$DATA"`
or replace `short` with `2k`. The [draft checkpoint](phase9-dflash2.md)
requires a Qwen4 MTP block, one slot and depth 4–7. The server can fall
back to MTP for a request, so report this as a hybrid. Leave the draft
checkpoint out of C4. The default server settings are unchanged.

On the original target, the single-slot hybrid and M3 returned identical
non-streaming choices, finish reasons and usage for prose, counting and
a weather tool call (96-token cap, context 4,096). This checks the HTTP
response after detokenization. The frozen token checks run separately.

The server change in `51794e3` was also tested **before** the workspace
change, with the Phase 9 engine. Four invalid configurations were rejected,
four targeted CTests passed and the hybrid matched 300/300 essay tokens
with zero initial top-64 KL and maximum logit difference. Short p4 ABBA
at 100 W, fresh process per leg, separate warm-up before each sample:

| Leg | Decode tok/s (two 300-token completions) | Server reads incl. warm-ups (GB) |
|---|---|---:|
| MTP | 53.27, 60.71 | 0.42 |
| Hybrid | 53.29, 60.51 | 1.01 |
| Hybrid | 43.27, 59.44 | 3.31 |
| MTP | 54.13, 61.15 | 1.86 |

Medians were 57.42 and 56.37 tok/s for MTP and hybrid respectively.
The wide spread and variable reads preclude a speedup claim. Hybrid
serving stays opt-in.
