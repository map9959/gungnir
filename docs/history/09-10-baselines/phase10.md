# Phase 10: Qwen4 on Strix Halo

GUNG-280 starts at `6b62be2`, with the [Phase 9 HTTP results](phase9.md#release-http-comparison)
as historical controls. Use 100 W, native wave32, a 32 GiB allocation cap
and 2 GiB reserve. Report the original target first and MQ4 separately.
Validate changes with matched outputs and interleaved measurements against
the same build without the candidate. Report failed and inconclusive trials.

## Same-machine HTTP results

**Gungnir improved but still trails Loom on every shared row.** Compare
the original GGUF columns. MQ4 is a separate lossy conversion. Values
are median tok/s; [Phase 9](phase9.md#release-http-comparison) is historical.
Only the [native ABBA](#integrated-warm-comparison) isolates the combined
code change. None of the Phase 10 throughput targets were reached.

| Workload | Phase 9 | Phase 10 | Target | [Local Loom](phase10-loom.md) | Phase 10 MQ4 |
|---|---:|---:|---:|---:|---:|
| Short decode | 60.92 | 68.60 | 85 | 97.94 | 74.53 |
| 2K decode | 51.49 | 57.56 | 80 | 101.35 | 71.59 |
| 32K decode | 52.43 | 69.08 | 75 | 92.08 | 65.74 |
| C4 steady | 118.02 | 129.08 | 180 | 215.09 | 137.85 |
| 1K prefill | 2,045 | 2,159 | 2,800 | 3,284 | 1,924 |
| 2K prefill | 1,992 | 2,388 | 3,000 | 3,121 | 2,005 |
| 8K prefill | 2,051 | 2,133 | 3,300 | 3,453 | 1,876 |
| 16K prefill | 1,856 | 1,941 | 3,200 | 3,381 | 1,540 |
| 32K prefill | 235 | 1,766 | 2,500 | 3,077 | 1,580 |
| 16-client burst | 206.33 | 228.53 | 260 | — | — |

Both servers used the [same client, greedy prompts and timing boundaries](../../architecture/continuous-batching.md#loom-p4-and-c4-decode-workloads)
in separate sessions on the same machine. The nominal 100 W profile
does not guarantee equal power. Sampling `amdgpu` `power1_average` every
0.2 s during the HTTP panels gave about 85 W median on sustained rows
for both engines. The Gungnir 2K decode panel dropped to 71 W amid
paging. The short prefill panels varied between 64 and 99 W.

Gungnir `412fdec` used a fresh server per row, M4 depth 3, 65,536 draft
rows and FP16 KV. Single-stream contexts were 4,096 through 2K, then
9,216, 17,408 and 33,792. For C4 use four predictors and four slots at
1,024 context. Run three timed repetitions per row, with four prompts per
2K decode repetition. Take the median of each repetition's median rate.
All decode samples were valid; the shortest MQ4 2K response was 160 tokens.
Loom's modified presets use hybrid drafting, a different chat template
(11 more input tokens on p4), and partial prefix reuse on two 32K decode
requests. Neither engine truncated the document. The published 123 W
figures are excluded here.

### Latency and storage

Original weights. TTFT is median time to first text in seconds. For
single-stream decode, reconstruct full latency per sample from TTFT plus
`(output − 1) / decode_rate`, then take the median. C4 latencies are
server measurements across the 12 timed streams. Fault and read deltas
cover the server process from readiness through warm-ups and timed
requests; they exclude initial model loading.

| Row | TTFT s | Full s | GPU allocation GiB | Major faults | Reads MiB |
|---|---:|---:|---:|---:|---:|
| Short | 0.077 | 4.435 | 23.74 | 10,221 | 473 |
| 2K | 1.007 | 6.419 | 23.74 | 53,721 | 5,652 |
| 32K | 18.635 | 20.474 | 24.46 | 61,274 | 9,447 |
| C4 | 0.299 | 12.589 | 24.12 | 77,091 | 1,192 |
| pf1k | 0.523 | — | 23.74 | 56 | 222 |
| pf2k | 0.923 | — | 23.74 | 2 | 48 |
| pf8k | 3.836 | — | 23.87 | 29,156 | 5,657 |
| pf16k | 8.558 | — | 24.06 | 19,612 | 1,294 |
| pf32k | 18.918 | — | 24.46 | 82,829 | 11,757 |

The 2K decode repetition medians were 57.56, 41.13 and 69.75 tok/s.
Host memory PSI `full` advanced 7.35 s during this row. A separate
fresh-server repeat gave 53.82, 68.35 and 70.94 tok/s. All 12 responses
completed, but one took **70.67 s to first text**. The repeat recorded
37,290 major faults, 6,166 MiB of reads and median sampled power of 57 W.
The process counters cannot identify the cause of that individual stall.
The first panel remains in the table. The PLE cache requires capacity
at least 16,384, so it bypasses this 4,096-capacity server.

The 33,409-token prefill warm-up took **53.41 s**. Timed requests ran
at 1,739–1,781 tok/s. The earlier 235 tok/s baseline was paging heavily;
the comparison reflects changing residency as well as the cache. The
33,389-token decode requests produced 128 tokens each, with first text
after 22.55, 18.64 and 18.63 s. MQ4 median TTFT was 21.14 s for prefill
and 20.65 s for decode. Its 32K allocation was 25.65 GiB.

C4 passes delivered 129.08, 131.20 and 127.65 tok/s. Each stream
completed 400 tokens. The timed streams accepted 1,914/2,889 MTP drafts.
Acceptance alone cannot compare policies with different proposal widths.

The optional depth-seven hybrid on the release build delivered 67.62,
68.73 and 69.13 tok/s on short, 2K and 32K, with median TTFT of 0.078,
1.011 and 19.877 s. All 18 responses reached their output caps. At 32K,
the first timed request took **127.80 s** to first text; the session
recorded 114,219 major faults and 35.96 s of host memory stalls. These
are separate runs with different file residency. Long-context hybrid
serving can fall back to MTP. The repeated-document cache does not
eliminate first-use stalls.

### Burst and regression control

Use `--parallel 16 --speculative-slots 4 --ctx 512 --batch-stats`.
Four bursts per client count, then one 16-client `--turns 3` run.
All 344 timed requests completed. These rates include queueing and prefill.

| Clients | Qwen4 tok/s | Qwen3.6 tok/s | Qwen4 TTFT p50/p95 ms | Qwen4 gap p95 ms |
|---|---:|---:|---:|---:|
| 1 | 54.43 | 80.70 | 84 / 87 | 35 |
| 2 | 79.03 | 92.60 | 139 / 197 | 42 |
| 4 | 127.09 | 143.73 | 240 / 247 | 52 |
| 8 | 168.41 | 181.41 | 288 / 295 | 51 |
| 16 | 228.53 | 234.66 | 406 / 423 | 77 |
| 16, three turns | 225.17 | 235.32 | 403 / 416 | 67 |

At 16 clients Qwen4 burst and three-turn throughput rose 10.8% and
9.1% over the Phase 9 panel. Qwen3.6 stayed within 0.4% of its prior
235.48 and 235.64 tok/s.

## Decisions

The gains below are separate warm trials. They cannot be added together.
The original-weight target still evaluates the full vocabulary.

| GUNG | Investigation | Integration decision |
|---|---|---|
| 281 | [Performance budget](phase10-profile.md) | Prioritize compute and data movement. Prefill launch gaps were about 1%; routed experts accounted for 79% of the extra time from one to eight verification rows. |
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

**Independent parity still fails.** The [external cached replay](../../qwen4/reference.md#cached-forced-replay)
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

## Integrated warm comparison

Compare `d50ee95` (A) with `412fdec` (B) via `scripts/run_gpu.sh --bench`.
Run both prompts per leg, each in a fresh `gungnir-bench` process with
`--mode m4 --depth 3 --draft-vocab 65536 --warmup 1 --reps 3`, original
weights and FP16 KV. Use the printing press essay with 300 outputs,
then `--prompt-file doc_8000.txt --ctx 9216 --max-tokens 1` for prefill.
Cells are median [min, max] tok/s. Gains compare means of leg medians.

| Workload | A1 | B1 | B2 | A2 | Gain |
|---|---:|---:|---:|---:|---:|
| Essay decode | 61.09 [60.54, 61.10] | 68.74 [68.48, 68.84] | 68.80 [66.60, 68.84] | 61.12 [61.11, 61.14] | +12.54% |
| 8,143-token prefill | 2,021 [1,999, 2,021] | 2,143 [2,139, 2,145] | 2,141 [2,115, 2,143] | 2,023 [2,023, 2,023] | +5.92% |

All four essay legs reported 151 cycles and 148/307 drafts accepted.
Mean median full latency fell from 4.969 to 4.425 s. Document TTFT fell
from 4.027 to 3.802 s. GPU allocations fell from 24.306 to 23.847 GiB
on the essay and 24.326 to 23.866 GiB on the document.

Separate release diagnostics with `--memory-stats --spec-stats` on the
same essay (one warm-up, three timed generations):

| Mode | KV | Median decode tok/s [min, max] | Accepted / proposed | GPU GiB |
|---|---|---:|---:|---:|
| M3 | FP16 | 53.68 [53.53, 53.70] | — | 23.828 |
| MTP | FP16 | 68.82 [68.81, 68.85] | 148/307 | 23.847 |
| Hybrid | FP16 | 67.90 [64.76, 67.92] | 152/347 | 24.418 |
| MTP | Q8 | 68.43 [63.19, 69.44] | 149/301 | 23.764 |

Q8 KV changes precision. Hybrid acceptance includes fallback. The
32K native document probe below (33,370 inputs, one output, original
MTP, 24.462 GiB GPU) took 27.108 s on first use with 35,796 major faults
and 3.81 GB of reads. Repeats took 18.483, 19.587 and 18.621 s, with
45, 0 and 0 major faults and 4.36 MB of reads combined. Median warm
prefill reached 1,792 tok/s. This meets the repeated-document 20 s
milestone; the first request still depends on file residency.

## Public comparison (GUNG-281)

The [published package](https://huggingface.co/loom-fun/Qwen4-35B-A3B-UD-Q4_K_XL-loom/blob/da3648458a5fd85b7e354a98f38bb69aec30bc90/model.json)
names Unsloth revision `400b9113`. Both [GGUF shard SHA-256 values](https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF/revision/400b9113d44de8dfb8541a690aebbeaf8f597d3b?blobs=true)
match [the local test inputs](../../qwen4/reference.md) from revision `252c8a4e`.
The DFlash2 revision also matches. These checks establish common source
weights. Runtime conversion, draft selection and arithmetic can still differ.

The [December 12 session](https://huggingface.co/loom-fun/Qwen4-35B-A3B-UD-Q4_K_XL-loom/blob/da3648458a5fd85b7e354a98f38bb69aec30bc90/info.json)
reports 123 W, three decode/prefill runs, four 2K samples per run and nine
four-stream passes. Use the unsuffixed metrics for greedy comparisons and
the [pinned workload protocol](../../architecture/continuous-batching.md#loom-p4-and-c4-decode-workloads).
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
