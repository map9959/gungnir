# Phase 10: Qwen4 on Strix Halo

GUNG-280 starts at `6b62be2`, with the [Phase 9 HTTP results](phase9.md#release-http-comparison)
as historical controls. Use 100 W, native wave32, a 32 GiB allocation cap
and 2 GiB reserve. Report the original target first and MQ4 separately.
Validate changes with matched outputs and interleaved measurements against
the same build without the candidate. Report failed and inconclusive trials.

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
