# Phase 9: Qwen4 performance experiments

Baseline: `7e9c8c1`, Qwen4-35B-A3B-UD-Q4_K_XL (two shards), `gfx1151`, 100 W.
Keep the 32 GiB allocation cap and 2 GiB reserve. Measure original weights
first. Report lossy MQ4 and Q8 KV separately.

## Reproducing the diagnostics

Set `MODEL` to the first GGUF shard. Use the Release build from the README.

```sh
scripts/run_gpu.sh --bench -- build/gungnir-bench \
  --model "$MODEL" --mode m4 --depth 3 --draft-vocab 65536 \
  --prompt 'Write a detailed 300-word essay about the history of the printing press.' \
  --max-tokens 300 --stop-eos --warmup 1 --reps 3 --spec-stats
```

`spec_by_depth` contains one entry per timed repetition and actual draft
depth used by standalone Qwen4 MTP. The first token comes from prefill.
For a fixed-length run without early termination:

* `sum(cycles + accepted)` is output length minus one.
* `sum(depth * cycles)` is total drafts proposed.
* `rejected_cycles` counts cycles with a mismatch, including partial accepts.
  `above_prefix` counts first mismatches where the verified token ID is at
  least the positive `--draft-vocab` limit. For a contiguous prefix, these
  predictions were impossible. A larger shortlist can still mispredict them.
* `draft_ms`, `verify_ms`, and `commit_submit_ms` are **totals** in host
  wall time per bucket. The first two include the existing transfers and waits.
  Commit measures submission only; outstanding device work can appear in
  the next draft. No additional synchronization is inserted.

Compare against `--draft-vocab 0` for full-vocabulary drafting. Use
`--prompt-tokens 2048` separately to reproduce the repetitive synthetic
workload. Its acceptance rate is unsuitable for predicting essay throughput.
Use [external reference checks](qwen4-reference.md) and an unchanged
baseline's `--dump-oracle` / candidate's `--check-oracle` before comparing
timings. Repeat for Qwen3.6 when touching shared kernels.

## Profiling

```sh
scripts/run_gpu.sh --profile "$OUT/trace" -- build/gungnir-bench \
  --model "$MODEL" --mode m3 --prompt-tokens 2048 --max-tokens 1 --warmup 0 --reps 1
scripts/run_gpu.sh --profile "$OUT/waves" --pmc SQ_WAVES,SQ_INSTS_VALU -- \
  build/gungnir-bench --model "$MODEL" --mode m3 --prompt-tokens 2048 \
  --max-tokens 1 --warmup 0 --reps 1
```

Check that the profiler actually emitted kernel records. Use a ROCm runtime
with profiler registration enabled. Choose counters supported by the installed
SDK and collect incompatible sets in separate passes. Counter collection
can serialize dispatches; time the unprofiled binaries separately in warm
old/new/new/old order with `--bench`.
