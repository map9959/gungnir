# Phase 10.6: Qwen4 decode hyperconnections

Target: Qwen4-35B-A3B-UD-Q4_K_XL, original weights, FP16 KV, gfx1151,
M4 depth 3 with a 65,536-token draft vocabulary. Candidate base `ade98dc`.

## Baseline

Use the Phase 9 release runtime and the printing press prompt from
[Phase 9.1](phase9-norm.md). The shared rocprofv3 kernel trace used one
warmup and one 32-token generation. Select the second 29-row embedding
launch, skip through the first subsequent stage-2 argmax, then sort by
start time. The remaining 15 cycles accepted 16/31 drafts. Gaps below
are measured from the previous kernel's end. The trace includes host
stalls and profiling overhead: the largest gap before a down epilogue
was 6.12 ms. Do not project wall time savings from summed gaps.

| Decode stage | Calls | Total ms | Median µs | Median preceding gap µs |
|---|---:|---:|---:|---:|
| HC combine / norm / quant | 1,262 | 8.37 | 6.00 | 2.48 |
| Separate grouped norm / quant | 113 | 0.66 | 5.56 | 2.48 |
| Q8 HC down | 1,215 | 18.31 | 14.12 | 2.44 |
| HC down epilogue, all types | 1,314 | 2.25 | 1.40 | 2.52 |
| Q8 HC up / collapse | 1,215 | 39.17 | 27.56 | 2.36 |
| Q5_K HC up / collapse | 99 | 2.29 | 22.76 | 2.44 |

The shared `FETCH_SIZE` pass over the same decode interval reported
1,361.36 MiB for Q8 up, 1,328.31 MiB for Q8 down, 69.67 MiB for Q5_K up,
92.30 MiB for combined residual/norm, 5.03 MiB for standalone grouped
norm and 2.56 MiB for the epilogue. These are sums of SDK KiB samples;
they differ from the logical payload (one Q8 up call reports about
1.12 MiB versus 2.125 MiB of weights). The hypothesis is to save
dispatch and serialize fewer loads in the up projection. Removing the
epilogue alone would save little bandwidth. The separate `WRITE_SIZE`
pass returned zero for every HC decode record despite known stores;
it cannot quantify bytes saved.

## Experiment

HC residual update, RMSNorm and quantization already share one workgroup
per stream and token. The down projection needs all four streams. Its
260 workgroups each reduce across 8,192 inputs; no block-local barrier
can make all the resulting columns available. Keep that kernel boundary.

Instead, specialize native Q8 up for one to four rows. Each of 64 blocks
recomputes the SiLU and Q8 epilogue for 256 low-rank values, keeping the
rounded scales and bytes in LDS. Only block zero copies injection values.
Each wave computes four output columns across four streams, sharing
weights across token rows. After a block barrier, one wave per row reads
32 contiguous values from each normalized stream and performs the original
ordered sigmoid-weighted accumulation and output quantization.

This removes 81 dispatches per verification cycle. Per row it avoids
writing 288 bytes and reading them in 64 blocks, at the cost of reading
1,024 bytes in each block instead of once. This increases logical load
volume; the small overlapping reads may hit cache. The Q8 up weights alone
are 2,228,224 bytes per call. The normalized FP32 values must survive the
down projection for collapse, and the quantized values feed the projection.
Wider WMMA and other formats retain their existing paths.

## Other boundaries

* Attention preparation took 0.55 ms in 181 calls. The 181 split-KV
  reductions (1.73 ms) already quantize the output. Every split needs
  completed cache writes, and output projection needs every head.
* GDN convolution and normalization took 1.69 ms across 450 calls;
  recurrence, gating and quantization took 9.26 ms. Multiple value heads
  consume the same normalized Q/K. Combining them would require assigning
  ownership of history updates and rollback snapshots while preserving
  inter-row order.
* The 600 MoE combines took 1.25 ms. Folding each into the following
  four HC blocks would repeat the eight-expert reduction four times or
  require a different reduction layout. Single-row expert down already
  combines its outputs.

These totals give little reason to introduce a cooperative grid barrier
or to change the ownership of recurrent state in this experiment.

## Correctness and decision

**Keep `ab684ff`.** ROCm Clang 22.0.0, Release. The first version differed
in low FP32 bits despite matching mixed Q8 bytes, scales and injection.
Disabling implicit contraction in the new kernel while retaining explicit
`fmaf` gave zero maximum difference against the split path in the four-row
operator test, including a zero low-rank group. `qwen4-kernels` passed
(65.00 dB Q8 versus CPU, max error 0.00092). `gungnir-batch-test MODEL
--four --mtp` passed isolated greedy parity, four predictors with 16
verification rows and two rejected spans with AR max KLD 0.

All frozen checks matched: 64/64 generated tokens at each of 512, 2,048
and 4,096 input tokens and 300/300 on printing press prose against M3.
Initial top-64 KLD and maximum absolute difference were zero in each case.

Use the same `gungnir-bench` executable with the Phase 9 release shared
libraries (A) or candidate libraries (B), `--mode m4 --depth 3
--draft-vocab 65536 --warmup 1 --reps 3 --memory-stats`, under the exclusive
benchmark lock. Use `--prompt-tokens N --max-tokens 64` or
`--prompt 'Write a detailed 300-word essay about the history of the printing press.'
--max-tokens 300 --stop-eos`. Values are median decode tokens/s [min–max];
gain compares the means of the two leg medians.

| Input | A1 | B1 | B2 | A2 | Gain |
|---|---|---|---|---|---:|
| 512 | 107.172 [106.502–107.259] | 109.729 [89.928–111.185] | 111.002 [109.531–111.064] | 106.752 [105.577–107.108] | +3.18% |
| Prose | 60.712 [60.612–61.089] | 63.282 [62.922–63.298] | 63.311 [63.015–63.329] | 60.361 [58.966–61.076] | +4.56% |
| 4,096 | 101.230 [101.168–101.264] | 104.768 [104.756–104.819] | 104.749 [104.724–104.792] | 100.913 [100.670–101.084] | +3.65% |

All legs reported 24.306 GiB GPU allocation. The synthetic cases stayed
at 47/47 drafts in 16 cycles; prose stayed at 148/307 in 151 cycles.
Median TTFT ranges across legs were 274.4–276.6, 76.1–76.5 and
1,887.7–1,936.3 ms respectively. Timed synthetic repetitions reported
zero major faults and zero storage reads, including the slow 512 B1
sample. That leg recorded 4.36 ms of host full memory pressure across
three runs; the cause of the outlier is unknown. Timed prose repetitions
summed to three major faults and 5,705,728 bytes read for A versus five
and 16,265,216 bytes for B. Warmups excluded; prose warmups alone read
up to 569 MB. These comparisons measure warm generation.
