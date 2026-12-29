# Phase 11.5: Qwen4 Q8 prefill projections (GUNG-302)

Release `d924222`, gfx1151, ROCm clang 22.0.0, UD-Q4_K_XL, M3 with
9,216 context slots. This experiment leaves HC, MoE and decode unchanged.

## Baseline

`rocprofv3` kernel trace with `SQ_WAVES,SQ_INSTS_VALU`, synthetic pp2048,
one generated token, no warmup, one rep. Times sum all calls; counters
are per dispatch. The two HC calls and small projections are excluded.

| N × K or operation | Calls | ms | Waves | VALU instructions | VGPR | LDS KiB |
|---|---:|---:|---:|---:|---:|---:|
| 12288 × 2048 GDN | 30 | 97.14 | 12288 | 103440384 | 144 | 20 |
| 8192 × 2048 attention | 10 | 20.47 | 8192 | 68960256 | 144 | 20 |
| 2048 × 4096 output | 40 | 62.87 | 2048 | 43816960 | 224 | 40 |
| QKV/gate split | 30 | 26.74 | 196608 | 2031616 | 8 | 0 |

The output projection runs at 21.9 TFLOPS versus 31.8 and 33.6 on the
two input projections. The 40 KiB double buffer permits just one block
per 64 KiB CU, and adjacent pairs of threads fetch activations 8 KiB
apart. This makes it a candidate for packed activations and the 20 KiB
register-prefetch loop. The split alone accounts for 3.35% of traced
kernel time, making a 10% overall gain unlikely from removing it alone.

## GDN projection layout

For each of 30 GDN layers the merged projection writes 12,288 FP32 values
per token. The split kernel reads them back and writes the first 8,192
to QKV and the final 4,096 to the sigmoid gate. At 2,048 tokens this
copy accounts for 5.625 GiB of logical reads and writes. At 210–230 GB/s
it would take 26–29 ms if all the traffic reached DRAM.

Instead, use two views of the original Q8_0 weight bank. Row 8,192
starts at byte 17,825,792. Both widths are multiples of the 128-column
tile and the eight-tile swizzle group. The two WMMA grids write directly
into the existing buffers, preserve K order and together replace the
merged GEMM and split with the same number of dispatches. No extra
allocation or load-time repack is required. Both single- and multi-span
prefill use the same helper. Keep the original dispatch for prompts of
64 tokens or fewer and for other weight formats.

## Output projection layout

Isolated Q8_0 N=2048, K=4096 HIP event timings in ms. Four rotating
buffers, four warmups and 40 timed launches per variant, averaged over
forward and reverse order. A random BF16 input and constant weight bytes
gave identical FP32 outputs for all four variants after poisoning the
destination. These timings exclude the producer and use a different
cache workload from inference.

| Tokens | Row major, two stages | Row major, prefetch | Packed, two stages | Packed, prefetch |
|---:|---:|---:|---:|---:|
| 512 | 0.487 | 0.377 | 0.367 | 0.309 |
| 2048 | 2.285 | 2.714 | 1.174 | 1.146 |
| 4096 | 3.826 | 3.746 | 2.433 | 2.186 |

The GDN scan writes BF16 directly in `[128][tokens][32]` order. Each
wave of the 128×128 register-prefetch kernel now reads 16 adjacent
64-byte segments per K step. The scan still reads gate values in token
order. Only single-span Q8 GDN output uses this specialization, above
64 tokens. Multi-span scans have independent row counts and offsets;
they retain row-major output, as do the dense and sparse attention
producers. No transpose launch is included.

## Validation and warm ABBA

Clean Release build of `6e86dfb`. Both `prefill-wmma` and `qwen4-kernels`
passed. The former checks the packed input against the original WMMA
on 129 tokens and 2,047 output columns, including both tails. All four
frozen M3 checks gave zero top-64 KLD and zero maximum logit difference:
64/64 greedy matches at 512, 2048 and 4096 synthetic tokens, and 32/32
on the serialized 8143-token real document.

One `scripts/run_gpu.sh --bench` scope, separate processes in release,
candidate, candidate, release order per length. `--mode m3 --ctx 9216
--max-tokens 2 --warmup 1`, three timed reps per process for synthetic
prompts and two for real text. Rates (tokens/s) and TTFT are means of
the two process medians; brackets show the full timed sample range.

| Tokens | Release | Candidate | Change | TTFT ms A → B |
|---:|---:|---:|---:|---:|
| 512 | 1954.1 [1945.1, 1980.2] | 2018.1 [2008.8, 2032.1] | +3.3% | 262.0 → 253.7 |
| 2048 | 2535.7 [2423.0, 2573.9] | 2638.3 [2524.1, 2690.8] | +4.0% | 807.7 → 776.3 |
| 4096 | 2323.6 [2314.7, 2408.6] | 2421.8 [2237.7, 2530.0] | +4.2% | 1762.8 → 1691.4 |
| 8143 real | 2163.1 [2161.3, 2165.9] | 2256.6 [2247.1, 2265.3] | +4.3% | 3764.5 → 3608.5 |

Keep the combined change. Both candidate process medians beat both
release medians at every length with 23.845 GiB allocated throughout.
Individual timings overlap at 2K and 4K. The gain falls short of 10%.
Multi-span prefill was not timed separately. An initial incremental
build did no work and its measurements were excluded; these numbers
do not isolate the contributions of the two changes.
