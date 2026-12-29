# GUNG-325: Qwen4 dense Q8 projections

**Neither variant retained.** Reproduce the engine and tests at
`bb9e509`. Split layout passed correctness but lost both essay orders.
BF16 improved aggregate KL but failed two workload gates and lost the
isolated SSM screen. The final branch restores production code and tests.

Experimental branch `p13-325`, base `c813190`. [Phase 12](phase12-wide.md)
measured 9.675 ms per eight-row pass in wide Q8, including 1.741 ms in
shared gate, up and down. A 12,288 × 2,048 projection already reached
195 GB/s. Streaming 1,497,088,000 bytes of trunk dense and shared weights
once takes 6.51–7.13 ms at 230–210 GB/s, before activation and scale traffic
outside the weight bank. Test whether two BF16 WMMAs per block and a single
barrier can improve on four integer WMMAs and seven barriers, including
conversion overhead and the cost of underfilled tiles at small widths.
The integrated Phase 13 control (`bd68a17`) reports 7.15 ms dense and
1.64 ms shared at width three, 7.93 and 1.82 ms at width eight. Widths
two to four account for 34 of 35 MTP targets; eight accounts for 235
of 244 C4 targets.

## Controls

Use the original shards and `--repack none`. Leave `GUNGNIR_QWEN4_DENSE`
unset for the native control. The two experimental settings are:

* `split`: transpose each eight-block group in place in the engine's
  private GPU bank to eight FP16 scales followed by 256 original signed
  bytes (RQ8). Use the native narrow reduction order and the existing
  wide RQ8 kernel. No extra weight allocation or temporary GPU buffer.
* `bf16`: same layout, one wave per K partition, eight waves per tile.
  Expand signed codes exactly, accumulate both 16-element halves in FP32,
  then apply the original scale in FP32 before reducing the partitions.
  Use this path for every decode width, including AR.

Both settings leave the draft block, head, router, routed experts, HC
weights and indexer in their original formats. Prefill reads the transformed
matrices through existing RQ8 code; native-only packed prefill shortcuts
can therefore change. Check prompt boundaries separately.

## Activation ownership

HC materializes FP32 for each GDN or attention input. Convert once to
row-major BF16 for QKV/gate and beta/alpha or Q/K/V. GDN and sparse
attention write their gated FP32 output into the existing attention
scratch, respecting span offsets; dense attention already exposes FP32.
Convert this once for the output projection. Skip Q8 quantization for
these producers. The FFN mix still feeds routed Q8 and FP32 routing.
Convert that mix once for shared gate/up and write SiLU(gate) × up
directly to BF16 for shared down. No BF16 input comes from Q8 activations.

The stream reuses a single 4,096-element BF16 row per decode slot:
8,192 additional allocated bytes per row, 128 KiB for 16 rows. Per layer
and row, three cast launches read 8,192 floats and write 8,192 BF16
values (49,152 logical bytes), plus a shared SiLU launch reading 1,024
floats and writing 512 BF16 values. The latter replaces existing shared
quantization; narrow gate/up no longer use the fused Q8 dispatch.
Time the entire graph if the [quality gates](phase13.md) pass.

## Operator checks

Release, ROCm Clang 22.0.0, gfx1151 on map9959. The initial engine
build's `dense_rq8_bf16` code object (`llvm-readobj --notes`) uses
68 VGPRs, 15 SGPRs, 8,192 bytes LDS and zero private bytes or reported
spills. `llvm-objdump` shows two `v_wmma_f32_16x16x16_bf16` instructions
in the loop and one `s_barrier` for the reduction. This establishes the
instruction selection, not achieved utilization.

`qwen4-kernels` checks 35 output rows and K = 512, 2,048 and 4,096.
The scalar reference decodes the original interleaved bytes directly and
accumulates in double with both unrounded and independently rounded inputs.
Widths 1–5, 8, 12, 15–17 include a zero row when possible, halfway values
of both parities, finite checks and output canaries. The local screening
thresholds are 0.005 relative L2 for rounding, 110 dB SNR, 3e-6 relative
L2 and 1e-4 maximum absolute error for accumulation. The split control
checks all bytes and compares native and split Q8 outputs at the same
widths through 16.

All 36 CTests passed. The synthetic suite passed all 30 shape/width pairs. Worst relative
input error was .00157. Against the double reference with BF16 inputs,
the largest accumulator relative error was 9.23e-8, lowest SNR 140.7 dB
and largest absolute error 4.31e-6. Split Q8 outputs matched native at
every tested width. The FP32 GDN and sparse attention producer checks
passed their 100 and 90 dB floors.

An optional matched-input run takes the model and the five FP32 rows
from the Phase 11 `0.final_output-0.0` capture (SHA-256
`6160b6751e33161f8049fc7ecc8164650c755403aa1e50048622d2426f161884`).
It reads `blk.0.ssm_out.weight` via the native loader and repeats the
five input rows cyclically for larger widths. Use frozen SSM limits from
`5526366`: relative L2 ≤2.2e-6, SNR ≥113 dB and max ≤1.3e-5. Only
activations round to BF16; the codes and FP16 scales remain exact.

```sh
scripts/run_gpu.sh -- build/gungnir-qwen4-kernels-test "$MODEL" "$CAPTURE"
```

The matched run passed all ten widths. At five rows (10,240 outputs),
BF16 input rounding alone gave relative L2 .00128 and max .00501.
Accumulator relative L2 was 8.80e-8, SNR 141.1 dB and max 4.62e-7.
Across widths the worst accumulator results were 9.61e-8, 140.3 dB
and 4.62e-7. The Q8 layout control matched every tested width through 16.

## Model protocol

Engine source `7afb469`. Release build, GCC 16.2.1 host, HIP Clang
22.0.0. With `LD_LIBRARY_PATH` set to the private build, `ldd` on
the frozen `score` resolved all nine Gungnir libraries there. SHA-256:

```text
13cc2b53fe30d03ef793188fd91f05ee7e719e064734da858b4fdd35def0f288  libgungnir_engine.so
c55718934c177da9ffb8f5b9f7d94d92e40ed05236b6201ab9ae6df0b7af2355  libgungnir_qwen4.so
```

Use `scripts/run_gpu.sh -- env LD_LIBRARY_PATH="$PWD/build"
GUNGNIR_QWEN4_DENSE=bf16 "$REF/score" check-cached "$REF/plain/$case.ids"
"$REF/plain/$case.f32" "$MODEL" 0.001` from the private tree.
All six corrected ID/logit pairs passed `sha256sum -c` against `7ba5158`.
The original tiled capture was
withdrawn (`2e8331d`); its queued run was cancelled and no scores used.
The Phase 9 CPU files separately match the original hashes.

`gungnir-batch-test --mtp` reported 1,497,088,000 bytes repacked in
place in both modes. `split --four` took 30.491 ms to repack and
`bf16 --wide` took 32.914 ms (individual initialization samples).
Both passed isolated greedy parity and depths 0–3 with zero transition
KL, and tested 16 verification rows. Split had four predictors, two
rejected spans and zero isolated KL; BF16 had eight predictors, three
rejected spans and maximum isolated KL 5.34e-13. Mixed MTP versus AR
maximum KL was zero in both. Different-boundary diagnostics A/B/C/D
were 0/9, 5/5, 5/5, 3/3 for each.

BF16 `--four` and `--four --long` passed with four predictors, 16 rows,
three and four rejected spans respectively. Both had zero maximum KL in
the matched comparisons, including the mixed-context QSA boundary. The
short diagnostics matched `--wide`; both long diagnostics were 10/10.
Repacking took 31.205 and 31.007 ms respectively.
The three-slot `--mtp --long` variant passed three sparse pooled block
rollbacks and the second mixed run with seven rejected spans (AR KL 0).

## Split layout only

`split --mtp --wide` passed the same 16-row test with eight predictors,
two rejected spans and zero transition and AR KL. Isolated maximum KL
was 7.57e-13 (max absolute difference 2.86e-6, SNR 138.8 dB).
Cached FP32-reference score logs for prose, code and long (24 forced
positions) had identical SHA-256 to Phase 12, including free prefixes.
`--check-oracle` passed M4 essay (300/300, top-64 KL and max absolute
difference zero) and M3 8K (8/8, KL 7.03e-6, max absolute 4.73939).
The native 8K control produced the same three measurements.
Oracle SHA-256 prefixes were `282b3021f6aa` and `6d8073cdf486`.

Screen with `scripts/run_gpu.sh --bench` on the same private binary:
A unset, B `split`, printing-press essay, 4,096 context, 300 output
tokens, M4 depth three and 65,536 draft rows. Fresh process per leg,
one warm-up and three measured repetitions with speculative and memory
statistics. Sample device power every 250 ms over the entire process.

| Leg | Decode tok/s median (range) | Median W |
|---|---:|---:|
| A1 | 69.421 (68.532–69.465) | 85.060 |
| B1 | 68.790 (68.048–68.791) | 85.063 |
| B2 | 68.703 (68.697–68.713) | 85.037 |
| A2 | 69.182 (68.917–69.418) | 85.046 |
| B3 | 68.716 (68.515–68.727) | 85.046 |
| A3 | 69.451 (69.412–69.457) | 85.055 |
| A4 | 69.301 (68.885–69.426) | 85.047 |
| B4 | 68.681 (68.669–68.686) | 85.047 |

**Reject split alone.** Six-run medians A → B were 69.300 → 68.708
(−0.85%) and 69.419 → 68.684 (−1.06%). All legs reported 23.742 GiB,
148 accepted drafts over 151 cycles and 307 proposals on the last run.
No timed run incurred a major fault or storage read. A1 and B1 warm-ups
had 1,283 and one major faults respectively; all others had zero.
Repack took 29.335–29.559 ms. This regression ends the layout screen.

## Decision: reject BF16 promotion

Across all 2,112 held-out predictions, mean KL fell 10.50% from
.00389776 to .00348864 and forced agreement rose from 2,090 to 2,094.
The frozen gate applies to each workload independently.

The corrected story mean exceeds the Phase 12 limit from `1c1daf3`:
.004590283669375124 versus .004567387105982265. The improved p95
and two more forced matches cannot compensate under the per-workload
rule. At the worst candidate step, 234, both versions selected 3990
instead of 3008. The reference margin was .61072 and the candidate
reversed it by .73374. At the Phase 12 worst step, 623, both retained
513 and KL fell from .220875 to .110583. Source passed all three
relative checks, correcting the Phase 12 mismatch at its worst step
552 (248044). Ledger improved mean and p95 but lost one forced match
(699 versus 700): at step 401, 5956 beat 1330 by .04914 logits
despite a .23876 reference margin for 1330. Both versions missed
ledger step 284 (33633 instead of 2542). These are logit observations;
no router trace was collected. No BF16 model timing or default change.

### Corrected FP32, cached

KL in nats. Over counts rows above .001; steps are zero-based.

| Workload | Mean | p95 | Max (step) | Over | Forced | Free prefix |
|---|---:|---:|---:|---:|---:|---:|
| Prose | .02511933 | .13180562 | .131806 (7) | 6 | 8/8 | 8/8 |
| Code | .00074646 | .00253080 | .002531 (3) | 2 | 8/8 | 8/8 |
| Long | .00018422 | .00146559 | .001466 (0) | 1 | 8/8 | 8/8 |
| Story | .00459028 | .02360691 | .123789 (234) | 239 | 692/704 | 20/704 |
| Source | .00123817 | .00553510 | .137704 (552) | 121 | 703/704 | 367/704 |
| Ledger | .00463746 | .01510101 | .257185 (284) | 93 | 699/704 | 242/704 |

### Isolated SSM screen

`bb9e509`, same Release configuration. Run the matched test above with
`scripts/run_gpu.sh --bench` and append `--screen-ssm`. Each width
warms up each implementation with 32 launches, then runs ABBA and
BAAB with 256 projections per leg. HIP events bracket the whole leg.
Cycle through 32 copies of the validated layer-zero weights per format
(272 MiB each bank) to avoid benchmarking a single hot matrix. Reuse
the captured FP32 rows, repeating cyclically at eight. A uses ready
Q8 activations as supplied by the legacy fused recurrence; B includes
the FP32-to-BF16 cast on every projection. Neither measures recurrence,
the cost of storing its output, or model throughput.

| Width | Legacy µs, median (range) | BF16 + cast µs, median (range) | Latency change |
|---:|---:|---:|---:|
| 1 | 45.313 (45.238–45.402) | 48.509 (48.367–48.698) | +7.05% |
| 3 | 46.792 (46.752–46.924) | 48.088 (47.963–48.128) | +2.77% |
| 8 | 47.672 (47.583–47.721) | 48.312 (48.293–48.360) | +1.34% |

Each value summarizes four per-leg means. BF16 with conversion was
slower in both orders at every width. The gap narrowed as more of the
16-row tile filled. This result applies to SSM output only.

### Original CPU reference

Full recomputes prefixes via prefill; cached uses the candidate for
incremental steps. Free generation uses M3 in both modes. All checks
below fail the absolute .001 gate.

| Case | Mean | p95 | Max (step) | Over | Forced | Free prefix |
|---|---:|---:|---:|---:|---:|---:|
| Prose full | .025785 | .102082 | .154227 (19) | 50 | 60/64 | 8/64 |
| Prose cached | .039210 | .165068 | .241783 (7) | 50 | 58/64 | 8/64 |
| Code full | .001881 | .009996 | .025445 (19) | 18 | 64/64 | 64/64 |
| Code cached | .001801 | .011574 | .026452 (19) | 19 | 64/64 | 64/64 |
| Long full | .00059797 | .002388 | .002388 (0) | 1 | 4/4 | 4/4 |
| Long cached | .00059751 | .002388 | .002388 (0) | 1 | 4/4 | 4/4 |
