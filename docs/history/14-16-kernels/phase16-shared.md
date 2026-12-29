# GUNG-375: Shared expert by width

**Keep the current decode gate/up and combine.** At width 3, shared down
accounts for 0.093 ms of the 0.110 ms net difference from Loom's narrow
reference. At width 8, Gungnir spends less time across the three operations
than Loom's C4 M16 path. The larger opportunity is prefill: shared gate/up
alone takes 87.20 ms versus 50.40 ms over roughly 8K tokens.

## Decode: milliseconds per 40-layer target pass

Offline analysis of the [Phase 15 traces](phase15-audit.md) (`d8b4d17`,
gfx1151), checked against source at `95e2c5c`. Sort by start timestamp,
sum end minus start for each operation within a pass, then take the median
by live width. Total is the median of pass sums. These are device durations;
profiler overhead, scheduling overlap and acceptance preclude translating
differences directly into throughput.

| Trace / width | Passes | Gate/up + SiLU | Shared down | Experts combine | Total |
|---|---:|---:|---:|---:|---:|
| Solo 1 (tail) | 1 | 0.516 | 0.313 | fused | 0.829¹ |
| Solo 2 | 3 | 0.545 | 0.351 | 0.082 | 0.977 |
| Solo 3 | 10 | 0.556 | 0.367 | 0.083 | 1.005 |
| Solo 4 | 5 | 0.566 | 0.395 | 0.086 | 1.048 |
| Solo 2–4 pooled | 18 | 0.556 | 0.368 | 0.084 | 1.008 |
| Fixed 8 | 16 | 0.610 | 0.402 | 0.096 | 1.108 |
| Loom forced MTP ≤4 | 146 | 0.501 | 0.274 | 0.120 | 0.895² |
| Loom C4 M16 | 200 | 0.701 | 0.345 | 0.150 | 1.196² |

¹ Projections only. Width 1 has **1.680 ms of routed down plus combine**
in `qwen4_moe_down_combine_t1_kernel`. Only 40 of its 78 solo launches
belong to that target pass. No separate combine duration can be inferred.

² Sums of component medians from the [Loom dense audit](../../audits/loom-audit-dense.md)
(`da364845`, installed 0.3.0, `single-full` and `fine-c4`). These are
execution classes, not matched live widths. No isolated Loom AR or exact
width-8 timing is available in that table. Widths 12 and 16 have no
Gungnir samples here.

### Attribution and implementation

* Anchor each layer at `qwen4_shared_gu_silu_128cta_kernel<8,T,...>` in
  `run_ffn_tile` and check 40 anchors per target head after prefill.
  The **next** dispatch alone is `sh_down`: `qwen4_q8_gemv_kernel` at
  T=1–4, `wmma_wide_kernel<8,false>` at T=8. Remove those calls from
  dense totals before adding this bucket. Skip routed gate/up and routed
  down; at T>1 take `qwen4_ffn_combine_decode_kernel` at offset +4
  (720 solo, 640 wide). This includes the weighted top-eight reduction
  and sigmoid-gated shared contribution. Exclude the router projection,
  predictor, and following HC combine throughout.
* The [Phase 14 change](phase14-shared.md) already replaced the old
  16-CTA narrow and split wide launches. All sampled widths use 128
  workgroups of 128 threads. Four waves produce four rows; the last of
  eight workgroups per 32 rows reloads the FP32 SiLU product and quantizes
  Q8_1. This epilogue is included in gate/up. At T=3 the 89.13 MB of
  Q8_0 gate/up weights per pass imply 160 GB/s of useful payload; down
  delivers 121 GB/s on 44.56 MB. These are weight bytes divided by time,
  not DRAM counter measurements.
* Installed Loom `dispatch/experts.loom` selects `q4_shared_bf16_` variants
  `g1_m1_2w`, `g2_le4_2w`, `g2_le8_2w` or `m9_16` by stage. The C4 trace
  uses the last, even though a distinct ≤8 kernel exists. Loom writes BF16
  hidden values directly. Shared down uses the four-row packed Q8 dense
  path (`q8_dec_g4_le4_4w` or `q8_dec_m16_nodup_2w`); `experts_combine`
  accumulates eight BF16 vectors in FP32, adds the gated shared vector,
  and rounds to BF16. Narrow down can overlap routed work in the command
  schedule. Gungnir's wide down uses 8 KiB LDS and 96 VGPRs versus zero
  LDS and 40 VGPRs in its width-3 GEMV.

The pooled narrow difference is +0.113 ms. At width 8 the component
differences are −0.091 / +0.057 / −0.054 ms. A future decode trial should
focus on short-K down (512 inputs, 2,048 outputs) while preserving Q8_1
and reduction order. The [shared-only BF16 trial](phase15-dense.md)
changed draft acceptance and lost essay throughput.

## Prefill: milliseconds over the request

| Trace | Gate/up + SiLU | Shared down | Experts combine | Total |
|---|---:|---:|---:|---:|
| Gungnir 4,096 + 4,047 | 87.20 | 33.57 | 80.23 | 201.00 |
| Loom 4 × 2,048 | 50.40 | unresolved | 61.29³ | unresolved |

`run_ffn_prefill` gives 80 consecutive triples: `gated_prefill<8,false,false>`,
`dense_bf16_wmma_128x128<8,3,false,false>`, `combine_bf16_vec_kernel`.
The 160 other `gated_prefill` calls are outside this bucket. Epilogue 3
applies the sigmoid gate and initializes FP32 block output; combine reads
and updates it with weighted BF16 routed results. Both projections report
40 KiB LDS and 224 VGPRs. The triple accounts for 7.0% of 2,859 ms traced.

³ The [Loom prefill audit](../../audits/loom-audit-mem-prefill.md) reports 160
`q4_shared_bf16_64x128` calls and 163 `experts_combine` calls including
extra work. Shared down is buried in 568 `flash_next_q8_matrix_256`
dispatches of different shapes. Neither proportional allocation nor
charging the entire 480.41 ms isolates it. The installed source also
offers a wide HC-fused combine; the recorded standalone calls determine
the accounting here. Gate/up is the cleanest comparison: 10.71 versus
6.15 µs/input token. Test register-resident Q8 weights and reduced LDS
staging there first, retaining BF16 output and validating numerical
agreement before paired end-to-end timing.

SHA-256 prefixes for reproduction: solo `dacb0a870da0`, fixed 8
`312cebeb48b6`, prefill `785c4cf938c5`; installed `experts.loom`
dispatch `7a63d163e567`, shared BF16 kernel source `8170e072bae4`.
