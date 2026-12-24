# GUNG-380: register reuse in narrow routed gate/up

The [Phase 15 solo trace](phase15-audit.md#fresh-kernel-traces-gung-367)
recorded 432 Q4_K and 288 Q5_K packed gate/up calls in 19 cycles.
Together they took 104.81 ms, or 5.52 ms/cycle. At width eight these
projections already use the [staged path](phase15-routed-decode.md).

Candidate `c3958ae` against `95e2c5c` (gfx1151, ROCm Clang 22 Release):
move the four K iterations outside the row and projection loops. Each
lane loads two Q8 planes per consumer and reuses the words, integer sum
and scale for four rows of gate and four rows of up. Specialize fanouts
1–4. Preserve the K order, wave reduction, SiLU and Q8 rounding. This
targets repeated activation loads and sums; weight bytes are unchanged.
Single-row AR, grouped widths ≥8 and down keep their original paths.

`llvm-readelf -n` on the engine code objects shows 82 → 150 VGPRs for
Q4_K and 92 → 173 for Q5_K, zero scratch and no VGPR spills. The largest
fanout holds 32 FP32 accumulators per lane. All fanouts share each
format's kernel allocation. These counts indicate a risk to occupancy;
they do not measure resident waves. Kernel symbol sizes (`llvm-nm -S`)
also rose from 10.7 to 40.8 KiB and 11.0 to 45.1 KiB, respectively.

## Correctness

`qwen4-kernels` passed with both narrow and staged Q4_K/Q5_K kernels
checked against sparse union at fanouts 1–4 (equal Q8 bytes and finite,
equal scales).

The frozen printing press essay matched 300/300 greedy tokens with zero
top-k KLD and maximum logit difference. Wide MTP passed three rejected
spans with zero maximum AR KLD. Corrected FP32 replay logs matched the
reference reports byte for byte: story 690/704, source and ledger each
700/704 forced matches. This preserves the existing 438 steps above
0.001 KLD across the three workloads.

## Paired ABBA

Original Qwen4-35B-A3B UD-Q4_K_XL, FP16 KV, `run_gpu.sh --bench`.
The printing press essay (29 prompt tokens, M4 depth 3, draft vocabulary
65,536, one warmup and three runs per leg) produced 300 tokens in 149
cycles with 150/301 drafts accepted in each leg. Decode tok/s:

| Leg | Median | Min–max |
|---|---:|---:|
| A1 baseline | 78.336 | 78.328–78.559 |
| B1 streaming | 78.719 | 78.681–78.908 |
| B2 streaming | 78.656 | 78.654–78.768 |
| A2 baseline | 78.159 | 78.136–78.342 |

`gungnir-verify-width MODEL 96`, ms/cycle median [min–max]. The wrapper
timed out during B2's last width-16 repetition. A2 ran under a fresh
lock after other GPU work. Use the first warm repetition per leg for
width 16 and both warm repetitions elsewhere. Per-step commit counts
matched across arms. Both benchmarks had zero timed major faults and
storage reads.

| Width | Baseline | Streaming | Δ time |
|---:|---:|---:|---:|
| 1 | 17.796 [17.789–17.803] | 17.779 [17.774–17.780] | −0.10% |
| 2 | 22.016 [22.013–22.023] | 22.233 [22.226–22.246] | +0.99% |
| 3 | 25.573 [25.571–25.574] | 25.412 [25.396–25.473] | −0.63% |
| 4 | 29.041 [29.032–29.184] | 28.670 [28.575–28.688] | −1.28% |
| 8 | 37.346 [37.268–37.358] | 37.405 [37.372–37.447] | +0.16% |
| 12 | 45.640 [45.621–45.656] | 45.794 [45.741–45.840] | +0.34% |
| 16 | 53.421 [53.302–53.540] | 53.604 [53.573–53.636] | +0.34% |

**Reject the blanket narrow dispatch.** The essay improved 0.56% by
mean of leg medians, and widths three and four improved. Width two
regressed in every warm sample by more than the drift on unchanged
paths. A separate width-three/four dispatch would need independent
qualification; the results here cover only the combined candidate.
