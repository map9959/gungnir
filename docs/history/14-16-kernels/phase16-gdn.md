# Qwen4 prefill boundaries and recurrence (GUNG-384)

Keep the arithmetic defaults. [Phase 15](phase15-audit.md#numerical-discrepancies-gung-371)
found a greedy flip when a 73-token prefill was split at 64. There are two
separate boundaries in single-slot `batch_prefill`:

* Above 64 rows `prefill_gdn_ordered` uses parallel convolution and Q/K
  normalization, then a 16-row blocked solve with FP16 WMMA operands and
  FP32 state. At 5–64 rows it uses separate convolution and normalization,
  the FP32 `scan_head_tiled` recurrence and a separate gate. Both paths
  normally feed BF16 to the next projection.
* At 1–4 rows `prefill_chunk` calls `decode_batch`. This changes the entire
  trunk, including the layer-0 QKV projection (Q8 activations and GEMV
  instead of BF16 prefill). The head now emits one result per row.

## Checks

Release `95e2c5c`, gfx1151, HIP 7.2.53211, Clang 22.0.0.rocm. Scratch
builds used the project's Ninja compile and link flags. The FP32 diagnostic
disabled both `rows > 64` branches in `prefill_gdn_ordered` and disabled
packed GDN output at the single-span caller: the separate gate writes
row-major output. Other projections retained their usual width selection.
“FP32” below describes the scan only.

### Operator

Test `prefill_gdn_ordered` directly at 65 and 256 rows (16 key heads,
32 value heads, D=128), with FP32 output, zero initial state/history and
unit last convolution tap only. Fill QKV in row order with
`float(gen() >> 8) / 8388608 - 1` using one `std::mt19937 gen(384)`.
Set alpha, beta, dt and z to zero, decay to −0.1, norm weights to one,
epsilon to 1e−6 and use sigmoid gating. Independently compute head zero
in CPU double after SiLU and Q/K L2 normalization. For each value row
`s`, use `g = 2^decay`, `delta = (v - g * dot(s,k))/2`,
`s = g*s + delta*k`, then `dot(s,q)/sqrt(128)` before RMS normalization
and multiplication by 0.5. Round references to float for comparison.

| Rows | Scan | Output SNR (dB) | Max abs | Final state SNR (dB) | Max abs |
|---:|---|---:|---:|---:|---:|
| 65 | WMMA | 70.96 | 7.43e−4 | 70.51 | 5.80e−5 |
| 65 | FP32 | 137.64 | 3.58e−7 | 139.17 | 2.98e−8 |
| 256 | WMMA | 70.87 | 9.27e−4 | 70.64 | 5.77e−5 |
| 256 | FP32 | 137.68 | 5.36e−7 | 139.16 | 2.98e−8 |

Across all heads, default calls of 64+1 and 4×64 rows carried state and
history and matched the respective contiguous FP32 runs exactly (output,
state and history). Contiguous WMMA differed from FP32 in output and state
at both lengths, with maximum state errors 7.29e−5 and 7.03e−5. History
matched. All comparisons were finite. The one-row operator call here
exercises `prefill_gdn_ordered` directly, bypassing engine dispatch.

### Model

Original Qwen4-35B-A3B UD-Q4_K_XL, FP16 KV, no MTP, capacity 512,
256-row blocks. Use slot zero, reset per run, with token IDs
`100 + (65*997 + 173*i) % 10000` starting at i=0 (batch fixture A).
Compare all final logits against contiguous prefill of the same length
in the same mode, KL(contiguous ‖ split) in nats. Read row `tail-1` for
verification and row zero for normal prefill; check argmax against the
returned seed. Disable graph capture for synchronous layer probes.

| Length | Split | Scan on contiguous input | Seeds (contiguous / split) | KL | Max abs |
|---:|---|---|---|---:|---:|
| 73 | 64+9 | WMMA | 198 / 510 | 0.012429 | 0.80653 |
| 73 | 64+9 | FP32 | 510 / 510 | 0 | 0 |
| 256 | 4×64 | WMMA | 197 / 197 | 0.016097 | 0.90212 |
| 256 | 4×64 | FP32 | 197 / 197 | 0 | 0 |

Hold the FP32 prefill path fixed and change the last chunk only:

| Split | KL | Max abs |
|---|---:|---:|
| 72+1 or 36+36+1 | 0.005357 | 0.57590 |
| 71+2 | 0.009077 | 0.77152 |
| 70+3 or 35+35+3 | 0.005140 | 0.43784 |
| 69+4 | 0.006780 | 0.66211 |
| 34+34+5 | 0 | 0 |

All chose 510. For tails 1–4, the last token's layer-0 QKV channel zero
was already −2.33889 before convolution versus −2.37258 in prefill.
Bypassing the tiny-chunk branch and selecting head row zero restored
−2.37258 and zero max logit error on all seven splits. Thus changing the
scan alone cannot ensure chunk consistency. This probe does not isolate
individual verification kernels or test continuation after a tiny tail.

## Cost and decision

`prefill` and `qwen4-kernels` CTests passed. Before timing, repeat the
model comparisons with graph capture enabled and require zero maximum
error for both FP32 64-row splits and all seven ordinary-prefill controls.
Under the benchmark lock, use one resident engine, one warm-up ABBA and
three measured ABBA rounds per length. Time contiguous `batch_prefill`
through synchronized seed return, excluding reset, layer probes and logit
readback. Median [min, max] wall time in ms, six samples per mode:

| Tokens | A: default | B: FP32 diagnostic | Extra latency |
|---:|---:|---:|---:|
| 73 | 89.08 [88.99, 89.36] | 93.92 [93.81, 94.56] | 5.4% |
| 256 | 132.47 [131.76, 136.49] | 150.55 [146.21, 150.66] | 13.6% |

These costs include convolution, normalization and output layout changes.
The `rocprofv3` operator run produced no counter files, so the table
cannot apportion the slowdown among kernels. For earlier per-dispatch
evidence see the [Phase 12 trace](../11-13-verification/phase12-gdn.md#cost-and-experiment).
The timings cover neither long prompts nor decode. No state bookkeeping
defect was demonstrated. Matching a split run and improving one synthetic
head's SNR do not establish full-model accuracy. Require held-out CPU
logit comparisons (unchanged 0.001-nat limit), greedy checks and long
context replay before considering any arithmetic change. The independent
[Phase 15 failures](phase15-audit.md#numerical-discrepancies-gung-371)
remain open.
