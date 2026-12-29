# GUNG-360: dense WMMA and hyperconnections

Candidate `09e9315` ports the `9ca00e5..eb7c2eb` change to `d9c0c92`.
The [Phase 13 profile](../11-13-verification/phase13-profile.md) attributed 7.18 ms per target
pass to dense projections outside shared experts and 3.11 ms to HC.
The experiment tests whether sharing four rows of Q8 weights and feeding
BF16 activations directly to WMMA helps independently of changing HC.

The experimental implementation is isolated on `p15-360` (`337b233`).
On that branch only, set `GUNGNIR_QWEN4_DENSE_WMMA` **before loading** the model:

| Value | Experimental path |
|---|---|
| unset, `0`, unrecognized | Native |
| `shared` | Only shared expert down; convert gate × up to BF16 |
| `dense` | Shared down plus GDN QKV/beta-alpha and output, attention Q/K/V and output. Convert native HC FP32 mix to BF16 for these projections. |
| `1` | Dense plus HC down/inject and collapse, with direct BF16 handoff |

The shared-only control limits the arithmetic change to a single projection
family outside recurrent state updates. All four arms were fixed before
held-out replay. The weight permutation preserves bytes, but activation
rounding and reduction order change. Permuted weights also use the
corresponding prefill loader. Dense repacking disables the experiment;
mixed layers including the Q5_K MTP block stay native. HC uses cooperative
launch for widths 1–4 only when both kernels can admit 65 blocks, otherwise
the split path. Unset the variable and reload to revert.

## Gates

Release, Clang 22.0.0 on gfx1151 (map9959), Qwen4-35B-A3B-UD-Q4_K_XL.
`qwen4-kernels` and `qwen4-dense-wmma` passed, including permutation
round-trip, prefill parity, dense and fused QKV/beta-alpha widths 1–16
(worst SNR 133.65 dB, max error 4.578e-5), HC (101.03 dB), and four graph
replays per width 1–4 (160 dB).

Frozen M4 printing-press essay: prompt top-64 KL and max difference both
zero in every arm. The disabled path matched 300/300 generated tokens;
`dense` and `shared` matched the first 31, `1` the first 48. These three
experimental modes passed `gungnir-batch-test --wide --mtp` (8 predictors,
16 verification rows, four rejected spans each, post-rollback AR KL zero).
Combined also passed `--long --mtp` with four sparse pooled block rollbacks,
eight rejected spans and AR KL zero.

`09e9315` also tested HC alone, supplying Q8 to native dense. It matched
48 essay tokens and passed transitions at depths 0–3 but failed wide
rollback (`delayed step 1`, KL 0.002735). Excluded from timing and held-out
replay; the final branch removes that selector. Compare `dense` with `1`
to measure HC together with the direct handoff. This includes avoiding the
separate FP32-to-BF16 conversion.

## Corrected FP32 replay

Used the [Phase 13](../11-13-verification/phase13-quality.md) `plain` traces after verifying
their checksums, `check-cached` at 0.001, and the archived Phase 14
baseline. Each cell gives mean KL / p95 KL / forced matches / free M3
prefix, with 704 positions per workload. No held-out tuning.

| Path | Story | Source | Ledger |
|---|---|---|---|
| Phase 14 | .004567 / .024818 / 690 / 20 | .001632 / .006448 / 700 / 367 | .005494 / .015935 / 700 / 242 |
| Dense | .004971 / .027919 / 687 / 10 | .001205 / .005388 / 703 / 424 | .004251 / .018999 / 699 / 242 |
| Combined | .003094 / .016565 / 692 / 20 | .001254 / .004921 / 701 / 367 | .004419 / .014618 / 699 / 242 |
| Shared | .004072 / .020923 / 692 / 20 | .001429 / .005982 / 698 / 147 | .004937 / .014845 / 699 / 242 |

**No arm clears every workload.** Dense regresses story and ledger.
Shared improves all six KL summaries but loses two net source matches
and one ledger match. Combined reproduces GUNG-352: 2,092 vs 2,090
matches overall, with one net loss on ledger. It gains one ledger row
and loses steps 287 and 401 (zero-based), choosing the FP32 runner-up
at gaps .246508 and .238760 logits, sixth and fifth smallest of 704.
Both other arms also lose 401. These margins do not waive the gate.
Combined's worst KL is .11514 at story 686, .13732 at source 552 and
.29609 at ledger 243, below the respective baseline maxima .22087,
.23431 and .33076. No routing attribution or CPU qualification claimed.

## Paired diagnostic timing

One `run_gpu.sh --wait 7200 --bench` lock, Phase 14 final binaries,
then `09e9315` dense, combined, shared, followed by the reverse order.
FP16 KV, 65,536 draft rows. Each leg: one warmup and one measured
300-token M4 depth-3 essay, then `gungnir-verify-width MODEL 8` with
rep 0 discarded per width. Zero measured major faults.

| Arm | Essay decode tok/s, first / second | Median TTFT ms | Accepted / drafted | Cycles |
|---|---:|---:|---:|---:|
| Phase 14 | 78.307 / 78.412 | 73.15 | 150 / 301 | 149 |
| Dense | 76.889 / 76.887 | 74.29 | 147 / 306 | 152 |
| Combined | 80.247 / 80.306 | 77.71 | 152 / 304 | 147 |
| Shared | 77.444 / 77.466 | 72.83 | 148 / 309 | 151 |

Median committed tok/s [min, max] across four warm observations, one
slot through width 4 and four thereafter:

| Width | Phase 14 | Dense | Combined | Shared |
|---:|---:|---:|---:|---:|
| 1 | 56.31 [56.29,56.33] | 55.43 [55.40,55.45] | 55.83 [55.81,55.88] | 56.36 [56.34,56.42] |
| 2 | 74.35 [74.32,74.36] | 73.87 [73.73,73.90] | 74.60 [74.53,74.65] | 74.51 [74.47,74.56] |
| 3 | 89.57 [89.46,89.59] | 89.35 [89.32,89.37] | 90.89 [90.87,90.92] | 89.88 [89.86,89.89] |
| 4 | 92.87 [92.52,92.90] | 92.88 [92.86,92.99] | 94.98 [94.92,94.98] | 92.94 [92.84,92.98] |
| 8 | 194.57 [193.98,195.03] | 182.07 [181.99,182.26] | 193.43 [193.06,193.57] | 194.31 [193.84,194.48] |
| 12 | 212.37 [211.75,212.76] | 197.40 [195.87,197.53] | 217.35 [217.32,218.12] | 213.98 [213.50,214.73] |
| 16 | 210.18 [210.10,210.29] | 209.84 [208.50,210.32] | 214.58 [214.44,214.88] | 210.20 [210.03,210.36] |

At width 8 dense and combined both committed 54 tokens over eight cycles.
Adding HC reduced median cycle time from 37.074 to 34.896 ms, but the
baseline committed 56 at 35.976 ms. Combined gained 2.45% on essay decode
and 2.09% at width 16. Different continuations and acceptance confound
the kernel contribution. Keep disabled. After removing HC-only, both
operator tests passed again and `hc` fell back to 300/300 with KL zero.
