# GUNG-363: anchored greedy Q6_K screen

`GUNGNIR_EXPERIMENTAL_TARGET_SCREEN=1` opts into screening for Qwen4
deferred greedy verification (up to four rows, 65,536 draft vocabulary,
no DFlash2). Ordinary AR, prefill, exported logits, contextual drafting and
wide WMMA stay dense. The Q6_K bank remains resident. The separate 4.5-bit
bank costs 286,064,640 bytes, plus 993,280 bytes of radii, 248,320 bytes of
mask and scratch/argmax storage. It duplicates the draft prefix.

## Bound for the narrow gfx1151 kernels

Let `x = int8 * float_scale` be the **stored** Q8 input used by both
projections. No original FP32 activation enters the inequality. Let `w` be
the decoded Q6 row, `h` the row decoded from the actual packed Q4 codes
and rounded half scales, and `b` the vector with entries `23 * abs(half_scale)`
for Q4. The coarse expression uses unsigned codes up to 15 and a separate
offset of 8, so even cancellation in that expansion is covered by `b`.

* With binary32 round-to-nearest, no reassociation and wave32, each integer
  dot and its integer scale product converts exactly (Q6 magnitude at most
  `4*32*128*128`, Q4 at most `32*15*128`). Decoding Q6 from a half and
  integer factors up to 128 and 32 takes at most 23 significant bits.
  Each dot path has fewer than 32 rounding steps: Q6 has two plane products,
  their sum, block scaling, eight accumulations and five wave additions;
  Q4 has offset, two block contributions and five wave additions.
* For `u=2^-24`, `gamma32=32u/(1-32u)`, forward errors sum to at most
  `gamma32 * (||w|| + ||b||) * ||x||` by summing absolute terms and applying
  Cauchy–Schwarz. Thus `||w-h|| + 2^-17 * sqrt(||w||² + ||b||²)` is a
  conservative radius for the difference of the two **machine** scores
  per unit input norm (`sqrt(2)*gamma32 < 2^-17`).
* For each norm, the positive sum path includes at most 32 local additions,
  six reduction levels, residual subtraction and squaring, scaling and
  square root. Even counting subtraction error twice and allowing four ulps
  for sqrt, the relative loss including radius assembly is below `gamma64`.
  Multiplying each of radius and input norm by `1+2^-14` more than covers
  this and the final storage rounding. Q8 group sums of squares are exact
  integers. Zero is allowed; other Q8 scales outside `[2^-40,2^40]` in
  magnitude, including nonfinites, force every row open. Within that range
  finite dot terms are multiples of `2^-87` (scale grid `2^-63`, half
  grid `2^-24`); partial sums stay below `2^87`. Nonzero squared residuals
  and Q8 scale squares are at least `2^-48` and `2^-80`, respectively.
  These limits avoid underflow and overflow in the norms and scores for
  finite stored half scales. Nonfinite bounds or scores force rescoring.
* The anchor is the gathered Q6_K GEMV score of the coarse winner, using
  the same width and reduction tree as dense verification. It is itself
  a candidate machine score. A single rounded FMA forms `coarse + radius *
  norm`; monotonic rounding preserves an upper bound on a representable
  Q6 score. Drop a row only for strict inequality below the anchor on
  **every** query. Recompute survivors with the original GEMV arithmetic,
  set others to negative infinity and use the original smallest-ID argmax.
  The argument depends on these reduction trees and compiler semantics.

## Results on map9959

Release ROCm Clang 22.0.0, gfx1151, Qwen4-35B-A3B-UD-Q4_K_XL, FP16 KV,
`d9c0c92` Phase 14 baseline vs `3559d7a` enabled. Both `qwen4-kernels`
and `qwen4-q6k-head` passed. Widths 1–4 cover exact ties, a Q4 tie with
a different Q6 winner, 3× scaling, noise, zero, tiny, huge and NaN scales.
Frozen `ar.gnor`: 300/300 greedy, prompt top-k KLD and max difference 0.
`--mtp --wide` passed 8 predictors / 16 rows (dense wide fallback);
`--mtp --long` passed four sparse pooled rollbacks and seven rejected
spans, mixed AR KLD 0.

On the 48-token printing-press prefix, rocprofv3 mean GEMV times for
widths 2/3/4 were 1.789/1.803/1.820 ms (6/12/5 calls). The coarse pass
took 1.324/1.309/1.299 ms, masked GEMV 0.072/0.078/0.086 ms, and
anchor selection, gather, norms and mask together about 0.022–0.032 ms.
The common final argmax is excluded. Screen preparation took 3.19 ms.

Printing-press essay, 29 prompt / 300 output tokens, M4 depth 3, draft
vocabulary 65536, one warmup and three measured repetitions per arm
under `scripts/run_gpu.sh --wait 7200 --bench`:

| Arm | Decode tok/s median (range) | Median total ms | GPU GiB |
|---|---:|---:|---:|
| A1 | 78.142 (78.140–78.189) | 3901.740 | 24.007 |
| B1 | 80.283 (80.280–80.294) | 3797.022 | 24.274 |
| B2 | 80.290 (80.282–80.306) | 3796.496 | 24.274 |
| A2 | 78.138 (78.123–78.170) | 3901.819 | 24.007 |

Mean of arm medians: **+2.75%** with identical 149 cycles, 301 drafts
and 150 accepts. Keep opt-in: this is one throughput workload, the extra
bank costs 0.267 GiB, and low-separation inputs can pay for both passes.
