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
