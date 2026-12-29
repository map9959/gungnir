# Phase 40: input rounding in one-token decode (GUNG-558)

Start from `3c89c98`, original Q4_K_XL weights, FP16 KV, gfx1151.
The [Phase 39](phase39.md) FFN experiment changed prompt processing.
Here keep the original prompt processing and vary one family of
projections in one-token decode. No external activations or routes
enter the model. Use the [same reference checks](phase36.md#independent-reference-checks)
and the same 0.001 nat threshold.

## Controls

`check-cached` sends each forced token through a one-slot tile in
`batch_decode`. Its independent free M3 generation uses untiled
decode. In an initial diagnostic, limit the change to untiled decode.
The three 704-step forced traces reproduced the Phase 37 controls
byte for byte. Free generation still matched 20, 367 and 242 tokens
on story, source and ledger; the short prose probe diverged at token
six. Use both dispatches for the comparisons below.

## Separate projection experiments

* **GDN inputs.** Preserve the FP32 HC mixture. After the native Q8
  projection, overwrite only the first 8,192 outputs (Q, K and V)
  before convolution. Keep the gate and beta/alpha outputs native.
  This tests whether rounding the activations before they enter the
  convolution history causes the recurrent errors. The state itself
  already uses FP32.
* **HC down.** Materialize the normalized 8,192-element residual in
  FP32 instead of replaying normalization at collapse. Use that vector
  for the 260-row down/inject and 256-row final down projections.
  Leave the up projection and downstream activation quantizers alone.
* **GDN output.** Save the 4,096 gated, normalized values before
  Q8 conversion and project those directly through the Q8_0 output
  weights. Run separately and together with the GDN input change.

These diagnostics read original Q8_0 weights, one wave per output.
Each lane multiplies eight signed codes by FP32 inputs, accumulates
the partial dot with the block scale and uses the native wave sum.
This changes accumulation rounding too, especially for HC down where
the normal path splits the reduction. These scratch kernels isolate
numerical effects and are unsuitable for throughput measurements.

## Results

Each long trace has 704 positions. The free prefix is the number of
consecutive matching tokens from a separate M3 generation.

| Variant | Trace | Wrong winners | KL > .001 | Mean KL | p95 | Max KL | Free prefix |
|---|---|---:|---:|---:|---:|---:|---:|
| Native | Story | 14 | 226 | .004567 | .024818 | .220875 | 20 |
| Native | Source | 4 | 120 | .001632 | .006448 | .234305 | 367 |
| Native | Ledger | 4 | 92 | .005494 | .015935 | .330756 | 242 |
| GDN input | Story | 12 | 235 | .004789 | .023589 | .230354 | 20 |
| GDN input | Source | 2 | 130 | .001272 | .005793 | .124474 | 367 |
| GDN input | Ledger | 7 | 89 | .004796 | .017894 | .386842 | 242 |
| HC down | Story | 13 | 245 | .004914 | .027714 | .186707 | 20 |
| HC down | Source | 4 | 118 | .001715 | .005724 | .350150 | 164 |
| HC down | Ledger | 3 | 90 | .004605 | .018092 | .245307 | 242 |
| GDN output | Story | 14 | 241 | .005382 | .029590 | .191738 | 11 |
| GDN output | Source | 3 | 117 | .001219 | .004684 | .131612 | 367 |
| GDN output | Ledger | 4 | 88 | .005538 | .017502 | .426180 | 242 |
| GDN input + output | Story | 14 | 222 | .005238 | .022429 | .182191 | 20 |
| GDN input + output | Source | 2 | 122 | .001309 | .005445 | .136460 | 424 |
| GDN input + output | Ledger | 5 | 86 | .004836 | .012119 | .348503 | 242 |

GDN input reduced mean KL from .003898 to .003619. It repaired
seven winners but lost six others, and removed 57 threshold failures
while adding 73 (438 → 454). No long free prefix improved. The
eight-token prose probe lost a winner and matched only its first
five tokens freely. Reject the input change in isolation.

HC down reduced the wrong-winner count to 20 (ten fixed, eight
introduced). It cleared 57 KL failures but added 72, raising the
total to 453. Both eight-token probes kept all winners. On source
the unchanged count hides an earlier divergence: at step 164 the
reference preferred ID 2739 by .0893 logits, while the trial picked
1267 by .0517. Reject the change. Of the 438 native KL failures,
348 persisted in both separate input trials.

GDN output alone reduced source mean KL by 25%, but cut the story
prefix from 20 to 11 and increased total KL failures to 446. Reject.

Combining GDN input and output reduced total KL failures from 438
to 430 (75 cleared, 67 new) and wrong winners from 22 to 21 (six
recovered, five new). Mean KL fell from .003898 to .003794 and all
three p95 values improved. However, story mean KL rose 14.7%, source
added two threshold failures and ledger lost a net winner. Both short
probes matched 8/8 winners but still exceeded the limit on six prose
and three code rows. Of 438 original KL failures, 310 persisted in
all four trials. The 2,112 rows are repeated diagnostic fixtures;
the small net gains need independent confirmation.

## Frozen oracle decision

Run `gungnir-bench --mode m3 --model "$MODEL" --check-oracle "$ORACLE"`
on the original 300-token essay. Control and combined GDN both had
zero prompt top-k KL and zero maximum absolute difference. The control
matched 300/300 generated IDs. The combined trial matched only the
first 31, then diverged at token 32. The checker measures the common
prefix and does not compare later positions after divergence.

**Reject the combined change.** Keep the frozen oracle and production
arithmetic unchanged. The independent FP32 gate remains open.

## Expert selection on shared prefixes

Copy the eight expert IDs after each layer's FFN in the HIP graph,
then sort each set before comparing. Both instrumented builds repeated
their original essay oracle results. Through the 31 decode passes
with identical input IDs, 274 of 1,240 sets changed. The first pass
matched throughout. On the second pass layer 3 replaced expert 60
with 75. By the end of that pass 13 layers had selected different
sets, yet the two builds continued to choose the same output token.
On pass 31 (predicting token 32), nine layers differed, starting
at layer 21 where 50 replaced 209. These comparisons show where
membership differed, not which change caused the token flip. The
prompt and earlier decode passes also influence the recurrent state.

For forced replay, index by the actual batch position relative to
the first forced input, starting at one. Counting graph launches
would skip the first uncached tile and sparse ledger calls. Read
the sets after `decode_batch` on both paths. The instrumented story
and ledger reports matched the corresponding uninstrumented reports
byte for byte. These are the five new wrong winners against FP32:

| Trace | Step | FP32 winner margin | First differing layer | Different sets / 40 |
|---|---:|---:|---:|---:|
| Story | 213 | .17733 | 12 | 8 |
| Story | 374 | .19056 | 5 | 9 |
| Story | 395 | .08733 | 20 | 7 |
| Story | 666 | .00670 | 12 | 18 |
| Ledger | 401 | .23876 | 11 | 12 |

The two native builds selected different sets in 54 of 200 layers
on these rows. There is no common first layer. The margin is from
the independent FP32 logits; the sets compare production against
the combined trial. Neither set is known to be the reference choice.
