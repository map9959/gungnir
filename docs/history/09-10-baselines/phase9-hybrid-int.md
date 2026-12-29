# Qwen4 DFlash2 with adaptive MTP fallback

Select the Q8_0 drafter explicitly on a single Qwen4 M4 stream:

```sh
scripts/run_gpu.sh -- build/gungnir-bench --model "$MODEL" --mode m4 \
  --dflash2 "$DRAFT" --depth 7 --draft-vocab 65536 --spec-stats \
  --prompt 'List the integers from 1 to 500 in order, separated by commas.'
```

`--dflash2` requires depth 4–7, a 248320-row Q6_K, Q8_0 or MQ4 target
head, and the target's blk.40 predictor. The engine rejects parallel
configuration. Without the drafter, depths 0–3 retain the existing AR and
adaptive MTP behavior. The batched MTP API still uses up to four rows per
predictor. No server option is added.

The drafter always proposes seven tokens from an anchor and seven masks.
The target verifies only the requested prefix, shortened for output and
context limits. Verification uses the full target vocabulary. `--draft-vocab`
controls MTP only, including its contextual 16384-row Q6_K mode. The
per-depth statistics count verified draft positions, so shortened DFlash2
cycles can appear at depths below four. `above_prefix` excludes DFlash2.

After at least four block cycles, fewer than two accepted drafts per cycle
on average switches the rest of the request to adaptive MTP. At 8192
committed input positions the next cycle also uses MTP; prompts already
that long start with MTP. The switch needs no replay: the predictor receives
only committed token/hidden pairs, including the pair across block boundaries.

## Width and rollback

* With a drafter, the decode allocation covers eight rows, including HC,
  attention normalization and split workspace, expert intermediates, trunk
  states, logits, positions and output IDs. Prefill scratch still uses the
  configured block size (default 4096, minimum allocation 64). The feature
  bank holds five 2048-channel taps per prefill row. The separate draft KV
  ring holds the latest 2048 committed positions per layer.
* Widths 5–8 use the independent-row dense attention launch with shared
  sequence KV and distinct causal endpoints. A span ending above 2051
  positions uses QSA. It can complete two four-token pools. Earlier rows
  through position 2050 select every causal key. Rejection clamps the pool
  count to the committed prefix; subsequent stores replace stale KV.
* Seven post-row snapshots cover GDN recurrence, convolution and PLE. On
  rejection after `a` accepted drafts, snapshot `a` includes the anchor and
  those drafts. Full acceptance retains the final live state. Only committed
  features enter the draft ring. The tests compare all seven GDN snapshots
  with CPU recurrence and replay the eighth PLE row from snapshot six.

## Validation

Release, gfx1151, ROCm Clang 22.0.0, Qwen4-35B-A3B-UD-Q4_K_XL,
original weights, FP16 KV. Hybrid `f615134` is based on `cba450c`.
The validation build also took the attention implementation and test from
`5250f55` separately. Prompt KLD and maximum absolute logit difference
refer to the final prompt position; greedy agreement covers generated IDs.

All 35 tests passed. Default M4 depth three with a 65536-row draft prefix
matched the frozen 2048-token prompt oracle (64/64). The `--mtp --four`
test passed isolated parity, four predictors with 16 verification rows,
and mixed requests with two rejected spans. Its separate comparison of
chunked request A with contiguous M3 reported 0/9; the contiguous prefill
seed check passed, as did the isolated versus batched comparison (KLD 0).

Against baseline M3 oracles, DFlash2 depth seven with the same MTP prefix
matched 96/96 tokens on each case below. Depths four, five and six also
matched 96/96 on numbers. All these prompt KLDs and maximum differences
were zero.

| Case | Prompt tokens | Input |
|---|---:|---|
| Numbers | 30 | List the integers from 1 to 500 in order, separated by commas. |
| Prose | 23 | Explain GPU megakernels in two concise sentences. |
| Tool | 34 | Call get_weather for Paris, France, using Celsius. Return only a JSON tool call with name and arguments. |
| Boundary | 2048 | Continue the list of integers. (`--prompt-tokens 2048`) |

The prose run accepted 12 of 49 proposals over seven depth-seven cycles.
It then completed 41 MTP cycles at depths one through three. The tool run
accepted 60 proposals in 28 full-width cycles before the shortened tail.
The benchmark reported 25.123 GiB allocated with DFlash2.

With `5250f55`, depth seven and `--draft-vocab 16384`, the prompt “Write
a detailed 300-word essay about the history of the printing press.” matched
the M3 oracle for all 300 tokens (29 prompt tokens, KLD and max error zero).

## Numbers benchmark

Warm ABBA under `--bench`, same integrated binary with `5250f55`, 30 prompt
tokens, `--draft-vocab 65536 --max-tokens 256 --warmup 1 --reps 1
--spec-stats` per invocation. Both modes first matched the 96-token numbers
oracle. Values are medians [min, max] over two samples per mode.

| Mode | Decode tok/s | TTFT ms | Total ms | Cycles | Accepted |
|---|---:|---:|---:|---:|---:|
| A: adaptive MTP, depth 3 | 102.845 [102.780, 102.910] | 76.42 [75.69, 77.16] | 2555.89 [2555.05, 2556.72] | 66 | 189/193 |
| B: DFlash2, depth 7 | 154.587 [154.350, 154.823] | 77.79 [76.69, 78.88] | 1727.35 [1723.73, 1730.97] | 33 | 222/225 |

This predictable sequence gained 50.3% in decode throughput and used
0.817 GiB more GPU memory. The result does not establish a speedup for
low-acceptance prompts. DFlash2 remains opt-in.

## Repeat with final cache synchronization

With `663f4ce` and the draft transition fix from `d50ee95`, the timer waits
for pending GPU updates before returning. All 35 CTests passed. The four
96-token DFlash2 checks above and both 96-token MTP controls (numbers,
prose) passed with zero prompt KLD and maximum logit difference.
Follow-up checks covered the full timed lengths: both modes matched
`7e9c8c1` M3 for 256/256 tokens on each prompt (1,024/1,024 total), with
zero prompt KLD and maximum logit difference in all four checks.

Use the same original-weight ABBA protocol with `--warmup 1 --reps 2`,
without `--spec-stats`. Both prompts generated 256 tokens in every timed
run. Rates are means of the two process medians [min, max over four
samples]; times include prefill.

| Prompt | MTP tok/s | DFlash2 tok/s | Change | Total ms, MTP → hybrid | Acceptance, MTP → hybrid |
|---|---:|---:|---:|---:|---:|
| Numbers | 100.21 [92.42, 103.07] | 152.13 [147.40, 154.44] | +51.8% | 2,630 → 1,755 | 97.93% → 98.67% |
| Prose | 69.25 [68.26, 70.18] | 67.83 [67.26, 68.22] | −2.1% | 3,758 → 3,834 | 61.51% → 54.81% |

The counting result is specific to a highly predictable continuation.
Even with automatic fallback, starting with the wider draft cost time
on prose.
