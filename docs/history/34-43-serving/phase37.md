# Phase 37: Qwen4 tokenizer, expert routing and repeated prefill

Starting point `d42d1a3`, original Qwen4-35B-A3B-UD-Q4_K_XL shards,
FP16 KV, gfx1151. The three experiments use different inputs and
measurements. Only the tokenizer change affects production inference.

## Embedded tokenizer

`tokenizer.ggml.pre=qwen4` selects the author's byte-level BPE split
expression. It groups Unicode marks with letters and excludes them from
the punctuation run. Other and missing pre-tokenizer tags keep the
previous rule. Explicit tokenizer files and chat framing are unchanged.
The synthetic GGUF test makes a BPE merge across `e` and U+0301 possible,
checks both split behaviors next to punctuation and preserves the literal
special-token and history tests.

Use the [two pinned tokenizer files](phase34-554.md#reproduce) and the
[Phase 36 panel](../../benchmarks/prompts/phase36-prompts.txt):

```sh
build/gungnir-gguf-toks-test "$MODEL" "$AUTHOR_JSON" docs/benchmarks/prompts/phase36-prompts.txt
build/gungnir-gguf-toks-test "$MODEL" "$CARD_JSON" docs/benchmarks/prompts/phase36-prompts.txt
```

Both paths use `toks` and the same model's chat renderer. This compares
tokenizer configurations, without testing an independent implementation
of the tokenizer or exposing Loom's internal IDs. Both comparisons
passed all 50 raw and chat ID checks, including byte-exact raw decoding.
The integrated build passed 43/43 CTests and the frozen 300-token
oracle with zero top-k KL and maximum error. The [original
audit](../optimization-history.md) isolated the only changed panel input:
line 44, Hindi, fell from 91 to 64 raw IDs and 114 to 87 with chat
framing. Decoded text stayed identical. Earlier HTTP timings remain
measurements of the old inputs.

Replay that one line via the [fixed-work client](phase36.md) twice
on the updated single-slot server. Both reported 87 prompt tokens and
512 generated tokens, at 86.16 and 89.69 decode tok/s. This confirms
the serving path uses the corrected tokenizer. The input IDs changed;
these samples cannot establish a speedup against the old run.

## First divergent expert set

Repeat the [Phase 24 probes](../24-26-accuracy/phase24-509.md) at code layer 1, position
7 and prose layer 8, position 0 (zero-based). Capture step-zero
activations with the [corrected FP32 backend](../11-13-verification/phase13-quality.md).
Both eight-step ID and full-logit files reproduced their frozen
controls byte for byte. Start native M3 from a reset state, prefill
all 15 code or five prose IDs and evaluate the last prompt row.

In a diagnostic build, replace one tensor across **all prompt rows**
at the indicated boundary and continue with native arithmetic.
“Entry” supplies the preceding layer's external `l_last` before
any PLE work and recomputes the input normalization. The tested
GDN layer starts with empty recurrent and convolution histories.
Preceding layers' stored histories are left alone. For a replacement
`hc_combine`, recompute FFN normalization. The two `hc_mixed`
substitutions and `hc_norm` use round-to-nearest-even BF16 as
required by their consumers. No external expert IDs are supplied.

Margins are native router scores for the reference's eighth minus
ninth expert (118−200 for code, 100−167 for prose), in logits.
Check top-eight membership separately: every negative margin below
lost one reference expert; positive margins matched all eight.
KL is over all 248,320 **final** logits against FP32, in nats.

| External substitution | Code margin | Code KL | Prose margin | Prose KL |
|---|---:|---:|---:|---:|
| None | −.000291 | .000116 | −.000204 | .008217 |
| Previous layer pre-FFN residual | −.000301 | .000215 | +.001664 | .002552 |
| Previous layer FFN output | +.001380 | .000019 | +.000136 | .007130 |
| Both previous substitutions | +.000240 | .000269 | +.000263 | .002602 |
| Entry | −.000332 | .000167 | +.000849 | .004886 |
| Entry + GDN input `hc_mixed` | +.000623 | .000148 | +.001044 | .004202 |
| Entry + `linear_attn_out` | +.000864 | .000446 | +.000775 | .002302 |
| Entry + pre-FFN `hc_combine` | +.000631 | .000230 | +.001256 | .002908 |
| Entry + FFN `hc_norm` | +.000631 | .000259 | +.001256 | .000266 |
| Entry + FFN `hc_mixed` | −.000009 | .000286 | +.001863 | .003892 |

The preceding FFN output alone recovered membership in both cases.
The incoming residual alone recovered prose, while code required
another change. In code even the externally computed mixed activation
rounded to BF16 inverted the FP32 margin of +.000605. Substituting
the earlier GDN input instead restored membership. Improving a local
decision can still increase final KL: on prose, substituting either
pre-FFN residual or normalized input gave the same margin but left
different residuals for downstream layers. All ten runs per prompt
predicted the same first token (328 for code, 11751 for prose).
These two rows cannot justify changing inference arithmetic.

The integrated engine also repeated `check-cached` on the three
[held-out FP32 traces](../11-13-verification/phase13-quality.md). After removing the two
new reporting fields, every row and summary matched Phase 36 byte
for byte. All three still fail the external gate: 438 of 2,112 rows
exceed 0.001 nat and 22 disagree on the winner. These replays use
fixed IDs and bypass text tokenization.

### Native precision experiment: rejected

In a separate scratch build, recompute the four-stream HC mixture
before its final BF16 store on the short unfused prefill path (under
48 rows). Add `W × (mixed_fp32 − mixed_bf16)` to the native router
logits before top-eight selection using the same packed router
weights and a wave reduction. Keep the rounded input for expert
projections. This uses no external values. Earlier BF16 operations
and native accumulation error remain. Among the three held-out
prompts only story uses this path (20 rows; source has 48, ledger
2,495).

| Cached FP32 replay | Mean KL, original → trial | p95, original → trial | Above .001 | Matched winners |
|---|---:|---:|---:|---:|
| Prose | .016780 → .037740 | .084826 → .250250 | 7 → 7 | 8 → 8 |
| Code | .001372 → .000963 | .004664 → .001957 | 3 → 3 | 8 → 8 |
| Story | .004567 → .004812 | .024818 → .028819 | 226 → 254 | 690 → 689 |

On story the intervention repaired 17 KL failures and introduced
45. Six misses became correct and seven correct decisions became
misses. The free greedy prefix stayed at 20. The candidate failed
the held-out mean, p95 and winner requirements; discard it without
timing. Correcting only the last rounding step is insufficient.

## Repeated conversation history

```sh
scripts/run_build.sh -- cmake --build build --target gungnir-prefix-cost
scripts/run_gpu.sh --bench -- build/gungnir-prefix-cost "$MODEL"
```

The manual C++ benchmark uses the Qwen4 batch API, two slots with
only slot zero active, MTP enabled, a 65,536-row draft vocabulary,
4,096 context and 256-token prefill chunks. Each conversation has six
user questions and scripted assistant history about an inventory. In
the edit control the system message changes at turn four. Each workload
gets a warmup conversation and two measured repeats. Check every
prefill seed against warmup.

At each turn compare the rendered token IDs with the prior prompt.
Restrict reuse to whole 256-token chunks that were non-final in both
requests. Reset the slot and actually run **all** chunks. Synchronous
`batch_prefill` calls give elapsed time to the last reusable boundary
and to the seed. The timer excludes reset, tokenization, HTTP, queueing
and generation. `prefix_ms` measures potentially avoidable prefill
before checkpoint overhead. No state is reused across requests.

All 48 measured seeds matched warmup. Totals below are means per
six-turn conversation, including the first request. Percentages use
the sum of prefix times divided by the sum of full times.

| Records | Turns with a reusable chunk | Reusable / total tokens | Full ms | Prefix ms | Share |
|---|---:|---:|---:|---:|---:|
| 6 | 1/6 | 256 / 1,378 | 979 | 147 | 15.0% |
| 48 | 5/6 | 4,352 / 6,082 | 3,745 | 2,505 | 66.9% |
| 48, edited | 4/6 | 3,584 / 6,088 | 3,744 | 2,061 | 55.1% |
| 160 | 5/6 | 15,360 / 19,054 | 11,369 | 8,938 | 78.6% |

On the edit turn just 16 IDs matched, so no full chunk survived.
The long case repeated the same 3,072-token prefix on five requests.
These are synthetic inventory sessions with stable instructions.
Arbitrary edits, tool histories, changing templates and concurrent
admission can reduce reuse or change chunk boundaries.

### Copy and memory budget

A separate HIP microbenchmark copied a representative checkpoint
to a second device buffer and back. Each direction used 48 sequential
`hipMemcpyAsync` calls on one stream followed by synchronization.
Use the 30 FP32 GDN states and convolution histories, PLE history and
MTP hidden state (63.125 MiB combined), then 11 sets of FP16 K, V,
index keys and pooled index keys (1,024 + 1,024 + 256 + 64 bytes per
position per set). This models ten attention layers and one predictor
at a completed prefill boundary. The measured numbers below exclude
engine activity, token history, metadata, allocation and dispatch
decisions. Two warmups, then 21 round trips.

| Positions | One copy, MiB | Round trip min / median / max ms |
|---:|---:|---:|
| 256 | 69.48 | 1.554 / 1.564 / 1.584 |
| 768 | 82.20 | 1.799 / 1.809 / 1.884 |
| 1,024 | 88.56 | 1.912 / 1.920 / 1.936 |
| 3,072 | 139.44 | 2.827 / 2.839 / 2.855 |

For the longest conversation, charging a full round trip on each
of five hits costs about 14 ms against 8,938 ms of repeated prefill.
That margin justifies prototyping a **single session-local prefill
checkpoint**. It is not an observed serving speedup. A prototype
needs exact token and chunk matching, a separate memory budget above
the reserve, invalidation on edits or cancellation, and cold vs
restored logits and continuation checks. Never share state between
unrelated requests. This estimate excludes DFlash2 and active decode
rollback state.
