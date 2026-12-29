# Phase 39: open Qwen4 goals (GUNG-557)

Baseline `5f47d6d`, original Q4_K_XL, FP16 KV, gfx1151. Compare
Gungnir and Loom 0.3.0 on the same GPU. Separate forced replay, greedy
answer quality, fixed-length decode and first-text latency.

## GUNG-558: preserve normalized FFN inputs through HC mixing

[Phase 37](phase37.md) corrected the last rounding step before routing.
This scratch build instead saved the FP32 grouped normalization output
when combining the attention residual, before its BF16 conversion.
For prefill chunks up to 64 rows, mix those FP32 values with the
existing sigmoid gates and round the mixture to BF16 for all FFN
consumers. For 48–64 rows explicitly materialize the gate projection
from the same low-rank activations. The trial therefore also changes
the fused dispatch for source. No external activations enter inference.

Run `check-cached` against the frozen corrected FP32 traces. Each
column shows baseline → trial.

| Trace | Wrong winners | KL > .001 nat | Mean KL | p95 KL | Free prefix |
|---|---:|---:|---:|---:|---:|
| Story | 14 → 16 | 226 → 241 | .004567 → .004743 | .024818 → .024239 | 20 → 20 |
| Source | 4 → 2 | 120 → 127 | .001632 → .001421 | .006448 → .005563 | 367 → 443 |
| Ledger | 4 → 4 | 92 → 92 | .005494 → .005494 | .015935 → .015935 | 242 → 242 |

Maximum KL in nats changed from .220875 to .163934 on story,
.234305 to .214695 on source and stayed at .330756 on ledger.
Maximum absolute logit error changed from 4.837 to 5.953, 8.942
to 6.651 and 12.346 to 12.346 respectively. The historical CPU
traces remain a [separate comparison](phase36.md#independent-reference-checks).

The long ledger prompt bypassed the intervention and reproduced its
control byte for byte. Across story and source, 50 KL failures cleared
but 72 new ones appeared. Seven winners recovered and seven were lost.
The separate eight-step prose and code probes both kept 8/8 winners;
mean KL rose from .016780 to .027729 on prose and fell from .001372
to .001043 on code. **Rejected**: 460 rather than 438 exceedances
and the same 22 wrong winners across the 2,112 held-out predictions.

## GUNG-563: protocol fixed before generation

Use 32 new prompts, eight each for executable postfix arithmetic,
CSV tables, facts and multilingual instructions. One greedy response
per engine and prompt, thinking off, 256-token safety cap. Require a
natural stop; record truncation separately and count it as a failure.
Score without engine labels using the same deterministic C++ grader.
Trim surrounding whitespace. Execute only the restricted expression
language, never model-supplied host code. Require correct results at
all 121 integer pairs in [-5,5]². For the remaining items require the
specified text exactly after trimming and CRLF normalization.

Proposed screening margin: 10 percentage points. Require at least
28/32 correct and no domain below 6/8 for Gungnir. Bound the paired
loss probability (Loom correct, Gungnir wrong) with a one-sided 95%
exact binomial upper bound. Zero losses gives 1−0.05^(1/32) = 8.94%;
one or more fails this screen. This is a conservative bound on the
net deficit under independent sampling. These hand-picked items share
formats, so the bound is illustrative. A pass covers this panel only.
General answer quality, including open-ended prose and real code,
requires a larger independently sampled evaluation.

Build `gungnir-quality` explicitly. With no arguments it emits prompts
in order, one per line. Send each as a single user message with
`temperature: 0`, `max_tokens: 256`, `stream: false` and
`chat_template_kwargs.enable_thinking: false`. Save the responses as
1.json through 32.json in a separate directory per engine. From each:

```sh
for i in {1..32}; do
  jq -ej '.choices[0] | .finish_reason, "\u0000", .message.content, "\u0000"' "$i.json" || exit 1
done | "$BUILD/gungnir-quality" --score
```

The three output columns are item number, finish reason and pass bit.
The program rejects malformed or incomplete batches. A postfix answer
with a stack underflow, extra operands or intermediate magnitude above
one million fails. No shell or external compiler runs model output.

### Results

Both engines scored **29/32** with 32 natural stops each. Both passed
8/8 postfix, 8/8 CSV, 8/8 facts and 5/8 multilingual instructions.
There were no discordant pass bits. Both returned additional formatting
and commentary for Tokyo (29), Hindi addition (30) and Arabic
multiplication (31). The requested bare answers were `東京`, `26`
and `54`. Gungnir's Hindi answer included the correct arithmetic but
extra text. Loom also included a contradictory number in words.
Both used Arabic-Indic numerals in their final Arabic answers.

The zero-loss bound and overall score passed, but multilingual
performance missed the predeclared 6/8 minimum. Keep the quality
goal open. Do not relax the grader after observing the answers.

## GUNG-562: four streams

Repeat the [Phase 36 changing-prompt benchmark](phase36.md#concurrent-serving)
with depth-three MTP, four slots and predictors, 65,536 draft rows,
1,024 context per slot and no prefix reuse. Two fresh Gungnir servers
produced four valid windows at 208.89, 223.73, 221.09 and 221.74 tok/s.
Reaching 230 tok/s requires a 5.1% gain over the 218.86 mean. All 16 streams
delivered 400 tokens. Server first-token times were 89.7–260.0 ms,
individual first-to-last rates 51.17–57.26 tok/s, and 2,461 of 3,965
proposals were accepted. Device-wide sampled VRAM plus GTT peaked at
25.26 GiB on the second server. The aggregate uses only the common
overlap, so adding individual rates measures something different.

After integrating the batch checkpoint code, repeat with caching off.
The client now records first nonempty content and individual rates.
The two windows yielded 218.70 and 225.14 tok/s (mean 221.92),
92.60–263.20 ms to first content and 54.00–56.82 tok/s per stream.
All eight responses contained 400 events and 400 output tokens.
Both windows are below target; this is a repeatability check, with
different timestamps in the prompts. The integrated build passed
43/43 CTests and matched 300/300 frozen oracle IDs with zero top-k
KL and maximum error.

In a separate HIP build put an AMD compiler scheduling barrier
between the unrolled adjacent Q4_K gate and up projections. Test
whether limiting the overlap of live temporaries helps width eight.
The frozen oracle passed and every token and commit count in
`gungnir-verify-width "$MODEL" 12 --tokens` matched across ABBA.
Exclude repetition zero and average two warm runs per process.
At width eight each run committed 85 tokens in 12 cycles. Leg means
were 26.159, 26.152, 26.165 and 26.210 ms/cycle. The 0.10% reduction
is smaller than the control spread. Discard the barrier. These fixed
prompts and short native cycles do not measure HTTP concurrency.

## GUNG-559 and GUNG-560: coding and tables

Repeat the [50-prompt HTTP panel](phase36.md) after the Hindi fix,
512 generated tokens per request and a separate essay warmup. Keep
Gungnir's 4,096-token context and DFlash2 defaults; Loom 0.3.0 uses
the full automatic preset and its larger context. Both use the same
weights and greedy decoding with thinking disabled. The first Loom
launch failed the memory admission check while previous allocations
were still visible. Its default 27 GiB budget also failed a separate
quality smoke request. Use the Phase 36 setting of 29,184 MiB with
the original memory guards. Exclude failed launches.

In the Loom → Gungnir pair all 50 prompt lengths matched, including
87 for Hindi. Internal Loom IDs remain unobserved. Each rate pools
511 commitments per request over the summed first-content-to-end
windows. The five code responses required 839 passes in each Gungnir
run; tables needed 472. Across both runs code accepted 3,432/5,151
proposals, tables 4,166/5,038. Verification accounted for 36.03 of
41.53 seconds of code drafting plus verification and 24.24 of 28.37
seconds for tables. These are instrumented stage timings, not GPU
kernel durations.

Successful run order was Gungnir, Loom, Gungnir, Loom with other
experiments between runs. All 200 requests reached 512 tokens and
reported matching prompt lengths across engines. Two runs per engine:

| Workload | Gungnir runs | Loom runs | Pooled Gungnir / Loom (tok/s) | Difference |
|---|---:|---:|---:|---:|
| Whole panel | 104.69, 107.54 | 105.72, 106.34 | 106.10 / 106.03 | +0.06% |
| Code | 121.12, 124.17 | 133.98, 134.46 | 122.62 / 134.22 | −8.64% |
| Tables | 177.26, 181.40 | 204.53, 204.28 | 179.31 / 204.41 | −12.28% |
| Structured records | 152.81, 156.06 | 164.89, 165.23 | 154.42 / 165.06 | −6.45% |

The aggregate difference is smaller than the run variation. Code
and tables trailed on both comparisons, even with high acceptance on
tables. These fixed-length samples cannot establish answer quality.

### Width-eight target head

Collect `FETCH_SIZE` with `rocprofv3` on the first table prompt
(line 7), `gungnir-bench --max-tokens 512 --warmup 0 --reps 1
--spec-stats` with DFlash2. Across the process, 88,896 dispatches
reported 291.41 GB (KiB × 1,024), including startup and prefill.
The 30 dense Q6_K WMMA target passes accounted for 8.92 GB, about
297 MB each. Routed Q4_K and Q5_K gate/up accounted for 69.78 GB.
Profiling overhead changed the time-based handoff: only 48 of 114
cycles used DFlash2, including all 30 seven-proposal cycles. Do not
use profiled speed or the width mix as a normal HTTP measurement.

Keep the three-bit bank for assisted proposal ranking and narrow
verification. Try adding the [existing four-bit screen](../22-23-fusion/phase23-493.md)
for eight-row greedy target verification. This costs about 229 MiB
and leaves dense logit export unchanged. The original Q6_K head
rescores surviving rows. The candidate matched the frozen 300 IDs
with zero top-k KL and maximum error.

Native `generate_m4` at depth seven, draft vocabulary 65,536,
4,096 context, 512 outputs ignoring EOS. Alternate code and tables
in Phase 36 file order in each fresh process. No separate warmup.
Compare all 5,120 output IDs per leg with A1. All matched.

| Native tok/s | A1 | B1 | B2 | A2 | Change |
|---|---:|---:|---:|---:|---:|
| Code | 126.69 | 127.70 | 127.46 | 126.95 | +0.60% |
| Tables | 182.13 | 184.35 | 184.02 | 181.72 | +1.24% |

All legs used 182 and 300 full-width passes respectively. This trial
includes model generation only.

Repeat with [six new HTTP prompts](../../benchmarks/prompts/phase39-prompts.txt), alternating
code and tables. Use a fresh server per leg, one warmup and 512 tokens
per response. The integrated candidate adds the second bank only if
it fits the configured cap and reserve. Reported allocation increased
from 24.65 to 24.87 GiB. All 24 requests completed. The candidate
passed 43/43 CTests and the 300-token oracle with zero top-k KL and
maximum error.

| HTTP tok/s | A1 | B1 | B2 | A2 | Pooled change |
|---|---:|---:|---:|---:|---:|
| Code | 137.51 | 141.88 | 141.34 | 141.70 | +1.46% |
| Tables | 210.71 | 216.49 | 216.09 | 213.51 | +1.98% |
| Combined | 166.42 | 171.42 | 170.90 | 170.35 | +1.66% |

Both table legs beat both controls. The coding ranges overlap,
and the slower first control accounts for much of the pooled gain.
The new prompts have no corresponding Loom measurements.

Finally repeat the 50-prompt panel in ABBA order with fresh servers.
All 200 responses reached 512 tokens.

| HTTP tok/s | A1 | B1 | B2 | A2 | Pooled A → B | Change |
|---|---:|---:|---:|---:|---:|---:|
| Whole panel | 107.97 | 108.19 | 108.33 | 108.04 | 108.01 → 108.26 | +0.24% |
| Code | 126.57 | 127.32 | 127.32 | 126.57 | 126.57 → 127.32 | +0.60% |
| Tables | 181.84 | 184.04 | 184.44 | 181.79 | 181.82 → 184.24 | +1.33% |
| Structured records | 156.57 | 157.39 | 158.20 | 156.97 | 156.77 → 157.80 | +0.66% |

Keep the automatic screen. Both candidate runs beat both controls
on each row above. Explanations dipped 0.29% (107.99 → 107.68);
other categories changed by −0.01% to +0.38%. These small differences
come from two runs per arm. The earlier Loom measurements were outside
this ABBA sequence. Neither the code nor table rate reached those
earlier Loom rates, and the faster controls preclude attributing the
entire change since the paired comparison to the screen.

## GUNG-561: shorter prefixes on the batch path

The batch scheduler already runs 256-token chunks. Changing the
single-slot chunk size would change the numerical control. Use the
existing batch schedule and one checkpoint for slot zero. Other slots
run normally. Only a full, non-final chunk can trigger a save; such
chunks run alone because the scheduler packs spans of at most 64 rows.
Save the latest eligible boundary through 4,096 positions. Compare
the complete saved ID vector before restoration. A hit reinstates
both the engine cursor and slot history. A longer prompt can advance
the checkpoint. On cancellation a shared flag prevents later reuse
without retaining a finished request or accessing HIP from a worker.

```sh
scripts/run_build.sh -- cmake --build build --target gungnir-prefix-cost gungnir-serve gungnir-concurrent
scripts/run_gpu.sh -- build/gungnir-prefix-cost "$MODEL" --check
scripts/run_gpu.sh --bench -- build/gungnir-serve --model "$MODEL" --mode m4 \
  --draft-vocab 65536 --depth 3 --ctx 8448 --parallel 2 --prefix-cache --port 18476
```

From a second terminal run `build/gungnir-concurrent local 4 --batch-prefix`
and `build/gungnir-concurrent local 2 --prefix`. Both use a public
fixture key on an isolated server. Real clients must use private
session keys as described in [Phase 38](phase38.md). The shorter
workload uses 75 inventory records. Each measured group compares four
32-token responses in bypass, hit, hit, bypass order. The native check
uses the four Phase 37 conversations, compares the seed, then checks
four full next-token distributions and their greedy IDs at each turn.

All 24 turns matched, including the edit control. Of these, 15
restored a checkpoint (1 short, 5 medium, 5 long and 4 edited);
the other 9 correctly recomputed the whole prompt. All 96 compared
rows were finite and equal. The CPU scheduler test also exercises
an exact chunk multiple, an unkeyed bypass, a session switch, an edit,
callback cancellation, checkpoint advancement and the 4,096 limit.

A diagnostic build also copied the full final prefill row immediately
after selecting the seed, before decode overwrote the buffer. All 24
cold/keyed pairs were finite and equal across the vocabulary. Together
with the 96 decode comparisons this covers 120 rows. The diagnostic
copy is excluded from production and timing runs.

### Streaming results

Two-slot MTP, one active client. A is bypass, B is hit, both on
the same warm server. Each ABBA group produced the same 32-token
content across all four requests. Exclude the priming group.

| Input | Restored | Groups | First text A → B, median ms | Reduction | Total A → B, median ms |
|---:|---:|---:|---:|---:|---:|
| 982 | 768 | 4 | 586.8 → 152.2 | 74.1% | 874.2 → 437.4 |
| 5,138 | 4,096 | 2 | 3,110.3 → 694.8 | 77.7% | 3,438.7 → 992.4 |

Short first-text ranges were 571–590 ms and 145–154 ms. The first
keyed short request took 572 ms to first text. The long priming
request reused 768 rows from the shorter fixture before advancing
to 4,096. Startup reported 24.65 GiB allocated including about
165 MiB for the checkpoint. The batched path has higher uncached
latency than [single-slot DFlash2](phase38.md). These gains apply
to hits within the batch configuration. A busy slot zero can leave
a follow-up on a different slot, where it gets no reuse.

In a separate non-streaming control, prepend `New: ` to the system
message twice, keeping the session key fixed. For 985, 986 and 988
input tokens, bypass took 838, 820 and 866 ms total. The corresponding
keyed misses took 816, 811 and 861 ms, and subsequent 768-token hits
took 392, 390 and 420 ms. Each triplet returned identical choices.
The small sample shows no clear cold penalty; it cannot resolve the
cost of the checkpoint copy in isolation.

On a fresh two-slot server, prime the 985-token request, then occupy
slot zero with an unkeyed request for up to 512 tokens. The concurrent
keyed request reported no reuse. After the other request finished,
the next keyed request reused 768 tokens. All three 32-token choices
matched, so the bypass preserved the original checkpoint.
