# Phase 10.14: Loom on the Phase 9 machine (GUNG-295)

## Local results

The shipped preset did not fit the memory budget. With **modified
presets**, Loom delivered 97.94 / 101.35 / 92.08 tok/s on short / 2K /
32K decode and 215.09 tok/s in four-stream overlap. For comparison, the
[Phase 9 original-weight release](phase9.md#release-http-comparison) on
this machine recorded 60.92 / 51.49 / 52.43 and 118.02 respectively.
These were separate sessions, with different chat templates, cache
histories and speculative decoding policies. Measured Loom PPT settled
near 85 W. These figures cannot establish a matched-power speedup.

The table uses the largest tested prefill size that completed three
valid repetitions per single-stream row. **Decode** excludes TTFT;
**full** includes it. **Prefill** measures prompt tokens divided by
time to first text (TTFT), using separate nonce-prefixed requests.
Rates show min / median / max; latency columns show medians. Reads
include each row's warm-up. Peak is sampled system VRAM + GTT.

| Workload | Prefill capacity | Input → output | Timed tok/s | TTFT (s) | Full (s) | Reads (MiB) | Peak (GiB) |
|---|---:|---|---:|---:|---:|---:|---:|
| Short decode | 2,048 | 40 → 300 | 95.72 / 97.94 / 97.98 | 0.072 | 3.125 | 42.0 | 28.72 |
| 2K decode | 2,048 | 2,199, 2,226, 2,016, 2,151 → 256 each | 98.95 / 101.35 / 101.36 | 0.709 | 3.201 | 454.6 | 29.10 |
| 32K decode | 1,024 | 33,400 → 128 | 86.67 / 92.08 / 92.18 | 10.604 | 11.983 | 37.6 | 29.24 |
| pf1k | 2,048 | 1,139 → 4 | 3,242.9 / 3,284.3 / 3,285.0 | 0.347 | — | 3.5 | 29.10 |
| pf2k | 2,048 | 2,216 → 4 | 3,118.6 / 3,121.4 / 3,125.5 | 0.710 | — | 1.6 | 29.10 |
| pf8k | 2,048 | 8,192 → 4 | 3,452.5 / 3,452.6 / 3,461.1 | 2.373 | — | 276.1 | 29.22 |
| pf16k | 2,048 | 16,626 → 4 | 3,372.8 / 3,381.3 / 3,388.2 | 4.917 | — | 255.2 | 29.41 |
| pf32k | 1,024 | 33,420 → 4 | 3,073.6 / 3,076.7 / 3,077.6 | 10.862 | — | 1,269.1 | 29.24 |

Full-request median output rates were 96.00, 79.98 and 10.68 tok/s.
The 2K decode rate takes the median of four samples per repetition.
Short and 2K had no cache hits. At 32K, the first decode had zero
cached tokens and 10.887 s TTFT; the next two reused 1,024 each.
The full 33,528 positions fit the 33,792 context. Each prefill row
reported 12 decode tokens beyond the first tokens across four requests
(one warm-up plus three timed), consistent with four outputs each.

Both sessions used the [control command](#control-256-token-prefill-one-stream)
with `--memory_bytes=29184mib` (28.5 GiB), a separate 32,000,000,000-byte
total-memory stop threshold and the indicated `prefill_capacity`.
The first ran short, 2K, then pf1k through pf16k. The second ran pf32k
then 32K decode with `--weight_slab_bytes=64mib --state_slab_bytes=16mib`.
Server RSS peaked at 577 and 570 MiB respectively. Row median PPT ranged
from 84.99 to 85.18 W. Including p4 warm-ups, accepted / proposed drafts
were 948/1,860 (short), 2,259/3,714 (2K) and 654/1,266 (32K).

**Why the smaller 32K setting:** at 2,048 prefill the first server
returned an empty stream for pf32k, then HTTP 503 for decode. A fresh
server with smaller slabs completed the pf32k warm-up (11.052 s) but
rejected the next request for insufficient capacity. One uncached
decode completed at **84.50 tok/s** (9.811 s TTFT, 33,400 → 128,
peak 29.66 GiB). The client excluded both repeats because they reused
32,768 tokens. The 1,024 setting above completed both rows. Launches
that encountered high initial allocation stopped before loading.

## Inputs and storage

The [pinned Loom package](https://huggingface.co/loom-fun/Qwen4-35B-A3B-UD-Q4_K_XL-loom/tree/da3648458a5fd85b7e354a98f38bb69aec30bc90)
uses Unsloth `400b9113` and DFlash2 `fa5e3c75`. I fetched its program tree,
configuration, tokenizer and lock directly at that revision. The isolated
user environment used the Linux x86-64 PyPI wheel for `hrx-loom==0.3.0`
(SHA-256 `6252bb0df262351175bdb2c4aaca22ffa63d80d791659aa4d2fa5c92a0af426f`).
`loom-serve` reports `e2c41a720363911c04606ce0f4417e2d55630352`.

The data volume started with 86 GiB free. A second copy of the two GGUF
shards alone would cost 33.75 GiB. Links reused both shards, the DFlash2
draft and the vision projector. Only the separate 1.87 GiB Q8_0 MTP
checkpoint needed downloading. The runtime accepts GGUF directly, so the
disk budget included no converted checkpoint or duplicate hub cache. I
allowed 1 GiB for the wheel, installation, source and cache, 2 GiB for
download staging and 16 GiB for compiler scratch and logs on the data
volume, leaving over 65 GiB free even with all allowances in use. The
installation and model directory used 2.1 GiB before startup (84 GiB
free). All six assets passed SHA-256 verification against `model.json.lock`;
the 165 program files matched the pinned Git blob IDs.

## Comparison protocol

Use the [Phase 9 HTTP workloads](../../architecture/continuous-batching.md#loom-p4-and-c4-decode-workloads)
and the same release `gungnir-concurrent` executable (SHA-256
`adfbbde837823c066cfbdcacb0777cbc49d191568de405803290e83eb4dfc412`).
The prompt list matched the documented SHA-256. The client sends model
`qwen`, greedy sampling and thinking disabled. The endpoint is loopback
only. I used `scripts/run_gpu.sh --wait 7200 --bench` on the same
Ryzen AI Max+ 395 / Radeon 8060S machine with the existing nominal 100 W
profile, 32 GiB GPU cap and 2 GiB reserve. **Measured PPT was about 85 W**
on sustained single-stream rows (amdgpu `power1_average`, 0.2 s sampling;
256-token control session maximum 106.74 W). The wrapper serializes
work and does not set the power limit. I could not confirm a sustained
100 W limit. The [public results](phase10.md#public-comparison-gung-281)
use a different machine and 123 W.

## Stock preset and short-context capacity check

**No stock rate.** With only the model ID changed to `qwen`, the shipped
`vision-mtp-32k` preset (16,384 prefill, 32,768 context) failed registration:
parameters plus invocation working set exceeded the 28 GiB elastic budget.
The stock context is also too short for the entire p4 32K request. The
default 1M fixed pool exceeds the machine budget per the model card; I
did not attempt it. The following check uses a separate 28 GiB pool.

I tested one row, 4,096 context, one checkpoint, one continuation
epoch and 1,024 max output with the same hybrid drafter and launch flags
as below. Both 4,096 and 3,072 prefill failed the same memory check.
At 2,560, registration succeeded but the first request failed with
insufficient completion capacity. At **2,048 prefill**, the largest
tested capacity that passed, the same three-repetition client produced
the following results, in order:

| Row | Timed tok/s (min / median / max) | TTFT (s) | Full (s) | Reads (MiB) | Peak (GiB) |
|---|---:|---:|---:|---:|---:|
| Short decode | 96.25 / 97.84 / 98.21 | 0.072 | 3.128 | 42.3 | 28.72 |
| 2K decode | 98.83 / 101.40 / 101.52 | 0.707 | 3.198 | 356.5 | 29.10 |
| pf2k | 3,113.3 / 3,115.2 / 3,122.1 | 0.711 | — | 4.7 | 29.10 |

Prompt counts and decode output lengths matched the smaller prefill
panel below, with zero cached tokens. Median PPT by row was 84.99–85.11 W.
The larger prefill setup delivered 69% more pf2k tokens/s with similar
decode rates. Context and checkpoint settings also changed, and these
were separate server sessions.

## Control: 256-token prefill, one stream

The four-row 512-token prefill trial (33,792 context, one checkpoint,
two continuation epochs, 27 GiB elastic pool) compiled but returned
`RESOURCE_EXHAUSTED` on a 24-token generation request. For the measurements
below I changed `vision-mtp-32k` in a local card copy:

```sh
jq '.model.id="qwen" | .presets["vision-mtp-32k"].execution |=
    (.rows=1 | .continuation_epochs=1 | .prefill_capacity=256 |
     .checkpoint_capacity=0 | .context_capacity=33792)' original.json > card/model.json
loom-serve --model=card --preset=vision-mtp-32k --listen=127.0.0.1:19985 \
  '--device=amdgpu://?completion_spin_ns=4294967295' \
  --pool_backing=elastic --memory_bytes=28gib --weight_slab_bytes=128mib
```

The hybrid `auto` drafter remained enabled (configured depth 7, threshold
8,192; the card describes MTP fallback at depth ≤3). A greedy check answered
“The capital of France is **Paris**.” (30 input, 9 output). This checks
real text generation; it does not establish token equivalence or KLD.

I ran `gungnir-concurrent loom 3 --url http://127.0.0.1:19985/v1/chat/completions
--loom ROW DIR` in table order on one server. Rates are medians of three
timed repetitions (2K: median over four prompts within each repetition).
TTFT is median time to first text over all timed requests. Reads are
server process `read_bytes` deltas for each whole row including warm-ups,
excluding startup and the check. Peak memory is sampled **system-wide**
VRAM + GTT, including ~1.09 GiB before server start. The elastic budget
excludes native allocations; I also monitored the total with a stop
threshold of 31.7 billion bytes. The peak reported elastic backing was
27.84 GiB; process RSS high-water mark was 543 MiB.

| Row | Input tokens | Timed tok/s (min / median / max) | TTFT (s) | Reads (MiB) | Peak (GiB) |
|---|---:|---:|---:|---:|---:|
| Short decode | 40 | 96.41 / 98.22 / 98.25 | 0.072 | 51.7 | 28.53 |
| 2K decode | 2,199 / 2,226 / 2,016 / 2,151 | 98.96 / 101.49 / 101.62 | 1.197 | 464.4 | 28.79 |
| pf1k | 1,139 | 1,764.0 / 1,765.6 / 1,774.7 | 0.645 | 3.7 | 28.79 |
| pf2k | 2,216 | 1,841.8 / 1,843.3 / 1,847.0 | 1.202 | 1.9 | 28.79 |
| pf8k | 8,192 | 1,879.2 / 1,879.9 / 1,880.8 | 4.358 | 289.0 | 28.85 |
| pf16k | 16,626 | 1,863.7 / 1,864.7 / 1,868.8 | 8.916 | 278.2 | 29.04 |
| pf32k | 33,420 | 1,850.5 / 1,851.4 / 1,853.8 | 18.051 | 439.1 | 29.04 |
| 32K decode | 33,400 | 89.06 / 92.47 / 92.51 | 17.964 | 6.9 | 29.04 |

All timed short, 2K and 32K requests completed 300, 256 and 128 tokens
respectively. Loom reported 11 more input tokens than [Phase 9](phase9.md#release-http-comparison)
on short, 32K and pf32k with the same client text. The 33,528 positions
used for long decode fit without truncation. Its first request reported
zero cached tokens and 18.128 s TTFT; the next two reported 256 cached
tokens each. Short and 2K reported zero. The long decode followed the
document prefills, so storage residency and prefix reuse differ from the
fresh servers in Phase 9. Prefill divides prompt count by TTFT after a
nonce-prefixed warm-up; the client asks for four output tokens.

### Prompt accounting and latency

Both servers disable thinking. The release server defaults to off and
parses a top-level `enable_thinking`; the client puts it under
`chat_template_kwargs`, which Loom reads. Loom's
[renderer](https://huggingface.co/loom-fun/Qwen4-35B-A3B-UD-Q4_K_XL-loom/blob/da3648458a5fd85b7e354a98f38bb69aec30bc90/program/shared/program/text/qwen3_8/chat.loom)
adds a system turn `Reasoning effort is set to off.` and ends the
assistant prefix with `<think></think>`. [Gungnir](../../../src/gguf/tokenizer.cpp)
adds no system turn and ends with `<think>\n\n</think>\n\n`. That
explains why equal user text does not give equal model input. The
observed count differences are 40 vs 29, 33,400 vs 33,389 and 33,420
vs 33,409; these are comparisons of native chat templates.

I also replayed one repetition of each row with a separate copy of
the C++ client that saved the SSE events. All six p4 replies contained
distinct, readable text and no reasoning deltas. Short described woodblock
printing and Gutenberg; 2K covered HTTP serving, buffers, command programs
and control flow. The fastest 2K response included an eight-item Markdown
table of contents with matching anchor links. The 32K reply opened with
“A Comprehensive Analysis of the Loom Compiler Documentation” and discussed
installation, testing and specialization. I saw no looping paragraphs or
malformed streams. Output caps cut off the prose. All five prefill prompts
returned four tokens each in this replay, including their warm-ups. The
release client's prefill log omits completion counts.

For draft acceptance I removed the p4 warm-up in a separate untimed
replay of the 256-token configuration. Deltas of the `/metrics` fields
`draft_accepted_inputs / draft_proposed_tokens` were **160/312 (51.3%)**
short, **597/930 (64.2%)** across the four 2K requests and **62/114
(54.4%)** at 32K. The counters establish active drafting but do not
identify the MTP or DFlash2 route. In particular, configured depth seven
does not mean seven tokens proposed every pass.

The p4 rate measures `(output − 1) / (HTTP end − first text)`.
For full-request latency, I reconstructed each duration from the printed
TTFT plus `(output − 1) / decode_rate` before taking medians. The 2K
latency and full-request rate pool all 12 samples. Prefill rows above
are separate requests and measure time through first text only.

| Decode row | Timed requests | Output each | Median full seconds | Median output tok/s including TTFT |
|---|---:|---:|---:|---:|
| Short | 3 | 300 | 3.116 | 96.28 |
| 2K | 12 | 256 | 3.680 | 69.56 |
| 32K | 3 | 128 | 19.337 | 6.62 |

### C4 steady overlap

I started a fresh server with the same hybrid settings and 256-token
prefill, four rows, 1,024 context, one checkpoint, one continuation
epoch and `max_tokens=512`. After three warm-up passes, the release
client reported **215.09 tok/s** median aggregate overlap (215.09,
222.11, 214.76; windows 6.982, 6.896, 7.176 s). Each timed pass
completed 4 × 400 tokens. The overlap estimator weights each stream's
events by tokens per event; the timed streams had 189–217 events each.
This measures simultaneous decode only. Reads including warm-ups were
442.2 MiB, sampled VRAM + GTT peaked at 28.97 GiB, process RSS peaked
at 586 MiB and median PPT was 85.00 W.

The release C4 summary omits prompt counts and latency. In a separate
diagnostic replay with those fields printed, the three timed passes
reported inputs `(60,58,60,59)`, `(60,60,60,59)` and `(60,60,58,59)`;
timestamps in the user messages vary. All twelve outputs were 400 tokens.
Median TTFT was 0.121 s and median full latency was 7.461 s. Across
the whole replay including greeting and warm-ups, `/metrics` reported
4,682 accepted inputs from 9,530 draft proposals (49.1%).
