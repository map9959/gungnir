# Continuous batching for agent workloads

**Status: implemented, opt-in · Phase 7 · Strix Halo (`gfx1151`)**

An agent can be generating a long patch when several subagents return from tool
calls with fresh prompts. Give each ready request a turn at the next decode
boundary. A short response should be able to finish and free its slot while the
patch is still streaming. Keep one copy of the weights and reuse each weight tile
across independent requests in the GPU kernels.

**First acceptance test:** start A and B with different prompt lengths. Submit C
after A starts streaming. Have B finish early, then admit D into B's slot. C and D
must both emit text before A finishes. Trace a shared projection containing rows
from different requests and compare each token stream to its isolated run.
Run this test on both the cooperative and graph paths.

## Running the implementation

Start `gungnir-serve` with `--parallel N` (2–16). The server uses a bounded set
of HTTP workers, one `BatchScheduler` GPU owner, and one weight bank. Workers
deliver tokens and check disconnects outside the GPU thread. Each GPU call
completes before slot reuse, so a request's shared object serves as its identity;
there are no outstanding device callbacks needing a generation counter.
`--prefill-chunk` sets the total prefill budget per iteration. Up to three short
prompts (≤64 tokens each) can share that budget. Longer chunks run one per turn.
`--max-batch-rows` bounds the ready set per round and rotates it when oversubscribed.

Qwen 3.6 uses HIP Graphs by default. Its wide WMMA path shares dense projections
across up to 16 rows; expert dispatch uses groups of four to preserve the
existing routing ABI. `--batch-cooperative` selects the cooperative megakernel
with up to four independent rows per launch. Qwen 4 shares supported dense and
head projections across 16 rows and runs four-row hyper-connection tiles in
one grid. Above four rows, Q4_K/Q5_K/Q6_K expert projections group up to four
assignments to the same expert across the whole batch. Each result returns to
its original token and rank before summation. Dense attention uses independent
cache pointers and positions in a shared grid. Qwen 4 retains eight recent
graphs keyed by slot membership or verification span. Independent decode
uses direct launches until the same dense slot set repeats. Sparse attention
above 2,051 tokens uses direct launches.

For M4 with positive `--depth`, `gungnir-serve` reserves predictors for the
first `--speculative-slots N` slots. The default is `min(4, parallel)` and the
maximum is `--parallel`. Each ready decoder gets one row before predictors
share spare rows. Acceptance adjusts each predictor's depth up to `--depth`
(maximum 3). If live requests exceed N or fill the row budget, a final
one-row verification commits pending state before the stream switches to
shared autoregressive decode. Both models use fixed context slices.

Qwen 4 batches active predictors at each draft depth, then reads back the
packed tokens once for PLE. A shared trunk pass verifies up to 16 rows, with
independent acceptance and rollback for each sequence. Qwen 3.6 drafts per
slot and shares trunk verification in graph mode; cooperative mode verifies
slots individually.

Startup reports weights including repacks, history memory per slot, other
resident allocations, deferred predictor workspace and the reserve. Qwen 4
also reports `snapshot_rows`, the shared rollback capacity included in
`other`. Each draft row needs one snapshot. The scheduler distributes these
rows in rotating order within the memory and batch limits. Engines without
this pool report zero. HIP graph captures can increase memory use later.
See [Qwen 4 shared drafting and rollback](../history/09-10-baselines/phase9-batch.md) for sizing and
measurements. `--batch-stats` logs per-request queue wait, prefill time,
first token, completion time, decode rate, peak rows, drafted and accepted
counts, cancellation and error status.

Run model-backed checks separately from the model-free CTest suite:

```sh
scripts/run_gpu.sh -- ./build/gungnir-batch-test "$MODEL" --wide --repack mq4
scripts/run_gpu.sh -- ./build/gungnir-batch-test "$MODEL" --wide --mtp
scripts/run_gpu.sh -- ./build/gungnir-batch-test "$MODEL" --four --mtp
scripts/run_gpu.sh -- ./build/gungnir-batch-test "$MODEL" --long --kv-q8
scripts/run_gpu.sh -- ./build/gungnir-batch-test "$MODEL" --mtp --repack mq4
scripts/run_gpu.sh -- ./build/gungnir-batch-test "$MODEL" --mtp --scheduler --repack mq4
scripts/run_gpu.sh -- ./build/gungnir-batch-test "$MODEL" --long --mtp --repack mq4
# Qwen 3.6 only:
scripts/run_gpu.sh -- ./build/gungnir-batch-test "$MODEL" --cooperative --wide
```

With the server listening on loopback port 18476, run `gungnir-concurrent local 4`
for the burst panel. Add `--agents --require-overlap` for staggered arrivals and
`--disconnect` to cancel a stream. Set `--parallel 3` to force reuse in this
four-request scenario. Each benchmark validates HTTP status, SSE completion and
output counts. The client uses the first nonempty text delta for timing.
`--clients 16 --turns 4` runs four requests per client without waiting for peers.
`--agents --stall-ms 1800` pauses the anchor's HTTP reader after first text.
The scheduler test also holds a token callback until a peer completes, directly
exercising backpressure even when TCP buffers would absorb all output.
`--agents --tool-tokens 8192` simulates a large incoming tool response using
repeated text. Allow context for the prompt plus its output (e.g. `--ctx 8448`).

### Historical single-stream workload

Run `./build/gungnir-concurrent local 3 --single` against a fresh server
with `--parallel 1 --ctx 4608`. Use `--mode m3` for AR or `--mode m4
--depth 3 --draft-vocab 65536` for MTP. Repeat with `--repack none` and
`--repack mq4`. The client asks for a science lesson about rain at the
shortest length (33 tokens for the original template, 44 for Qwen4),
512, 2,048 and 4,096 prompt tokens. At each length it discards one warm-up
and reports medians for first text, decode (63 tokens divided by the time
from first text to HTTP completion), and total latency. The first row
warms the short decode path. A prompt count mismatch, a reported cache hit
or fewer than 64 output tokens invalidates the run.

### Burst and steady decode throughput

Run `gungnir-concurrent local 5 --clients 4` for five measured four-stream
bursts after warm-up. `tps` divides all completed output tokens by wall time
from the start barrier through the last HTTP completion.

For synchronized single-turn bursts, `steady_tps` follows
[Loom's c4_steady.py](https://raw.githubusercontent.com/loom-fun/loom-skills/main/skills/loom-benchmark/scripts/c4_steady.py).
The window starts at the latest first nonempty content delta and ends at the
earliest last one. Count both endpoints. For each stream, multiply its count
of deltas inside the window by `usage.completion_tokens / total_content_deltas`.
This estimates speculative token delivery when individual delta sizes vary.
Sum across streams and divide by `window_s` for each repetition before
summarizing rates. `window_tokens` and `window_s` show separate medians.

`steady_runs` counts positive-duration windows over all measured repetitions.
Empty windows still contribute to burst metrics; `steady_tps=NA` means none
overlapped. `--agents` and `--turns N` with N > 1 omit the steady metrics.
`--raw` keeps the legacy rows on stdout and sends summaries to stderr.

### Loom p4 and C4 decode workloads

`gungnir-concurrent --loom ROW DIR` uses the client-side decode methodology
from [Loom's benchmark scripts](https://github.com/loom-fun/loom-skills/tree/01179f6ca99a7b92938f24f30899664217b25833/skills/loom-benchmark/scripts).
It measures greedy streamed chat with `chat_template_kwargs.enable_thinking=false`.
The client also supports uncached document prefill. It leaves prompt files
outside the source tree. Measure draft acceptance separately in `gungnir-bench`.

Prepare `DIR` once from the pinned public files, or use local copies of the
same files. The extraction below reads the two scripts as text. The ten lines
are the short essay, the first document instruction, three pairs of instruction
and heading, the C4 essay, and its warm-up greeting.

```bash
data=$(mktemp -d)
base=https://raw.githubusercontent.com/loom-fun/loom-skills/01179f6ca99a7b92938f24f30899664217b25833/skills/loom-benchmark
curl -fsSL "$base/data/doc_{2000,32000}.txt" -o "$data/doc_#1.txt"
# DOC_PREFIX byte lengths from the pinned bench_common.py
head -c 4688 "$data/doc_2000.txt" > "$data/doc_1000.txt"
head -c 36510 "$data/doc_32000.txt" > "$data/doc_8000.txt"
head -c 73839 "$data/doc_32000.txt" > "$data/doc_16000.txt"
curl -fsSL "$base/scripts/{prompt_set,c4_steady}.py" -o "$data/#1.py"
{
  sed -n '/^ESSAY = /p; /^DECODE_2K = /,/^$/p' "$data/prompt_set.py" | grep -o '"[^"]*"' | tr -d '"'
  sed -nE 's/.*\{i\}\] ([^"]+)".*/\1/p; s/^stream.*"content": "([^"]+)".*/\1/p' "$data/c4_steady.py"
} > "$data/prompts.txt"
sha256sum "$data/prompts.txt"  # f29ddde27351eab499d47079ecff02dd56bc65d31b9d0c59c544ca47f3487240
```

For a standalone kernel diagnostic, `gungnir-bench` can read the document
directly. This avoids the Linux per-argument size limit and preserves final
newlines. The standalone run omits the HTTP benchmark's nonce and question;
use the HTTP client below for matched rates.

```bash
scripts/run_gpu.sh --bench -- ./build/gungnir-bench --model "$MODEL" \
  --prompt-file "$data/doc_32000.txt" --ctx 33792 --mode m3 --max-tokens 1
```

Run each row on a fresh server under `scripts/run_gpu.sh --bench`, with the
server and client in the same locked shell. For example, set `MODEL` to the
first GGUF shard and run the following once per `row`. The example selects
lossy MQ4 with speculative M4. Record the weight layout and server revision
with the rates. This example pins one predictor: at four simultaneous
requests the scheduler switches to shared AR. For the four-predictor
comparison, use `--speculative-slots 4` with `row=c4`.

```bash
row=2k  # short, 2k, 32k, or c4
scripts/run_gpu.sh --bench -- bash -eu -c '
  ctx=4096 parallel=1
  case "$1" in
    32k|pf32k) ctx=33792 ;;
    pf8k) ctx=9216 ;;
    pf16k) ctx=17408 ;;
    c4) ctx=1024 parallel=4 ;;
  esac
  ./build/gungnir-serve --model "$2" --port 18476 --ctx "$ctx" --parallel "$parallel" \
    --mode m4 --depth 3 --speculative-slots 1 --draft-vocab 65536 --repack mq4 &
  pid=$!
  cleanup() { kill "$pid" 2>/dev/null || :; wait "$pid" || :; }
  trap cleanup EXIT
  until curl -fs http://127.0.0.1:18476/health >/dev/null; do kill -0 "$pid"; sleep .25; done
  ./build/gungnir-concurrent local 1 --loom "$1" "$3"
' bash "$row" "$MODEL" "$data"
```

- `pf1k`, `pf2k`, `pf8k`, `pf16k`, and `pf32k` request four output tokens
  after a fresh nonce and document. Rep 0 is an untimed warm-up excluded
  from the median. The rate is actual prompt tokens divided by client-side
  first-text latency. Cached samples and missing prompt counts fail the run.
  Use `--repack none` for the original-weight comparison.
- `short` requests 300 tokens. `2k` takes the median of four distinct
  256-token requests, including three sections cut by Unicode character count
  and paragraph boundary. `32k` requests 128 tokens and reports HTTP 400 as
  over-context. Actual prompt sizes depend on the tokenizer and chat template.
  For Qwen4-35B-A3B-UD-Q4_K_XL the full prompt takes 33,389 tokens, requiring
  at least 33,517 positions. Use `ctx=33792` for the full prompt. Qwen4
  switches to sparse attention before the dense 32,768-position limit;
  the KV stride can exceed this limit. Never truncate the document
  to fit a shorter context when reporting p4.
- `diverse` extends the comparison with six fixed short prompts (C++,
  scheduling, fiction, French, Chinese, JSON), each capped at 512 tokens.
  Run `gungnir-concurrent LABEL 1 --url FULL_ENDPOINT --loom diverse DIR`
  against each fresh server. The client reads `prompts.txt` for warmup.
  Append `--prompt-file docs/benchmarks/prompts/phase34-prompts.txt` for the 16-message
  scheduling and diverse panel, or supply one nonempty user message per
  line in a UTF-8 file. This replaces the six timed prompts. Compare
  corresponding `sample` indices across servers. The command fails
  if any repetition has fewer valid samples than requested.
  Add `--output-tokens 512` for the fixed-work regression protocol:
  require reported usage, a length finish, exactly 512 output tokens,
  no reported cache hits and no retries. The client reports pooled
  decode throughput as well as the median. See the [50 prompts](../benchmarks/prompts/phase36-prompts.txt).
- Each p4 row warms up with a separate 300-token request. Decode tok/s is
  `(completion_tokens - 1) / (HTTP completion time - first text time)`.
  Without `--output-tokens`, a response below half the requested length gets one retry with a new prefix.
  A second short response or a reported cache hit above half the prompt drops
  that sample. Check `valid` before comparing medians; `NA` means no samples.
- `c4` launches four fresh timestamped essay prompts capped at 400 tokens each.
  It sends an eight-token greeting request, then three to six full warm-ups
  until successive rates agree within 10%. `--warmups 1` caps full warm-ups
  for a smoke run. Positional `REPS` repeats timed passes after warm-up.
  Shorter completions contribute their actual tokens to the inclusive overlap
  estimate above. A failed pass or empty overlap is skipped; zero valid
  timed passes returns failure.
- `--loom c4 DIR --prompt-file FILE` runs a separate `c4_fixed` comparison.
  Supply exactly four nonempty lines. Each stream gets its original line
  without a timestamp and must report 400 generated tokens, no cache hit
  and a length stop. A failed window fails the run. To reproduce the
  first [Phase 42](../history/34-43-serving/phase42.md) table group, use
  `sed -n '7p;17p;27p;37p' docs/benchmarks/prompts/phase36-prompts.txt > tables.txt` and
  pass `--prompt-file tables.txt --warmups 0` after warming the server.
- Both modes count a nonempty reasoning or content delta once. They request
  usage and, outside fixed-work runs, fall back to event counts only when absent (`usage=0` or `*`
  in C4); `-1` means an unreported prompt or cache count. Event fallback
  can undercount speculative output. The client expects a finish reason
  (`stop` or `length`) and `[DONE]` to reject interrupted streams.

## Reproducing the burst comparison

The [historical burst tables](../benchmarks/history.md#continuous-batching-performance) use Gungnir
`6e41909`, upstream ROCm `8fc9d4a` and Strix Vulkan `0d74e79`. All three
used the same Unsloth `UD-Q4_K_XL` files per model: Qwen 3.6 35B-A3B **MTP**
and Qwen 4 35B-A3B (two shards). The Gungnir M3 rows use autoregressive
decode. The M4 rows show speculative decoding with original weights and
with lossy MQ4 repacking.

Run each server separately. For Gungnir, use `--parallel 16 --ctx 512`
with `--mode m3 --repack none` or `--mode m4 --draft-vocab 65536 --speculative-slots 1`.
Add `--repack mq4` for the MQ4 row.
For both `llama-server` builds use `-ngl 99 -np 16 -c 8192 -cb --no-cache-prompt
-cram 0 --fit off -fa on -a qwen --chat-template-file matched.jinja`. The
template below matches `Tokenizer::format_chat` with thinking disabled.
Qwen 4's default template added 11 tokens to the 33-token requests.

```jinja
{%- for message in messages -%}
{{- '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\n<think>\n\n</think>\n\n' -}}
{%- endif -%}
```

Use port 18476 and `gungnir-concurrent local 4`, then `gungnir-concurrent
local 1 --clients 16 --turns 3`. Each invocation starts with a two-client
warmup. The burst panel visits 1, 2, 4, 8 and 16 clients in order four
times. First-text percentiles at 16 clients pool all 64 measured requests.
These short bursts include admission and prefill, so they do not measure
steady-state kernel throughput.

For the Qwen 4 single-stream table, use one slot, context 4,608 and the same
streaming client logic with a single request at a time. Start from the
33-token `rain` prompt in `bench/gungnir_concurrent.cpp`. For length `N`,
prepend `(N - 33) / 7` copies (integer division) of `Use concrete observations
and simple language. ` followed by `(N - 33) % 7` copies of `Clear `.
Confirm the input count in the usage response. Run lengths 33, 512, 2,048
and 4,096 in order, discarding the first of four requests at each length.
For MTP, add `--spec-type draft-mtp --spec-draft-n-max 3` to `llama-server`
or use Gungnir `--mode m4 --depth 3 --draft-vocab 65536`. Generation is greedy;
different kernels and weight precision can change the output and MTP acceptance.

## Historical baseline and goals

Before Phase 7, `src/engine/server.cpp` accepted a connection, ran generation to completion and
wrote the response before accepting another. `Engine::generate_m3/m4` own the
whole generation loop. The four M4 verification rows represent consecutive
positions in **one** history. Reusing that layout for four clients would mix
their attention and recurrent state.

Measured on Radeon 8060S, Qwen3.6-35B-A3B-UD-Q4_K_XL. Four synchronized bursts
per configuration, 33 input and 64 output tokens per request, distinct prompts,
greedy streaming over loopback. Throughput is the median of total output tokens
divided by elapsed time from burst release to last completion, including queueing
and prefill. First text is the median time to the first nonempty content delta.

| Clients | Gungnir M3 tok/s | Gungnir M4 MQ4 tok/s | Strix Vulkan tok/s | First text, M4 / Strix (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 60.2 | 85.0 | 55.1 | 97 / 141 |
| 2 | 60.1 | 87.2 | 65.5 | 453 / 275 |
| 4 | 60.1 | 83.7 | 88.9 | 1,249 / 409 |
| 8 | 60.1 | 80.0 | 105.7 | 2,807 / 736 |
| 16 | 60.1 | 82.3 | 153.9 | 6,038 / 905 |

M3 used original weights. M4 used lossy MQ4 repacking, depth 3 and a 65,536-token
draft vocabulary. Strix `4e0d91775` used 16 slots of 512 tokens, continuous
batching and no prompt cache. Strix varied from 47.7 to 122.1 tok/s at four
clients. Rerun the control alongside each candidate. These short prompts measure
burst behavior; they do not establish performance on long tool transcripts.

Proposed performance gates for the same short workload:

- Keep single-client throughput within 5% of the matching existing mode, with
  no artificial delay to fill a batch.
- At 16 clients target ≥154 output tok/s, median first text ≤1 s and p95 first
  text ≤1.5 s. Current M4 p95 is 11.65 s. Report native and MQ4 separately.
- Require progress for every ready stream under sustained arrivals. Measure the
  longest gap between emitted tokens as well as aggregate throughput.

### Phase 7 measurements

The same Qwen 3.6 burst workload, four repetitions with `--parallel 16 --ctx 512
--mode m4 --draft-vocab 65536 --repack mq4` and default graph dispatch:

| Clients | Output tok/s (median) | First text p50 / p95 (ms) | Completion p50 / p95 (s) |
| ---: | ---: | ---: | ---: |
| 1 | 87.4 | 74 / 75 | 0.73 / 0.74 |
| 2 | 88.7 | 117 / 166 | 1.43 / 1.45 |
| 4 | 123.4 | 193 / 308 | 2.07 / 2.09 |
| 8 | 147.9 | 358 / 673 | 3.43 / 3.46 |
| 16 | 166.5 | 707 / 1,378 | 6.04 / 6.15 |

All 124 measured streams completed. At 16 clients the throughput range was
166.0–169.4 tok/s. The earlier four-row implementation reached 122.6 tok/s
in a single trial. The wider kernel and short-prompt admission policy were
measured together. The Strix results above are historical controls; Strix
used the original GGUF weights while this Gungnir run used lossy MQ4.

Additional burst results (aggregate output tok/s):

| Mode | 1 | 2 | 4 | 8 | 16 | 16-client first text p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 3.6 M3 native, two runs | 60.0 | 67.3 | 112.3 | 141.1 | 160.6 | 712 / 1,381 ms |
| Qwen 4 M4 MQ4, one run | 50.1 | 69.3 | 85.3 | 84.9 | 81.8 | 926 / 1,895 ms |

Qwen 3.6 M3 uses its existing single-token megakernel when slot zero is
alone. The Qwen 4 row above is the original four-row implementation.
The newer Strix comparison above covers both models. Both models passed
staggered HTTP arrivals, replacement and disconnect checks.

### Qwen 4 scaling beyond four clients

Warm old/new/new/old sweep against `e801cf5` on gfx1151 (ROCm clang 22.0.0,
M4 MQ4, 16 slots, 512 context, one predictor, 33 prompt and 64 output tokens).
Each server ran one burst per width, in ascending order. Aggregate tok/s:

| Version | 1 | 2 | 4 | 8 | 16 | 16-client range | First text p50 / p95 at 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `e801cf5` | 51.0 | 69.9 | 85.8 | 91.2 | 92.3 | 91.6–93.1 | 921 / 1,860 ms |
| Optimized | 57.2 | 80.8 | 107.8 | 134.0 | 158.9 | 158.8–158.9 | 785 / 1,512 ms |

The latency columns give the midpoint of the two per-burst percentiles.
Both optimized bursts missed the 1.5 s p95 target (1,510 and 1,513 ms).
In a separate three-turn run, 48/48 streams completed at 160.4 tok/s with
684 / 1,301 ms first text and a maximum inter-delta gap of 319 ms.

Independent decode transposes each slot's recurrent state once for contiguous
wave access, reversing the transpose before more prefill. Unrolling the state
update reduced reported per-thread scratch from 528 to 44 bytes. In successive
16-row integration traces, grouping experts reduced projection dispatches
from 480 to 120 and GPU time from 44.9 to 28.7 ms per step. Short prefill
uses one wave per 16×16 tile for narrow projections and bounds expert grids
by assignment count. These changes retain the existing precision settings.

Both models passed isolated-versus-interleaved checks including full-width
graph replay with zero maximum KLD and absolute error. Qwen 4 M3 MQ4 matched
64/64 greedy tokens with zero top-k KLD against the previous build at 256
prompt tokens and against the prefill control at 33. These controls establish
regression parity; an independent Qwen 4 oracle remains unavailable.

### Earlier wide Qwen 4 decode and independent predictors

On the same short workload, a warmup followed by one burst at each width
per server start, in old/new/new/old order, gave these Qwen 4 M4 MQ4 medians:

| Version | 1 | 2 | 4 | 8 | 16 | 16-client range (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Four-row control | 51.4 | 69.6 | 85.8 | 85.8 | 85.2 | 84.7–85.7 |
| Wide | 51.9 | 70.0 | 86.6 | 92.8 | 93.2 | 93.1–93.4 |

First text at 16 clients took 900–910 ms median and 1.82–1.83 s p95 on the
wide path. Qwen 4 remains below the Qwen 3.6 throughput and tail latency goals.
The control's `--wide --repack mq4` integration trace recorded 152,967 kernel
dispatches, including 7,929 repacked WMMA calls (417 ms) and 1,881 wide WMMA
calls (97 ms). The latter used 176 VGPRs with no reported scratch. The trace
includes prefill and correctness checks. Hardware counter collection aborted
on `SQ_WAVES`; these are dispatch timings and metadata only.

At two clients, four bursts per policy in paired order gave shared AR versus
two independent predictors of 88.6 vs 86.3 tok/s (Qwen 3.6) and 69.9 vs
55.0 tok/s (Qwen 4). With 16 clients replenished for three turns each, all
48 streams per model completed at 168.4 and 92.2 tok/s respectively. Maximum
gaps were 293 and 434 ms. Three-slot tests combining a 1.8 s reader pause,
a disconnect, replacement and five total verification rows passed on both.

With `--parallel 3 --speculative-slots 3 --ctx 8448`, an 8,188-token tool
return and the replacement stream both produced text before the anchor ended
on each model. Across the four streams, the longest first-text wait and
maximum inter-delta gap were 6.44 s and 250 ms on Qwen 3.6, and 9.58 s and
656 ms on Qwen 4. These are single runs. The three trunk histories occupied
683 MiB and 762 MiB respectively.

A separate two-burst repeat with default predictor settings gave:

| M4 MQ4 | 1 | 2 | 4 | 8 | 16 | 16-client first text p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 3.6 | 87.3 | 88.7 | 122.6 | 147.5 | 165.2 | 712 / 1,382 ms |
| Qwen 4 | 51.0 | 69.5 | 85.6 | 89.6 | 92.3 | 915 / 1,843 ms |

In separate three-slot Qwen 3.6 agent runs, a joining request with a 2,042-
or 8,188-token synthetic prompt and a replacement request both emitted content
before the 192-token anchor stream ended. Maximum observed gaps between text
deltas were 183 ms and 217 ms respectively. These were single trials. With
two slots and twelve simultaneous nonstreaming requests, the overload test
returned five completions and seven HTTP 429s; a subsequent request succeeded.

For both models the slot tests compare against isolated execution using the
same chunks and precision. The reference includes a different test against the
original M3 path. Greedy continuations can change when prefill is split into
different chunk sizes or when switching decode implementations. Qwen 4 also
uses deterministic sparse block ordering: earlier runs could select different
blocks on ties or reduce values in different orders. This affects long-context
single-request runs too. There is no independent Qwen 4 oracle here.

The wide MQ4 interleaving tests reported zero maximum KLD and absolute
error for both models. Mixed-length Q8 KV tests also reported zero KLD.
On the code completion prompt, transitions from solo speculation to shared
decode preserved the tested next greedy token at depths 1–3 (maximum KLD
0.000471). These tests use the same model as their reference.

Separately, single-request native Qwen 3.6 M3 matched the previous build's
512-token synthetic control (64/64 greedy, top-64 KLD 0). The older frozen
exact oracle **failed** on both builds with the same 33/64 greedy prefix and
top-64 KLD 0.000119 using default prefill. Switching to exact attention and
step GDN also produced 33/64 on both. This discrepancy remains unresolved.

## Design reference and follow-up work

The sections below describe the original design goals. The implementation
above uses synchronous ownership and supports shared mixed-span verification.
Generation-tagged device callbacks, paged KV and reusable transcript
checkpoints remain extensions.

Use one C++ engine owner and one HIP compute stream initially. Network I/O and
tokenization can progress while a step runs. Keep the existing synchronous API
as a single-request entry point and retain the current fast path when batching
is disabled. A batch is rebuilt at every iteration; it has no fixed membership.

| Lifetime | Contents |
| --- | --- |
| Model | Immutable weights, tokenizer metadata, repacked matrices and graph executables |
| Request | ID, prompt cursor, output budget, stop policy, stream decoder, cancellation and bounded output queue |
| Resident slot | Generation counter, committed position, pending token, KV bounds, GDN matrix and convolution history, model-specific state, optional predictor and rollback storage |
| Step | Packed row descriptors, sequence spans, projection scratch, expert maps, reductions and per-slot results |

Use a stable `(slot_id, generation)` handle. A packed row carries that handle,
input token, absolute position and offset within its sequence span. A span gives
the first row, number of rows, committed cache length and state addresses.
Packing moves descriptors, never the histories. Track processed input tokens
separately from the last sampled token awaiting consumption. An emitted token
must enter the cache exactly once on the following step.

### One iteration

1. Retire completed GPU work, validate handles, commit each sequence's accepted
   state and publish only its verified output. Apply EOS, stop and token limits
   independently. Discard cancelled results.
2. Reclaim finished slots after their last GPU event. Admit queued requests in
   arrival order subject to memory and slot limits. Age large requests so a
   steady stream of short requests cannot bypass them indefinitely.
3. Give ready decoders one row each before allocating spare rows to speculation.
   Rotate the starting slot when a launch cannot cover all ready sequences.
   Run at most one bounded prefill chunk between decode rounds while streams
   are active. Rotate partially prefilled prompts; use larger chunks when idle.
4. Pack rows by sequence, upload descriptors once, dispatch the selected kernel
   or graph and collect compact token/acceptance results. Repeat immediately.
   A returning tool result joins as a new request with its supplied transcript.

Start with separate prefill and decode launches. Tune the prefill chunk limit
against p95 inter-token gaps with 2K and 8K tool results. Preserve absolute
positions, attention history and recurrent state across chunks. Run the final
prompt token through the decode handoff exactly once. Never reset the entire
engine to admit a request.

## Kernel changes

### 1. Separate independent sequences from speculative depth

In `src/decode/megakernel.hip`, `m4_megakernel.hpp` and `m4_trunk.hip`, replace
single-history state lookups with the same device-side span table. Split the
scalar `CycleState` into per-slot entries. Let `B` count sequences and `R` count
packed rows. For ordinary decode `R = B`; for verification
`R = sum(1 + draft_depth[i])`. Keep the initial row budget at 16, with up to
four consecutive rows per sequence. At saturation all 16 can decode one token.
Audit every fixed four-row buffer, stride, launch dimension and bit mask before
increasing `R`. Exercise partial batches such as 3, 7 and 15.

- **Cooperative launch:** distribute projection tiles and sequence-local work
  across the resident grid. All blocks must reach every grid barrier, including
  blocks with masked rows. Derive the grid limit from occupancy for each
  specialization. Keep per-row scratch out of per-thread register arrays.
- **HIP Graphs:** retain stable descriptor and scratch addresses. Capture row
  capacities 1, 2, 4, 8 and 16 as needed. Mask unused rows before reading
  descriptors or writing state. Avoid graph recapture when membership changes.
  Keep the existing specialized kernels as a performance control: the previous
  monolithic M4 kernel hit 249 VGPRs and 48 bytes of spills.
- **Dense and shared projections:** load a weight tile once for several active
  rows. Compare dot4 and WMMA across row counts and weight formats. Compute
  normalization, scales, logits and argmax independently per row. Return only
  selected tokens to the host outside diagnostic runs.
- **MoE:** route top-8 per row, group `(expert, row, rank)` assignments by
  expert and scatter weighted results to their source rows. Size maps for up to
  `8 × R` assignments, including all-distinct and all-overlapping routes. Check
  `m4_router.hpp` and the quantized expert dispatch for four-row assumptions.

### 2. Isolate all history-dependent operations

- **Attention (`src/decode/m4_attention.hip`):** index KV by slot, layer, head
  and position. Use each row's absolute RoPE position and causal upper bound.
  Split-KV partials and reductions belong to one query. Share KV reads across
  GQA heads and consecutive rows of the same span only. Test FP16 and Q8 KV.
- **GDN and convolution:** parallelize across slots and heads, process rows
  within a span in time order. Each slot owns its recurrence, convolution
  cursor and replay banks. Ensure chunked prefill and decode refer to the
  same slot storage.
- **Speculation (`src/mtp/`):** first validate one-row decode. Then give each
  sequence independent draft tokens, predictor KV, acceptance count, replay
  metadata and cache cursors. On rejection commit only the verified prefix,
  invalidate the remaining speculative tail and retain the correction token
  for the next step. Handle EOS inside a prefix. Switching depth (including
  zero) must leave predictor state synchronized or explicitly rebuild it.
- **Qwen 4 (`src/qwen4/`):** apply the same contract to its dedicated graph
  engine. Isolate PLE convolution history, QSA index cache and top-k selection,
  hyper-connection scratch and `blk.40` predictor state. Index GDN/PLE rollback
  snapshots by both sequence and draft offset. Keep the IQ4_NL table shared
  and host-mapped. Test mixed lengths on both sides of the QSA threshold.

### 3. Bound memory before admission

Start with fixed per-slot KV slices and persistent state pools for a configured
context. Keep `--ctx` per sequence. Add proposed `--parallel`, `--max-batch-rows`
and `--prefill-chunk` options; default to one slot until validated. Report the
effective slot count and memory breakdown at startup.

```text
peak = shared weights and repacks + graphs and scratch + prefill workspace
     + slots × (KV + recurrent and convolution state + model-specific caches)
     + speculative slots × (predictor state + rollback storage)
```

Compute bytes from actual tensor layouts, including alignment, quantization
scales, temporary allocations and graph capture peaks. Enforce the 32 GiB cap
and leave 2 GiB free. Reject impossible configurations with the required bytes;
queue transient pressure within a bounded limit. Reserve space through the
requested output limit before admission. Never evict a live recurrence to
make progress. If fixed slices constrain long transcripts, add a paged KV pool
behind the same span interface and retest page reuse and fragmentation.

## Serving agent traffic

Separate socket reads and SSE writes from GPU execution in `src/engine/server.cpp`.
Use bounded queues and per-request decoders. A blocked writer pauses only its
request; cancel on disconnect or sustained timeout. Return HTTP 429 on queue
overflow before streaming starts. Reject oversized contexts before allocation.
On slot reuse clear recurrent state, reset length metadata and ensure no old KV,
pending write or callback can be observed by the next client.

Tool execution stays with the caller. Release the slot when the model finishes
its turn. Initially re-prefill returning transcripts; measure that cost explicitly.
Later, evaluate immutable shared-prefix checkpoints containing KV **and** the
matching recurrent, convolution and position state. Require exact token-prefix,
model, configuration and tenant matches. Keep tool-call message formatting and
structured tool parsing as separate API compatibility work.

## Delivery and validation

- [x] **State isolation:** introduce slot allocation and step APIs in
  `src/engine/engine.hpp` and `engine.hip`. Establish single-slot parity and
  verify interleaved two-slot execution against isolated runs.
- [x] **Shared decode:** implement Qwen 3.6 cooperative and graph multi-sequence
  decode. Check staggered slot reuse and verify up to 16 rows against isolated
  execution. Hardware counter measurements remain outstanding.
- [x] **Live serving:** wire asynchronous admission, streaming, chunked prefill
  and cancellation. Test queue overflow and slot reuse over HTTP.
- [x] Stress slow readers and sustained replacement under load.
- [x] **M4 and Qwen 4:** enable mixed draft depths and independent rollback.
  Compare interleaved verification against isolated spans. The three-slot
  schedules exercised rejection on both models, reused a retired slot and
  matched subsequent AR logits exactly. Qwen 3.6 also passed cooperative mode.
- [x] **Performance:** extend the C++ benchmark with synchronized bursts,
  staggered arrivals and sustained replacement. Compare native and repacked
  modes against their own single-request controls and Strix where supported.

For every stage run C++/HIP `ctest` under `scripts/run_gpu.sh`. Compare
per-position logits, finiteness, SNR, max error, KLD and greedy tokens against
isolated execution at the same precision. Use an independent oracle where
available; Qwen 4 isolated parity alone cannot establish model correctness.
Investigate token divergences before enabling a path. Force rejection at each
draft offset, cancellation mid-prefill and mid-verify, slot permutation, context
exhaustion and stale handles. Verify each stream's usage counts and finish reason.

Replay a long coordinator stream alongside short subagent turns, simultaneous
tool returns and a stalled consumer. Record queue time, prefill time, first text,
inter-token gaps, completion p50/p95/p99, aggregate and per-client tok/s, active
rows, acceptance, peak memory, errors and starvation. Use enough sustained
samples for tail percentiles. Run warm interleaved ABBA comparisons and report
range and median. Profile bandwidth, VMEM waits, VGPR spills and occupancy with
`rocprofv3` before choosing dispatch thresholds. Publish the measured crossover
for speculation versus independent rows.
