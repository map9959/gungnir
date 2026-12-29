# Qwen4 prefill: separating workspace reuse from batch size

The baseline is `7e9c8c1`. The two candidates are `54a43fc` and a temporary
build of that commit with only `EngineConfig::prefill_block_rows` set to
2,048. Both candidates use identical fusion and workspace code. The baseline
caps Qwen4 batches at 2,048. Comparing baseline with the temporary build keeps
the batch size fixed; comparing the candidates changes batch size with the
same workspace layout and fusion policy. The earlier unfused 4,096-row run
provides a separate control for fusion.

All runs used original UD-Q4_K_XL weights and the standard memory limits.
The synthetic reference uses 8,192 prompt tokens, M4 depth 3, draft vocabulary
65,536, context 8,448 and eight greedy tokens. The real-text reference uses
`--mode m3 --ctx 9216 --prompt TEXT --max-tokens 32` with default chat
formatting. The input file SHA-256 was
`274765a2348933790266a5d662335d3dcf26544d20273de990c208ea7c78b8dd`.
A standalone shell script supplied the prompt as a single argument. The
baseline saved the prompt IDs, top 64 logits and greedy IDs via `--dump-oracle`;
`--check-oracle` replays those IDs on each build.

## Short-prompt control

The 513-token original-weight M3 ABBA (one warmup and one timed run per
process, two output tokens) gave 1,826.8 [1,822.2, 1,831.4] tokens/s on the
baseline and 1,853.7 [1,852.2, 1,855.1] on `54a43fc` (+1.5%). All 513 rows
fit in a single batch on both builds.

## Oracle isolation

The temporary build passed both `qwen4-kernels` and `prefill-wmma`. The
real-text prompt contained 8,143 tokens after chat formatting.

| Prompt | Candidate rows | Top-64 KLD | Max absolute difference | Greedy prefix | Gate |
|---|---:|---:|---:|---:|---|
| Synthetic | 2,048 | 0 | 0 | 8/8 | pass |
| Synthetic | 4,096 | 7.03e-6 | 4.7394 | 8/8 | pass |
| Real text | 2,048 | 0.850677 | 4.23065 | 32/32 | fail |
| Real text | 4,096 | 0 | 0 | 0/32 | fail |

The first real-text baseline oracle is internally inconsistent. Its highest
logit belongs to token 40, while its first generated token is 2064. The
benchmark runs prefill twice, once to capture logits and again to generate.
Matching one pass therefore does not establish correctness on the other.

A possible cause is the lifetime of the pinned PLE upload buffers. Each
chunk queues an asynchronous copy, and the host alternates between two
buffers without checking for completion before reuse. The 2,048-row builds
need four chunks here, while 4,096 rows require two. This affects the
baseline too. The GPU workspace aliases are stream ordered; that ordering
does not protect a host write to an in-flight upload buffer.

## Real-text ABBA with 2,048 rows

With default asynchronous copies, one warmup and one timed run per process,
M3 with 32 output tokens gave these medians [min, max] under the benchmark lock:

| Build | Prefill tokens/s | TTFT ms | GPU GiB |
|---|---:|---:|---:|
| Baseline | 1,766.6 [1,763.0, 1,770.2] | 4,609.4 [4,600.1, 4,618.7] | 24.331 |
| Fusion + scratch, 2,048 | 1,875.9 [1,875.4, 1,876.3] | 4,341.0 [4,340.0, 4,342.0] | 23.718 |

The 2,048-row build gained 6.2% and saved 0.613 GiB. Treat these as diagnostic
timings until the upload lifetime issue is resolved and correctness is rechecked.

## Repeatability

With default copy behavior the baseline failed its own original oracle:
KLD 0.850677474, maximum difference 4.23064804, greedy 32/32. A fresh dump
from the baseline was byte-identical to a fresh 2,048-row candidate dump;
both reported top-1 and generated token 2064. The 4,096-row candidate dump
reported top-1 and generated token 40. The first oracle therefore cannot
support rejecting either batch size on its own.

## Serialized-copy diagnostic and recommendation

With `AMD_SERIALIZE_COPY=3` set for both the dump and the checks, the baseline
produced a consistent reference (top-1 and first generated token 40). Baseline,
2,048-row candidate and 4,096-row candidate each passed with KLD 0, maximum
absolute difference 0 and 32/32 greedy tokens. The asynchronous 4,096-row
repeat dump was byte-identical to this serialized reference (SHA-256
`7429240d23401aca4a894f7a1cb67f265595ea7858f8c6bda0295a2919dd0102`).

Keep 4,096 as the Qwen4 default with per-bank upload completion checks.
Reverting to 2,048 increases buffer reuse and reproduced the baseline failure.
The two-bank limit still matters beyond two chunks at any batch size. The
copy diagnostic implicates timing but does not identify a particular transfer
in isolation. Recheck the integrated event fix against the serialized oracle
with normal asynchronous copies and exercise a prompt spanning at least three
chunks. No event implementation or default change is included in this report.

## Follow-up with upload events

On `1cd4c69` with the event change from `81ade7b`, both 2,048 and 4,096
rows matched the serialized baseline for 32/32 tokens, with zero prompt
KLD and maximum logit difference under normal asynchronous copies.
The smaller configuration used each pinned bank twice. For the ABBA
comparison, set `cfg.prefill_block_rows` to 2,048 in the benchmark client
for A and use the default for B. Both clients linked the same engine.
Use the real 8,143-token input above, original weights, M3, `--ctx 9216
--max-tokens 32 --warmup 1 --reps 2`. Rates are means of two process
medians with extrema over all four timed samples per configuration.

| Rows | Prefill tok/s [min, max] | TTFT ms | Total ms | GPU GiB |
|---:|---:|---:|---:|---:|
| 2,048 | 1,942.25 [1,940.71, 1,943.20] | 4,192.57 | 4,835.89 | 23.718 |
| 4,096 | 2,048.71 [2,047.44, 2,050.67] | 3,974.70 | 4,618.40 | 24.121 |

Keep 4,096 rows. The larger batch improved prefill 5.48% and cut first
token latency by 218 ms at a cost of 0.403 GiB. Decode stayed within 0.1%.

### Five-chunk test

With `--ctx 17408`, dump an original-weight M3 oracle on `7e9c8c1` with
`AMD_SERIALIZE_COPY=3` in the benchmark environment and
`--prompt "$(cat doc_16000.txt)" --max-tokens 32`. The prompt
contained 16,576 tokens. GNOR SHA-256:
`165db8a59246104ee896cca94cebf1ae58f8af353ddb54d9c4f02418e02c3572`.
The 4,096-row event build with ordinary asynchronous copies matched 32/32
twice, with zero prompt KLD and maximum logit difference. Five chunks
force reuse of both banks.

With the same capacity and serialized baseline, `--prompt-tokens 8192
--max-tokens 8` also matched 8/8 with both logit metrics zero. The old
asynchronous reference had shown KLD 7.03e−6 and maximum difference 4.7394.
