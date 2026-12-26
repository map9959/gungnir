# Phase 38: Single-slot conversation checkpoint

[Phase 37](phase37.md) measured the time spent processing repeated
256-token chunks in the batch API. Single-slot serving uses different
chunk sizes. This prototype preserves the server's cold chunk schedule
because changing it can change the output.

## Use

```sh
scripts/run_gpu.sh -- build/gungnir-serve --model "$MODEL" --dflash2 "$DRAFT" \
  --ctx 8448 --port 18476 --prefix-cache
```

Generate a fresh random 128-bit value for each conversation (for example
`openssl rand -hex 16`). Send it as a top-level JSON string `cache_session`
in each `/v1/chat/completions` request, together with the full message
history. Use exactly 32 lowercase hexadecimal characters and keep the
value private. Both streaming and ordinary responses report a hit in
`usage.prompt_tokens_details.cached_tokens`. `prompt_tokens` still counts
the full input. Omit the key to bypass the checkpoint. Supplying a key
without enabling the feature returns HTTP 400.

Use this only with trusted clients. The server has no authentication:
the caller supplies the key and must keep it distinct across users.
One eligible conversation can evict another. The checkpoint holds prompt
IDs and device state in memory until replacement or shutdown. It has
no disk persistence, expiry or secure erase.

## What is reused

Single-slot Qwen4 M4, FP16 KV, positive depth, context above 4,096.
The server allocates one checkpoint under the existing GPU cap and
reserve checks. It saves only the first **non-final** prefill chunk.
With DFlash2 this means 4,096 rows; plain MTP can select 8,192 instead.
Reuse requires the same session, identical first chunk length and exact
equality of every ID in it. A change inside that chunk causes a miss.
The suffix always runs through normal prefill and produces a fresh seed.

After reset the engine installs the new prompt history and restores
GDN state, convolution and PLE histories, each attention head's K/V,
index keys and pooled keys with their valid counts. The MTP checkpoint
includes the last hidden row and one fewer KV position. Deferred decode
rings remain empty. DFlash2 also needs its 2,048-position ring when
the suffix is shorter than that window. A checkpoint captured without
warming the ring cannot satisfy a later request that needs it. Device
copies are ordered on the inference stream. A callback cancellation
invalidates the matching key.

## Reproduction

```sh
scripts/run_build.sh -- cmake --build build --target gungnir-prefix-check gungnir-serve gungnir-concurrent
scripts/run_gpu.sh -- build/gungnir-prefix-check "$MODEL" "$DRAFT"
scripts/run_gpu.sh -- build/gungnir-prefix-check "$MODEL"
```

For timing, run the server above under `scripts/run_gpu.sh --bench`
and use `build/gungnir-concurrent local 3 --prefix` in a second terminal.
Use an isolated server: the synthetic fixture uses a public test key.
Each group sends the same request without the key, twice with it and
once without it. Group zero primes the checkpoint. Subsequent groups
change the department number near the end of the prompt. The client
requires length termination, 32 output tokens, matching serialized
content deltas and the expected hit counts.

## Results

Starting point `d941ae7`, gfx1151, original Qwen4-35B-A3B-UD-Q4_K_XL,
FP16 KV. The single-slot DFlash2 server reported 24.92 GiB of engine
allocations at startup. The checkpoint accounts for approximately
175 MiB including 10 MiB of draft ring. Plain MTP with an 8,192-row
arena can reserve about 267 MiB. These are allocation sizes, not
device-wide peak memory measurements.

### Live streaming

The 5,138-token HTTP fixture reused 4,096 tokens. All six timed
hits agreed with their uncached controls. Six samples per mode,
three ABBA groups after warmup, milliseconds:

| Client measurement | Bypass min / median / max | Hit min / median / max | Median reduction |
|---|---:|---:|---:|
| First nonempty content | 1,679 / 1,681 / 1,702 | 434 / 436 / 447 | 74.1% |
| Complete response | 1,971 / 1,999 / 2,037 | 726 / 752 / 760 | 62.4% |

The first keyed request missed (1,611 ms to first content). Malformed
and duplicate session keys returned HTTP 400. Both timed modes used
the same warm server, with the checkpoint allocated; bypass recomputed
all rows. This measures the effect of a hit, without estimating the
population hit rate or the cost of enabling the feature on unrelated
traffic. A prompt of 4,096 tokens or less saves **zero** work on this
server. That includes every Phase 37 synthetic conversation.

### Growing chat history

A separate non-streaming check used the same 380 inventory records
in a system message. At each turn ask for a report on the next shelf,
run once without a key and once with the conversation key, compare
the complete `choices` arrays and append the actual assistant reply.
All four pairs matched, with 32 generated tokens per request.

| Turn | Input tokens | Reused | Bypass seconds | Keyed seconds |
|---|---:|---:|---:|---:|
| 1 | 5,141 | 0 | 1.896 | 1.876 |
| 2 | 5,198 | 4,096 | 1.860 | .661 |
| 3 | 5,255 | 4,096 | 1.902 | .665 |
| 4 | 5,312 | 4,096 | 1.907 | .665 |

These are single observations of total client latency in fixed order.
The streamed ABBA panel above provides the paired first-text comparison.

### Fidelity

The full-model probe compared all 248,320 final logits for prompts of
4,097, 4,100, 4,101, 4,683 and 6,200 tokens. Both MTP and DFlash2
matched their own cold runs exactly, with finite scores and identical
32-token greedy continuations at each length. This covers tiny suffixes
on both sides of the four-row decode cutoff and a suffix longer than
the draft window. Changing the session or editing the last ID of the
first chunk forced a miss. Cancellation on the first callback forced
the next matching request to prefill again.

Shortening a fresh 6,200-token prompt to 4,200 correctly missed
with DFlash2 (missing draft history) and hit with plain MTP. At 8,200
tokens both configurations reproduced all 32 cold output IDs, restoring
4,096 and 8,192 rows respectively. The integrated build passed 43/43
CTests and matched the 300-token frozen oracle with zero top-k KL
and zero maximum error.

The independent FP32 goal remains open. Exact replay checks whether
reuse changes Gungnir's existing answers. It cannot resolve the
[22 winner differences and 438 KL exceedances](phase37.md) in the
2,112-position external comparison. No new inference arithmetic or
reference fixtures were introduced.
