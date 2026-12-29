# Deferred MTP work and packed activations

[Qwen4 history](../README.md) · [Qwen4 time to first text](../latency.md)

## Internal GDN state layout

The 5,436-token trace (4,096 + 1,340) recorded 330 C16 scans
taking 108.15 ms, 3.96 raw GB of fetches, 192 VGPRs and no
scratch. At nine internal boundaries per layer each wave stores
and reloads FP32 state with adjacent lanes 128 floats apart.
Test storing each register across all 512 threads consecutively.
Keep the original layout on entry and exit and preserve C16 cuts.

Against `2819403`, the boundary test passed with aligned splits
through 1,027 rows. The [operator replay](../../history/24-26-accuracy/phase24-511.md#qualification)
matched FP32 outputs, packed words, history and state for both
convolution widths and gates at all 12 lengths. All 300 oracle
tokens matched with zero top-k KL and maximum error.

| Rows | A1 ms | B1 | B2 | A2 | Change |
|---|---:|---:|---:|---:|---:|
| 4,047 | 2.7425 | 2.8164 | 2.8173 | 2.8066 | +1.52% |
| 4,096 | 2.8107 | 2.8524 | 2.8811 | 2.9164 | +0.11% |

**Reject the layout.** Each leg timed 12 calls after warmup.
Both pairs slowed at 4,047 rows and the direction reversed
between pairs at 4,096. Skip HTTP qualification.

## Defer MTP prompt projections beyond the dense attention window

The [4,096-row MTP setup](first-token.md#publish-the-first-verified-id-while-preparing-speculation)
costs 22.17 ms. After position 2,051
DFlash2 does not use the MTP vote, so only a subsequent switch to
MTP needs the prompt keys and values. Save the FP32 trunk rows in
the unused draft feature space after warming the ring. At 220 GB/s
the extra 128 MiB read and write should cost about 1.2 ms. Test
whether this saves about 20 ms for a short answer, while preserving
the original prompt projection shape and accepted-token updates
when an answer does switch. Keep checkpoint creation synchronous.

**Keep the deferral for complete, cold, single-chunk prompts from
2,052 rows** with adaptive DFlash2, an empty session and output limit
above one. Use the spare feature rows after the first eight, without
allocating more memory. Write each committed suffix at its usual MTP
position, postponing pooling until the prompt is present. On fallback
restore the original prompt projections without advancing the current
hidden state or position. Exclude the restore cost from the first
MTP width decision, but count it in elapsed time.

43/43 CTests, both prefix replays and all six paired prefill bounds
passed. All 716 oracle IDs matched with zero top-k KL and maximum
error, as did the 73 finite logit rows and 1,168 continuation IDs.
Compare 64 output tokens after eager checkpoint setup and cold
generation. Each run switched after three DFlash2 passes. Output IDs,
total cycles and draft counts agreed at 2,051 (25/60), 2,052 (26/56),
2,053 (26/53) and 4,096 (19/49).

| Retrieval, 20 requests | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Client HTTP completion, s | 23.614 | 23.243 | 23.288 | 23.687 |
| Server prefill, s | 21.917 | 21.946 | 21.986 | 21.986 |

Against `2819403`, all 80 natural responses matched frozen content,
stops and usage. Each leg used 75,708 prompt tokens, 140 outputs,
35 passes and 113 proposals with 101 accepted. No major decode faults.
Mean HTTP completion fell from 23.650 to 23.266 s (−1.63%). All 20
improved in both pairs. Early callback delivery already moved these
projections past the first token. This comparison measures completion.

### Integration with the draft network (`7becb28`)

Repeat the checks after adding the [two draft network changes](../proposals/draft-network.md#combined-draft-network-comparison).
All 43 CTests, both prefix replays and six paired prefill bounds
passed. The 716 oracle tokens matched with zero top-k KL and
maximum error. All 73 finite logit rows and 1,168 continuation IDs
matched. At all four lengths above, eager and cold generation each
ran three DFlash2 passes before switching. The 64 output IDs per
request matched across modes, with unchanged cycle and proposal
counts at every length. The four-stream smoke test used fixed
tables and does not measure changing essay throughput.

### Keep deferred MTP prompt rows in place

At 4,096 rows, saving the residuals before decoding reads and
writes 128 MiB each way. Try placing the decode workspace and
rollback buffers after the residuals when both fit in the existing
prefill allocation. Keep graph addresses fixed and use eager setup
if there is insufficient space. Across 75,708 retrieval prompt tokens,
avoiding the copies could save 22.6 ms at 220 GB/s.

Compare against `f35a302` at 12,288 context with prefix caching
disabled. Use shelf records ending in a request for the history
of the printing press. Force eager setup with a nonempty session,
then repeat with an empty session. Generate 64 tokens ignoring
stops, checking every callback. Both modes handed off to MTP.

| Prompt rows | DFlash2 passes (32 GiB / 28 GiB) | Total passes | Proposals |
|---|---:|---:|---:|
| 2,051 | 3 / 3 | 25 | 60 |
| 2,052 | 3 / 3 | 26 | 56 |
| 2,053 | 3 / 3 | 26 | 53 |
| 4,096 | 3 / 3 | 19 | 49 |
| 4,224 | 3 / 3 | 25 | 51 |
| 4,225 | 4 / 3 | 26 | 60 |
| 5,436 | 3 / 3 | 30 | 62 |
| 6,144 | 3 / 3 | 28 | 54 |
| 6,145 | 3 / 3 | 27 | 59 |

Both builds allocated 25.428 GiB by default and 25.074 GiB under
the 28 GiB cap, retaining the 2 GiB reserve. Explicitly limiting
prefill to 4,096 rows reproduced the lower allocation, IDs and
counts. Across 108 complete runs, eager and cold generation agreed
on IDs, pass and proposal counts, acceptances and per-depth counts.
At each configuration the builds matched on allocation, output IDs,
DFlash2 passes, total passes and proposals. At 4,225 and 6,144 rows,
cancelling after 1, 3 or 25 callbacks reproduced the eager prefix
in all 36 cases.

The trial passed 43 CTests, both prefix replays and all six paired
prefill bounds. The 716 oracle tokens matched with zero top-k KL
and maximum error. All 73 finite logit rows and 1,168 continuation
IDs matched. For retrieval, warm up on the 20 requests once, then
compare against `f35a302` at 8,192 context in ABBA order.

| Retrieval, 20 requests | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Client completion, s | 22.942 | 22.976 | 22.920 | 22.934 |
| Server prefill, s | 21.676 | 21.729 | 21.672 | 21.666 |
| Server time after prefill, ms | 1,221 | 1,200 | 1,202 | 1,221 |

All 80 timed replies matched frozen content, stops and usage.
Every leg took 35 passes and accepted 101 of 113 proposals.
No timed storage reads or major faults. The server interval
after prefill improved on 18 of 20 requests twice, saving 20.6
and 19.3 ms in total. Prefill took 52.3 and 5.9 ms longer.
Client completion rose 34.1 ms then fell 13.7 ms (+0.04% pooled);
11 of 20 requests finished faster twice. **Keep the existing
copy.** The measured saving after prefill did not translate to
a repeatable reduction in completion time.

## Keep packed HC output on layers without draft taps

At 4,096 rows, the trace has 40 separate activation transposes
before the wide input projections (3.68 ms, 336 raw MB). The draft
network reads row-major features at five layers. Use the existing
direct K32 stores on the other eligible GDN layers instead of
disabling them for the entire prompt. Saving 23 transposes at
the mean cost would recover 2.1 ms before producer effects. Keep
attention, the five taps and the initial unnormalized layers on
their existing paths.

**Keep the direct stores.** Against `2819403`, 43/43 CTests, both
prefix replays, six paired bounds and all 716 frozen tokens passed
with zero top-k KL and maximum error. All 73 finite logit rows and
1,168 continuation IDs matched. The 80 retrieval responses matched
content, stops and usage. Per leg: 35 passes, 113 proposals, 101
accepted, zero major decode faults.

| Retrieval, 20 requests | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Client HTTP completion, s | 23.666 | 23.626 | 23.620 | 23.681 |
| Server prefill, s | 21.973 | 21.928 | 21.920 | 21.984 |

Mean prefill fell 54.6 ms (−0.25%) and completion fell 49.7 ms
(−0.21%). Completion improved on 16 requests by mean and 15 in
both pairs. The gain is small but requires only reusing the tap
condition at dispatch.

## Reuse packed activations for the router and shared expert

The 4,096-row trace spent 29.94 ms (481 raw MB) on 40 BF16 router
projections and another 6.39 ms (336 raw MB) transposing the same
inputs for shared gate/up after the routed experts. Pack the input
once, immediately after HC, in its consumed normalization buffer.
Use consecutive K32 reads for both router operands, preserving
the K16 accumulation order. The shared expert can reuse that copy
after routed down. A 25% router improvement would save 7.5 ms
per request before charging the small weight transpose.

**Keep reuse from 1,024 rows.** The 8,192 BF16 elements per row
in the normalized HC buffer cover the packed input plus either
the 256 router rows or the 1,024 expanded gate/up rows. Routed
outputs start beyond that buffer. The shared expert overwrites
only the dead router weights. No increase in workspace.

The router matched the reference at 1,024, 1,025, 4,047 and 6,144
rows and the shared gate/up output matched both with and without
input reuse. 43/43 CTests, both prefix replays and six paired bounds
passed. The 716 frozen IDs matched with zero top-k KL and maximum
error. All 73 finite logit rows and 1,168 continuation IDs matched.

| Retrieval, 20 requests | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Client HTTP completion, s | 23.631 | 23.410 | 23.388 | 23.643 |
| Server prefill, s | 21.928 | 21.710 | 21.687 | 21.946 |

Against `2819403`, mean prefill fell 1.09% and completion fell
1.01%. Both improved on all 20 requests in both pairs. All 80
responses reproduced frozen content, stops and usage; per leg,
35 passes, 113 proposals, 101 accepted and no major decode faults.

### Combined streaming comparison at `b69babb`

**Exclude the first L/G/G/L attempt.** The last Loom server
reported ready with admission open and no compilation errors.
After the 15-second readiness delay its warmup returned an empty
HTTP reply (`curl` 52). The server log contained only the ready
event. Sampled VRAM plus GTT peaked at 28.57 GiB in that leg.
The cause is unknown.

The first three legs reproduced all 414 frozen responses, natural
stops and usage. Both Gungnir legs matched the `2819403` per-request
counts (512 passes, 2,678 proposals and 2,257 acceptances per leg).
Preserve those checks and discard the timings. Repeat the full
sequence with the same preset, memory budget and warmup.

**Exclude the repeat as well.** All 414 measured responses again
passed validation. The two Gungnir legs reproduced the counts above
per request, with zero major faults or storage reads. The last Loom
warmup again returned `curl` 52, with zero bytes in the answer file
and only the ready event in the server log. Its peak sampled VRAM
plus GTT was 28.68 GiB. Across both attempts and the interrupted
natural panels at `187e2b8` and `bef330f`, the last sample came
6.66–6.69 seconds after the first sample above 2 GB of VRAM.
Sampling every 200 ms cannot rule out a shorter spike. Successful
warmups also took around this long to load the weights. Keep this
build's isolated retrieval results separate from the later matched
streaming comparison.

---

[Previous: Greedy selection and early streaming](first-token.md) · [All chapters](../latency.md) · [Next: Attention layout and routed prefill](attention.md)
