# Draft encoder batching and Q8 precision

[Qwen4 history](../README.md) · [Qwen4 time to first text](../latency.md)

## Batch complete groups in the draft encoder

The 5,436-row trace used 24.52 ms and 1.01 raw GB for
3,400 KV projections, versus 21.48 ms and 3.86 raw GB for 340
input projections. After skipping overwritten rows, 128 complete
groups remain. Each KV projection launches only 16 blocks. Batch up
to eight groups in the same grid, placing adjacent groups on the
same weights and retaining the eight-wave reduction. Halving KV
time alone would save about 4.6 ms per retrieval request. Compare
the final partial group through the original dispatch.

**Keep the batched encoder.** Verify both Q8_0 projection shapes
at every multiple of 16 from 32 through 128 against independent
16-row calls, including guards around the outputs. Keep partial
tails and decode updates on their original path. The additional
scratch is 3.20 MiB per drafter, within the existing 24 MiB
allowance for scratch, logits and ring.

The trial passed 43/43 CTests, prefix replay, paired prefill
bounds with and without MTP and all 716 frozen tokens with zero
top-k KL and maximum error. All 52 short and packed-boundary
logit rows were finite and matched, as did 832 continuation IDs.

Repeat the 20 cold retrieval prompts against `f692274` at 8,192
context. All 80 HTTP responses matched the frozen content, stop
and usage. Each leg used 75,708 input tokens, 140 output tokens
and 35 verification passes. Proposal and pass counts agreed per
request. Neither prefill nor decode recorded major faults.

| Summed seconds | A1 | B1 | B2 | A2 | Mean A / B |
|---|---:|---:|---:|---:|---:|
| HTTP | 24.121 | 23.898 | 23.908 | 24.167 | 24.144 / 23.903 |
| Engine prefill | 23.032 | 22.792 | 22.801 | 23.071 | 23.052 / 22.797 |

Each prompt improved in both pairs on both measures. HTTP time
fell 1.00%, saving 12.1 ms per request. This test predates the
extended packed Q8 reader and measures the encoder in isolation.

### Full Q8 dots for DFlash2 prompt history

The input and KV projections above took 46 ms at 5,436 rows
before skipping overwritten groups and batching. Try two full
integer WMMA operations per 32-code Q8 group in place of four
partly filled ones. Apply the scales once per group. This changes
FP32 rounding in the draft ring. Restrict it to complete 16-row
groups in the prompt encoder. Keep partial tails, decode updates
and target verification unchanged.

Both projection shapes passed guard, finiteness, SNR (>120 dB)
and peak-relative error (<2 × 10⁻⁶) checks at every multiple of
16 rows through 128. At 128 rows the 10,240-input projection
measured 134.93 dB and maximum absolute error 4.58 × 10⁻⁵;
the 2,048-input projection measured 139.31 dB and 1.53 × 10⁻⁵.

After one untimed retrieval panel, all four legs completed 20
requests and 35 verification passes apiece.

| Summed ms | A1 | B1 | B2 | A2 | B − A by pair |
|---|---:|---:|---:|---:|---:|
| Client completion | 22,796.6 | 22,758.0 | 22,758.5 | 22,766.1 | −38.6 / −7.6 |
| Engine prefill | 21,528.9 | 21,544.4 | 21,542.3 | 21,497.7 | +15.5 / +44.6 |
| Client minus prefill | 1,267.7 | 1,213.6 | 1,216.2 | 1,268.4 | −54.1 / −52.2 |

Completion improved 0.10% overall. The longest five requests
saved 4.0 ms in one pair and lost 8.4 ms in the other. With
[early delivery](first-token.md#integrated-streaming-checks-2819403), engine
prefill waits for the seed event recorded before the prompt
encoder. Subtracting prefill gives a saving of 2.66 ms per request
on average, including decode and HTTP overhead. This difference
does not isolate kernel time.

Against `2095fea`, the candidate passed 43 CTests, both prefix
replays, six prefill bounds, 716 oracle tokens with zero top-k KL
and maximum error, 73 exact finite logit rows and 1,168 output IDs.
All 80 timed replies matched frozen content, stops and usage. Each
leg used 75,708 inputs, 140 outputs, 113 proposals and 101 accepted.
Per-request counts agreed, with zero timed reads or major faults.
Draft time fell by 54.28 and 54.08 ms. All 20 requests improved
twice on draft and decode time; 15 improved twice on completion.

### Streaming with full Q8 dots

Repeat against `2095fea` with a warm panel and A/B/B/A order.
All 552 measured streams matched the frozen content, stop and
usage. The subsequent proposal-count comparison failed on the
third timed request. Inspect all four legs: each build repeated
its own counts, but four requests differed between builds.

| Request | Input rows | Passes / proposals / accepted A | B |
|---|---:|---:|---:|
| 4 | 93 | 9 / 58 / 52 | 9 / 54 / 52 |
| 31 | 121 | 6 / 38 / 26 | 7 / 37 / 25 |
| 45 | 117 | 11 / 70 / 59 | 11 / 66 / 59 |
| 98 | 56 | 3 / 11 / 10 | 3 / 17 / 12 |

Each leg processed 83,408 inputs and 2,872 output tokens.
All requests satisfied the natural-stop accounting bounds.
Only B1 read from storage (159,744 bytes on 98 and 49,152
on 108). No major faults. Request 31 took 18.0 and 17.4 ms
longer in the engine. Verification of 98 took an extra 68.0
and 12.6 ms, including the first pair's storage activity.

| Completion, summed seconds | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| 73 prompts through 64 rows | 8.509 | 8.558 | 8.514 | 8.504 | +0.34% |
| 45 at 65–512 rows | 15.324 | 15.322 | 15.320 | 15.302 | +0.06% |
| 20 retrieval | 22.981 | 22.945 | 22.938 | 22.991 | −0.20% |
| All 138 | 46.815 | 46.825 | 46.772 | 46.797 | −0.02% |

**Reject the general dispatch.** Completion moved in opposite
directions overall. Retrieval repeated the earlier saving:
each pair saved 54.2 ms of draft time, with all 20 requests
faster on drafting and 17 faster both times on completion.
All retrieval prompts had at least 2,134 inputs and unchanged
proposal counts. Test only full 128-row batches when a single
update covers the entire 2,048-row DFlash2 ring. This leaves
shorter updates and partial tails on the existing arithmetic.

### Full Q8 dots during a complete ring refresh

`0e16969` applies the new accumulation order only when at least
2,048 rows remain after skipping overwritten groups and the current
batch has 128 rows. Optimized and sanitized C++ checked 327,680
combinations of prompt length, chunk limit and checkpoint policy.
On the 138 streamed requests, only the 20 retrieval prompts qualified,
with 16 full batches each. Target verification is unchanged. Rounding
in the draft history can still change proposals on other long prompts.

Against `ee52fac`, all 43 CTests, the 300-token oracle, 47 exact
sweep rows, both prefix replays, six multi-prefill bounds, scheduler
checks and three width-eight repetitions passed. After one untimed
control panel, all 552 timed streams matched frozen content, stop and
usage. Every request reproduced its pass, proposal and acceptance
counts across all legs, including requests 4, 31, 45 and 98. Each
leg used 512 passes and accepted 2,257 of 2,678 proposals, with zero
timed storage reads and major faults.

| Summed time, ms | A1 | B1 | B2 | A2 | B − A by pair |
|---|---:|---:|---:|---:|---:|
| Retrieval first text | 21,628.7 | 21,637.1 | 21,639.6 | 21,643.6 | +8.4 / −4.0 |
| Retrieval draft | 435.9 | 381.9 | 381.5 | 436.6 | −54.0 / −55.1 |
| Retrieval completion | 22,848.4 | 22,797.2 | 22,798.9 | 22,859.2 | −51.1 / −60.4 |
| All 138 complete | 46,429.4 | 46,377.8 | 46,345.9 | 46,459.4 | −51.6 / −113.5 |

All 20 retrieval requests improved twice on drafting and on time from
first text to completion. Eighteen finished sooner twice. Mean retrieval
completion fell 0.24%, with no consistent first-text improvement.
The 118 unaffected requests contributed 0.5 and 53.1 ms of the panel
savings. Keep the estimate specific to retrieval. Test `a8c305d`
against `8c5f4a2` with the compact third-step policy, all 200 frozen
answers and a separate reverse-order non-streaming retrieval comparison.

Both `8c5f4a2` and `a8c305d` reproduced all 200 frozen natural
answers, stops and usage. The pass, proposal and acceptance counts
matched per request (2,469 passes, 7,978 proposals and 5,683
accepted). The 138 shared answers retained the original 512
passes. The runs recorded 0 and 332 MB of reads respectively;
use these single legs for correctness only.

### Reverse-order retrieval with full-ring encoding

Warm each build on all 20 retrieval prompts, then run `a8c305d`
(B), `8c5f4a2` (A), A, B. All 120 replies matched the frozen
text, stop and usage. Each leg used 75,708 input tokens, produced
140 outputs and accepted 101 of 113 proposals in 35 passes. Counts
matched per request, with zero major faults and storage reads.

| Summed ms | B1 | A1 | A2 | B2 | Saved per pair |
|---|---:|---:|---:|---:|---:|
| Server prefill | 21,329.2 | 21,330.4 | 21,338.9 | 21,338.2 | 1.2 / 0.7 |
| Server draft | 379.0 | 432.8 | 432.8 | 380.5 | 53.8 / 52.3 |
| Client completion | 22,529.8 | 22,577.7 | 22,591.7 | 22,537.0 | 47.9 / 54.7 |

All 20 saved draft time twice. Seventeen completed sooner twice
and all 20 improved on average. Completion fell 0.23%, consistent
with the streamed comparison. Retain full-ring encoding at `ee9a762`
and check its interaction with six-bit drafting separately.

---

[Previous: Merged prefill and medium prompts](merged-prefill.md) · [All chapters](../latency.md) · [Next: Greedy selection and early streaming](first-token.md)
