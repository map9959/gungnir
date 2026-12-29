# Attention layout and routed prefill

[Qwen4 history](../README.md) · [Qwen4 time to first text](../latency.md)

## Dense attention value transpose

The 5,436-row trace spent 44.71 ms across ten dense attention
calls on the initial 2,048 rows (0.231 GB raw fetches, 256 VGPRs
and 28,544 bytes LDS per block). In the FP16 value transpose, 16
adjacent lanes wrote halfwords eight channels apart at a 36-half
stride. Their 144-word spacing hit just two of 32 banks. Group
four positions per lane to write each column as a 64-bit vector.
Keep the WMMA and softmax order and the existing Q8 KV path.
Compare two layouts:

1. XOR each channel index with its 16-channel group number to
   permute the stores across 16 pairs of banks.
2. Add one 36-half row per 16 channels (576 bytes per block).
   Starting rows 0, 8, 17, 25, … cover the same 16 bank pairs,
   with constant offsets for each lane's eight stores.

Both passed `flash-stride`, including a 33-row uniform causal
average with distinct values per channel, position and KV head.
Both matched the 300-token oracle with zero top-k KL and maximum
error. Compare shared libraries on identical random inputs at
bases 0 and 67 and 14 lengths from 1 to 2,051. All 28 BF16 outputs
were finite and exact in each comparison.

Time the complete BF16 attention call with HIP events. Each cell
is the median of five intervals after one warm interval, with 128
calls per interval through 512 rows and 15 above that. Run the
original against XOR, then XOR against padding in a separate ABBA.

| A → B | Rows | A1 ms | B1 | B2 | A2 | Change |
|---|---:|---:|---:|---:|---:|---:|
| Original → XOR | 128 | 0.0595 | 0.0576 | 0.0576 | 0.0601 | −3.58% |
| | 512 | 0.3539 | 0.3206 | 0.3107 | 0.3480 | −10.07% |
| | 1,024 | 1.3133 | 1.1518 | 1.1513 | 1.3164 | −12.42% |
| | 2,048 | 4.4643 | 3.7700 | 3.9269 | 4.5455 | −14.57% |
| | 2,051 | 4.6627 | 4.0018 | 4.0051 | 4.6819 | −14.31% |
| XOR → padded | 128 | 0.0575 | 0.0560 | 0.0560 | 0.0576 | −2.64% |
| | 512 | 0.3234 | 0.3096 | 0.3043 | 0.3077 | −2.72% |
| | 1,024 | 1.1457 | 1.1068 | 1.1087 | 1.1471 | −3.37% |
| | 2,048 | 3.7672 | 3.5857 | 3.7056 | 3.8867 | −4.74% |
| | 2,051 | 3.9818 | 3.8126 | 3.8183 | 3.9950 | −4.34% |

Both comparisons improved in both pairs at each length. Static
scratch loads and stores went from two to 20 with XOR and back
to eight with padding. At 2,048 rows padding saved 0.181 ms per
call against XOR. Measure retrieval over HTTP against each trial's
own control before selecting a layout.

### Retrieval with XOR indexing

Against `2819403`, the XOR candidate passed 43/43 CTests, both
prefix replays and all six paired prefill bounds. All 716 frozen
tokens matched with zero top-k KL and maximum error. All 73 finite
logit rows and 1,168 continuation IDs matched.

| Retrieval, 20 requests | A1 s | B1 s | B2 s | A2 s | Change |
|---|---:|---:|---:|---:|---:|
| Server prefill | 22.106 | 22.000 | 21.966 | 22.127 | −0.60% |
| HTTP completion | 23.810 | 23.701 | 23.670 | 23.833 | −0.57% |

All 80 replies matched frozen content, stops and usage. Per leg,
75,708 inputs, 140 outputs, 35 passes and 113 proposals with 101
accepted. Counts matched per request. No storage reads or major
faults. Completion improved by 135.5 ms per panel, or 6.78 ms
per request. All 20 improved by mean and 19 in both pairs. At
5,434 inputs one request took 12.4 ms longer in the first pair
and 19.7 ms less in the second. Each group of five at about
2,135, 3,235, 4,335 and 5,435 inputs improved in both pairs.

### Retrieval with padding

**Keep the padded FP16 transpose (`4b7df7d`).** Against `187e2b8`
it passed the same 43 CTests, both prefix replays, six paired
prefill bounds, 716 oracle tokens with zero top-k KL and maximum
error, 73 finite logit rows and 1,168 continuation IDs.

| Retrieval, 20 requests | A1 s | B1 s | B2 s | A2 s | Change |
|---|---:|---:|---:|---:|---:|
| Server prefill | 22.133 | 21.923 | 21.960 | 22.094 | −0.78% |
| HTTP completion | 23.801 | 23.584 | 23.626 | 23.757 | −0.73% |

All 80 replies matched the frozen content, stops and usage. Each
leg reproduced the same per-request counts as the XOR trial, with
zero storage reads and major faults. Completion fell by 216.9 and
131.6 ms, averaging 8.71 ms saved per request. All 20 improved by
mean and 18 in both pairs. The second pair lost 3.6 and 1.9 ms on
two requests. All four length groups improved in both pairs.

The two HTTP trials used different controls. Choose padding based
on the direct operator comparison, fewer scratch instructions and
consistent HTTP gains against its own control. The extra 576 bytes
leave room for two blocks in 64 KiB of LDS.

## Contiguous stores for routed down projections

At 4,096 rows the 16 Q5_K and 24 Q6_K down projections took
40.15 and 66.43 ms (1.39 and 4.12 raw GB of fetches). The
[earlier scatter](../../history/24-26-accuracy/phase24-500.md#operator-screens) exchanged
results between half-waves. Instead, within each group of 16,
map weight column `2i + h` to output channel `8h + i`. Each
lane then owns eight consecutive BF16 results. Keep the global
scatter, K order and rounding unchanged. For both formats,
disassembly replaced 80 halfword LDS stores with ten vector
stores at 160 rows, and 64 with eight at 128. No scratch.

The trial passed 43/43 CTests, both prefix replays and all six
paired prefill bounds. All 716 oracle tokens matched with zero
top-k KL and maximum error. All 73 finite logit rows and 1,168
continuation IDs matched. Against `0738177`, short prefill time
changed by +0.007% at 5–64 rows, −0.052% at 65–128 and −0.065%
at 129–512. Only 7/33, 5/15 and 9/30 repetitions respectively
were faster in both pairs.

**Exclude the first retrieval timings.** All 80 responses matched
content, stop and usage. Each leg used 75,708 inputs, 140 outputs,
35 passes and 113 proposals with 101 accepted. No major faults.
A1 read 18.40 MB in prefill and 1.09 MB in decode, the other legs
zero. The first request alone accounted for 50.0 ms of the first
pair's 101.1 ms prefill difference. The second pair saved 6.9 ms
in prefill and 10.0 ms in completion over all 20 requests, with
11 faster on each metric.

Repeat against `0738177` after warming all 20 retrieval requests.
The candidate also contains `bef330f`'s multi-slot ring reservation,
which is inactive on this single-slot workload. All 80 timed
responses and per-request counts matched. No storage reads or major
faults in either prefill or decode.

| Summed seconds | A1 | B1 | B2 | A2 | Faster in both pairs |
|---|---:|---:|---:|---:|---:|
| Prefill | 21.8292 | 21.7838 | 21.7976 | 21.7569 | 7/20 |
| HTTP completion | 23.0998 | 23.0540 | 23.0662 | 23.0252 | 6/20 |

**Reject the channel remapping.** The first pair saved 45.81 ms
to completion and the second lost 41.07 ms. The mean saving of
0.01% gives no convincing reason to change the layout.

## Q6_K scale loads in routed prefill

At 53 and 97 input tokens the 24 routed Q6_K down projections
cost 9.59 and 12.01 ms, with 2.38 and 3.01 raw GB fetched. The
4,096-row trace spent 66.43 ms here (4.12 raw GB). Both tile
sizes loaded the 16 scale bytes as eight halfwords and read the
shared FP16 multiplier twice per superblock. Load the scales as
one unaligned vector and the multiplier once before processing
either half. Retain the 210-byte stride, FP32 product, BF16
rounding and WMMA order.

Disassembly of both tile sizes showed 11 → 2 static global
halfword loads apiece, one additional 128-bit load and no scratch.
The trial passed 43/43 CTests, six paired prefill bounds, 716
oracle tokens with zero top-k KL and maximum error, 73 finite
exact logit rows and 1,168 continuation IDs. Compare short prompts
against `187e2b8` with three warm measurements at each length:

| Prompt rows | A1 ms | B1 ms | B2 ms | A2 ms | Mean change |
|---|---:|---:|---:|---:|---:|
| 5–64 | 63.429 | 63.426 | 63.476 | 63.539 | −0.05% |
| 65–128 | 90.798 | 90.755 | 90.749 | 90.847 | −0.08% |
| 129–512 | 147.763 | 147.692 | 147.713 | 147.788 | −0.05% |

The two pairs saved 0.037 and 0.075 ms per request. Nine of 26
lengths improved in both pairs. These lengths use 128-row tiles.

**Exclude the first retrieval timings.** All 80 responses matched
content, stop and usage. Each leg used 75,708 inputs, 140 outputs,
35 passes and 113 proposals with 101 accepted. No major faults.
A1 read 33.71 MB in prefill and 0.63 MB in decode; the other legs
read zero. The first prompt accounted for 95.1 ms of the first
pair's 103.5 ms HTTP difference. The second pair saved 1.8 ms in
prefill and 5.9 ms in completion across 20 prompts. The five
longest prompts together took 20.8 and 3.3 ms longer in the two
pairs.

Repeat against `187e2b8` after a full retrieval warmup. All 80
timed replies matched the frozen content, stop and usage. Each
request reproduced its pass, proposal and acceptance counts.
Storage reads occurred only during warmup. No major faults.

| Summed seconds | A1 | B1 | B2 | A2 | Faster in both pairs |
|---|---:|---:|---:|---:|---:|
| Prefill | 22.0789 | 22.0657 | 22.0869 | 22.0593 | 6/20 |
| HTTP completion | 23.7440 | 23.7263 | 23.7497 | 23.7237 | 4/20 |

**Reject the scale-load change.** Completion saved 17.78 ms in
the first pair and lost 26.01 ms in the second. The five longest
requests together took 1.28 and 8.38 ms longer. The small short
prefill gains did not carry over to retrieval.

---

[Previous: Deferred MTP work and packed activations](packed-state.md) · [All chapters](../latency.md) · [Next: Short Q8, expert and GDN kernels](short-kernels.md)
