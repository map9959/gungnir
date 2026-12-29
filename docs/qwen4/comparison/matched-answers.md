# Identical answers and fixed continuations

[Qwen4 history](../README.md) · [Matched Qwen4 comparisons with Loom](../comparison.md)

## Complete answers at `bef330f`

Repeat the [interrupted natural panel](../latency/matched-streams.md#interrupted-natural-panel)
in G/L/L/G order. Both Loom warmups succeeded. All 800 non-streaming
requests returned HTTP 200 and reproduced each engine's frozen text,
natural stop and usage. Each leg used 87,513 input tokens. The
[quality grades](../../history/34-43-serving/phase41.md#natural-answers-gung-563) still apply.
Loom's peak sampled VRAM plus GTT was 29.33 GiB.

| Summed client seconds | n | G1 | L1 | L2 | G2 | Mean G / L | G faster by mean / in both pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full panel | 200 | 98.707 | 103.119 | 102.125 | 98.015 | 98.361 / 102.622 | 133 / 125 |
| Identical answers | 138 | 47.114 | 47.396 | 47.432 | 47.111 | 47.112 / 47.414 | 93 / 86 |
| Different answers | 62 | 51.594 | 55.723 | 54.694 | 50.904 | 51.249 / 55.208 | 40 / 39 |
| Retrieval (within identical) | 20 | 23.236 | 23.328 | 23.313 | 23.236 | 23.236 / 23.321 | 13 / 13 |

Gungnir finished the full panel **4.15% sooner** with 8,282 vs
8,850 output tokens. The 62 different answers accounted for 3.959
of the 4.261 seconds saved. On identical answers, both engines used
83,408 inputs and 2,872 outputs. Gungnir finished **0.64% sooner**,
saving 283 and 321 ms in the two pairs.

| Domain | Identical / total | Output tokens G / L | Mean seconds G / L | G faster by mean |
|---|---:|---:|---:|---:|
| C++ generation | 21 / 30 | 2,763 / 2,886 | 15.793 / 16.191 | 9 |
| C++ repair | 12 / 20 | 1,455 / 1,676 | 11.654 / 13.576 | 5 |
| Mathematics | 11 / 25 | 434 / 669 | 4.528 / 5.845 | 24 |
| Logic | 14 / 20 | 90 / 48 | 2.301 / 2.202 | 19 |
| Structured data | 23 / 25 | 278 / 268 | 3.587 / 3.580 | 16 |
| Multilingual | 25 / 25 | 78 / 78 | 2.393 / 2.753 | 25 |
| Retrieval | 20 / 20 | 140 / 140 | 23.236 / 23.321 | 13 |
| Conversation | 12 / 15 | 67 / 65 | 1.920 / 1.897 | 10 |
| Writing | 0 / 20 | 2,977 / 3,020 | 32.949 / 33.258 | 12 |

The 25 multilingual answers saved 359 ms. The other 113 identical
answers together cost about 57 ms more. C++ used 344 fewer output
tokens and won only 14 of 50 requests by mean. Keep the fixed-work
coding target separate.

Both Gungnir legs matched `187e2b8` per request, with 2,456 passes,
8,089 proposals and 5,699 accepted. Neither recorded major faults.
Decode reads differed (293.26 vs 23.27 MB) and verification took
52.587 vs 51.988 s. Excluding requests with over 1 MB of combined
prefill and decode reads in either Gungnir leg retained 159 answers.
Gungnir finished these in 50.616 vs 51.715 s (−2.12%), ahead in
both pairs. All 138 identical answers remained, with 5.02 and
0.32 MB read in total.
The [two-order streaming comparison](../latency/matched-streams.md#reverse-order-streaming-at-bef330f)
measures a separate endpoint.

### Non-streaming completion in both orders

Repeat the comparison at `bef330f` in L/G/G/L order. All 800
responses reproduced each engine's frozen text, natural stop and
usage. Across both orders the same 138 answers matched between
engines, including 2,872 generated tokens per leg. Gungnir repeated
its per-request proposal counts. Reverse-order prefill recorded
zero storage reads; decode read 126,976 and zero bytes, with no
major faults. Loom's peak sampled VRAM plus GTT was 29.15 GiB.

| Order | Identical 138, mean seconds G / L | G time saved per pair, ms | Full 200, mean seconds G / L |
|---|---:|---:|---:|
| G/L/L/G | 47.112 / 47.414 | 283 / 321 | 98.361 / 102.622 |
| L/G/G/L | 47.100 / 47.197 | 136 / 59 | 97.847 / 101.660 |
| Both | 47.106 / 47.306 | 200 on average | 98.104 / 102.141 |

**Gungnir finished the identical panel faster in all four pairs**
(−0.42% pooled). It finished 90 of 138 requests faster by mean
and 83 faster every time. All 138 survived the storage check across
four Gungnir legs. The full panel improved 3.95%, with 568 fewer
generated tokens per leg. The 159 requests surviving the same
storage check took 50.588 vs 51.578 s (−1.92%).

The lead depends on the request mix. The 25 multilingual answers
saved 346 ms on average (2.392 vs 2.738 s), winning every comparison.
The other 113 identical answers together took 147 ms longer
(44.714 vs 44.567 s). The 33 identical C++ replies took 13.806 vs
13.404 s (+3.00%), with five faster by mean. Retrieval saved 52 ms
on average (23.239 vs 23.291 s), just 5 ms in the last pair. These
are repeat measurements of one frozen panel. Check newer integrated
builds separately.

## Fixed continuation capture at `cad2f6c`

The integrated [padded attention transpose](../latency/attention.md#retrieval-with-padding)
passed 43 CTests, both prefix replays, six paired multi-prefill
bounds and the scheduler checks. All 716 oracle tokens matched
with zero top-k KL and maximum error. The 73 finite logit rows and
1,168 continuation IDs matched. Each of three 196-cycle four-slot
runs reproduced all 1,315 IDs and 784 counts.

**Exclude the timing comparison.** The second Loom warmup in
G/L/L/G order returned `curl` 52 with an empty response. Status
before warmup showed ready, admission open and zero compilation
errors. The log contained only the ready event. Peak sampled
VRAM plus GTT in that leg was 28.66 GiB. The last sample came
5.93 s after the first above 2 GB VRAM. The cause remains unknown.
The completed Loom leg also recorded 1.046 GB of process reads
across the client run, including the client warmup. Gungnir had
zero timed decode reads or major faults.

### Same token count, different text

Keep the two completed legs for a diagnostic. Both produced
56 responses of 512 tokens, with 3,489 prompt tokens per leg.
Passes and accepted proposals summed to 511 on each request. Gungnir
matched all frozen content deltas. For each engine concatenate
the decoded JSON content strings before comparing: one stream
can group several tokens into an event. Count the common prefix
in Unicode code points, without normalizing whitespace.

Only **six of 56** continuations matched exactly: the order CSV,
triangle, squares and cubes, and all three additional tables.
None of the eight code continuations matched. These are single
observations per engine. Equality of visible text does not prove
equality of token IDs.

| Original prompt | Common prefix | Passes G / L |
|---|---:|---:|
| Rust parser | 304 | 140 / 204 |
| Priority queue | 20 | 189 / 200 |
| Interval tree | 58 | 195 / 153 |
| Event streams | 354 | 151 / 145 |
| Forest | 6 | 125 / 116 |
| Conversion | 189 | 88 / 90 |
| Squares and cubes | 680 (identical) | 77 / 78 |
| Amortization | 258 | 88 / 86 |
| Fibonacci | 3 | 120 / 113 |
| Dates | 0 | 99 / 90 |

For the dates request, Gungnir began with an introduction and
Loom opened a Markdown fence. Fibonacci diverged after “To ”.
These two requests account for 16 extra passes here, as in the
[earlier comparison](draft-network.md#dense-verification-overlap-0738177).
The captures establish different histories on this run only.
The throughput targets still apply to the entire fixed panel.
Repeat all four legs on the integrated build with diagnostics
on warmup failure.

### Fixed-work warmup failure at `15f2974`

The merged recent-ID build passed 43 CTests, both checkpoint
replays, six multi-prefill bounds, the oracle and continuation
checks, and scheduler and width-eight parity. The first 56 fixed
responses matched the reference deltas. All 10,578 passes plus
18,038 acceptances accounted for the 28,616 decode tokens. The
server recorded 4,751,360 bytes of decode reads and no major faults.

**Exclude this comparison.** The first Loom warmup returned no
answer. The post-failure status reproduced [the streaming warmup
error](../latency/matched-streams.md#interrupted-streaming-comparison-at-1b1c573):
registration changed from ready to failed, code 8, “model residency
is waiting for capacity”. Both failures reported a peak retained
allocation of 29,504,909,312 bytes against the 30,601,641,984-byte
elastic pool limit. The peak sampled VRAM plus GTT here was
28.68 GiB. The samples do not establish which allocation failed.
Keep the budget and warmup unchanged for a fresh four-leg comparison.

---

[Previous: Draft network and dense verification](draft-network.md) · [All chapters](../comparison.md) · [Next: Six-bit drafting and compact confidence](draft-precision.md)
