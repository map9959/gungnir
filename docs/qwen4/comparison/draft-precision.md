# Six-bit drafting and compact confidence

[Qwen4 history](../README.md) · [Matched Qwen4 comparisons with Loom](../comparison.md)

## Reverse-order fixed work at `ee52fac`

The integrated build through shared packed FFN inputs passed 43 CTests,
both prefix replays, six multi-prefill bounds, oracle and continuation
checks, and scheduler cancellation and reuse. Three 196-cycle repetitions
matched all 1,315 commits and 784 counts. This comparison predates the
third-step confidence change. Both Loom warmups succeeded with the same
29,184 MiB budget. Run in L/G/G/L order after the unrelated trace
analysis stopped.

All 224 responses had 512 output tokens, with 3,489 prompt tokens and
28,616 timed decode tokens per leg. Gungnir matched every frozen content
delta. Both engines independently reproduced their own visible text,
passes, proposals and acceptances per request. Gungnir took 10,578
passes per leg with 28,897 proposals and 18,038 accepted.

| Decode tok/s | L1 | G1 | G2 | L2 | Pooled G / L | G faster both times |
|---|---:|---:|---:|---:|---:|---:|
| Original code | 132.796 | 133.868 | 134.012 | 135.120 | 133.940 / 133.948 | 2/5 |
| Original tables | 202.945 | 193.316 | 193.480 | 203.528 | 193.398 / 203.236 | 0/5 |
| Original 50 | 105.005 | 111.227 | 111.487 | 107.114 | 111.357 / 106.049 | 33/50 |
| Additional code | 147.096 | 149.178 | 149.697 | 148.432 | 149.437 / 147.761 | 1/3 |
| Additional tables | 229.606 | 228.505 | 228.470 | 229.925 | 228.488 / 229.765 | 1/3 |
| All 56 | 109.884 | 115.997 | 116.266 | 111.989 | 116.131 / 110.926 | 35/56 |

**The original 50 improved 5.00% over Loom but missed 112 tok/s
in both pairs.** With 9,962 passes per run, reaching 112 requires
saving another 0.132 ms per pass on average. The extra six requests
remain outside that goal.

Coding finished 154 ms ahead in the first pair and 156 ms behind in
the second. The [per-prompt decomposition](early-prefill.md#where-the-fixed-work-gaps-come-from)
attributes 853 ms saved to fewer passes (781 vs 818) and 854 ms lost
to higher costs. The priority queue used 173 passes in both Gungnir
legs, also seen in the earlier `15f2974` capture. Its 195 ms advantage
offset a 196 ms deficit on the other four. The Rust parser saved 888 ms
and the interval tree lost 622 ms. Pooling all eight code prompts gives
139.359 vs 138.814 tok/s, again with opposing pair results. Repeatable
coding parity remains open.

Tables took 640 ms longer per panel, 404 ms from extra passes
(472 vs 457) and 236 ms from higher costs. Fibonacci and dates cost
247 and 138 ms more respectively. The eight tables pooled at 205.217
vs 212.434 tok/s. Matching the original five at unchanged yield needs
1.355 ms less per pass.

Across engines, the same [six visible continuations](matched-answers.md#same-token-count-different-text)
matched in both pairs as in the earlier capture. None of the eight code
answers matched. The four matching tables pooled at 226.748 vs 229.014
tok/s. Different greedy histories limit conclusions about kernel speed
from the other comparisons.

Gungnir allocated 24.88 GiB at startup, with no major faults and
7.95 / 0.05 MB of timed decode reads. Loom peaked at 28.82 GiB sampled
VRAM plus GTT. Its process read 1,066 / 228 MB across the two client
runs, including client warmup. Those totals cannot be attributed to
individual requests. Check the next integrated build in the other order.

## Fixed work with six-bit drafting at `93561b5`

Repeat in G/L/L/G order with the same Loom preset and budget. Relative
to `ee52fac`, only the [draft FFNs](../proposals/six-bit.md#six-bit-weights-for-the-dflash2-feed-forward-layers)
use lower precision. Target weights, FP16 KV and greedy verification
are unchanged. This build predates the compact third-step rule.
All 224 replies passed the fixed-work checks. Each engine reproduced
its own visible text on every prompt. The six cross-engine matches
and every common prefix length were unchanged from `ee52fac`. Only
Gungnir request 15 varied in proposal counts between legs: 550 vs
553 proposed, 305 vs 303 accepted and 206 vs 208 passes.

| Decode tok/s | G1 | L1 | L2 | G2 | Pooled G / L | G faster both times |
|---|---:|---:|---:|---:|---:|---:|
| Original code | 135.597 | 133.799 | 133.619 | 133.913 | 134.750 / 133.709 | 2/5 |
| Original tables | 196.357 | 204.214 | 201.955 | 195.092 | 195.722 / 203.078 | 0/5 |
| Original 50 | 111.605 | 106.237 | 105.379 | 111.719 | 111.662 / 105.806 | 34/50 |
| Additional code | 150.963 | 147.312 | 148.057 | 149.312 | 150.133 / 147.684 | 1/3 |
| Additional tables | 230.732 | 230.080 | 229.255 | 230.120 | 230.426 / 229.667 | 2/3 |
| All 56 | 116.453 | 111.100 | 110.274 | 116.501 | 116.477 / 110.685 | 37/56 |

The original 50 beat Loom by 5.53%. Reaching 112 at 9,937 passes
per run still requires 0.070 ms less per pass. Coding finished 253
and 42 ms ahead. The priority queue saved 240 ms on average while
the other four together lost 93 ms. All eight pooled at 140.134 vs
138.628 tok/s, ahead twice. None of the eight visible continuations
matched across engines. Check coding again in reverse order.

The five tables lost 473 ms: [347 ms from counts and 126 ms from
costs](early-prefill.md#where-the-fixed-work-gaps-come-from). Fibonacci accounted for
232 ms. All eight tables averaged 207.438 vs 212.295 tok/s. The four
identical continuations averaged 228.619 vs 228.875 tok/s, one win each.

Gungnir allocated 24.88 GiB, with no major faults. Timed decode read
667 / 584 MB, including 0 / 78 MB on original code and 0 / 19 MB on
original tables. Loom peaked at 29.33 GiB sampled VRAM plus GTT and
read 840 / 764 MB including client warmup. Storage activity limits
comparisons of small changes across runs. The [warmed comparison](../proposals/six-bit.md#warmed-http-comparison-of-six-bit-draft-ffns)
and [streamed completion](../proposals/six-bit.md#six-bit-drafting-with-recent-id-recovery-and-packed-prefill)
support retaining six-bit drafting. `f15bd14` combines it with
compact third-step confidence for the reverse check.

## Isolate compact third-step confidence at `8c5f4a2`

This parallel comparison adds only the [compact confidence rule](../proposals/confidence.md#warmed-http-comparison-of-third-step-confidence)
to `ee52fac`. It predates six-bit drafting and numeric forecasting.
The same G/L/L/G protocol produced 224 valid replies. Both Gungnir
legs agreed on all 56 texts and per-request counts, with 10,670
passes, 28,182 proposals and 17,946 accepted. The six cross-engine
text matches and all common prefix lengths were identical to those
in the six-bit comparison.

| Decode tok/s | G1 | L1 | L2 | G2 | Pooled G / L |
|---|---:|---:|---:|---:|---:|
| Original 50 | 111.878 | 106.559 | 107.009 | 111.888 | 111.883 / 106.783 |
| Original code | 134.070 | 134.713 | 135.055 | 134.076 | 134.073 / 134.883 |
| Original tables | 193.402 | 204.748 | 204.889 | 193.475 | 193.438 / 204.819 |
| All 56 | 116.643 | 111.490 | 111.924 | 116.655 | 116.649 / 111.706 |

Gungnir beat Loom by 4.78% on the original 50 but exceeded the
228.125 s budget by 250 and 229 ms. Coding lost 91 and 138 ms:
the priority queue saved 152 ms on average and the other four
cost 267 ms. Across all eight, code reached 139.538 vs 139.975
tok/s. No code continuations matched between engines.

The five tables lost 734 ms per panel, 403 ms from pass counts
and 331 ms from per-pass costs. Fibonacci accounted for 268 ms.
All eight tables reached 205.219 vs 213.881 tok/s; even the four
identical continuations trailed twice at 226.695 vs 230.340 pooled.

Gungnir allocated 24.88 GiB, recorded no major decode faults and
read 1.90 / 0.15 MB during timed decode. Loom peaked at 28.82 GiB
sampled VRAM plus GTT and read 107 / 5 MB including client warmup.

## Non-streaming completion at `746376c`

Combine wider numeric forecasts, full-vocabulary MTP fallback and
the four-slot draft vocabulary. Verify all 142 source and test files.
The build passed 43 CTests, the 300-token oracle with zero top-k KL
and maximum error, 47 exact sweeps, 104 prefill seeds, both prefix
checks, six prefill bounds, cancellation, reuse and mixed histories.
The two fixed four-slot essays reproduced all counts and IDs over
196 cycles (1,327 and 1,289 commits). The 13 forecast calls matched
5,750 tokens in 651 passes, including 100 twelve-row and 50 sixteen-row
passes.

Run G/L/L/G with 8,192 context on Gungnir and the same 29,184 MiB
Loom budget, preset and warmup. All 800 responses reproduced their
engine's frozen text, stop and token counts. This verifies the existing
[quality result](../../history/34-43-serving/phase41.md#natural-answers-gung-563) on the same
200 prompts. It adds no independent samples.

| Completion seconds | G1 | L1 | L2 | G2 | Mean G / L | Change |
|---|---:|---:|---:|---:|---:|---:|
| All 200 | 96.672 | 102.564 | 102.209 | 97.988 | 97.330 / 102.386 | −4.94% |
| Identical 138 | 46.433 | 47.187 | 47.276 | 46.800 | 46.616 / 47.232 | −1.30% |
| Identical C++ (33) | 13.652 | 13.325 | 13.406 | 13.657 | 13.655 / 13.365 | +2.17% |
| Retrieval (20) | 22.883 | 23.279 | 23.249 | 23.306 | 23.095 / 23.264 | −0.73% |

The identical replies saved 754 and 476 ms with 83,408 inputs and
2,872 outputs per leg. Both Gungnir legs accepted 2,258 of 2,699
proposals in 514 passes on this subset. Across all requests Gungnir
generated 8,282 tokens versus Loom's 8,850. Only C++ request 47
changed Gungnir counts between legs: 115→126 passes, 335→273 proposals
and 212→204 accepted. Its text differed from Loom's in both pairs.

Gungnir allocated 25.34 GiB. Loom peaked at 29.15 GiB sampled VRAM
plus GTT. Gungnir reported no major faults but read 24.08 and 191.03 MB
across prefill and decode. Excluding requests with over 1 MB in either
leg retains 173 requests at 56.304 vs 58.455 s (−3.68%), including
all 138 identical answers. The latter read 5.55 and 4.33 MB total.
Treat the full-panel times cautiously, especially for writing, which
accounted for 154.19 MB in G2. This comparison covers one order.

---

[Previous: Identical answers and fixed continuations](matched-answers.md) · [All chapters](../comparison.md) · [Next: Integrated checks, throughput and completion times](integrated.md)
