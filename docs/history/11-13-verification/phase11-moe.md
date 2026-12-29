# Phase 11.6 — Routed prefill gate/up staging

Base `d924222`, gfx1151, ROCm Clang 22.0.0, Qwen4-35B-A3B-UD-Q4_K_XL,
original weights, F16 KV, M3.

## Budget and hypothesis

[Phase 10](../09-10-baselines/phase10-moe.md) measured 149 ms for gate/up and about 885 ms
warm TTFT at 2,048 tokens. Improving overall throughput by 5% would require
saving about 42 ms, or 28% of gate/up if everything else stayed fixed.
The previous grouped trial increased weight reuse at the cost of additional
launches and register pressure. This trial keeps the 64 × 64 × 64 tile,
eight waves, one launch per layer and existing route order.

The baseline gathers two adjacent 16-byte vectors per lane after weight
unpack. It assigns four waves to gate and four to up, then exchanges
64 × 64 FP32 gate values through LDS before SiLU and multiplication.
The trial changes Qwen4 Q4_K and Q5_K gate/up for chunks of at least
1,024 tokens:

- Gather activations before unpacking weights. Eight adjacent lanes load
  one 128-byte row per instruction, with the second load 32 rows later.
  Keep both vectors in registers until the LDS store. This gives the
  compiler independent arithmetic to schedule while the loads complete.
- Keep the split weight loaders, but assign each wave 32 rows and 16
  columns of **both** projections. Each wave applies SiLU and multiplies
  its own results. This eliminates a 16 KiB LDS write, corresponding read
  and block barrier per tile. The baseline aliases gate scratch with
  weight storage, so removing the exchange does not free LDS capacity.

The two changes were tested together. Input precision, WMMA reduction
order, BF16 output indexed by consumer, down projection and decode are
unchanged.

## Correctness and timing

The GPU-locked `prefill-wmma` and `qwen4-kernels` CTests passed. Frozen
checks returned zero top-64 KLD and zero maximum logit difference for
512 (short-path control), 2,048 and 4,096 tokens with 64/64 greedy matches
each, and for the 8,143-token document with 32/32 matches.

Warm ABBA compared the Phase 10 release (A) against the trial (B) under
one `run_gpu.sh --bench` lock. Both inputs were chat-formatted real text,
with `--ctx 9216 --max-tokens 8 --warmup 1 --reps 3`. Rates and TTFT
are means of the two process medians per arm; brackets span all timed runs.

| Tokens | A tok/s | B tok/s | Change | A → B TTFT (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 2,167 | 2394.71 [2302.23, 2472.53] | 2425.63 [2330.93, 2471.38] | +1.29% | 905.51 → 893.38 |
| 8,143 | 2167.98 [2012.31, 2174.75] | 2160.57 [2136.24, 2164.84] | −0.34% | 3756.04 → 3768.91 |

## Kernel measurements and decision

Separate `rocprofv3` runs used `--pmc FETCH_SIZE` on synthetic pp2048,
one pass without warmup and two output tokens. Only 16/40 baseline calls
returned nonzero fetch counts versus 40/40 for the trial, so traffic totals
are incomparable. A 59.02 ms baseline Q4_K outlier also distorts summed
time. Median dispatch times under profiling and compiled VGPR counts from
`llvm-readobj --notes` follow. All variants used 27,904 bytes LDS per
block and zero private bytes.

| Gate/up | Calls per arm | A → B median ms | A → B VGPRs |
| --- | ---: | ---: | ---: |
| Q4_K | 24 | 3.568 → 3.764 | 112 → 110 |
| Q5_K | 16 | 4.102 → 4.280 | 135 → 141 |

Reverted the prototype. The short document's baseline medians (2456.27
and 2333.15 tok/s) bracket both trial medians, and both long-document
baseline medians exceed both trial medians. Neither length met the 5%
target. Removing the exchange saves one barrier after 32 K steps, leaving
64 inner barriers and the full weight unpack cost. The combined trial
cannot isolate the effect of earlier activation loads.
