# GUNG-311: wide Qwen4 Q8 verification

Base `e06bbab`, [Phase 12](phase12.md) C4 trace. The last 232 complete
eight-row passes had these median summed GPU times. Identify a pass by
the eight-row stage-two argmax and 40 wide router calls. Count the
three wide Q8 projections following each router as shared gate, up and
down, with SiLU and quantization between up and down.

| Dispatch family | ms/pass |
|---|---:|
| All wide Q8, including shared projections | 9.675 |
| Shared gate and up | 1.184 |
| Shared down | 0.557 |
| Shared SiLU and quantization | 0.076 |
| Router and shared scalar projection | 1.155 |
| Top-k routing | 0.337 |

The baseline WMMA block uses 96 VGPRs per thread, 8 KiB LDS and no
scratch. It shares weights across 16 token positions, but needs four
partial sums per token and seven block barriers to match solo rounding.
The experiment extends the Qwen4 solo dot-product kernel to eight and
16 token positions. Each wave reads eight adjacent 34-byte Q8 blocks
per iteration. Four lanes share each weight scale and each lane reuses
eight weight bytes across tokens. Inactive positions read token zero
and suppress stores. The XOR reduction still combines K groups before
the four sublane sums. Repacked projections, Qwen3.6, routing and the
Q6_K head retain their existing kernels.

## Decision: revert

The new kernel matched WMMA numerically at every width 5–16 on the five
shapes below, including untouched output tails. HIP event times in µs
are the mean of two 160-launch legs per implementation in ABBA order,
cycling through up to 64 weight matrices. Each cell shows WMMA → wave
dot product. The large 12,288 × 2,048 projection already streams 26.7 MB
in about 137 µs (195 GB/s of logical weights). The small projection
gain cannot offset the loss at 12–16 tokens. No separate shared FFN
fusion was attempted: the pointwise dispatch accounts for only 0.076 ms
per pass and the shared down projection already regressed at width eight.

| Outputs × inputs | 8 tokens | 16 tokens |
|---|---:|---:|
| 512 × 2,048 | 11.37 → 11.09 | 11.49 → 27.49 |
| 2,048 × 512 | 10.26 → 11.65 | 10.53 → 21.79 |
| 2,048 × 4,096 | 47.65 → 50.91 | 47.77 → 159.69 |
| 12,288 × 2,048 | 137.28 → 138.15 | 134.80 → 423.39 |
| 64 × 2,048 | 7.83 → 6.00 | 7.98 → 23.59 |

Release build, ROCm Clang 22.0.0, gfx1151. All 36 CTests passed.
Qwen4 and Qwen3.6 passed `--mtp --four` and `--mtp --wide`; the
Qwen3.6 depth-three transition KL was 0.0001341 with greedy agreement.
Ten frozen checks gave zero top-k KL, zero maximum absolute difference
and 1,048/1,048 greedy matches: both models at 512/2,048/4,096,
Qwen4 serial 8K/16K and the 300-token AR reference under MTP and hybrid.

Real C4, Phase 11 release A versus candidate B, original Qwen4, FP16 KV,
four predictors, depth three, 65,536 draft vocabulary, 1,024 context.
Each fresh server ran three warm-ups and two timed repetitions. All
streams reached 400 tokens. Qwen4 library SHA-256 prefixes:
`750028445504` (A), `8a35beb57075` (B).

| Leg | Steady tok/s, both runs | Median | Median W | Server reads GB | Major faults | Full memory stall s |
|---|---|---:|---:|---:|---:|---:|
| A1 | 125.04, 127.58 | 126.31 | 84.58 | 1.47 | 83,400 | 3.64 |
| B1 | 103.24, 124.24 | 113.74 | 85.13 | 2.62 | 70,015 | 1.89 |
| B2 | 127.87, 124.46 | 126.16 | 85.01 | 2.48 | 60,575 | 0.13 |
| A2 | 127.94, 128.56 | 128.25 | 85.00 | 2.07 | 59,465 | 0.11 |

Read and server fault deltas and system memory pressure include warm-ups.
The client did not report C4 TTFT. These legs cannot isolate kernel cost
from paging. Neither pair showed a throughput win, and the isolated
wide regressions rule out keeping the change.
