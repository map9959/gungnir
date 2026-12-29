# Qwen4 forecast integration test

With the original Q4_K_XL target and DFlash2 drafter, run:

```sh
scripts/run_build.sh -- cmake --build build --target gungnir-forecast-test
scripts/run_gpu.sh -- build/gungnir-forecast-test "$model" "$draft"
```

The test compares greedy IDs at 12 and 16 rows with an eight-row
reference generated in the same run. It checks callbacks, cancellation
at outputs 110 and 233, acceptance counters, reset and a padded prompt
that crosses into sparse attention and fills the context. Run the
frozen oracle separately to detect errors common to all widths.

# M1 standalone Q4_K streaming benchmark

Five implemented gfx1151 kernels, each producing `Y[row, token]` for T=1 and
T=4 from one compressed allocation:

* `q4k_fp16_wmma`: decode directly into fp16 register fragments, then gfx11
  16×16×16 WMMA with fp32 accumulation. One wave handles 16 rows. Unused token
  columns are zero-padded, so the cost of low WMMA utilization is included.
* `q4k_fp16_dot2`: fp16 weight/activation pairs accumulated with
  `__builtin_amdgcn_fdot2`, followed by a wave reduction. The compiler emits
  `v_dot2acc_f32_f16` (and dual-issue forms), the accumulator form of fp16 dot2.
* `q4k_q8_wave_integer`: symmetric q8 activations with one fp32 scale per 32
  elements; explicit integer multiplication and four-lane integer reductions.
  Each group computes `x_scale * (d*scale*sum(q*xq) - dmin*min*sum(xq))`.
   The compiler emits integer multiply-adds, not floating-point substitutes.
* `q4k_q8_native_dot4`: native mixed-sign dot4 with subgroup-strided K blocks,
  register-only weights and metadata broadcasts. No LDS or CTA barriers.
  **Passing candidate:** 240.2/192.2 GB/s for T=1/T=4 in the combined run.
* `q4k_fp16_dot2_register`: register-only weights, staged activations reused
  across four rows per wave. Faster T=1; T=4 still misses the gate.

The native GGUF Q4_K layout is 144 bytes per 256 weights: fp16 `d`, fp16 `dmin`,
12 packed scale/min bytes, and 128 packed-nibble bytes. Global compressed words
are loaded once per kernel pass into shared-memory tiles (original candidates)
or registers (new candidates), reused for all tokens. There is no global fp16
expansion. WMMA replicates fragments within a
wave as required by gfx11, without rereading global compressed weights.

`compressed_read` streams the same allocation with one observable XOR checksum
per 16 KiB CTA. Its first and final checksums are independently checked on CPU.
It is a read-throughput baseline, with a small checksum/reduction overhead.

## Build

CMake 3.24+ and TheRock HIP are required. Select the actual Clang executable,
not the hipcc wrapper, as CMake's HIP compiler:

```sh
export ROCM=/path/to/therock
cmake -S . -B build/m1 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER="$ROCM/lib/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151
cmake --build build/m1 -j2
```

## Run

```sh
# Small correctness suite; no event timing or large weight allocation.
build/m1/gungnir-m1 --self-test-only > smoke.jsonl

# Run performance measurements on an idle GPU.
build/m1/gungnir-m1 > m1.jsonl

# Serialize GPU work and monitor a resident llama-server for competing inference.
python3 tools/run_monitored.py -- build/m1/gungnir-m1 > m1-monitored.jsonl
python3 tools/summarize_m1.py m1-monitored.jsonl > m1-summary.json

# Shorter development run (not a bandwidth result for the default working set).
build/m1/gungnir-m1 --rows 4097 --repeats 3 --seeds 2 > development.jsonl
```

Defaults: K=2048; 1,649,306 rows; **1,900,000,512 compressed bytes**; three
independent seeds; two warmups and seven timed passes per candidate/token count
per seed. `--bytes` sets a minimum allocation rounded up to complete rows;
`--rows` overrides it. `--k` accepts multiples of 256 up to 65536.
Other controls: `--warmups`, `--repeats`, `--seeds`, `--samples` (128 by default).
Repeated timings and multiple seeds are required, including for development
runs (`repeats>=2`, `seeds>=2`, `warmups>=1`).

The monitored runner holds a shared advisory GPU lock and checks the specified
server's slots and counters before, during and after the run. Exit 3 means the
window is invalid (busy server, changed counters, monitoring error or timeout).
It does not stop services or change clocks. The summary requires valid monitoring
as well as correct results and per-seed bandwidth; a fast pooled mean cannot hide
a failing seed. Other independent GPU workloads still require an idle machine.

Every physical weight block is generated from its full block index and seed,
using a 64-bit random state. The benchmark does not tile a small weight buffer
to simulate a larger allocation. This is synthetic native-format data, not a
GGUF file loader or an end-to-end model benchmark. Initialization, CPU/GPU
copies, activation fp16 conversion/q8 quantization, and verification are outside
the timed interval. Activation preparation is deliberately amortized; its
exclusion is recorded in the config JSON. All candidates use identical weights
and original activations for each seed. Candidate order rotates between seeds.

## Correctness and output

Before streaming, every run fully checks 33 rows at each K=256,512,2048, all
seeds, both token counts, and all five candidates. The 33-row shape exercises
both WMMA and four-wave tail handling. Streaming checks use boundary rows plus
stratified randomized samples spanning the entire allocation, before and after
timing. `--samples` can be raised to the row count for full validation.

An independent CPU decoder computes two double-precision references:

1. Native Q4_K weights times the original fp32 activations.
2. The candidate's actual arithmetic inputs: fp16 weights/activations for
   WMMA/dot2, or native weights times reconstructed q8 activations for integer.

Every sampled output must satisfy a numerical tolerance against (2) of
`1e-5 + 2e-5*sum(abs(approximate products))`. Error against (1) must fit the
**measured per-output approximation budget** (sum of absolute product changes)
plus this numerical tolerance. Additional error caps are 0.001×sumabs for fp16
and 0.008×sumabs for q8 (plus the numerical tolerance and 1e-5); aggregate
relative L2 error must be ≤0.003 and ≤0.03 respectively. These sumabs checks
remain meaningful near cancellation, unlike a per-output relative tolerance.
Nonfinite results, failed reference checks, checksum mismatches, and HIP errors
return a nonzero exit status.

Exit codes: 0 for a successful self-test or passing bandwidth gate, 1 for
correctness/runtime/argument failure, 2 for an unmet bandwidth gate. Small
development runs are ineligible for the bandwidth gate and return 2 even when
correct. Final JSON separates `correctness_status` from `bandwidth_status`.
The bandwidth record reports T=1 and T=4 separately; the executable only marks
an overall pass if one candidate reaches 179.2 GB/s for both on every seed's
mean, with at least three seeds and 1.9 GB. This conservative combined check
also protects the T=4 reuse requirement.

Stdout is JSONL: config, correctness records, per-seed and all-seed timing
records, and final pass/fail. Stderr contains error details. Timing records
include mean, median, min/max, range (`spread_ms`), population standard deviation,
and the individual event timings (sorted). `logical_weight_GBps_*` is
**compressed_bytes / elapsed_seconds / 1e9**, never multiplied by T, and is not
a measurement of physical DRAM transactions. `seed=0` denotes the pooled
all-seed timing record, not an additional run. The read baseline has T=0.

## ISA inspection

TheRock 7.13.0 / Clang 23 gfx1151 compile probes found:

| Builtin | Result |
| --- | --- |
| `__builtin_amdgcn_sdot4` | Rejected: requires `dot1-insts` |
| `__builtin_amdgcn_udot4` | `v_dot4_u32_u8` |
| `__builtin_amdgcn_sudot4` | `v_dot4_i32_iu8`, supports mixed signs |

Thus absence of `sdot4` is **not** evidence that gfx1151 lacks all native integer
dot support. The original integer candidate measures explicit integer
multiply/wave-reduce; the new native-dot4 candidate uses mixed-sign dot4 directly.
Reproduce each probe separately (PROBE=0 is expected to fail on this compiler):

```sh
"$ROCM/lib/llvm/bin/clang++" -x hip --rocm-path="$ROCM" \
  --offload-arch=gfx1151 --cuda-device-only -O3 -S -DPROBE=2 \
  bench/isa_probe.hip -o probe.s

"$ROCM/lib/llvm/bin/clang++" -x hip --rocm-path="$ROCM" \
  --offload-arch=gfx1151 --cuda-device-only -std=c++17 -O3 -S \
  bench/m1.hip -o m1.s
grep -E 'v_wmma_f32|v_(dual_)?dot2acc_f32_f16|v_mad_i32_i24' m1.s
grep 'v_dot4_i32_iu8' m1.s
```

### Verified small-suite result

TheRock 7.13.0, Clang 23, gfx1151: all 54 checks / 4,455 outputs passed across
three seeds and K=256/512/2048, including baseline checksum checks. Maximum
relative L2 error across these checks:

| Candidate | Max relative L2 | Max arithmetic-only absolute error |
| --- | ---: | ---: |
| fp16 WMMA | 0.0003600051 | 0.001399369 |
| fp16 dot2 | 0.0003606033 | 0.00003535272 |
| q8 integer | 0.008064443 | 0.00001778955 |

These are correctness observations, not streaming throughput measurements.

## Full-stream result

The initial three-seed 1.9 GB run passed correctness but **failed M1 bandwidth**.
See [initial M1 results](../docs/milestones/m1-results.md). Its historical final `status: pass`
meant correctness only; reporting now distinguishes the bandwidth gate and
returns exit code 2 when it is unmet.

The authorized tuning round **passed** with native dot4: 240.2 GB/s T=1,
192.2 GB/s T=4, every seed above threshold and 27,375 output checks passing.
See [combined monitored results](../docs/milestones/m1-tuning-results.md). The original
paths are retained for comparison. This is Q4_K kernel feasibility, not a model
correctness or end-to-end inference speed claim.

# Focused Qwen4 verification replay

Use the [native test tier](../docs/PLAN.md#experiment-test-tiers) to
measure one shape after its correctness checks pass:

```sh
scripts/run_build.sh -- cmake --build build --target gungnir-verify-width
scripts/run_gpu.sh --bench -- build/gungnir-verify-width "$model" 96 --width 8 --tokens
scripts/run_gpu.sh --bench -- build/gungnir-verify-width "$model" 96 --width 8 --essay lighthouse --tokens
```

`--width` counts total rows: 1–4 use one slot, and 8, 12 and 16
divide rows equally across four slots. Omit it to sweep all seven
widths and compare their greedy prefixes. The default essay is `press`.
Use 1–96 cycles, or up to 230 when selecting width 8 alone.

Each invocation prints three JSON records per width and checks that
commits and token IDs repeat. Exclude `rep=0` from timing. With one
width, compare `tokens` against a frozen control separately: repeated
output alone cannot detect a consistent error. `counts` records the
number committed per slot in cycle order. For a draft change, compare
each slot's common token prefix and report changes in commit counts.
Use changing HTTP streams for the four-stream throughput goal.
