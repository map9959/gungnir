# Forensic Audit: Loom Routed MoE vs Gungnir 32-Channel WMMA (GUNG-339)

Offline comparison of the pinned Loom 0.3.0 program tree (`da364845`), its
compiled `gfx1151` HSACO output via `loom-compile`, and the captured IRPF
traces (`single-full.irpf`, `fine-c4.irpf`) against Gungnir Phase 13
(`1989120`) and the post-13 32-channel WMMA experiments (`58e07fa`,
`62d26fd`, `131836a`, `c810089`).

## The unexplained 30–40% MoE bandwidth gap

At width 3 (~15.85 distinct experts per layer from the archived route
replay), the 40-layer routed weight payload is **1,324 MB** (448.7 MB
Q4_K gate/up, 365.7 MB Q5_K gate/up, 182.8 MB Q5_K down, 327.2 MB Q6_K
down). At 220 GB/s sustained LPDDR5X bandwidth, the streaming floor is
**6.02 ms** (2.04 ms for the 24 Q4_K gate/up layers).

| Path (width ~3) | Q4_K gate/up (24L) | All routed (40L) | Effective GB/s | % of 220 GB/s roof |
|---|---:|---:|---:|---:|
| Hardware streaming floor | 2.04 ms | 6.02 ms | 220 | 100% |
| **Loom MTP (`le15`, mean 2.97 rows)** | **2.281 ms** | **6.896 ms** | **192** | **87%** |
| Gungnir 32-ch WMMA (`58e07fa`, Q4_K only) | 3.195 ms | 9.309 ms | 140 (Q4_K) | 64% |
| Gungnir Phase 13 integer (width 3) | 3.569 ms | 9.691 ms | 137 | 62% |

Across the 146 Loom MTP passes in `single-full.irpf`, `q4_gate_0ulp_le15_q4k`
quantiles (p10 / p50 / p90 = 1.757 / 2.281 / 2.816 ms) and total routed
quantiles (5.268 / 6.878 / 8.380 ms) track Gungnir widths 2, 3, and 4
(7.209 / 9.691 / 11.589 ms) at **27–29% lower device time at every multi-row
width**. At AR width 1 (`single-full.irpf` tail, 298 passes), Loom's routed
total is 3.771 ms vs Gungnir's 4.10 ms (−8%). At C4, Loom's M16 path
(`fine-c4.irpf`, 200 passes) runs all 40 routed layers in **15.93 ms** while
handling up to 16 active rows, vs Gungnir's **20.90 ms** for 8 rows.

## What `loom-compile` and the disassembled ISA show

Linking and compiling Loom's active kernels directly to `amdgpu-hsaco` for
`amdgpu:gfx1151` (`loom-compile --target=amdgpu:gfx1151 --format=amdgpu-hsaco
--compile-report=text-details`) exposes why Gungnir's 32-channel port still
trailed Loom by ~0.9 ms on Q4_K alone:

| Compiled Loom kernel | WG | VGPR | SGPR | LDS (B) | Resident waves/SIMD | Limiting | Spills | `global_load` | `ds_load` | `v_wmma` |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `q4_gate_0ulp_le15_q4k` (`M=4`) | 64 | 96 | 42 | 16,448 | 4 | LDS | 0 | 13 | 82 (32 b128) | 16 |
| `q4_down_0ulp_le15_q6k` (`M=4`) | 64 | 144 | 36 | 16,448 | 4 | LDS | 0 | 15 | 50 | 16 |
| `q4_s4_gate_0ulp_q4k` (`M=16`) | 64 | 136 | 36 | 16,384 | 4 | LDS | 0 | 37 | 182 | 63 |
| `q4_s4_down_0ulp_q6k` (`M=16`) | 64 | 136 | 20 | 16,384 | 4 | LDS | 0 | 45 | 130 | 64 |

Five concrete differences separate Loom's 192 GB/s MoE kernels from what
Gungnir tested in Phase 13 and GUNG-331/335/336/337:

1. **Activations staged in 16 KiB LDS (zero global activation loads in K-loop).**
   Gungnir's `qwen4_mixed.hpp` used 512 B LDS and loaded FP16 activations
   from global memory (`global_load_b128`) on every K=16 step alongside
   weights (41 `global_load_b128` in `c810089`), competing for L1D cache and
   VMEM issue slots. Loom loads up to 4 tokens (`4×2048×FP16 = 16 KiB` in
   `le15`) or double-buffered superblocks (`2×16×256×FP16 = 16 KiB` in `s4`)
   into LDS once, then feeds WMMA strictly via `ds_load_b128`. In
   `q4_gate_0ulp_le15_q4k`, 100% of K-loop global loads are pure weight
   streaming (only 13 `global_load_b128` in the entire kernel).

2. **Deliberate LDS occupancy throttling for L1D cleanliness.**
   Every one of Loom's four MoE kernels is explicitly LDS-limited at
   16,384–16,448 B (`resident_subgroups_per_simd = 4`, 25% occupancy),
   leaving ample L1D capacity per active wave. This directly explains
   GUNG-337's counterintuitive result where forcing higher occupancy
   (`waves_per_eu(16)`, 56 VGPRs) slowed every width while lower occupancy
   (152 VGPRs) sped up captured routes by 11%.

3. **Two-stage software pipelining (`pipeline(2)`) with non-blocking header fetch.**
   In `gate_le15_q4k.isa`, each superblock issues `hdr`, `q0`, and `q1`
   back-to-back (`global_load_b128 × 3`) and waits `s_waitcnt vmcnt(2)`
   for the header alone. Inside the pair loop (`loop_pipeline depth=2`),
   the compiler issues `q0, q1` for `pair+1` **before** executing the four
   WMMAs of `pair`, waiting only on `lgkmcnt` for LDS activations during the
   WMMAs and draining `vmcnt(0)` after the fourth WMMA. Gungnir's `58e07fa`
   stalled `vmcnt(0)` on the header before issuing payloads with no cross-pair
   overlap; `131836a` unrolled all four pairs, inflating VGPRs to 152 and
   issuing 21 global loads in one burst.

4. **All four formats unified on FP16 WMMA — no Q8 bridge and vectorized Q6_K.**
   Gungnir's Phase 13 GUNG-322 used 16 channels/wave with cross-lane
   `replicate()` shuffles and byte-by-byte Q6_K loads (+2.36 ms regression).
   Gungnir's post-13 GUNG-331/336/337 converted only the 24 Q4_K gate/up
   layers (30% of routed matrices), paid a separate F32→FP16 staging kernel
   plus a Q8 requantization kernel (introducing 42.4 dB SNR noise that
   shifted acceptance and failed held-out Story/Ledger gates), and left
   Q5_K gate/up, Q5_K down, and Q6_K down on ~125 GB/s integer kernels.
   Loom runs all four formats (`Q4_K`, `Q5_K` gate/up; `Q5_K`, `Q6_K` down)
   on the same 32-channel 0-shuffle WMMA + 16 KiB LDS + `pipeline(2)` pattern,
   passes FP16 directly from gate/up to down with zero Q8 requantization,
   and loads Q6_K `ql`/`qh`/`scales` with 14 aligned `global_load_b128` per
   superblock.

5. **Single-pass `s4` up to 16 uses (zero duplicate expert reloads).**
   At width 8, Gungnir's 4-entry groups split experts with >4 uses (`32.21`
   groups vs `29.01` unique experts = +11% weight traffic); at width 16
   this penalty grows further. Loom's `q4_s4_{gate,down}_0ulp_*` processes
   1..8 uses in one accumulator and 9..16 uses in two accumulators inside
   a single pass per unique expert, eliminating duplicate weight loads. For
   `M=2..4`, `le15` drops the separate grouping launch via 64 B inline LDS
   deduplication.

## Concurrency check in IRPF traces

Loom's `dispatch/routing.loom` and `dispatch/experts.loom` declare
`command.concurrent` for `route || shared_gate_up` and
`shared_down || routed_moe`. However, measuring the exact interval union vs
dispatch duration sum across all 146 MTP passes (`single-full.irpf`) and
all 200 C4 passes (`fine-c4.irpf`) shows **0.00 ms of actual concurrent
overlap** in the captured `dispatch-events` traces:

| Trace | Summed GPU ms | Union GPU ms | Overlap saved | Wall span ms | Inter-dispatch gaps ms |
|---|---:|---:|---:|---:|---:|
| Loom MTP (`cb 27/26`, 146 pairs) | 19.67 | 19.67 | 0.00 | 20.96 | 1.29 |
| Loom AR (`cb 27/26`, 298 pairs) | 15.96 | 15.96 | 0.00 | 16.41 | 0.45 |
| Loom C4 M16 (`cb 41/40`, 200 pairs) | 32.87 | 32.87 | 0.00 | 33.89 | 1.02 |

Whether `dispatch-events` tracing serializes dispatches or the runtime
executes them sequentially, Loom's 19.67 ms MTP and 32.87 ms C4 device
times come from per-kernel efficiency (~192–200 GB/s), not hidden
multi-kernel overlap. Notice also how small the non-routed FFN kernels
are in the same trace: `q4_route_fused_top10` takes 10.9 µs/layer
(0.435 ms total), `q4_shared_bf16_g2_le4_2w` takes 12.4 µs/layer
(0.501 ms), `shared_down` (`q8_dec_g4_le4_4w`) takes 6.7 µs/layer
(0.268 ms), and `experts_combine` takes 3.3 µs/layer (0.120 ms).
