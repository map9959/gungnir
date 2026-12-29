# GUNG-378 — Qwen4 scratch and locality at 95e2c5c

**Keep the shared arena.** Shrinking its reservation alone saves capacity but
removes no kernel accesses. The strongest prefill candidates are eliminating
large producer/consumer transfers in HC and GDN. For wide verification,
investigate the lifetime of captured transitions before changing precision.
There is no measured cache hit rate or demonstrated speedup here.

Scope: gfx1151, original 35B-A3B UD-Q4_K_XL, FP16 KV, in-file MTP,
65,536 draft prefix, ordinary full target head, no DFlash or screening.
MiB = 2^20 bytes. These are source calculations and existing trace checks.

## Device allocations

Reproduce from `src/qwen4/qwen4_engine.hip:1151–1429`: round each `alloc`
and `Cursor::take` up to 256 bytes. U is the prefill row limit, D the
reserved decode rows (four per predictor here), C the per-slot context.
For each mode take the largest branch end offset, including its common
prefix. Then allocate **one** arena of
`max(prefill_end, decode_end + D × 2,498,048)` for these MTP shapes.

| Mode U or D; C | PLE | GDN | dense attention | sparse attention | HC | FFN |
|---|---:|---:|---:|---:|---:|---:|
| U4096; 10240 | 560.06 | 578.06 | 378.06 | 410.10 | 486.13 | 376.33 |
| U4096; 34816 | 560.06 | 578.06 | 378.06 | 458.10 | 486.13 | 376.33 |
| D4; either | 0.56 | 0.58 | 1.58 | 1.68 | 0.49 | 0.38 |
| D16; either | 2.25 | 2.32 | 6.33 | 6.70 | 1.96 | 1.53 |
| U256; 1024 | 35.00 | 36.13 | 26.13 | — | 30.38 | 23.52 |
| D16; 1024 | 2.25 | 2.32 | 6.33 | — | 1.96 | 1.53 |

`PrefillWorkspace` rebinds addresses and restores decode pointers on exit.
PLE staging reuses key space; block output overlaps projection storage;
HC normalization starts beyond the projection so it can coexist with block
output. Dense work and sparse Q start at the same offset. Sparse scores
and union/split-KV work share storage after selection. GDN work aliases
the merged projection. Captures survive verification until commit, so they
start **after** decode scratch and overlap only the idle prefill allocation.

| Configuration | decode end + captures | arena | logits | PLE miss staging/maps | other scratch | total scratch |
|---|---:|---:|---:|---:|---:|---:|
| U4096 D4, either long C | 11.21 | 578.06 | 3.79 | 5.50 | 1.11 | 588.47 |
| U4096 D16, either long C | 44.82 | 578.06 | 15.16 | 5.50 | 3.90 | 602.62 |
| `bench/verify_width.cpp` U256 D16 C1024 | 44.45 | 44.45 | 15.16 | 0.34 | 3.88 | 63.83 |

Total covers the shared workspace allocation section, excluding weights
and the persistent 80 MiB PLE directory/payload. Miss storage is
`16U × (72 + 4×4) + 256` bytes. Other includes tokens, separate decode
activation/quantization arrays, routing, controls, MTP staging, saved
trunk rows and reductions (515 parts). Excludes host pins, graph/runtime
overhead and allocator granularity beyond engine rounding.

State is separate (`:1057–1145`): 68.78 MiB/slot including the eight-entry
ring and PLE history; 32 KiB hidden per predictor. K and V **each** cost
1,024 B/token/layer, plus 256 B raw and 64 B pooled index per token.
Ten target layers plus one predictor cost 254.375 / 864.875 MiB per
predictor-equipped slot at C10240 / C34816. At the [Loom audit](../../audits/loom-audit-mem-prefill.md)
C33792 this gives 839.44 MiB versus Loom's reported 686.4 + 68.8 MiB;
the old Gungnir total undercounts KV. Include predictor state explicitly
when reconciling the server breakdown. `BatchMemory::histories` is defined
as trunk history only; the MTP loop contributes to resident `other`.

## Decode: live through the target head

Use actual verified width T. The 96-cycle width panel (`audit96`, SHA-256
prefix `fd2624213b7f`) verified 96T rows per repetition; pruning can reduce
T. The benchmark keeps D16 even for one active slot. Solo T1 commits
directly; four slots of one row each instead use deferred verification.

| T (slots) | capture written | potentially needed at commit | full logits | commit-live + logits | Loom GDN capture estimate |
|---|---:|---:|---:|---:|---:|
| 1 (1) | 0 | 0 | 0.95 | 0.95 | — |
| 2 (1) | 4.76 | 3.36 | 1.89 | 5.25 | 0.95 |
| 3 (1) | 7.15 | 5.04 | 2.84 | 7.88 | 1.43 |
| 4 (1) | 9.53 | 6.72 | 3.79 | 10.51 | 1.90 |
| 8 (4) | 19.06 | 13.43 | 7.58 | 21.01 | 3.81 |
| 12 (4) | 28.59 | 20.15 | 11.37 | 31.52 | 5.71 |
| 16 (4) | 38.12 | 26.87 | 15.16 | 42.02 | 7.62 |

Per deferred row, FP32 writes `30 × (12288 + 8192 + 64) + 8192`
elements. After recurrence, commit can use only
`30 × (8192 + 6144 + 64) + 8192`: raw conv inputs, convolved K/V,
beta/alpha and normalized PLE (`qwen4_kernels.hpp:3797–3924`). Acceptance
is unknown until argmax; only the last three accepted raw rows per span
feed conv history. These are selected simultaneous payloads, excluding
32 KiB/row saved trunk and smaller arrays. Split-KV uses up to
`20 × 16 × 258 × 4` B/row earlier. [Loom's reported](../../audits/loom-audit-spec.md)
16,640 B/layer/row × 30 covers GDN alone; the column scales that layout
to equal widths, without assuming matching scheduling, logits or PLE.

## Prefill: working sets and evidence

| Payload per full chunk (MiB) | Gungnir 8K / 32K U4096 | Loom 8K U2048 | Loom 32K U1024 |
|---|---:|---:|---:|
| residual / normalized HC | 128 / 64 | 32 / 0.03125 inverse RMS | 16 / 0.015625 inverse RMS |
| mixed / block output | 16 / 32 | 8 / 8 | 4 / 4 |
| QKV / Z or fused convolved / gate | 128 / 64 | 32 / 16 | 16 / 8 |
| routed hidden / down | 32 / 128 | 16 / 64 | 8 / 32 |
| arena or reported transient slabs | 578.06 | 2,099 | 961.3 |

Loom figures are from the memory audit §§1–2.3; slab totals cover a
different allocation scope. At matching U2048/C10240 and U1024/C34816
Gungnir would reserve 289.03 and 144.54 MiB respectively (sparse attention
just wins at U1024). Chunk changes affect launch count and GEMM efficiency.

* A full PLE gate/norm dispatch spans 544 MiB: residual, key, gated and
  normalized at 128 each plus 32 value. HC combine with normalization
  touches 224 MiB of distinct large arrays and transfers 352 MiB logically
  because residual is updated in place.
* `project_qkv_z_prefill` writes split outputs directly for canonical Q8
  above 64 tokens. The 192 MiB merged reservation does **not** add a
  third projection here. During `conv_norm_parallel`, QKV and work each
  occupy 128 MiB; Z, residual, injection and split beta/alpha survive
  (449.06 MiB together including input/output, plus 16 MiB PLE embedding
  before layer 1). Scan consumes work and Z and emits 32 MiB BF16.
* Attention spans cap at 2,048 queries. Score reservation is 20 / 68 MiB
  (`2048 × floor(C/4) × 4`); at exact 8192 / 32768 depth the final full
  span has 16 / 64 MiB rectangular extent, with causal skips. Pooled
  keys occupy 0.5 / 2 MiB per layer; full K+V 16 / 64 MiB. Sparse queries
  select about 4 MiB of KV each before cross-query reuse and tail effects.

Existing Phase 15 `rocprofv3` kernel statistics (SHA-256 prefixes
`fb1c38eb274c` / `e66424bfbc50`, earlier engine revision, same workspace
and prefill paths) cover 8,143 / 33,370 tokens, two / nine chunks,
C10240 / C34816. No split-QKV copy appears. Conv took 76.68 / 315.41 ms
over 60 / 270 calls: counting one input and output gives 209 / 208 GB/s.
HC combine took 290.97 / 1,253.09 ms over 160 / 720 calls: 201 / 191 GB/s
counting 80 residual read/writes and block reads plus 78 normalized writes
per token. QSA scoring grew from 32.13 to 598.88 ms (30 / 160 calls).

Those logical rates approach the 210–230 GB/s streaming range. The traces
provide timing, not DRAM traffic or MALL counters. Zero private scratch in
sampled HC and conv dispatches says nothing about global arena reuse.
Even a single 32 MiB Loom residual leaves no nominal MALL space for competing
weights or outputs. Small decode arrays also face intervening layer and
head reads. Capacity alone cannot establish eviction or residency. Require
matched traffic counters where available, correctness gates and paired
end-to-end timing before crediting any locality change.
