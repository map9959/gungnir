# Phase 10.12 — Qwen4 GPU allocation lifetimes

The allocator now charges the larger of two layouts: prefill, or decode plus
rollback. The engine serializes work on one HIP stream. The prefill scope
selects host pointers for kernel submission and restores the decode pointers
on exit. GPU work already queued keeps its arguments. Captured decode and
MTP graphs always see the same addresses. All views start on 256-byte
boundaries, and one allocation owns the arena.

## Inventory

`U` is the existing prefill block bound (normally 4,096), `S = min(U, 2048)`
is the query span, `C` is context capacity and `D` covers solo verification
(4 rows, 8 with DFlash2), AR slots and packed verification within the batch
row limit. Sizes below describe logical buffers before alignment.

| Lifetime | Storage and reuse |
| --- | --- |
| Engine | Shard 0 payload, optional repacked matrices and optional DFlash2 weight bank remain resident. Shard 1 stays host mapped. The two pinned PLE banks and their upload events are unchanged. |
| Slot | 30 FP32 GDN states and convolution histories, plus optional PLE history. Each of 10 attention layers retains K/V (2,048 bytes/token FP16 or 1,088 Q8 combined) and raw/pooled FP16 index keys (320 bytes/token). Each enabled predictor adds another attention history and 8,192 FP32 hidden values. |
| Whole block | FP32 HC residual and injection weights survive the layer operations. The gathered PLE embedding survives through layer 1 in BF16 for prefill or FP32 for decode. The prefill FP32 staging area becomes PLE projection scratch after conversion. |
| PLE | Key, value, gated and normalized outputs need 26,624 floats per row together. The following HC mix can overwrite them after convolution. |
| HC and FFN | The block output and next norm coexist. The MTP EH projection stays live until its input norm finishes. Routed expert intermediates, shared expert and routing arrays reuse space after attention/GDN. |
| GDN | The 12,288-float merged projection becomes ordered GDN workspace after splitting. Split QKV, Z, alpha/beta and BF16 output retain all rows across independent sequences. |
| Attention | Q/gate, K/V, raw index K and BF16 output cover the full block. Index Q, scores, selection and normalized queries need only one span. Dense flash and sparse selection share storage. Scores expire before union construction or split-KV partials. Capacities below 2,052 skip sparse scratch. |
| Verification | Each rejectable prefix needs 30 × (8192 × 3 + 32 × 128²) FP32 values plus 9 × 8192 with PLE (63.094 MiB total). M3 uses zero, solo MTP three, DFlash2 seven. Packed MTP retains up to three per predictor within the row and memory budgets. All live after the decode workspace until commit/restore. |
| Separate allocations | Tokens, control records, expert routing metadata, decode quantization, logits, argmax and saved trunk rows stay independent. DFlash2 keeps its 10,240-float per-row feature bank through ring updates, the 10 MiB FP16 ring and proposal buffers. |

Prefills of up to four tokens use the decode layout on the single-span path.
This layout also accommodates MTP KV fill after a short prompt or DFlash2
commit. The snapshot pool can be overwritten only after verification and
rollback finish in stream order. Context, prefill block size, verification
width, slot count, KV precision and the configured cap/reserve are unchanged.

## Allocation accounting

For `U = 4096`, PLE enabled, the previous block scratch (including residuals
and embedding buffers) occupied 858.94 MiB at `C = 8448`, or 908.44 MiB at
`C = 33792`. Three extra snapshots cost 189.28 MiB; seven cost 441.66 MiB.
These figures exclude unchanged allocations such as tokens, routing metadata,
logits and the drafter's features. In both cases the new prefill maximum is
578.06 MiB (GDN). At `C = 8448` the decode view uses 1.68 MiB for four rows
or 3.35 MiB for eight, so either snapshot set fits inside that maximum.
For 16 rows with 12 snapshots, verification dominates at 763.83 MiB.
Small prefill blocks can likewise be dominated by verification; they save
less. These are layout sizes. The benchmark's `gpu_gib` includes engine-owned
device allocations and excludes the host mapping, pinned banks, driver and
HIP graph overhead.

## Validation and decision

Keep the arena for the reduction in resident device allocations. On gfx1151,
ROCm Clang 22.0.0, Release, the Phase 9 Qwen4 engine source matched `6b62be2`.
The original two-shard Qwen4-35B-A3B-UD-Q4_K_XL ran with `--repack none`,
FP16 KV and `--draft-vocab 65536`. The baseline profiling invocation reported
24.306 GiB but emitted no kernel records. The memory evidence below comes
from the allocator, with timing from separate unprofiled runs.

- Targeted `ctest -R qwen4-kernels` passed (1/1). The full suite was not run.
- M4 depth 3 matched all three frozen 64-token cases at 512, 2,048 and
  4,096 prompt tokens. M3 matched the frozen 300-token essay. Fresh Phase 9
  same-mode essay oracles matched 96/96 for MTP and 96/96 for DFlash2 depth 7.
  Each check reported zero initial top-64 KL and max absolute difference.
  GNOR checks only the initial logits and subsequent greedy IDs.
- `gungnir-batch-test "$MODEL" --mtp --wide` passed isolated greedy parity,
  eight predictors and 16 verification rows, including two rejected spans.
  `--mtp --long` crossed the sparse threshold, exercised three and seven
  rejections on its two schedules and restored four sparse pooled blocks.
  Reported AR maximum KL was zero in each case.

Warm ABBA under `scripts/run_gpu.sh --wait 7200 --bench`: A = Phase 9,
B = arena. Each entry is the median tok/s of three runs after one warmup,
64 output tokens, M4 depth 3 with `--prompt-tokens N` except the last row
(depth 7, Q8_0 DFlash2, prompt “Write a detailed 300-word essay about the
history of the printing press.”).

| Input / capacity | GPU GiB A → B | Saved GiB | Prefill A/B/B/A | Decode A/B/B/A |
| --- | --- | ---: | --- | --- |
| 512 / 8448 | 24.306 → 23.847 | 0.459 | 1859 / 1864 / 1869 / 1868 | 107.10 / 107.21 / 107.09 / 107.14 |
| 2048 / 8448 | 24.306 → 23.847 | 0.459 | 2233 / 2212 / 2211 / 2214 | 101.69 / 101.70 / 101.86 / 101.49 |
| 4096 / 33792 | 24.969 → 24.462 | 0.507 | 2167 / 2158 / 2169 / 2171 | 101.39 / 100.93 / 101.54 / 101.35 |
| DFlash2 29 / 8448 | 25.123 → 24.418 | 0.705 | 389 / 388 / 389 / 389 | 55.19 / 55.51 / 55.51 / 55.37 |

Across the six samples per build, prefill ranges A → B were 1852–1919 →
1855–1878, 2186–2304 → 2189–2305, 1818–2224 → 2069–2198 and 371–392 →
383–393 tok/s. Decode ranges were 106.05–107.45 → 105.73–107.49,
101.29–102.90 → 101.57–103.06, 100.84–101.61 → 100.44–101.55 and
54.96–55.65 → 55.03–55.83. The largest decrease in the mean of paired
process medians was 0.54% for 2,048-token prefill. Decode changed by under
0.5% on each input. Default capacity fell short of the 0.5 GiB goal. The
33,792-capacity test used 4,096 prompt tokens; it measures the allocation
at that capacity without claiming full-length throughput.

`libgungnir_qwen4.so` SHA-256:

- A: `df3bfb049508926704c2e14c97d9807aac11937bcaf859ed55f3d7b41c50b20f`
- B: `1674091723ec0afadb777852741838c18aca99ebe0f69bc5bf8f3111cee70c3b`
