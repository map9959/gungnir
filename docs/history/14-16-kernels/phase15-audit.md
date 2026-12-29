# Phase 15 discrepancy and bug audit (GUNG-366)

## Where time still goes

The [HTTP panel](phase15.md) compares the original Q4_K_XL, FP16 KV and
default verification with installed Loom 0.3.0 on the same `gfx1151` system
in different sessions. The last column is `Loom / Gungnir - 1`.

| Workload | Gungnir tok/s | Loom tok/s | Increase needed |
|---|---:|---:|---:|
| Short | 78.21 | 98.00 | 25.3% |
| 2K | 81.11 | 101.28 | 24.9% |
| 32K | 71.37 | 92.11 | 29.1% |
| Four streams | 169.31 | 218.77 | 29.2% |
| 1K prefill | 2,735.87 | 3,262 | 19.2% |
| 2K prefill | 2,921.49 | 3,125 | 7.0% |
| 8K prefill | 2,704.88 | 3,463 | 28.0% |
| 16K prefill | 2,515.76 | 3,397 | 35.0% |
| 32K prefill | 2,361.49 | 3,080 | 30.4% |

**Solo.** The unprofiled native essay produced 299 decode tokens in 149
cycles at 78.244 tok/s: 2.007 tokens and 25.65 ms per cycle. The middle
repetition spent 1.94 ms drafting and 23.70 ms verifying per cycle.
[Loom forced MTP](../../audits/loom-audit-spec.md) took 146 cycles, roughly 21 ms each.
Matching the pass count alone would buy 2.1%. Most of the difference is
time per pass.

**Four streams.** The 12 timed lighthouse streams accepted 1,884 of 2,923
drafts (64.5%). With one seed per stream, that implies 2,904 stream
verification calls for 4,788 decode tokens. At full concurrency this is
about 6.60 tokens per cycle, or 39.0 ms at 169.31 tok/s. This estimate
combines whole-request counts with steady-window throughput; joins and
tails prevent an exact epoch reconstruction. Loom's earlier auto control
was about 7.60 tokens per cycle at 34.74 ms. Both yield and latency matter.
The fixed native replay confirms the tradeoff:

| Width | Tokens / 96 cycles | ms/cycle | tok/s |
|---|---:|---:|---:|
| 8 | 645 | 37.33 | 179.97 |
| 12 | 756 | 45.72 | 172.24 |
| 16 | 841 | 53.48 | 163.81 |

### Fresh kernel traces (GUNG-367)

Phase 15 Release `d8b4d17`, `rocprofv3 --kernel-trace --stats`. Solo:
first 40 essay tokens, 19 cycles. Width eight: first 16 cycles of
`verify_width.cpp` restricted to width eight, one repetition. Exclude
everything through the final prefill Q6_K head. Sum dispatch durations
per cycle; these families include predictor work where kernels are shared.
Tracing slowed solo to 42.71 tok/s. Use unprofiled rates above for wall time.

| Kernel family (ms/cycle) | Solo | Width 8 |
|---|---:|---:|
| Routed gate/up and down | 9.15 | 15.46 |
| Q8 GEMV (solo) or wide WMMA | 7.35 | 7.99 |
| Hyperconnections (`hc_*`) | 3.23 | 3.69 |
| Q6_K target | 1.80 | 1.91 |
| GDN recurrence | 0.73 | 2.21 |
| GDN commit | 0.055 | 0.177 |
| All dispatches | 25.56 | 34.80 |

The earlier [Loom trace](../../audits/loom-audit-summary.md) put solo routed work near
6.90 ms and the heuristic target head near 0.81 ms. Its wide exact head
was about 1.98 ms. The strongest solo leads are routed projections and
the head. Wide verification needs to keep routed cost low as more drafts
survive. The two profilers and different live widths make direct subtraction
imprecise. GDN commit is now small on both paths.

Native one-token prefill, 8,143 and 33,370 input tokens. Selected families
in milliseconds, including all template variants of each named kernel:

| Kernel | 8K | 32K |
|---|---:|---:|
| `dense_bf16_wmma_128x128` | 892 | 3,734 |
| `moe_bf16_regstream` | 567 | 2,386 |
| `hc_combine_norm_quant_kernel` | 291 | 1,253 |
| `gated_prefill` | 232 | 975 |
| `qsa_shared_kv_prefill` | 208 | 1,900 |
| `qsa_score_blocks_kernel` | 32 | 599 |
| `qsa_select_topk_kernel` | 12 | 139 |
| All dispatches | 2,859 | 13,448 |

The three sparse attention kernels grow from 253 ms to 2,638 ms for
4.10× more input. They account for about 20% of the 32K trace. Dense
projections have the largest absolute cost; scoring and shared KV attention
are the clearest length-dependent targets. The previous WMMA and query
grouping experiments regressed end-to-end performance; these totals are
priorities for investigation, not predicted savings.

## Numerical discrepancies (GUNG-371)

- **Qwen4 A:** contiguous 73-token prefill chose token 198; 32+32+9
  chose 510 (KL 0.01243 nats, max logit difference 0.80653). Embeddings
  matched. The first observed layer-0 mixer difference was already at
  token 0, channel 0: −0.181977227 vs −0.181937590. A 64+9 split gave the
  same discrepancy; 65+8 restored the winner with different logits.
  Disabling packed GDN output alone changed none of these results.
  With packing disabled, using the short convolution and normalization
  for 73 rows changed the winner to 510 but left KL 0.01171 and the same
  first mixer difference. Also forcing `scan_head_tiled` (FP32) in place
  of `scan_and_gate_v128_c16` (FP16 fragments) produced **zero KL and zero
  max difference** for splits beginning with 32, 41, 48, 64 and 65 rows.
  This isolates the discrepancy to the GDN path switch for this prompt.
  The 36+36+1 split still had KL 0.00536; tails of four or fewer tokens
  use verification kernels. No arithmetic change was promoted.
  A manually linked diagnostic library aborted on teardown; the reported
  comparisons used the project's Ninja compile and link commands and
  completed successfully.
- **Qwen3.6 B:** the prompt has just 31 tokens. Holding prefill and slot
  zero fixed, changing from batch decode to `prefer_m3` recovered the
  original result. Logits first differed at position 31 (max 0.40955);
  KL reached 0.11749 at 33. At 34 the batch winner was 248046 vs 198
  for M3 (KL 0.02837). This reproduces without chunking or concurrency.
- Independent CPU parity remains open: 51/64 prose, 20/64 code and 1/4
  long positions exceeded 0.001 nats in Phase 15. No equivalent full-logit
  Loom replay is available for an accuracy ranking.

## Loader and serving defects

### Qwen3.6 peak residency (GUNG-368)

The Qwen3.6 loader unmapped shard zero after copying it, but touched the
entire mapping during the upload. Sampling RSS after construction concealed
the peak. Both engines now unmap before streaming 64 MiB windows with
`pread` and advising away clean pages after the synchronous GPU copy.

ABBA under the benchmark lock, one fresh process per leg, identical C++
probe against Phase 15 and `befe74e`. Each process attempted an impossible
128 GiB reserve, then loaded Qwen3.6 with a 2 GiB reserve, 1,024 context,
MTP and a 65,536 draft prefix. Timings include both attempts and teardown.
Peak RSS and minor faults are process measurements from `/usr/bin/time`.

| Leg | Seconds | Peak RSS (KiB) | Minor faults |
|---|---:|---:|---:|
| Phase 15 A1 | 6.90 | 22,572,024 | 5,633,759 |
| Audit B1 | 6.40 | 341,540 | 76,012 |
| Audit B2 | 6.33 | 341,892 | 76,019 |
| Phase 15 A2 | 6.73 | 22,572,616 | 5,633,747 |

All four admitted 22,942,931,604 GPU bytes with the normal reserve. Both
versions showed about 335 MiB RSS after construction and zero live GGUF
mappings or descriptors. This is a load-time win; decode speed was outside
the probe.

### Qwen4 reserve and shard ownership (GUNG-368–370)

- Phase 15 single-stream Qwen4 admitted 25,124,743,936 GPU bytes with a
  128 GiB reserve. The fix rejected the initial 24,708,099,584-byte bank
  before upload and left zero GGUF mappings and descriptors. With 2 GiB
  reserved, both versions admitted the same allocation. The patched
  process peaked at 335,156 KiB, with zero GGUF mappings, one PLE descriptor
  while live and zero on teardown. Optional repacks now check budget before
  allocation. Invalid repack names are rejected before loading either model.
- A synthetic GGUF reproduced wrapped tensor offsets and descriptor
  inheritance across exec. Check tensor sizes and ends before mapping
  access, set close-on-exec and register shard ownership before parsing.
  Reject split Qwen3.6 and DFlash2 inputs where only one bank is uploaded.
- A trailing PLE table on shard zero is excluded from the resident span.
  Interior tables still occupy their original offsets. The trailing layout
  has a host fixture; the production GPU run used the original two shards.
  PLE types, dimensions, hash lengths and row ranges are now checked before
  setup. Cache publication checks launch status before dequantization.

### Serving and speculation (GUNG-370, GUNG-372)

- Injecting a prefill exception stopped the scheduler permanently while
  the old `/health` handler always returned 200. The patched handler
  returned 200 before injection and 503 after both failed requests. The
  engine still needs a restart after terminal failure. Retrying in place
  would require invalidating partially advanced history and recurrent state.
- Confidence stops shortened verification without updating the scheduler's
  drafted count, peak rows or adaptive depth. At `mtp_min_prob=1`, six
  width-16 cycles actually verified 48 rows, including 24 anchors, and
  committed 43. Counting the requested widths would report 72 drafts
  instead of 24. The default floor of zero does not shorten spans.
  Rebuild C++ clients because the optional width outputs change the
  speculative API symbols.
- Finishing more prompts than decode rows could overrun Qwen4 seed buffers.
  Save one row per resident slot and tile the head. Qwen3.6 now splits
  retained MTP histories before their sum exceeds one slot's scratch
  capacity. The multi-block fallback skips discarded hidden outputs instead
  of writing them past a block-local normalization buffer.

## Integrated checks (`befe74e`)

The Release build passed all 41 CTests. Both models passed
`gungnir-batch-test MODEL --prefill-bounds --mtp` with six slots and
four decode rows. Qwen3.6 passed `--prefill-fallback` with 64- and
128-row blocks. These are output and state checks; they do not instrument
every device memory access. Qwen4 passed mixed QSA contexts, four sparse
pooled rollbacks and transitions at depths 0–3 with zero reported KL.
Both models passed stalled-reader, cancellation and reuse checks. The
frozen Qwen3.6 512-prompt and Qwen4 essay comparisons matched 64/64 and
300/300 generated tokens respectively. Hybrid essay, MQ4 code and 16K
context matched 300/300, 128/128 and 32/32, for 824/824 across the five
checks. All 96-cycle commit sequences matched Phase 15 at widths 1, 2,
3, 4, 8, 12 and 16. Story, source and ledger replay reports matched the
corrected FP32 baseline reports byte for byte (690, 700 and 700 forced
matches out of 704 each). These checks establish regression parity only.
