# GUNG-376: Qwen4 PLE projection and cold reads

**Keep the exact decode projections, concurrent reader and intact decode
graph.** The remaining PLE opportunity is first-use long prefill. In one
33,370-token trace, the GPU waited about 1.43 s between layer 0 and cache
publication, almost entirely in the last five chunks. The two projections
combined took 69 ms. Warm prefill still trails Loom by seconds.

Scope: `gfx1151`, Qwen4-35B-A3B UD-Q4_K_XL, original weights, FP16 KV.
Source baseline `95e2c5c`; timings reuse the Phase 15 archive and the
installed Loom 0.3.0 (`da364845`) controls from separate sessions. The
archived engine source matches `5bcc58c`; the reader and Qwen4 kernel
header match `95e2c5c` byte for byte. The baseline retains the same
projection and overlap strategy, with intervening loader, validation,
publication error checking and batching changes. These are historical
measurements, with no new GPU run, cache eviction or paired speedup claim.

## Projection cost

Sort `rocprofv3` dispatches by start timestamp. For each `ple_gate_norm`
use the two immediately preceding BF16 kernels (key, value), excluding
QSA, lookup, gate and convolution. Separate prompt chunks from decode
using gate grid Y and kernel specialization. Times in ms are means per
decode pass and totals per native prompt. Last column identifies each
kernel trace by SHA-256 prefix.

| Workload | Passes/chunks | Key | Value | Pair | Trace |
|---|---:|---:|---:|---:|---|
| Solo M4, widths 1–4 | 19 | 0.147 | 0.041 | 0.189 | `dacb0a870da0` |
| Four slots, width 8 | 16 | 0.178 | 0.055 | 0.233 | `312cebeb48b6` |
| Prefill 8,143 | 2 | 12.96 | 3.55 | 16.51 | `785c4cf938c5` |
| Prefill 33,370 | 9 | 54.37 | 14.34 | 68.71 | `49c1b9513014` |

[Loom's projection pair](../../audits/loom-audit-dense.md) took 0.202 ms solo MTP
and 0.211 ms C4. Widths and drafting differ; the 0.022 ms C4 difference
includes one 0.388 ms Gungnir pair. Streaming the 40 MiB of BF16 weights
once at 220 GB/s costs 0.191 ms before cache effects. Keep the
[FP32 activation path](phase14-ple-proj.md). Even eliminating both
prefill projections saves at most 0.58% and 0.46% of these profiled
2.874 and 14.949 s requests respectively. No isolated Loom prefill
pair timing was available in the HTTP controls.

## First use and repeats

HTTP `read_bytes` is the server's physical read delta after startup across
**all four** requests. TTFT is first request versus median of repeats
1–3. First use can encounter partially resident pages; neither per-request
bytes nor PLE-only disk traffic can be inferred from these counters.

| Engine | Prompt tokens | Session MiB | First s | Repeat s | Extra s |
|---|---:|---:|---:|---:|---:|
| Gungnir | 8,181 | 328.4 | 3.816 | 3.025 | 0.791 |
| Loom | 8,192 | 276.5 | 2.724 | 2.365 | 0.359 |
| Gungnir | 33,409 | 591.9 | 15.356 | 14.147 | 1.209 |
| Loom | 33,420 | 1,260.6 | 12.142 | 10.849 | 1.293 |

At 32K, Loom read nearly the full [1,263 MiB distinct-page
footprint](../../audits/loom-audit-mem-prefill.md). Gungnir's lower volume cannot
establish better I/O efficiency: [earlier native cold tests](phase14-ple.md)
read 1,179–1,195 MiB on that document and zero on repeats. First-use
penalties include setup and run variance. At 8K they account for 0.432 s
of the 1.091 s first-request gap; at 32K the warm gap alone is 3.299 s.

## Where reads can block

Both engines deduplicate 72-byte rows in an 80 MiB GPU cache. Loom
issues indirect reads before the layer-0 prefix and joins before layer 1.
Gungnir prefill plans misses, queues layer 0, queries the stream and runs
host reads before uploading and publishing for layer 1. In the native
traces, measure the interval from the final layer-0 `hc_combine_norm_quant`
end to `ple_cache_publish` start. This includes upload and submission
delays; kernel timestamps alone cannot isolate storage or prove GPU idle.

* 8K: 0.067 and 0.061 ms exposed. Plan end through layer-0 completion
  spanned 67.6 ms total, only part of which is available for reads.
* 32K: first four chunks each exposed 0.055–0.078 ms, then 453.8,
  307.2, 311.1, 310.4 and 44.0 ms. Full chunks had only 33–35 ms
  from plan end through layer 0. This pattern is consistent with a
  resident prefix and cold suffix; no per-chunk residency samples exist.
  The native and HTTP rows are independent runs.
* Decode fetches precede graph replay. Plan end to dequant start averaged
  0.400 ms solo and 0.857 ms at width 8, including synchronization,
  copies and publication. Changing-prompt HTTP C4 read 155.6 MiB vs
  Loom's 422.1 MiB across three warmups and three timed passes; prompts,
  generated rows and cache histories differ. Neither control isolates
  Loom's exposed read wait.

The old serial cutoff explains the large historical C4 stalls: 676 timed
128-row requests with misses spent 2.643 s fetching, 671 below the
128-miss parallel threshold. With [persistent helpers](phase15-ple-reader.md),
1,434 nonempty fetches of up to 256 rows consumed 0.702 s across six
passes (55.43 s of measured windows). Even hiding all of that host time
is roughly 1.3% on this sample; the populations differ. Splitting every
decode replay would also charge hits.

If cold TTFT becomes the priority, first measure per-chunk read bytes,
worker completion and GPU publication on unrelated then repeated prompts.
Only test bounded next-chunk staging if the long tail recurs. Preserve
cache epoch ownership and gate any change with cache/reader tests, greedy
and KLD replay, then paired first-use and repeat timings.
