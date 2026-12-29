# Earlier benchmarks

These measurements cover older builds and workloads. For the integrated
Qwen4 comparison with Loom 0.3.0, see the [current results](../../README.md#qwen4-benchmarks).
All tables below use AMD Strix Halo (`gfx1151`, 40 CUs, LPDDR5X-8000,
100 W PPT). Compare rates **within** each table: the prompt length,
generation budget and timing interval vary between tests.

## Qwen4 and Loom 0.3.0

The [16-prompt comparison](../history/34-43-serving/phase35.md#final-build-versus-loom-030) used
the same Qwen4 `UD-Q4_K_XL` weights on both engines. Each engine ran
twice with greedy decoding and thinking off. Each request produced 512
tokens, of which 511 were timed. The prompt lengths matched but the
answers differed.

| Single-stream HTTP decode | Gungnir (tokens/s) | Loom (tokens/s) |
| :--- | ---: | ---: |
| Museum scheduling | 142.97 | 164.11 |
| All eight scheduling prompts | 136.11 | 146.27 |
| Other eight prompts | 100.26 | 94.46 |
| All 16, pooled by decode time | 115.47 | 114.79 |
| Original six-prompt subset | 102.45 | 96.49 |

The two-run ranges overlapped. Excluding Chinese, Gungnir trailed by
2.20%. Peak sampled VRAM plus GTT was 25.99 GiB for Gungnir and 28.82 GiB
for Loom. See the [prompts](prompts/phase34-prompts.txt) and
[delayed handoff experiment](../history/34-43-serving/phase35.md#delayed-handoff).

Earlier comparisons used Gungnir's MTP path without DFlash2. The four-stream
and prefill ranges overlapped.

| HTTP workload | Gungnir (tokens/s) | Loom (tokens/s) | Source |
| :--- | ---: | ---: | :--- |
| Four concurrent streams, aggregate decode | 221.07 | 217.83 | [Four-stream comparison](../history/27-33-drafting/phase30.md#wide-verification-c4-and-prefill) |
| Short essay decode | 97.88 | 98.26 | [Essay tests](../history/24-26-accuracy/phase25.md) |
| 2K essay decode | 103.77 | 101.57 | [Essay tests](../history/24-26-accuracy/phase25.md) |
| 32K essay decode | 100.29 | 92.35 | [Essay tests](../history/24-26-accuracy/phase25.md) |
| 32K document continuation | 109.80 | 113.31 | [Document tests](../history/24-26-accuracy/phase25.md) |
| 8K prefill | 3,462.79 | 3,466.84 | [Prefill tests](../history/24-26-accuracy/phase25.md) |
| 32K prefill | 3,107.37 | 3,097.86 | [Prefill tests](../history/24-26-accuracy/phase25.md) |

The subsequent [50-prompt run](../history/34-43-serving/phase43.md#fresh-comparison-with-loom-030)
reached 109.29 vs 107.33 tokens/s. At that point, Gungnir trailed on
code and tables. Later [combined forecast and fallback measurements](../qwen4/comparison/integrated.md#combined-forecast-and-fallback-checks-at-bc68b54)
use the same original 50 prompts plus six additional prompts.

## Single-stream comparisons with llama.cpp

The baselines are upstream `llama.cpp` ROCm
[`8fc9d4a`](https://github.com/ggml-org/llama.cpp/commit/8fc9d4a) and
`strix-llama.cpp` Vulkan
[`0d74e79`](https://github.com/halo-box/strix-llama.cpp/commit/0d74e79).
All engines loaded identical GGUF files per model. **MQ4** is an optional,
lossy Gungnir repack. Use the original-weight column to compare at the
same weight precision.

- Standalone prefill used `llama-bench -fa 1 -ngl 99` and `gungnir-bench`
  with three repetitions.
- HTTP tests used the same ChatML prompt, greedy decoding and 64 streamed
  output tokens. Each length had one warmup and three timed requests.
  Decode rate divides 63 tokens by the time from first text to completion.
  Total time includes prefill.
- AR means autoregressive decoding. MTP used up to three draft tokens
  and `--draft-vocab 65536` in Gungnir.

Each cell lists **512 / 2,048 / 4,096** input tokens in that order.
The Qwen3.6 prefill row also includes **8,192**.

### Qwen3.6-35B-A3B-UD-Q4_K_XL

| Metric | Upstream ROCm | Strix Vulkan | Gungnir original | Gungnir MQ4 |
| :--- | ---: | ---: | ---: | ---: |
| Prefill (tokens/s) | 1,630 / 1,653 / 1,606 / 1,524 | 2,262 / 2,138 / 2,000 / 1,947 | 2,232 / 3,090 / 2,919 / 2,619 | 2,315 / 3,032 / 2,917 / 2,629 |
| AR first text (ms) | 342 / 1,258 / 2,469 | 281 / 1,010 / 1,903 | 217 / 703 / 1,425 | 229 / 708 / 1,420 |
| AR decode (tokens/s) | 59.0 / 58.4 / 57.9 | 63.2 / 61.8 / 60.5 | 63.6 / 61.7 / 59.4 | 80.2 / 77.3 / 73.7 |
| MTP decode (tokens/s) | 66.7 / 73.2 / 64.5 | 61.3 / 66.9 / 56.2 | 86.5 / 77.4 / 72.9 | 99.5 / 109.1 / 89.9 |
| AR total time (s) | 1.411 / 2.336 / 3.556 | 1.281 / 2.029 / 2.936 | 1.208 / 1.724 / 2.487 | 1.015 / 1.523 / 2.275 |
| MTP total time (s) | 1.309 / 2.148 / 3.507 | 1.343 / 2.036 / 3.184 | 0.989 / 1.555 / 2.332 | 0.894 / 1.318 / 2.158 |

On a separate native workload with high draft acceptance, MTP reached
127.2 / 123.9 / 113.5 tokens/s at 512 / 2,048 / 8,192 input tokens.
With `--repack mq4 --kv-q8`, it reached 145.1 / 142.0 / 130.2 tokens/s.

### Qwen4-35B-A3B-UD-Q4_K_XL

| Metric | Upstream ROCm | Strix Vulkan | Gungnir original | Gungnir MQ4 |
| :--- | ---: | ---: | ---: | ---: |
| Prefill (tokens/s) | 1,336 / 1,296 / 1,267 | 2,097 / 2,096 / 1,871 | 1,851 / 2,162 / 2,005 | 1,836 / 2,132 / 1,974 |
| AR first text (ms) | 428 / 1,624 / 3,195 | 306 / 1,087 / 2,080 | 280 / 975 / 2,047 | 280 / 983 / 2,070 |
| AR decode (tokens/s) | 46.3 / 45.7 / 44.8 | 53.9 / 51.2 / 51.8 | 50.6 / 48.4 / 48.3 | 62.0 / 58.9 / 58.7 |
| MTP decode (tokens/s) | 62.1 / 61.2 / 50.0 | 67.6 / 47.6 / 52.7 | 67.8 / 59.0 / 60.1 | 69.8 / 59.5 / 61.6 |
| AR total time (s) | 1.788 / 3.002 / 4.605 | 1.475 / 2.319 / 3.295 | 1.526 / 2.277 / 3.358 | 1.322 / 2.053 / 3.144 |
| MTP total time (s) | 1.466 / 2.642 / 4.416 | 1.304 / 2.509 / 3.489 | 1.231 / 2.068 / 3.129 | 1.193 / 2.055 / 3.140 |

On a separate native workload with high draft acceptance, MTP reached
107.8 / 102.4 tokens/s at 512 / 2,048 input tokens with original weights
and 122.4 / 116.0 with MQ4.

## Continuous batching performance

These short bursts include queueing and prefill. Each server used 16 slots
of 512 tokens, no prompt cache, 33-token prompts and 64 streamed output
tokens. Rates are aggregate output tokens/s from burst release to the last
response, using the median of four runs per client count. The sustained
column reports a separate three-turn run at 16 clients. All configurations
completed 48/48 sustained requests.

| Model | Server | 1 client | 2 | 4 | 8 | 16 | First text p50 / p95 at 16 (ms) | Sustained at 16 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.6 | Upstream ROCm | 53.8 | 51.6 | 80.2 | 99.1 | 218.4 | 630 / 638 | 214.5 |
| Qwen3.6 | Strix Vulkan | 54.6 | 49.7 | 63.2 | 72.3 | 182.3 | 648 / 655 | 179.3 |
| Qwen3.6 | Gungnir M3 original | 59.8 | 71.4 | 130.1 | 181.7 | 234.7 | 350 / 353 | 234.6 |
| Qwen3.6 | Gungnir M4 original | 80.9 | 93.8 | 143.2 | 180.8 | 234.0 | 352 / 355 | 235.0 |
| Qwen3.6 | Gungnir M4 MQ4 | 87.8 | 112.4 | 154.1 | 198.3 | 248.2 | 346 / 350 | 248.6 |
| Qwen4 | Upstream ROCm | 42.8 | 68.3 | 66.7 | 68.2 | 195.4 | 746 / 1,278 | 169.9 |
| Qwen4 | Strix Vulkan | 47.3 | 72.2 | 53.2 | 67.1 | 128.8 | 697 / 712 | 126.9 |
| Qwen4 | Gungnir M3 original | 47.3 | 70.0 | 104.7 | 157.2 | 205.3 | 452 / 470 | 205.3 |
| Qwen4 | Gungnir M4 original | 50.2 | 73.7 | 111.4 | 155.0 | 204.5 | 454 / 474 | 205.2 |
| Qwen4 | Gungnir M4 MQ4 | 66.0 | 87.2 | 118.9 | 168.7 | 215.1 | 448 / 462 | 215.7 |

See [server and client settings](../architecture/continuous-batching.md#reproducing-the-burst-comparison)
for the burst workload. The [four-stream essay test](../qwen4/concurrency/overlap.md#four-stream-http-with-the-combined-solo-forecasts-bc68b54)
measures overlapping decode on longer outputs.

## Earlier Qwen4 investigations

- [Original baselines](../history/09-10-baselines/phase9.md#release-http-comparison), [memory pressure](../history/09-10-baselines/phase9.md#32k-memory-pressure-follow-up)
  and [early DFlash2 trials](../history/09-10-baselines/phase9-hybrid-int.md)
- [Same-machine HTTP comparisons](../history/09-10-baselines/phase10.md#same-machine-http-results)
  and the [MQ4 verification fix](../history/09-10-baselines/phase10-mq4.md)
- [Verification width](../history/11-13-verification/phase12-controls.md), [independent FP32 controls](../history/11-13-verification/phase13-quality.md)
  and [integrated kernel measurements](../history/11-13-verification/phase13.md#integrated-qualification-gung-329)
- [Long-context qualification](../history/14-16-kernels/phase14-qualification.md), [original-weight throughput](../history/14-16-kernels/phase15.md)
  and [greedy vocabulary screening](../history/14-16-kernels/phase15-screen.md)
