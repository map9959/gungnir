# Phase 9.10 — Qwen4 DFlash2 hybrid drafting

`4a32ccd` adds opt-in single-stream greedy DFlash2 to the standalone C++/HIP
Qwen4 engine, using the GGUF loader from `aa6deea`. Keep depth-3 MTP as the
default. Depth-7 DFlash2 improved warm decode by 44% on regular JSON and 52%
on counting, but lost about 7–8% on binary search and a multiplication table.

The [original-weight integration trial](phase9-hybrid-int.md) measured
102.85 → 154.59 tok/s on counting with 0.817 GiB extra GPU allocation.
That comparison also predates the final stream synchronization in `663f4ce`.

## Checkpoint and precision

- Target: Qwen4-35B-A3B-UD-Q4_K_XL, both GGUF shards, with in-file `blk.40` MTP.
- Draft: [Loom Q8_0 GGUF, pinned revision](https://huggingface.co/loom-fun/Qwen4-35B-A3B-dflash2-GGUF/resolve/fa5e3c75a6f798427e28345ae7716dc4c0af20f9/Qwen4-35B-A3B-DFlash2-Q8_0.gguf),
  420,178,784 bytes. Verified SHA-256 of the full download:
  `5f3749e9b08b03a3de426dd5bdbc847bb156aaf9b170297aafafcb8bb6a18581`.
  The loader checks the schema and layout; verify the digest separately.
- Source: [RadixArk BF16 configuration](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8/config.json)
  (Apache-2.0). The [Loom package](https://huggingface.co/loom-fun/Qwen4-35B-A3B-UD-Q4_K_XL-loom/blob/main/model.json)
  identifies the conversion. Execution uses native Gungnir kernels.
- `--repack none` retains the original target GGUF precision, including its
  Q6_K head. All reported measurements and AR oracles used `--repack mq4`,
  which requantizes eligible target dense matrices and the shared head to
  four bits. The external drafter stays Q8_0 with F32 norms and convolution
  bases. Exact greedy agreement applies to the tested MQ4 target only.
  Original-precision DFlash2, BF16 draft parity and Q8 KV remain unverified.

## Execution and limits

Use `gungnir-bench --model "$TARGET" --mode m4 --repack mq4 --draft-vocab 65536
--depth 7 --dflash2 "$DRAFT"` with the first target shard and the verified
draft file. The benchmark accepts DFlash2 depths 4–7. The shortlist applies
to MTP; DFlash2 and target verification use the full 248,320-token head.

1. Capture the mixed attention inputs at zero-based trunk layers 20, 24, 28,
   32 and 36 during prefill and verification. These are the next-layer HC
   inputs corresponding to source IDs 19, 23, 27, 31 and 35. Project the
   concatenated 10,240 channels to 2,048, normalize and populate a 10 MiB
   FP16 K/V ring for five draft layers.
2. Embed the anchor and seven masks (ID 248077). Each layer uses causal
   sliding-window attention (2,048 positions, 16 query and two KV heads of
   width 128), NeoX RoPE, two-tap dynamic convolutions in groups of 16 and a
   6,144-wide SwiGLU. A rank-256 predecessor/successor selector reranks the
   top 16 candidates per masked position.
3. Verify up to eight consecutive rows in one target pass. Each row has a
   causal end; sparse QSA can pool two completed blocks. On rejection,
   restore the GDN and PLE state at the accepted prefix, trim history and
   QSA pool counts, and overwrite stale KV at subsequent positions. Only
   committed rows warm the draft ring and MTP cache. Emit accepted drafts
   plus the target's next greedy token, subject to output and EOS limits.
4. Start with MTP for prompts of 8,192 tokens or more. Switch permanently to
   MTP for the request once the committed position reaches 8,192 or, after
   at least four cycles, cumulative acceptance averages fewer than two
   drafts per cycle. MTP resumes at depth two and adapts up to three.
   Configuring DFlash2 requires a single slot and a target with the embedded
   `blk.40` MTP block enabled. The engine rejects other configurations,
   invalid draft files and insufficient memory. Omit `--dflash2` for batching.

Per-stage statistics measure host wall time. Asynchronous cache updates
can count toward the next draft. The initial results below stopped timing
after the final token callback and may exclude outstanding cache updates.
The integrated timer now waits for the last update before reporting totals.

The default target capacity is 8,448 tokens; `--ctx` must be a multiple of
256, with a nonempty prompt shorter than capacity. The 2,048-token draft
window and 8,192-token routing threshold are separate from target capacity.
At default capacity the benchmark reported 25.700 GiB for MTP and 26.438 GiB
for the hybrid, including seven rollback positions. These are engine
allocations, not system-wide peaks. The draft admission check accounts for
the configured 32 GiB cap and 2 GiB reserve.

## Exact inputs and correctness

Text prompts used the default single-user chat template, thinking disabled,
fixed output lengths and no EOS stop. Quoted content below is literal input.

| ID | Prompt tokens | Output tokens | `--prompt` |
|---|---:|---:|---|
| Code | 20 | 128 | `Write a C++ function for binary search` |
| Math | 38 | 128 | `Give the multiplication table for 7 from 1 through 30. Show each line as 7 x n = result.` |
| Count | 53 | 256 | `Output exactly the integers from 1 through 200, comma separated. Begin immediately with 1, 2, 3, 4, 5, and continue. No other text.` |
| JSON | 64 | 256 | `Output ONLY JSON lines for 20 user records with sequential id, name and email. Start with {"id":1,"name":"User 1","email":"user1@example.com"}. Use exactly the same keys and pattern, no spaces between fields.` |

For `--prompt-tokens 23`, `2049` and `8192`, the benchmark replaces the
chat input with the repeated and truncated tokenization of
`The quick brown fox jumps over the lazy dog while computing matrix multiplications on RDNA3.5.\n`
(`\n` is one newline, special-token parsing disabled).

The baseline `--mode m3 --dump-oracle` captured the final prompt's top 64
logits and generated greedy IDs. `--check-oracle` measured KLD on that
support and the exact greedy prefix. Every row below had **KLD 0 and
maximum absolute prompt-logit difference 0**. This does not measure full
vocabulary KLD at every generated position.

| Input | Greedy match | Build and route |
|---|---:|---|
| Code, shortened | 64/64 each | Final MTP depth 3 and hybrid depths 4, 5, 6, 7 |
| Code, Math | 128/128 each | Eight-row depth 7 |
| Count | 256/256 | Eight-row depth 7 |
| JSON | 256/256 | Final depth 7 |
| 23, 2,049 synthetic | 24/24 each | Eight-row depth 7; 2,049 repeated on final build |
| 8,192 synthetic | 16/16 | Eight-row build before final cleanup, MTP fallback |

The 8K run checks routing and target output. It does not demonstrate DFlash2
proposal quality at 8K. Final cleanup skipped unnecessary draft warming
when starting on MTP and consolidated shared-head dispatch.

Three targeted CTests passed: `dflash2-gguf` (real directory, sparse
payload and six malformed cases), `qwen4-kernels` (including CPU FP32
comparison of all seven GDN snapshots), and `dflash2-kernels` (top-16
tie handling, coupled selector and causal attention). The verbose attention
run measured 141.27 dB SNR / 2.74628e-7 maximum error at position 13 and
123.67 dB / 1.88579e-6 at 2,053, across ring wrap. The widened GDN test
passed its 100 dB state/snapshot and 40 dB quantized-output gates.

## Warm ABBA measurements

Strix Halo `gfx1151`, ROCm clang 22.0.0, default context and FP16 target KV.
Each `scripts/run_gpu.sh --bench` sequence used A = baseline MTP depth 3,
B = hybrid depth 7, both MQ4 with `--draft-vocab 65536`. Each invocation
used `--warmup 1 --reps 3`. Cells show decode tok/s median [min–max].
Percentages compare the means of the two per-arm medians. Code, Math and
Count used the eight-row build before cleanup; JSON used the final build.

| Input | A1 | B1 | B2 | A2 | Change |
|---|---:|---:|---:|---:|---:|
| Code | 100.499 [98.525–101.262] | 93.576 [93.425–95.589] | 92.460 [79.002–95.734] | 101.136 [101.045–101.284] | −7.7% |
| Math | 112.802 [112.598–113.559] | 104.823 [104.484–105.219] | 104.823 [104.606–105.401] | 112.791 [112.504–113.326] | −7.1% |
| Count | 120.239 [120.047–120.497] | 182.895 [182.662–186.627] | 182.977 [182.578–186.617] | 120.090 [120.012–120.153] | +52.2% |
| JSON | 117.509 [117.322–117.861] | 168.728 [164.152–169.810] | 169.828 [169.680–172.659] | 117.448 [117.407–117.711] | +44.1% |

Paired medians below are listed in run order within each arm. Acceptance
counts come from the last repetition and include MTP cycles after fallback.

| Input | Accepted/drafted A → B | TTFT ms A → B | Total ms A → B |
|---|---|---|---|
| Code | 88/109 → 97/206 | 66.818, 66.300 → 68.494, 68.050 | 1352.754, 1321.330 → 1425.404, 1441.611 |
| Math | 93/98 → 92/118 | 84.310, 83.434 → 85.351, 85.156 | 1210.172, 1209.368 → 1296.228, 1295.545 |
| Count | 191/191 → 223/223 | 92.785, 91.975 → 97.324, 97.421 | 2216.076, 2216.762 → 1491.564, 1491.041 |
| JSON | 191/191 → 223/223 | 101.174, 105.391 → 107.591, 107.699 | 2274.167, 2277.317 → 1626.799, 1609.220 |

## Failed candidate and measurement limits

The first implementation verified two four-row tiles, skipping the second
on early rejection. It matched Code 64/64 and synthetic 23 and 2,049 at
24/24 each. Warm Code ABBA for 128 outputs gave 101.661 [101.267–101.861],
79.940 [79.876–80.286], 79.963 [79.846–80.542], 101.324 [101.297–101.603]
tok/s. It used 26.187 GiB and accepted 95/223 drafts. The single-pass
implementation replaced it. Even with the wider pass, rejection wastes
target work; the fallback heuristic did not eliminate the Code and Math losses.

Cold diagnostic runs used the Code prompt with `--warmup 0 --reps 1`.
Under `--profile`, MTP at 32 outputs measured 75.706 tok/s and 1147.857 ms
TTFT; the discarded two-tile draft at 64 outputs measured 15.705 tok/s and
197.816 ms TTFT. A separate 16-output counter attempt on that draft gave
63.720 tok/s and 1462.811 ms TTFT. Different lengths, graph initialization
and instrumentation preclude a paired cold comparison. No final cold ABBA
or usable profiler trace/PMC files were obtained. The measurements support
opt-in use for highly predictable streams; stochastic decoding, simultaneous
DFlash2 requests and representative production traffic were not evaluated.
