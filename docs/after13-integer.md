# Grouped Q4_K activation reuse (GUNG-333)

**Reject `66bd6b4`**, reverted in `e716038`. The original sums are
expensive in instruction count, but saving them did not consistently
shorten verification.

The Phase 13 grouped gate and up dots each sum the same eight signed
activation bytes per lane, once per output row. Instead prepare one
16-byte record with both four-byte words, their sum and the FP32 scale.
One additional dispatch per eligible layer writes 4 KiB per token into
unused gate scratch. This increases the activation footprint from
2,304 bytes per token. Integer products, minimum correction, reduction
order and output quantization remain unchanged.

Disassemble the gfx1151 bundle of `libgungnir_qwen4.so` with
`llvm-objdump --offloading`, then `-d --demangle` on the extracted GPU
object. Across the grouped Q4_K kernel body (modes 2 and 3), static
`v_dot4_i32_iu8` counts fell from 80 to 40. The 72 `global_load_b32`
instructions became 14 b32, two b96 and 18 b128. Both had 71
`ds_bpermute_b32`. These counts exclude the preparation kernel and
do not measure DRAM traffic.

The GPU operator CTest matched all output bytes and finite scales at
widths 2–16. The frozen 300-token M4 essay matched with zero prompt
KL and logit error. Wide mixed MTP passed with two rejections and
zero subsequent AR KL.

## Paired screen

Release, gfx1151, original Q4_K_XL. Use `scripts/run_gpu.sh --bench`
and `gungnir-verify-width "$MODEL" 24`, switching shared libraries with
`LD_LIBRARY_PATH` between `1989120` and the trial. ABBA then BAAB,
one warm-up and two measurements per width per leg. Eight observations
per cell, median [range] in ms/cycle, including preparation and rollback:

| Rows | Phase 13 | Prepared |
|---:|---:|---:|
| 1 | 18.583 [18.569–30.083] | 18.566 [18.534–18.581] |
| 2 | 23.803 [23.727–23.828] | 23.749 [23.660–23.783] |
| 3 | 28.146 [27.904–28.179] | 28.271 [28.236–28.410] |
| 4 | 32.341 [32.243–33.578] | 32.382 [32.312–32.489] |
| 8 | 42.387 [42.221–42.942] | 42.255 [42.144–43.370] |
| 12 | 54.001 [53.906–54.492] | 53.868 [53.605–58.558] |
| 16 | 65.577 [65.342–68.200] | 65.297 [64.964–66.216] |

Per-slot commit counts agreed. Removing five of 112 observations with
reads or major faults leaves 28.158 → 28.271 at three rows and
42.366 → 42.255 at eight. The small width-eight benefit does not justify
the added path and the loss at three rows. No HTTP promotion run.
