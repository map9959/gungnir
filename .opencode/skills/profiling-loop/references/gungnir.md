# Gungnir `gfx1151` Hardware & Operating Reference

See [`docs/PLAN.md`](../../../docs/PLAN.md) for the active standalone C++/HIP
architecture and phases.

## Hardware invariants (AMD Strix Halo / `gfx1151`)

- **Memory:** Unified LPDDR5X-8000 (~256 GB/s theoretical, ~210–230 GB/s sustained).
  Keep one canonical weight bank and respect the 32 GiB GPU cap / 2 GiB reserve
  unless explicitly overridden.
- **No managed memory:** `gfx1151` reports `XNACK: 0`. Never enable
  `hipMallocManaged` or `GGML_CUDA_ENABLE_UNIFIED_MEMORY`.
- **Wavefront & LDS:** Native `wave32`, RDNA 3.5 `16×16×16` WMMA, **64 KiB LDS per CU**.
  Cap occupancy math at 64 KiB even when newer ROCm runtimes report 128 KiB/WGP.
- **GPU & build exclusivity / teardown:** Launch GPU work via `scripts/run_gpu.sh`
  (blocking `flock` on `/tmp/opencode/gungnir-gpu.lock` + `systemd-run --user --scope`;
  use `--bench` or `--profile` to also hold `/tmp/opencode/gungnir-build.lock` for a
  quiet 100W PPT / LPDDR5X bus) and builds via `scripts/run_build.sh`.
  Keep remote hostnames and credentials outside the repository.

## Canonical model profile (`Qwen3.6-35B-A3B`)

- 40 layers: 30 Gated DeltaNet (GDN) + 10 full attention (`head_dim = 256`).
- MoE: 256 routed experts (top-8 active) + 1 shared expert; `vocab = 248320`.
- Active logical payload on `UD-Q4_K_XL` is ~2.75 GB/token (~76–85 tok/s AR ceiling)
  because dense, shared, and output-head matrices are `Q8_0`.
- Draft heads (MTP / DFlash) do **not** need full 248K vocabulary evaluation;
  a 16K–32K shortlist or parallel DFlash block draft remains **lossless** as long
  as the target verifies against the full 248K vocabulary.
