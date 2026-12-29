# Gungnir `gfx1151` Hardware & Operating Reference

See [`docs/PLAN.md`](../../../../docs/PLAN.md) for the active standalone C++/HIP
architecture and tasks.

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

## SQLite trace analysis

Copy a completed trace off the GPU machine and open it read-only. Apply
`timeout --kill-after=5s 60s` to the process running the analysis. SQLite's
`.timeout` limits lock contention only. A read-only connection can still
generate substantial temporary-file traffic.

`kernels` joins several profiler tables. For repeated lookups, extract the
columns once and index the lookup key. This example checks the plan for the
124 dispatch IDs preceding each selected kernel in a single-process trace:

```sql
PRAGMA temp_store = MEMORY;
CREATE TEMP TABLE k AS
SELECT dispatch_id, name, duration FROM kernels;
CREATE UNIQUE INDEX dispatch_key ON k(dispatch_id);

EXPLAIN QUERY PLAN
SELECT k.name, count(*), sum(k.duration)
FROM k AS a CROSS JOIN k
WHERE a.dispatch_id < 172808 AND a.name LIKE '%filter_scores<7>%'
  AND k.dispatch_id BETWEEN a.dispatch_id - 124 AND a.dispatch_id - 1
GROUP BY k.name;
```

Use memory-backed temporary tables only when the working set fits. The
`CROSS JOIN` keeps the selected dispatches in the outer loop in SQLite.
Look for `SEARCH k USING INDEX dispatch_key` with both range bounds.
An inner `SCAN` repeated for every outer row can turn a small report into
hours of work. Remove unused window functions and check the plan again
after any rewrite.

Run the `SELECT` without `EXPLAIN QUERY PLAN` in the same session only
after checking the plan. Verify the number of matching dispatches and
joined rows before interpreting timings. The example trace had 96 matches
and 11,904 joined rows. If IDs have gaps, use an indexed row number for
positional windows, as in [`scripts/qwen4_wide.sql`](../../../../scripts/qwen4_wide.sql).
