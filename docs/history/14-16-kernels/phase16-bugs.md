# Phase 16 bug sweep (GUNG-385)

Baseline `95e2c5c`. This follow-up to the [Phase 15 audit](phase15-audit.md)
checks queue admission, Qwen3.6 prefill storage and speculative dispatch.

## Cancelled requests held queue capacity

With two slots, block the owner inside its first prefill, then submit four
requests whose cancellation probes return true immediately. All four calls
return, but their prompts remain in the waiting deque. The next live caller
gets `inference queue full` before the owner can make another admission pass.

`batch-queue` links the real scheduler to a CPU engine and uses promises to
force that ordering. It failed on the baseline and passed 100 runs plus an
ASan/UBSan run with the fix. A cancelling caller now removes its own waiting
entry under the queue lock. The owner still controls active slots. On terminal
failure it also releases references to finished requests after notification;
the exception remains available to future callers. There is no restart logic.

## Discarded Qwen3.6 prefill history and seed

Standalone M3 and logit evaluation requested normalized hidden rows that
neither caller consumed. Single-span batch prefill did the same outside
predictor slots. Each row copied 2,048 FP32 values device to device. The
destination slab used `capacity * 8192` bytes even for a short prompt:
256 MiB at 32,768 context. Standalone allocated it on first multi-token use;
batch allocated it at construction, including with MTP disabled.

Use the existing one-segment prefill path with a null hidden destination.
It runs the same block loop and skips those copies. Slot zero retains its
own MTP history. Additional predictors still share a capacity-sized scratch
slab for prompt chunks and boundary rows. Logit evaluation also skips the
separate multi-token argmax and blocking four-byte seed readback. A one-token
prompt still uses M3. The requested logits readback remains synchronous.

## Qwen3.6 dispatch validation

The cooperative fallback called single-slot verification in order, validating
each request as it went. Repeating slot zero at the same position advanced
the first request before the second failed. Both cooperative and graph paths
also wrote verified widths before validating the batch. Validate all spans,
slot uniqueness and previous anchors first. Keep the 16-row packed workspace
limit on shared verification; serial calls use independent widths of 1–4.

Standalone M3 and M4 also added two signed lengths before checking capacity.
Check the limit first and compare the prompt size with the remaining space.
M4 sends the final prompt token directly to the device predictor, bypassing
prefix validation. Reject an invalid anchor before resetting the engine.
The HTTP handler already checked lengths; these are C++ API checks.

## Reproduction and decision

Release, `gfx1151`, original Qwen3.6 Q4_K_XL with MTP weights, FP16 KV,
no repack. Run `gungnir-batch-test MODEL --check-dispatch` under the GPU
wrapper, then repeat with `--mtp` and `--mtp --cooperative`. For the baseline
control, link the `95e2c5c` engine with the probe, skipping the invalid
generation inputs and printing the allocation delta and first output fields.
The duplicate-slot request uses one anchor per entry and zeroed outputs.

| Check | Baseline engine | `f3ab283` |
|---|---|---|
| Five-token evaluation, capacity 512, engine-owned bytes added | 4,194,304 | 0 |
| Rejected duplicate, cooperative: first count / width | 1 / 1 | 0 / 0 |
| Rejected duplicate, graph: first count / width | 0 / 1 | 0 / 0 |

Both fixed paths accepted the corrected two-slot retry at the original
positions. Seed matched the maximum logit. The new limit and anchor checks
passed; invalid generation inputs were tested only on the fix. The Release
`batch-queue` CTest and `--scheduler`, `--prefill-fallback` (64 and 128 rows),
`--prefill-bounds --mtp` (six slots, four rows) and `--mtp` passed. Isolated
batch and mixed MTP-to-AR comparisons reported zero maximum KL. Transition
depths 0–3 matched greedily with maximum KL 0.00013409. The separate
original-path B diagnostic still matched only 4/5, consistent with the
Phase 15 discrepancy.

Keep the fixes for admission, validation and eliminated unused storage.
The allocation counter excludes private library workspaces. Copy sizes
follow from the guarded calls; no transfer trace, throughput trial, full
CTest suite, frozen oracle or Qwen4 run was part of this sweep.
