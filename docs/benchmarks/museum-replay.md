# Museum scheduling: prompt and continuation replay

The [eight-request comparison](../history/27-33-drafting/phase33.md#scheduling-sensitivity)
found a 61-pass difference on the original museum request. Two
effects stand out: Loom's answer was easier for Gungnir to draft,
and Gungnir left DFlash2 after three blocks even on that answer.

## Change the prompt, let Gungnir generate

Use the Phase 33 engine on gfx1151, original Qwen4-35B-A3B-UD-Q4_K_XL,
Q8_0 DFlash2, 4,096 capacity, greedy, 512 outputs. Reset between
requests. Reconstruct [Loom's non-thinking format](../history/09-10-baselines/phase10-loom.md#prompt-accounting-and-latency)
by prepending a system turn containing `Reasoning effort is set to off.`
and removing both pairs of newlines from `<think>\n\n</think>\n\n`.
Run the original, both changes, system only, suffix only, both, original.

| Format | Input tokens | Passes | Accepted | DFlash2 blocks |
|---|---:|---:|---:|---:|
| Gungnir | 78 | 183 | 328 | 3 |
| System only | 91 | 162 | 349 | 3 |
| Suffix only | 76 | 166 | 345 | 3 |
| Both | 89 | 168 | 343 | 3 |

Repeated pass counts agreed. Both changes matched Loom's reported
input length. The generated text matched only the first 40 bytes of
Loom's answer before diverging. Gungnir's original format reproduced
its entire 1,816-byte HTTP answer. Changing format alone saved 15
passes, leaving 46 to Loom's 122.

## Hold the continuation fixed

In a scratch build, re-encode the saved HTTP content without special
tokens. Both answers encoded to 512 tokens and decoded byte-for-byte.
Seed with the first recorded token. At each pass, run the normal draft
and target, compare the drafts against the recorded continuation, commit
the matching prefix and advance with the next recorded token. Preserve
the ordinary rollback, state updates, depth trimming and 8,192 cutoff.
For the second policy disable only the time-based handoff. Check that
every resulting ID matches the replay input.

| Prompt | Recorded answer | Normal passes / accepts | Stay on DFlash2 passes / accepts |
|---|---|---:|---:|
| Gungnir | Gungnir original | 183 / 328 | 159 / 352 |
| Reconstructed Loom | Gungnir with both format changes | 168 / 343 | 132 / 379 |
| Reconstructed Loom | Loom | 153 / 358 | 114 / 397 |
| Gungnir | Loom | 152 / 359 | — |

The first two normal results are the free-generation controls. Replaying
the original reproduced all 183 passes and 498 proposals. The target
agreed with every checked label on both of its own continuations.
With the reconstructed prompt and Loom answer, 14 of 511 next-token
choices differed from Gungnir's greedy target, starting at zero-based
output index 8. This is why free generation and forced replay differ.

Loom's live counters were 122 passes, 389 accepts and 513 proposals.
Gungnir's forced replay with DFlash2 retained took 114 passes, 397
accepts and 516 proposals. Loom's internal token IDs were unavailable:
equal lengths and byte round trips cannot guarantee identical token
boundaries. These are diagnostic pass counts, not a speed comparison.

Keeping DFlash2 active universally previously [slowed the original
request](../history/27-33-drafting/phase31.md#switching-on-the-gpu-gung-544). Test whether the
controller can recognize later high-yield spans using only committed
history. Measure elapsed time as well as passes on unseen prompts.
