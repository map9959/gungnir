# Qwen4 time to first text (GUNG-571)

Baseline `ec14d85`, original Q4_K_XL and Q8_0 DFlash2, FP16 KV,
automatic drafting and greedy verification. On the [138 matched
answers](phase43.md#where-identical-answers-take-longer), 3.14 of
the 4.12 extra seconds occurred before the first visible text.
The ten longest prompts contributed 1.70 seconds of that difference.

## Avoid overwritten DFlash2 ring entries

The 3,235-row profile for the [prefill investigation](phase43.md#gung-570-cold-retrieval-prefill)
included 2,222 wide Q8 dispatches for 202 full draft groups, totaling
28.46 ms and 2.89 raw GB of fetches. The draft encoder projects 16
rows at a time, with one input and ten KV projections per group.
Only the last 2,048 prompt entries can survive in its circular buffer.
Test skipping complete groups overwritten before first use. At 5,436
rows this should remove 211 of 340 groups, about 30 ms extrapolating
from the shorter trace. A reusable checkpoint must retain its own
full window, even if the current request needs only a suffix. Keep
absolute rotary positions and the original batch sizes for retained
rows. Leave target KV, GDN state and all generation work unchanged.

For a cold 5,436-token request the first chunk has 4,096 rows with
1,340 more to come. Keep its last 720 rows (708 live, rounded up to
45 full groups), then all 84 groups of the second chunk. When saving a
reusable first chunk, keep 128 groups there instead: a subsequent hit
may supply a shorter suffix. With 2,048 or more rows still to come,
the existing code already skips that entire chunk and marks the
checkpoint unwarmed.

The CPU `qwen4-depth` test passed group alignment, short final
group, full overwrite and checkpoint retention checks. A separate
CPU simulation wrote absolute row indices modulo 2,048 for all
prompt lengths 1–8,191, with and without checkpointing, at chunk
limits 64, 65, 255, 256, 1,009, 2,047, 2,048, 2,049, 2,064, 3,071,
4,095 and 4,096. All 242,267 final and saved windows contained every
live index in its original slot. This does not check GPU arithmetic.

The full-model
`gungnir-prefix-check` probe saves a 6,143-token request and retries
with 4,097 tokens. Compare the first verification pass's draft and
acceptance counts to a cold request as well as the verified IDs.

Hardware checks are pending. Compare the checkpoint probe, full
logits and continuations, then cold retrieval ABBA, the streaming
subset and the complete natural panel. `eval_last_logits` without a
session bypasses draft warmup, so its wall time cannot measure this change.
