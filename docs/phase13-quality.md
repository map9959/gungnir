# GUNG-320: frozen Qwen4 controls

Use the [Phase 9 shards and embedded tokenizer](qwen4-reference.md), raw
UTF-8, no added or parsed special tokens. Tuning uses the three Phase 9
inputs (prose, code and long), 8 incremental predictions each for FP32.
The original CPU controls stay at 64/64/4. Held-out FP32: 704 predictions
each (2,112 total). Inputs below are C++ strings, no implicit trailing LF:

```cpp
run("story", "After the tide withdrew, the lighthouse keeper found a wooden box on the stairs. Inside it was", 704);
run("source", "#include <vector>\n#include <algorithm>\n\n// Merge overlapping closed intervals, ordered by start.\nstruct Interval { int start, end; };\nstd::vector<Interval> merge(std::vector<Interval> intervals) {\n", 704);
std::string ledger;
for (int i = 0; i < 100; ++i)
    ledger += "Entry " + std::to_string(i) + ": the north platform received " + std::to_string((37*i+9)%101) + " crates of pears and returned the empty baskets by rail.\n";
run("ledger", ledger + "Summarize the deliveries, starting with the first ten entries:\n", 704);
```

Fresh state per input; no sampling, EOS stop, template, penalties or drafts.
Use the external greedy ID (lowest ID on ties) to advance every participant.
One prompt prefill followed by single-token steps; use cached M3 with one
active slot, original weights, FP16 KV and full head. Score each workload
separately over all 248,320 logits using double KL(reference || evaluated)
in nats, nearest-rank p95, and forced argmax matches. Changed arithmetic
must have mean and p95 no higher and matches no lower than Phase 12 on
**each** held-out set. Review worst rows and routing separately. Do not
tune on these sets. No automatic promotion: require operator, rollback and
schedule checks in [Phase 13](phase13.md) and explicit review of CPU
failures. CPU still requires every row ≤0.001 and exact forced and free
greedy agreement on both full and cached replays.
