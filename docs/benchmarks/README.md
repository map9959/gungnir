# Benchmarks and test inputs

[Documentation index](../README.md) · [Current results](../../README.md#qwen4-benchmarks) · [HTTP client options](../architecture/continuous-batching.md)

## Fixed-length prompts

Each file has one user message per line. Keep the original ordering:
experiment reports use one-based line numbers.

| File | Prompts | Purpose |
| :--- | ---: | :--- |
| [Original panel](prompts/phase36-prompts.txt) | 50 | Mixed workloads, including the original coding and table groups |
| [Additional prompts](prompts/phase39-prompts.txt) | 6 | Three coding and three table requests |
| [Scheduling panel](prompts/phase34-prompts.txt) | 16 | Eight scheduling requests and eight other workloads |
| [Held-out prompts](prompts/phase35-held.txt) | 8 | Additional requests for the earlier scheduling comparison |

To assemble the 56-prompt comparison from the repository root:

```sh
panel=$(mktemp)
cat docs/benchmarks/prompts/phase36-prompts.txt \
    docs/benchmarks/prompts/phase39-prompts.txt > "$panel"
```

Pass `--prompt-file "$panel"` to `gungnir-concurrent --loom diverse`.
See the [fixed-work protocol](../history/34-43-serving/phase43.md#fresh-comparison-with-loom-030)
for request order, warmup and timing. The [historical tables](history.md)
and [museum scheduling replay](museum-replay.md) cover different workloads.

## Natural answers

The [200-prompt panel](../history/34-43-serving/phase41.md#reproduction)
uses `gungnir-panel41` and allows each response to stop naturally.
The [writing evaluations](prompts/phase41-writing.txt) and
[thinking subset](prompts/phase41-thinking-writing.txt) record the blinded
writing judgments. Use the [grading protocol](../history/34-43-serving/phase41.md#frozen-evaluation-protocol)
when interpreting the scores.
