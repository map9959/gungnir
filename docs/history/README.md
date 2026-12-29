# Experiment history

[Documentation index](../README.md) · [Current plan](../PLAN.md) · [Optimization history through Phase 36](optimization-history.md)

## After Phase 43

The [Qwen4 experiment history](../qwen4/README.md) continues by task.
It covers the changes integrated in `96b9a24` and the subsequent
four-stream trials through `a551cd2`.

| Task | Outcome |
| :--- | :--- |
| [First text and completion](../qwen4/README.md#first-text-and-complete-answers) | Gungnir finished the 138 identical answers sooner overall. C++ remained slower. |
| [Coding, tables and fallback](../qwen4/README.md#coding-tables-and-automatic-fallback) | Tables and warmed coding beat Loom in all four pairs. Mixed coding won three. |
| [Quality and numerical checks](../qwen4/README.md#qualification-and-numerical-limits) | The frozen answers held. Independent FP32 discrepancies remain open. |
| [Four concurrent streams](../qwen4/README.md#four-concurrent-streams) | Changing essays averaged 221.79 tokens/s against a goal of 230. |

## Numbered experiments

These reports preserve the original experiment numbers, measurements and
decisions. Each range links to its directory of detailed studies. Use the
summary links to find the outcome of a particular phase. Some reproduction
instructions refer to files at a specific historical Git revision.

| Reports | Phase summaries |
| :--- | :--- |
| [09–10 · Baselines](09-10-baselines/) | [9: Qwen4 bring-up](09-10-baselines/phase9.md) · [10: Strix Halo comparisons](09-10-baselines/phase10.md) |
| [11–13 · Verification](11-13-verification/) | [11: Numerical checks](11-13-verification/phase11.md) · [12: Verification and prefill](11-13-verification/phase12.md) · [13: Cooperative kernels and WMMA](11-13-verification/phase13.md) · [Q4_K follow-up](11-13-verification/after13-synthesis.md) |
| [14–16 · Kernels](14-16-kernels/) | [14: Qualification](14-16-kernels/phase14-qualification.md) · [15: Decode and memory](14-16-kernels/phase15.md) · [16: Component costs](14-16-kernels/phase16.md) |
| [17–18 · Decode](17-18-decode/) | [17: Throughput experiments](17-18-decode/phase17.md) · [18: Single-stream performance](17-18-decode/phase18.md) |
| [19–21 · Projections](19-21-projections/) | [19: Hyperconnections](19-21-projections/phase19.md) · [20: Projections](19-21-projections/phase20.md) · [21: Loom comparison](19-21-projections/phase21.md) |
| [22–23 · Fusion](22-23-fusion/) | [22: Kernel fusion](22-23-fusion/phase22.md) · [23: Throughput and rejected trials](22-23-fusion/phase23.md) |
| [24–26 · Accuracy](24-26-accuracy/) | [24: Residency and accuracy](24-26-accuracy/phase24.md) · [25: Decode parity](24-26-accuracy/phase25.md) · [26: Fidelity and coverage](24-26-accuracy/phase26.md) |
| [27–33 · Drafting](27-33-drafting/) | [27: Adaptive speculation](27-33-drafting/phase27.md) · [28: Proposal selection](27-33-drafting/phase28.md) · [29: Cost per token](27-33-drafting/phase29.md) · [30: Profiling](27-33-drafting/phase30.md) · [31: DFlash2](27-33-drafting/phase31.md) · [32: Measurements](27-33-drafting/phase32.md) · [33: Automatic settings](27-33-drafting/phase33.md) |
| [34–38 · Serving](34-43-serving/) | [34: Scheduling](34-43-serving/phase34.md) · [35: Chat and fallback](34-43-serving/phase35.md) · [36: Workload coverage](34-43-serving/phase36.md) · [37: Tokenization and routing](34-43-serving/phase37.md) · [38: Prefix caching](34-43-serving/phase38.md) |
| [39–43 · Evaluation](34-43-serving/) | [39: Evaluation goals](34-43-serving/phase39.md) · [40: Input rounding](34-43-serving/phase40.md) · [41: Quality and latency](34-43-serving/phase41.md) · [42: Code, tables and concurrency](34-43-serving/phase42.md) · [43: Verification and proposal traffic](34-43-serving/phase43.md) |

The [early scaling plan](qwen4-scaling-plan.md) and [Loom audit](../audits/loom-audit-summary.md)
provide context for the original performance targets.
