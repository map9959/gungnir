# Four simultaneous essay streams (GUNG-562)

## CPU waiting during verification

The [last changing-prompt HTTP comparison](phase43.md#gung-562-width-16-expert-locality)
averaged 220.33 tok/s. At unchanged acceptance, 230 tok/s requires
4.2% less time per cycle. Since the CPU and GPU share a power budget,
test whether blocking host waits free enough power to reduce that time.

Use `ec14d85`, gfx1151, ROCm Clang 22 Release. Restrict
[`verify_width`](../bench/verify_width.cpp) to eight rows and extend
its cycle limit to 220 in a temporary build. Four slots, one proposal
each, fixed printing press prompts, 1,024 context, FP16 KV. Call
`hipSetDeviceFlags(hipDeviceScheduleBlockingSync)` before creating
the engine in B. `hipGetDeviceFlags` returned 1 in A and 4 in B.
Run 24 cycles per repetition first, then 196 in ABBA order under
the benchmark lock. Compare IDs and commit counts across builds.

| Leg | User CPU s | System CPU s | Warm ms/cycle, reps 1 / 2 | Warm tok/s, reps 1 / 2 |
|---|---:|---:|---:|---:|
| A1 | 22.63 | 16.84 | 29.540 / 29.507 | 227.12 / 227.38 |
| B1 | 4.24 | 17.38 | 30.358 / 30.367 | 221.00 / 220.94 |
| B2 | 4.23 | 17.43 | 30.443 / 30.391 | 220.39 / 220.76 |
| A2 | 23.05 | 16.32 | 29.549 / 29.513 | 227.05 / 227.33 |

**Reject blocking waits.** User CPU time over the whole process
fell, but mean warm latency rose from 29.53 to 30.39 ms/cycle.
All legs committed the same 1,315 tokens per repetition. The native
probe measures synchronous verification; the goal remains a mean
of 230 tok/s over the standard changing HTTP essay windows.
