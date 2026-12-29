# Phase 29: cost per committed token (GUNG-538)

**Decision:** Keep the one-way budget with first-position assistance
as experimental `GUNGNIR_ADAPTIVE_DFLASH2=2`. It improved the two
focus requests over option 1 in both native and HTTP pairs. It showed
no general lead over sequential MTP. Keep defaults unchanged.

[Phase 28](phase28.md#live-equal-weight-blend) saved 26 passes on
scheduling but lost 1.7% throughput. A pass with seven draft tokens
costs more than a pass with two, and updating both predictors consumes
time. Test whether charging actual time per committed token can avoid
that loss while keeping the C++ gain.

## Request-local comparison (GUNG-539)

Start with `735d5ed` plus the Phase 28 scratch equal-weight selector
where indicated. Same model, Q8_0 DFlash2, FP16 KV, original target
head, 4,096 context and 512 generated tokens as in Phase 28. Use
the existing cycle clock from before drafting until after submitting
commit and cache updates. This excludes streaming callbacks. Some
asynchronous work is charged to the next cycle. Add no GPU fences.
Sum elapsed milliseconds and divide by total committed rows, including
one anchor per pass. Ignore a predictor's first sample, uncaptured
verification graphs and invalid or ≥100 ms samples.

* **Block first:** Run six assisted blocks, ending the trial early
  if their measured cost exceeds 12 ms/token. Otherwise sample eight
  sequential MTP cycles. Return to DFlash2 only with a measured 2%
  advantage, continuing to compare cumulative costs on each block.
* **MTP first:** Take the same eight MTP samples before the six
  assisted blocks. This tests sensitivity to the sampled span.
* **Unassisted:** Run the block-first trial with Phase 27 ranking.

Maintain the DFlash2 ring during MTP sampling using the same five
target feature taps and only the committed prefix. Normal MTP history
updates continue during DFlash2 cycles. Once the controller commits
to MTP, stop updating the ring. The existing 8,192-position cutoff
applies in every case.

Both targeted CTests passed. Each trial matched 300 essay oracle IDs
with zero top-k KL and max error, and all 5,120 native output IDs.
Single locked screen, one engine per leg, one reset per request.

| Trial | C++ tok/s | Scheduling tok/s | Six originals, s | Four additions, s |
|---|---:|---:|---:|---:|
| Block first | 130.46 | 124.12 | 31.746 | 17.061 |
| MTP first | 127.53 | 124.13 | 32.282 | 16.723 |
| Unassisted | 129.72 | 124.14 | 31.759 | 16.871 |

All three brought scheduling back toward sequential MTP. However,
sampling order changed the apparent winner. The assisted block-first
trial took 172 C++ passes versus 138 for the Phase 28 blend. On book
exchange it fell to 105.36 tok/s versus 113.66 for that blend.
MTP first lost on the original panel. The unassisted trial reached
only 115.31 tok/s on CSV versus 122.50–122.56 for Phase 28's control.
Reject these short trials. Different spans have different predictability
and charging ring maintenance to the MTP trial can favor DFlash2.

## One-way cost budget

[GUNG-540](phase29-540.md) tested four one-way policies on the
unassisted Phase 28 recordings. A four-block window at 11 ms/token
saved an estimated 89 ms on the original panel, mostly on JSON, but
switched away from DFlash2 after only 16 C++ blocks. The replay uses
historical MTP rates for scoring only. It cannot measure the cost of
switching predictors.

Test a different one-way policy with the assisted selector. Use the
Phase 27 sequential MTP rates of approximately 125–130 tok/s on the
focus pair to set an initial 8 ms/token budget. Check the cumulative
ratio after blocks three through eight. Allow 9 ms/token thereafter
so an isolated slow span does not trigger a permanent switch. For
cold graphs substitute the Phase 28 depth cost table. This version
pays no MTP sampling cost. The thresholds are device-specific. The
original six and the four Phase 28 additions informed the design.

Enable before loading the original Q6_K target and Q8_0 draft with
`--mode m4 --depth 7 --draft-vocab 65536 --dflash2 "$DRAFT"` and
the default probability floor. The first mask's 16 candidates receive
equal-weight MTP and DFlash2 scores while the MTP position uses dense
attention (anchor position ≤2,051). A separate HIP graph reuses the
existing MTP hidden computation without overwriting the verified
hidden state. The committed fill replaces the speculative KV row.
Later positions use the normal selector. Timed fallback remains
active past the dense boundary and the original position cutoff wins.
Clock noise can change the handoff point. All proposals still require
exact target verification.

### Paired results

ROCm Clang 22.0.0, gfx1151. A = option 1, B = option 2,
M = depth-three sequential MTP (`GUNGNIR_BUDGET_DRAFT=2`).
The comparison measures the whole change, including the selector.
Native A B B A, times in seconds, all 5,120 IDs matched each leg:

| Group | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| C++ and scheduling | 8.1305 | 7.9821 | 8.0015 | 8.1209 |
| Other originals | 23.7133 | 23.8527 | 23.7565 | 23.7124 |
| Phase 28 additions | 16.5300 | 16.4774 | 16.4693 | 16.5398 |

The six originals gained 0.13%. C++ took 144 → 138 passes and
scheduling 185 → 183. With the same assisted ranking and the old
acceptance rule, [Phase 28](phase28.md) took 159 scheduling passes
at only 120.25 tok/s. Earlier fallback reached 123.62 tok/s here.

Fresh servers, same [Phase 27 HTTP protocol](phase27.md#combined-qualification),
order A1 B1 M1 M2 B2 A2. All 36 responses completed on the first
attempt with 512 tokens each. Rates in tok/s.

| Prompt | A1 / A2 | B1 / B2 | M1 / M2 |
|---|---:|---:|---:|
| C++ | 129.28 / 129.53 | 133.10 / 132.71 | 128.77 / 129.71 |
| Scheduling | 122.62 / 122.63 | 124.26 / 123.51 | 123.85 / 124.57 |
| Fiction | 94.30 / 94.22 | 93.93 / 93.89 | 94.06 / 94.01 |
| French | 92.21 / 92.24 | 92.00 / 91.98 | 93.08 / 93.08 |
| Chinese | 63.65 / 63.62 | 63.81 / 63.82 | 63.18 / 63.20 |
| JSON | 108.03 / 108.03 | 107.92 / 107.90 | 109.75 / 109.54 |

Decode seconds in execution order: 31.8393, 31.6895, 31.7607,
31.7183, 31.7287, 31.8371. B gained 0.41% over A and 0.10% over M.
Peak sampled device-wide VRAM plus GTT: 25.985 / 25.985 / 25.412 GiB
for A / B / M. Scheduling still trails M on average. No new Loom run.

After timing, move the policy into the depth header and guard the
Q6_K gather against a missing shortlist entry. The final build passed
both targeted CTests and matched all 716 frozen IDs with zero reported
top-k KL and max error. Sequential MTP also matched its 300-token
oracle. A final native check reproduced all 5,120 IDs and the paired
run's cycle and proposal counts. The CPU depth test passed address
and undefined-behavior sanitizers. No full-suite or independent
numerical parity claim.

### Fresh requests

Use four unseen requests: a C++ blocking queue, workshop rotations,
a Rust sorted merge and a kitchen rota. The native order was M A B
B A M, with M = sequential MTP option 2, A = Phase 27 adaptive and
B = assisted one-way budget. Every leg matched all 2,048 MTP IDs.
This run acquired the benchmark lock after the build and before the
separate oracle gate. Treat it as exploratory.

| Request | M1 / M2 | A1 / A2 | B1 / B2 |
|---|---:|---:|---:|
| Queue | 117.53 / 121.33 | 120.04 / 121.16 | 121.19 / 120.49 |
| Workshop | 121.30 / 125.31 | 123.58 / 124.96 | 122.30 / 123.79 |
| Rust | 132.04 / 135.86 | 136.43 / 137.02 | 135.63 / 135.55 |
| Kitchen | 123.13 / 126.40 | 125.99 / 126.42 | 126.24 / 126.37 |

Total seconds in execution order: 16.581, 16.194, 16.210, 16.182,
16.079, 16.094. B lost 0.37% to A. The first M leg was slower on
every prompt than the second; B lost to M in the second comparison.
No convincing improvement on these requests.

### Measurement limits

The `rocprofv3` baseline probes completed, but the kernel trace and
counter output directories were empty, including explicit CSV output.
The 48-token C++ probe reported 11 passes, 36 accepts and 57 proposals
through application statistics. Use end-to-end timings to judge the
policies; no new hardware counter attribution.
