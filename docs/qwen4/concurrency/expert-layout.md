# Expert scheduling and adjacent Q4_K loads

[Qwen4 history](../README.md) · [Four simultaneous essay streams](../concurrency.md)

## Width-eight expert projections at `bc68b54`

Test two independent changes against the same integrated control.
The [width-eight profile](span-reservation.md#can-an-eight-row-verifier-skip-expert-work-on-uncertain-proposals)
put Q4_K gate/up at 4.084 ms per cycle and the four routed projections
together at 10.95 ms. Each trial used a new A/B/B/A comparison at
1,024 context, with 96 cycles per repetition on each fixed essay.
Exclude repetition zero in every process. Each build reproduced
the control IDs and 384 counts in all repetitions: 650 commitments
on printing press, 630 on lighthouse. No timed reads or major faults.

Both trials passed `qwen4-kernels`, `qwen4-depth`, `qwen4-q6k-head`
and the solo oracle (300 greedy matches, zero top-k KL and maximum
error). The stalled reader, cancellation, reuse, swapped histories
and mixed MTP checks passed, including seven rejected spans with
AR maximum KL zero.

### Interleave expert groups

At `717b1a5`, visit 16 routed groups before advancing one 32-row
gate/up stripe or four 32-row down stripes. This mixes groups with
different numbers of consumers while preserving the router's order.
On the [five HTTP captures](../../history/24-26-accuracy/phase25-519.md#gateup-q4_k-24-layers)
with split groups placed together, slide a window over 80 consecutive
active blocks in grid order. Compare the mean consumers per block to
the layer mean. The RMS difference fell from 0.505 to 0.353 for gate/up
and from 0.791 to 0.393 for down. Only 12 of 471 split experts crossed
a tile boundary. Optimized and sanitized replays checked all 200 layers
and every grid coordinate. This measures the proposed issue order;
hardware can execute blocks in a different order.

| Native ms/cycle | Median A [range] | Median B [range] | Throughput change by pair |
|---|---:|---:|---:|
| Printing press | 29.147 [29.083–29.179] | 29.121 [29.075–29.171] | −0.033%, +0.148% |
| Lighthouse | 28.888 [28.854–28.926] | 28.866 [28.835–28.891] | +0.048%, +0.119% |

The mean savings of 17 and 24 µs fell well below the projected
0.22 ms. Printing press split by pair. Skip HTTP and retain the
original grid.

### Exchange one Q4_K word with a neighboring lane

At `777cc09`, each quad reads pairs starting at words 0, 4, 2 and 6.
One word per lane is already in place. Exchange the other with the
adjacent lane using DPP before selecting the two integer dot inputs.
This keeps native weights, headers and accumulation order. Unlike
the [earlier DPP trial](../../history/24-26-accuracy/phase24-503.md#route-replay), it needs one
exchange instead of four per pair. On the adjacent reader, static
`ds_bpermute` fell from 133 to five, `s_waitcnt` from 91 to 61, and
adjacent quad permutations rose from 20 to 52. Both used 114 global
load instructions, 223 VGPRs and zero private bytes.

| Native ms/cycle | Median A [range] | Median B [range] | Throughput change by pair |
|---|---:|---:|---:|
| Printing press | 29.158 [29.120–29.198] | 29.106 [29.077–29.145] | +0.188%, +0.155% |
| Lighthouse | 28.861 [28.837–28.890] | 28.833 [28.804–28.861] | +0.089%, +0.115% |

Mean savings were 50 and 29 µs per cycle. Both native pairs improved
on each essay. Compare the same changing prefixes across HTTP arms
to separate such a small effect from changes in proposal acceptance.

### Paired HTTP prefixes at `777cc09`

Generate 16 distinct groups of four timestamped lighthouse prompts,
spacing groups eight seconds apart. Give each pair its own eight
groups and replay them in the same order on fresh servers. Each
group starts with the client's eight-token greeting. Exclude the
first three groups per server. Identical inputs reduce variation,
though admission order and slot assignment can still differ.
Keep the [independently changing windows](overlap.md#four-stream-http-with-the-combined-solo-forecasts-bc68b54)
as the acceptance workload.

The first A/B/B/A comparison produced 220.049 / 220.469 / 220.131 /
220.327 tok/s. All 80 timed responses delivered 400 events for
400 tokens. Mean throughput rose from 220.188 to 220.300 tok/s
(+0.051%), with paired changes of +0.191% and −0.089%. The ten
windows per arm ranged from 217.000 to 223.018 and 217.012 to
223.710. Including tails, A accepted 6,244/9,804 proposals and B
6,242/9,812. Mean time per slot step was 29.940 vs 29.936 ms.

Timed storage reads were 237.88 / 0.75 / 172.18 / 0.66 MB. Both
second servers benefited from much warmer files. The 41 µs
difference per slot step between first and second servers is
comparable to the native gain.

Repeat in B/A/A/B order after running all eight groups once on
every server before the same three warmup and five measurement
groups. All 80 timed streams again delivered 400 events and 400
tokens. All four legs had zero timed major faults and at most
304 kB of timed reads. Both builds allocated 23.91 GiB.

| Warm comparison | B1 | A1 | A2 | B2 |
|---|---:|---:|---:|---:|
| Mean tok/s | 222.070 | 221.145 | 221.078 | 221.191 |
| Mean ms per slot step | 29.891 | 29.926 | 29.730 | 29.686 |
| Accepted / drafted | 3,139/4,890 | 3,142/4,881 | 3,104/4,918 | 3,106/4,923 |

Warm mean throughput rose from 221.111 to 221.631 tok/s (+0.235%),
with gains of 0.419% and 0.051%. Medians were 221.907 and 221.949,
ranges 217.809–223.658 and 218.595–225.390. First text averaged
207.69 and 207.42 ms. The 39 µs saving per slot step is consistent
with the native comparison. Check independently changing windows
and solo verification before combining this change.

### Independently changing HTTP prompts at `777cc09`

Repeat A/B/B/A against `bc68b54` with new timestamps at every
request. Use three warmups and five timed essay windows per server,
then two windows per structured group. All 80 timed essay streams
returned 400 tokens in 400 events. The 128 fixed replies matched
byte for byte, including 50,984 text events, both within this run
and against the [shortlist comparison](shortlist.md#changing-http-essays-at-c423c9f).
No cancellations, errors or major faults. All four servers allocated
23.91 GiB. Essay reads including warmups were 125/125/123/105 MB;
the fixed groups read at most 283 kB per server.

| Group | Mean overlap tok/s A / B | Change by pair |
|---|---:|---:|
| Essays | 219.300 / 219.948 | +0.484%, +0.105% |
| Tables | 283.090 / 283.039 | −0.012%, −0.024% |
| Code | 219.865 / 220.368 | +0.068%, +0.390% |
| Additional tables | 308.097 / 309.242 | +0.257%, +0.487% |
| Additional code | 244.685 / 243.771 | +0.949%, −1.679% |

The +0.295% essay mean includes a change in accepted proposals
from 6,167/9,899 to 6,203/9,890. Mean slot steps took 29.861 and
29.845 ms over 9,793 and 9,757 steps, including tails. First text
averaged 207.28 and 207.49 ms. Essay medians fell from 219.58 to
219.44 and ranges were 215.05–222.69 and 212.58–227.32. Attribute
only a small part of the throughput change to the kernel on this
evidence.

Run a solo DFlash2 control in B/A/A/B order at 4,096 context. In
each process warm all four requests once, then repeat the same
four: streaming CSV parser, miles conversion, interval tree and
integer powers. All 32 responses matched the 512 frozen IDs each.
All timed passes matched the corresponding depth, rejection and
cycle counts with zero reads and major faults. Pool by decode time:

| Focused solo control | tok/s A / B | Gain by pair | Mean verification ms A / B per two prompts |
|---|---:|---:|---:|
| Code | 132.134 / 132.186 | +0.023%, +0.057% | 6,873.85 / 6,872.03 |
| Tables | 253.368 / 253.765 | +0.156%, +0.157% | 3,682.29 / 3,676.83 |

The effect is small enough that the solo check primarily rules out
a large regression on these shapes. Keep `777cc09` available for
combined testing.

---

[Previous: Integrated HTTP throughput and the cost of extra predictions](overlap.md) · [All chapters](../concurrency.md) · [Next: Two-bit shortlisting and early rejection](shortlist.md)
