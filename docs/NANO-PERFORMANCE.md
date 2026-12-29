# Nano throughput on six RX 6700 cards

These tests separate the cost of reading fresh input from the cost of producing the answer. A user who submits a fresh prompt pays for both. The cached-prompt numbers in [Several conversations at once](LANES.md) measure a different workload.

## Serial release versus lanes · 2026-12-29

A fixed-length test compares `780ba17` and `3e29d2c`. Arrows in the tables go from the serial version to the version with lanes. Each job below reads 4,096 new tokens and produces 4,096 tokens. All jobs complete prefill before joint decoding begins. Group time includes both phases. New TD per job is total TD divided by the number of jobs.

| Jobs | PP | TD | New TD per job | Group time (s) | Overall speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,891 → 1,889 | 73.0 → 76.4 | 76.4 | 58.3 → 55.8 | 1.04× |
| 2 | 1,881 → 1,879 | 74.1 → 94.2 | 47.1 | 114.9 → 91.3 | 1.26× |
| 4 | 1,877 → 1,215 | 74.3 → 173.2 | 43.3 | 229.3 → 108.1 | 2.12× |
| 6 | 1,876 → 1,881 | 75.2 → 239.2 | 39.9 | 339.9 → 115.8 | 2.94× |

**Concurrent jobs.** Aggregate TD increased in 48 of the 48 multi-client cases. Read plus decode was faster in 42 of 48. For outputs of 128, 512, 1,024 and 4,096 tokens, respectively 7, 11, 12 and 12 of 12 cases finished sooner. Six 32,768-token inputs with 128-token answers took 100.89 → 102.31 s.

**Single client.** Group time changed by less than 0.5% in 14 of 16 cases. A 2.69 s pause in the serial trial with a 4,096-token input occurred between the 512 and 1,024 checkpoints. It affected the 4,096-token measurement too. Checkpoints in the same run share work. The case counts describe this grid only.
These are aggregate rates from the native engine, with the prompt cache cleared. On the serial side the selected jobs run one after another. The new scheduler runs one conversation with speculation or overlaps several conversations on the pipeline. A long pause affected one of the four reads in the four-client trial. That time is included.

No differences in 208 prefix comparisons. Matching final state pairs at 4,096 tokens reached 52 of 52. There were 0 prefix observations with an early stop.

[Full comparison](NANO-NATIVE.md) covers 1,024 to 32,768 input tokens and 128 to 4,096 output tokens for 1, 2, 4 and 6 submitted jobs. It includes capacity limits, pauses, measurement conditions and total time. The HTTP experiment below addresses a separate change to the prefill policy.

## Effect of the prompt interruption policy · 2026-12-29

On X99, six clients each sent 4,096 uncached tokens and requested 128 output tokens. Limiting the interrupt signal to a lone long prefill raised aggregate prompt throughput from 965 to 1,696 tokens/s and cut median time to first output from 24.69 to 13.23 seconds. The longest pause within an answer rose from 390 to 732 ms. Applications that stream output should take both values into account.

The experiment used the same native binary and HTTP adapter at `c5bed5d` for both policies. The second policy suppressed interrupts during shared prefill steps. The equivalent scheduling rule entered the branch in `28f2a68`. Both sides of this experiment already have lanes enabled. The original serial release `780ba17` is a separate baseline.

| Clients | PP span before | PP span after | PP active after | TD active before | TD active after | TD after / clients | Output per wall second after |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,894 | 1,894 | 1,894 | 74.4 | 74.4 | 74.4 | 32.6 |
| 2 | 1,053 | 1,809 | 1,811 | 92.3 | 91.8 | 45.9 | 34.8 |
| 4 | 958 | 1,733 | 1,849 | 131.3 | 140.7 | 35.2 | 40.4 |
| 6 | 965 | 1,696 | 1,862 | 172.7 | 170.7 | 28.4 | 42.7 |

| Clients | Median first output before / after (s) | Worst run p95 gap after (ms) | Max gap before / after (ms) | PP span after, run range | TD active after, run range |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.20 / 2.20 | 20 | 58 / 58 | shared control | shared control |
| 2 | 7.95 / 4.70 | 27 | 44 / 55 | 1,809–1,809 | 91.4–92.2 |
| 4 | 16.94 / 9.11 | 33 | 439 / 700 | 1,727–1,739 | 139.9–141.5 |
| 6 | 24.69 / 13.23 | 43 | 390 / 732 | 1,695–1,697 | 170.0–171.3 |

Each client used a distinct, fixed synthetic code-edit task. Six individual runs supplied the common one-client control. Each group used the first 2, 4 or 6 tasks. The order was after, before, after, reversing the client counts on the last pass. There was one run per group before the change and two after it. Both passes with the revised policy and the original policy matched the single-client token IDs, streamed deltas, finish reasons and counts on all 4,608 compared tokens.

A second test used six unequal fresh inputs totalling 45,391 tokens, each with a 32-token answer. PP span rose from 951 to 1,614 tokens/s. Median time to first output fell from 38.55 to 21.04 s. The maximum pause grew from 691 to 977 ms. Both measurements have one run each. With equal 4,096-token inputs and 32-token outputs, two runs per policy gave 964–967 versus 1,702–1,725 tokens/s.

## Reading the numbers

All throughputs are aggregate tokens per second except for the explicit division by clients. Rates pooled over trials use the sum of tokens divided by the sum of the corresponding times. A sum of overlapping per-user rates would double-count time.

- PP span divides uncached input tokens by the time between the first read starting and the last read finishing. This interval includes intervening generation and scheduling. The read steps are serial.
- PP active counts only the elapsed times of the native prompt commands. It helps distinguish the cost of prefill itself from waiting for another turn.
- TD active counts output tokens over the time spent in generation steps, once per group. In the interruption experiment the scheduler clock ends at the last reply from each generation step. The final speculative token can still be in flight, especially in the single-client case. The separate release comparison uses a completion fence.
- Output per wall second includes prompt processing, waiting and the final HTTP response. TD divided by client count is an equal-share reference, not a per-user latency measurement.
- Time to first output starts at the individual HTTP request and ends at the first nonempty streamed delta. Role and progress events are excluded. Gaps are times between consecutive output events in one stream. Each event can contain several bytes or tokens.

## Conditions and limits

The Nano UD-Q4_K_XL weights and Q8_0 draft model used a shared 200,704-row context on six 10 GiB cards. Synthetic tasks used temperature 0.7, top-p 0.95, min-p 0.005 and seeds 144–149. Every group ran after a context reset, with the model already loaded. No cached input tokens were charged as fresh work. The native generator advances one lane speculatively and several lanes in joint windows of 16. Prompt processing can interleave with these windows.

A client can be queued even when the server accepts its HTTP request. With 32,768 input tokens each, six bounded requests require 198,144 rows at 128 output tokens and 200,448 rows at 512, including guards and rounding. At 1,024 and 4,096 output tokens they need 203,520 and 221,952 rows. The last two cases allow at most five resident requests under this profile. Fragmentation or a short answer ending early can reduce actual overlap further. Report the observed number generating together alongside the submitted count.
