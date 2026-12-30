# Six fresh 32K prompts with the FP16 cache

> The service has read prompts with 8-bit activations since the evening of 2026-12-30. This report used the FP16 kernels. The FP16 cache and the scheduler are the same. See the [same bursts with 8 bits](NEMO-RX6700.md#full-context-bursts-and-ram).

**2026-12-30, six RX 6700 cards.** All six clients read 32,768 fresh
tokens each and received **4,096 tokens each in 203.22 s** over local HTTP.
All six generated together for 251 joint rounds. The intersection of
their visible streams lasted 104.28 s. The latest first content arrived
97.28 s after its request. The run did not restore prompts from RAM.

This tests two separate changes.

1. Compact placement and a 221,952-row FP16 pool allow six contiguous
   reservations of 36,992 rows. All rows are reserved in this case.
   The [row budget](LANES.md#fp16-row-budget) explains the guard, alignment
   and the difference between reserved rows and device memory.
2. Balancing the last reads reduces the time the whole group waits.
   Against a 4,096 shared limit at the **same capacity**, the 32K + 4K run
   saved 9.88 s (4.6%). The first individual reply started 3.20 s later.
   The last started 10.40 s earlier. These are group extrema. They need
   not belong to the same clients across trials.

## Cold HTTP throughput

The comparison uses the six-card configuration, including a 138 W limit
per card. The old service control was `056a38e`. The two larger-pool
runs used the same native engine from `c1b3717`. The first adapter was
`c5c538b` and the balanced one was `cbc9ec8`. All rows below use 221,952
shared rows and the same weights, tokenized inputs, seeds and output caps.
Rates use the sum of tokens divided by the sum of active phase times across
runs. Ranges give minima and maxima. Each client had the indicated budget.

| Requests × input + output | Policy | Runs | PP, tok/s | TD, tok/s | Reading, s | All done, s |
|---|---|---:|---:|---:|---:|---:|
| 2 × 16,384 + 128 | 4,096 | 2 | 1,922.6 | 83.6 | 17.04–17.05 | 20.14–20.16 |
| 2 × 16,384 + 128 | Plain 8,192 | 2 | 1,877.1 | 77.5 | 17.46 | 20.80–20.81 |
| 2 × 16,384 + 128 | Balanced | 2 | 2,050.4 | 90.4 | 15.97–15.99 | 18.85–18.87 |
| 6 × 32,768 + 128 | 4,096 | 1 | 1,929.0 | 109.8 | 101.92 | 109.12 |
| 6 × 32,768 + 128 | Plain 8,192 | 1 | 1,997.4 | 116.1 | 98.43 | 105.23 |
| 6 × 32,768 + 128 | Balanced | 1 | 2,051.9 | 167.3 | 95.82 | 100.57 |
| 6 × 32,768 + 4,096 | 4,096 | 1 | 1,919.2 | 222.6 | 102.44 | 213.10 |
| 6 × 32,768 + 4,096 | Plain 8,192 | 1 | 1,938.6 | 215.1 | 101.42 | 215.90 |
| 6 × 32,768 + 4,096 | Balanced | 1 | 2,061.3 | 228.3 | 95.38 | 203.22 |

### First output and concurrent writing

A full round is a joint generation command involving all the clients.
Overlap is the interval from the latest first visible content to the
earliest last visible content, clipped at zero. A zero indicates that
some streams finished before all clients were writing, even though all
requests were admitted and completed. With balancing, all six 32K + 128
streams overlapped for 1.20 s.

| Requests × input + output | Policy | First output, s | Median first, s | Max gap, ms | Full rounds | Overlap, s |
|---|---|---:|---:|---:|---:|---:|
| 2 × 16,384 + 128 | 4,096 | 15.09–17.88 | 16.47–16.49 | 697.1 | 4 | 1.34–1.35 |
| 2 × 16,384 + 128 | Plain 8,192 | 12.83–19.13 | 15.98–15.99 | 702.8 | 0 | 0.00 |
| 2 × 16,384 + 128 | Balanced | 16.02–16.29 | 16.15–16.16 | 65.1 | 7 | 2.37 |
| 6 × 32,768 + 128 | 4,096 | 89.23–106.30 | 103.75 | 768.6 | 0 | 0.00 |
| 6 × 32,768 + 128 | Plain 8,192 | 74.67–102.68 | 99.47 | 1,293.8 | 0 | 0.00 |
| 6 × 32,768 + 128 | Balanced | 92.51–97.72 | 95.49 | 1,279.4 | 3 | 1.20 |
| 6 × 32,768 + 4,096 | 4,096 | 89.33–107.68 | 105.42 | 766.9 | 236 | 97.96 |
| 6 × 32,768 + 4,096 | Plain 8,192 | 74.60–111.02 | 108.76 | 771.8 | 216 | 89.83 |
| 6 × 32,768 + 4,096 | Balanced | 92.54–97.28 | 95.04 | 846.9 | 251 | 104.28 |

For the long answers, the median wait fell from 105.42 s to 95.04 s.
The worst observed gap inside a stream rose from 767 to 847 ms.
With 128 output tokens, the group finished 8.55 s sooner, while the
maximum gap grew from 769 to 1,279 ms. A higher aggregate rate can
therefore coincide with less regular delivery for individual users. A plain
8,192 limit lets one request finish reading earlier. The other readers
then have to share 1,024-token steps with an active writer. The first
experiment failed the concurrency check on the short bursts. We kept
that check and changed the scheduler.

### Work done by the reader

Counts include an initial solo command if one reader got a head start.
A limit is an upper bound on one command. A 1,024 limit can be either
a final read or a read interleaved with writing. The longest command is
a potential wait for a peer. An interrupt may end a command sooner.

| Requests × input + output | Policy | Reads | 1,024 limit | Longest command, s |
|---|---|---:|---:|---:|
| 2 × 16,384 + 128 | 4,096 | 12 | 4 | 2.05 |
| 2 × 16,384 + 128 | Plain 8,192 | 14 | 8 | 3.76 |
| 2 × 16,384 + 128 | Balanced | 7 | 2 | 3.79 |
| 6 × 32,768 + 128 | 4,096 | 62 | 17 | 2.12 |
| 6 × 32,768 + 128 | Plain 8,192 | 43 | 17 | 3.99 |
| 6 × 32,768 + 128 | Balanced | 31 | 6 | 3.94 |
| 6 × 32,768 + 4,096 | 4,096 | 64 | 20 | 2.12 |
| 6 × 32,768 + 4,096 | Plain 8,192 | 60 | 40 | 3.99 |
| 6 × 32,768 + 4,096 | Balanced | 31 | 6 | 3.94 |

## Output checks

The second candidate run covered 9 cold bursts and 32 streams,
including repeats. All 29,056 output token IDs matched the independent
fixed-work reference by sequence digest. All six full-length target
and draft state pairs also matched it. The comparison with the first
run matched 48 stream records including repeats, checking the content
chunks, token IDs and both state digests. This is a fixed-work regression
test. It does not characterize arbitrary prompts, sampling settings or
the accuracy of a longer context.

The small controls cover both builds. Times in this table include HTTP.
The match column counts distinct clients for that input and output budget.
The two solo controls also matched the original proposal counters, with
94 of 127 and 365 of 511 proposals accepted.

| Clients | Input | Output | Previous, s | Candidate, s | Matched results |
|---:|---:|---:|---:|---:|---:|
| 1 | 1,024 | 128 | 2.36 | 2.15 | 1 |
| 1 | 4,096 | 512 | 8.62 | 8.51 | 1 |
| 2 | 4,096 | 512 | 15.50 | 15.39 | 2 |
| 6 | 4,096 | 128 | 17.75 | 17.76 | 6 |

### Separate RAM replay

* RAM replay of six 4,096-token inputs, 128 output tokens each. 4.74 s, 4,096 tokens restored per lane.
* RAM replay of six 32,768-token inputs, 128 output tokens each. 5.80 s, 32,768 tokens restored per lane.

The 32K replay measures only a 128-token prefix of the 4,096-token
reference. Do not compare this timing directly with the full cold burst.

## Free VRAM by device

Minimum sampled free memory in MiB for each device in the second run.
Card numbers follow device order, starting at one. The rows cover the
small controls with the previous build and the entire balanced HTTP run.
The sampling target was one observation every 0.3 s. The first experiment
with 4,096 and plain 8,192 limits had a separate 56.2 MiB minimum.

| Run | Samples | Card 1 | Card 2 | Card 3 | Card 4 | Card 5 | Card 6 | Max junction, °C |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous | 223 | 334.0 | 113.6 | 776.3 | 425.1 | 113.7 | 317.7 | 67 |
| Candidate | 1,540 | 276.8 | 86.2 | 748.7 | 372.1 | 60.6 | 291.3 | 90 |

The smallest recorded margin in the balanced HTTP run was 60.6 MiB.
This leaves little room for competing allocations. Keep the cards
exclusive, verify device margins after changing software or weights, and
use 200,704 rows on a machine without adequate headroom. There is no
compression in this configuration. The [BC5 report](BC5.md) explains
why the sampler was set aside.

## How to read the numbers

Each client sent a distinct, reproducible input through a local HTTP server
using the normal tokenizer, request parser, scheduler and streaming adapter.
Each input length includes the chat template. For a cold burst, the model was
already resident, all six lanes had been cleared, and each stream had to report
zero cached tokens. An early stop or a partial response failed the trial.
A separate replay test parked all lanes in host RAM and verified their
first 128 output tokens after restoration.

* **PP** is total fresh input divided by the time spent in native read commands.
* **TD** is total output divided by time spent generating, shared across
  concurrent clients. These are aggregate phase rates, in tokens per second.
* **First output** runs from each HTTP request to its first visible content
  delta. A role-only event does not qualify. **All done** runs from the
  first request start to the last response end. These times include the
  local adapter. They exclude model loading, network travel to the host
  and separate state checks after the responses.
* **Max gap** measures the longest pause between visible content events on
  any one stream. A content event can represent more than one token.
  Ranges show observed extrema. A lone value represents one observation
  or values equal at the displayed precision.

## What was held constant

The first comparison checks the original 200,704-row service build against
the candidate on short inputs that fit both. It checks generated IDs, the
stream of content chunks and committed target and draft state. Single-client
cases also compare attempted and accepted draft counts.

The second comparison uses the same native binary and 221,952-row pool
in two hardware runs. The first run alternated a 4,096-token shared limit
and a straightforward 8,192-token limit. The longer limit applied only if
every reader had at least that much input left. We reversed the order for
the repeat at 16K and for the short replies at 32K. All three schedules
allow a lone reader to request up to 16,384 tokens and reduce that to 1,024
beside a writer.

The second run used the [balanced policy](LANES.md#balancing-the-last-prompt-reads).
The server reran the small controls and two 16K bursts around the two 32K
bursts. The comparison reuses the 4,096 controls from the first run. Each
32K cell is one observation. The balanced schedule ran last, so time drift
and the exact arrival of clients can influence the differences. First
output ranges span clients, not repeated hardware runs.

The third comparison is against the earlier [fixed-token series](NANO-NATIVE.md).
Only compare work with the same rendered input and seed per request.
The earlier 248.75 s for 32K + 4K used the native engine in two groups
of five and one. The earlier 118.17 s are an HTTP measurement with
128 output tokens, peaking at four active streams. Another preliminary HTTP
test used 32,542 input tokens per client. Its 109.3 s were cold with 128
output tokens. Its 112.5 s with 4,096 output tokens included a RAM replay.
None is a matched, cold HTTP reference for six concurrent 32,768 + 4,096
streams.

## Reproduction

Use the RX build in the [README](../README.md) with the six-card profile,
Nano UD-Q4_K_XL, Q8_0 draft, four speculative stages, six lanes, temperature
0.7 and 138 W per card. The diagnostics branch contains
`bench/rx6700/pp_compare/README.md` with the case order for `cold_lanes.py`,
the independent `followup_eval.py` verifier and the native
`pair_sweep.py` experiment. Keep token IDs, prompts, responses and per-request
records out of the repository. Record VRAM separately for each card.
An observed minimum is an upper bound on the actual minimum between samples.
These measurements used one machine and synthetic inputs. They test exact
execution, capacity and latency under those conditions. They do not measure
the quality of a single conversation at the full pool length.
