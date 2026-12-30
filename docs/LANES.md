# Several conversations at once

`NEMO_LANES=2..6` lets one engine answer several requests at the same time. Unset or `1`, the engine and the server work as before.

## Why it works here

The six cards form a pipeline. One token visits them one after another, so with a single conversation most cards wait. The draft model fills a part of that time with guesses. With several conversations each card works on a different one instead.

- Weights are loaded once. A lane has its own recurrent state (about 1 MB per GDP block) and a contiguous region of the KV rows.
- The kernels still see single rows. A conversation therefore gets the same tokens and the same state as it would alone. No batched decode kernel was added.
- All lanes share the `--ctx` rows. Each conversation also needs a guard and alignment space. The pool is separate from the RAM cache.

## Scheduling

`serve/nemo/lanes.py` has one thread that owns the engine:

- A lone conversation runs the ordinary three-token speculation.
- Two or more generate together, 16 tokens per round, without speculation. Draft rows are written after each round, so speculation can resume.
- A prompt that arrives beside running answers is read in steps of 1,024 tokens, with one round of the others between the steps.
- When several requests are reading and none is writing, the usual limit is 4,096 tokens. The scheduler raises it to 8,192 for a group of similar long prompts. The final shared reads get smaller limits to keep one early writer from delaying every other prompt.
- Only a new request at the front of the queue may interrupt a long shared step when a lane is free. If there is no suitable region, the scheduler marks the request as deferred. Its timed waits cannot repeatedly interrupt the readers. The scheduler retries admission at the next scheduling opportunity. Cancellation allows the new front of the queue to interrupt.
- A lone prompt is read in steps of 16,384 tokens. When another eligible request arrives, the server sends `SIGUSR1`. The tiles in flight finish before the scheduler chooses the next reader and limit.
- Each admission reserves room for the input, at most 8,192 answer tokens and a guard. A lane can grow in place. If a neighbour is in the way, the conversation is requeued and may be parked in RAM and placed again.
- An existing prefix may be reused at its current address. Otherwise, when all answers fit their reservations, the allocator uses the start of the first adequate gap. Check the full input for a partial reader and the committed length plus remaining budget for a writer. If more room could be needed, the allocator leaves growth space in the largest gap.
- If a new conversation fits only into the sum of the holes, the running ones move together first. They go through RAM and continue.
- Finished conversations stay on the cards until someone needs their rows, then they move to the RAM cache.

### Balancing the last prompt reads

The long-read policy applies when all rendered prompts are at least 16,384
tokens, their lengths differ by at most 1,024 and their remaining counts
differ by at most 16,384. Before the first read the scheduler counts the
whole input. After a partial read it subtracts the prefix the engine
actually reports. An older prompt in a reused slot cannot reduce the
estimated length of a new request before its first read.

Give the next turn to the reader with the most input left. Break ties in
round-robin order. For `r` remaining tokens the upper bound is

```
min(8192, max(1024, 1024 * floor((r - 1) / 1024)))
```

For example, with 8,192 left, request up to 7,168. This gives the other
readers a chance to reach their last 1,024 before the first answer starts.
These limits apply to commands. Engine tiling, a restored prefix or an
interruption can change the number of tokens actually read. Once a lane
is writing, the 1,024 limit and round-robin order take precedence. A new
queue head may still interrupt. The heuristic limits the time between
first outputs on matched bursts. It can delay the earliest first output.

Tile sizes of prefill change rounding. The engine plans the tiles as for a prompt that is alone, and shorter steps only cut that plan, so an answer does not depend on who else is using the server. Extending a cached prompt is a different split than reading it cold, with or without lanes.

## Commands

| Command | Reply | |
| --- | --- | --- |
| `L lane base rows` | `OK tokens` | bind a lane to a region. A conversation that has to move is parked, its next `P` restores it |
| `F lane` | `OK 0` | park a lane and free its rows |
| `H rows` | `OK rows` | longest prefill step, a multiple of 128 |
| `A lane temp top_p top_k min_p seed...` | `OK jobs` | queue up to 128 tokens for a lane whose prompt is complete |
| `G stop...` | `t lane token` lines, then `DONE jobs` | generate on all queued lanes. A lane ends after a stop token |
| `U` | `BUSY tokens seconds`, then one duration per stage and one for the head | Joint decoding since the last `U`. All times are in seconds. Reading resets the counters. |

On six GPUs, the last seven numbers are the six stage times in device order and the head time. Divide each by the joint elapsed seconds when that value is positive to get a share. The timers start after their respective locks are acquired. Stages can overlap, so the shares need not add up to one.

`P`, `C`, `X`, `M`, `S`, `D` and `J` act on the bound lane.

## FP16 row budget

For a fresh request with a rendered input length of `n` tokens and a generation
limit of `k`, the initial reservation in rows is

```
min(pool, 128 * ceil((n + min(k, 8192) + 16 + 8) / 128))
```

The extra 16 rows cover one generation window. Eight more are guard space.
The pool is shared by all lanes. Count the template and tool definitions in
the rendered input. On a clean layout, the following limits apply to **six**
equal requests with 32,768 input tokens each.

| Output per request | Per lane | Six lanes | Free at 200,704 | Free at 221,952 |
|---:|---:|---:|---:|---:|
| 128 | 33,024 | 198,144 | 2,560 | 23,808 |
| 512 | 33,408 | 200,448 | 256 | 21,504 |
| 1,024 | 33,920 | 203,520 | −2,816 | 18,432 |
| 4,096 | 36,992 | 221,952 | −21,248 | 0 |

Negative values mean that the sixth request needs to wait. At 221,952 rows
there are 104 extra tokens per lane before the next alignment boundary.
For example, 32,872 + 4,096 fits and 32,873 + 4,096 needs another 128 rows
per lane. Zero unallocated rows does not mean zero free VRAM. A two-layer
device needs about 52 MiB more memory for the larger pool. Weights, scratch
buffers and other processes affect the usable margin.

## Integrity of joint windows

The adapter checks the number of queued jobs after every `A`, each token's
lane and range, and the final `DONE` count. Each lane needs its entire window
unless it emits a native stop. Its last token is held until the whole window
passes these checks. A missing, extra or malformed record fails the stream.
This does not detect a substitution by another valid token ID or retract bytes
already delivered. Token comparisons and committed state digests are separate
checks. The worker's synchronization objects now exist before its thread starts.

## Cold HTTP measurements with 221,952 rows

The [six-client FP16 trial](NANO-FP16.md) used 32,768 input and 4,096
output tokens per client. The scheduler admitted all six, with 251
full-width decode rounds and 104.28 seconds of simultaneous streams.
All six generated token sequences and the corresponding target and
draft state digests matched the independent native reference.

## Earlier measurements with 200,704 rows

Six RX 6700, UD-Q4_K_XL, 200,704 rows, over HTTP, 400 tokens each, temperature 0. The prompts were already in the cache, so the totals show writing and include only the restore. New prompts share one prefill rate, about 2,000 tok/s then and about 2,480 with 8-bit prefill.

| Users | Total tok/s | Per user | Longest gap |
| ---: | ---: | ---: | ---: |
| 1 | 69-78 | 69-78 | |
| 2 | 92 | 48-49 | 42 ms |
| 3 | 127 | 46-47 | 78 ms |
| 4 | 158 | 44-46 | 77 ms |
| 6 | 204 | 40-42 | 128 ms |

A 43,003-token prompt takes 20.6 s alone and 26.1 s beside three writers, whose longest gap is 0.71 s.

A lone conversation is faster per user because it keeps the speculation. All answers were equal to the ones each conversation gets alone, also at temperature 0.7.

A 98,324-token prompt that needed such a move beside two writers was placed after 0.7 s. The longest gap of the writers was 1.1 s. Beside a long prompt they write about 16 tok/s each, because every round of 16 tokens waits for a step of 1,024 prompt tokens.

See [Nano performance](NANO-PERFORMANCE.md) for measurements on fresh prompts and the effect of interrupting prompt reads.

## Known limits

- A partially read prompt cannot move. Reused positions, mixed budgets and
  long growing replies can still split free space into unusable holes. A
  request at the front of the queue can delay smaller requests behind it.
- Earlier HTTP runs peaked at four active requests with six fresh inputs
  of 32,768 tokens and 128-token answers. The allocator at that time left
  growth gaps even when all answers fit. Increasing the pool alone did
  not eliminate those gaps in the scheduler tests.
- A single request gets the speculative path. The current multi-request
  path shares the six stages. A slow prefill step can increase first-token
  latency or interrupt an answer even if aggregate decode throughput is high.
- The configured context is a row capacity. A full single conversation at
  the new limit needs separate validation of model quality and service time.

## Checks

- `tests/test_nemo_lane_integrity.py` covers controls, missing tokens, guards and row placement.
- `tests/test_nemo_prompt_step.py` covers long reads, short tails, a blocked queue and cancellation.
- `tests/test_nemo_lanes.py`: the scheduler against a strict fake engine, no cards needed
- `bench/rx6700/lanes.py`: tokens and state digests of 1 to 6 lanes against each conversation alone
- `bench/rx6700/lanes_split.py`: prompts read in short steps beside a writer
- `bench/rx6700/lanes_http.py`: several users over HTTP, pauses, cancellation, soak
