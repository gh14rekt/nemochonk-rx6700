# Several conversations at once

`NEMO_LANES=2..6` lets one engine answer several requests at the same time. Unset or `1`, the engine and the server work as before.

## Why it works here

The six cards form a pipeline. One token visits them one after another, so with a single conversation most cards wait. The draft model fills a part of that time with guesses. With several conversations each card works on a different one instead.

- Weights are loaded once. A lane has its own recurrent state (about 1 MB per GDP block) and a contiguous region of the KV rows.
- The kernels still see single rows. A conversation therefore gets the same tokens and the same state as it would alone. No batched decode kernel was added.
- All lanes share the `--ctx` rows. Two long conversations fit only if their sizes add up to less than that.

## Scheduling

`serve/nemo/lanes.py` has one thread that owns the engine:

- A lone conversation runs the ordinary three-token speculation.
- Two or more generate together, 16 tokens per round, without speculation. Draft rows are written after each round, so speculation can resume.
- A prompt that arrives beside running answers is read in steps of 1,024 tokens, with one round of the others between the steps.
- Several waiting prompts take turns in steps of 4,096 tokens while nobody is writing.
- A lone prompt is read in steps of 16,384 tokens. If someone else arrives meanwhile, the server sends `SIGUSR1`: no new tile enters the first card, the tiles in flight finish, and the rest of the prompt continues in short steps.
- A lane reserves its prompt plus up to 8,192 rows and grows. If a neighbour is in the way, it is parked in RAM and placed again.
- If a new conversation fits only into the sum of the holes, the running ones move together first. They go through RAM and continue.
- Finished conversations stay on the cards until someone needs their rows, then they move to the RAM cache.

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

## Measured

Six RX 6700, UD-Q4_K_XL, 200,704 rows, over HTTP, 400 tokens each, temperature 0. The prompts were already in the cache, so the totals show writing and include only the restore. New prompts share one prefill rate of about 2,000 tok/s.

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

- **Six long prompts do not always run together.** Six requests of 32,768 tokens with 128-token answers fit into the rows, but over HTTP only four were active and two waited. A conversation cannot be moved while its prompt is being read, so the free rows can be split into holes that are too small. All six finished after 118 s.
- **Long inputs with long answers need more rows than there are.** Six times 32,768 + 1,024 tokens is over 200,704 with guards. Five run and the sixth waits.
- **Reading several prompts is slower than reading one.** Shared reads use shorter steps: about 2,000 instead of 2,150 to 2,190 tok/s from 16,384 tokens on. With 128-token answers a group of long prompts can finish slightly later than one after another.
- **A damaged token stream is not detected.** The server does not check the job count in `DONE` or that every lane delivered all its tokens. A simulated loss went through as a success. It has not been seen on the cards.
- **The engine can hang when it exits right after the start.** The worker thread may run before its mutex is initialized. It happened in 7 of 160 runs of a CPU model of the loop. The service manager ends such a process after its stop timeout.

## Checks

- `tests/test_nemo_lanes.py`: the scheduler against a strict fake engine, no cards needed
- `bench/rx6700/lanes.py`: tokens and state digests of 1 to 6 lanes against each conversation alone
- `bench/rx6700/lanes_split.py`: prompts read in short steps beside a writer
- `bench/rx6700/lanes_http.py`: several users over HTTP, pauses, cancellation, soak
