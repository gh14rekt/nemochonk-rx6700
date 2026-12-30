# NemoChonk on six Radeon RX 6700

A native HIP engine that runs [Mistral 5 NemoChonk Nano 95B-A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) on six RX 6700 10 GB cards (RDNA2, gfx1031) in a dual-socket X99 machine. It serves up to six conversations at a time over an OpenAI-compatible HTTP API, with speculative decoding for a lone conversation and a cache of idle ones in host RAM.

This is a port of [GCNStrata](https://github.com/0FL01/GCNStrata) at `aaf5fdb8`, which targets the MI50 and is itself a fork of [Strata](https://github.com/Niko1221/Strata). Both are MIT licensed. See [LICENSE](LICENSE). The rest of the GCNStrata tree is unchanged and its other engines are not tested here.

## What the port adds

- gfx1031 support, a variable number of stages and sharded GGUF input
- Wave32 kernels for dense and MXFP4 expert projections during prefill
- [8-bit activations](docs/NEMO-RX6700.md#integer-activations-for-prefill) for the dense projections of prefill
- a paired GDP recurrence kernel
- six pipeline stages with four of them speculating ahead
- parking of idle conversations in RAM, so that returning to one does not read it again
- [lanes](docs/LANES.md): several conversations at once, each on a different card of the pipeline

## Measured

### 8-bit prefill

Since the evening of 2026-12-30 the profile reads prompts with **8-bit activations** in the dense Q8_0 matrices (`NEMO_PREFILL_BITS=8`). The weights, the expert matrices and decoding are the same as before. Decode speed does not change.

**FP16 → 8 bits**, six cards at 138 W each. One request, fresh prompt:

| Prompt tokens | Prefill, tok/s | Gain |
| ---: | ---: | ---: |
| 300 | 811 → 1,076 | 33% |
| 1,000 | 1,208 → 2,054 | 70% |
| 4,096 | 2,030 → 2,517 | 24% |
| 16,384 | 2,359 → 2,866 | 21% |
| 209,297 (over HTTP) | 1,965 → 2,337 | 19% |

Several clients at once over local HTTP, fresh prompts, one run per cell with 8 bits:

| Clients | Input | Output | PP, tok/s | TD, tok/s | Median first output, s | All done, s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 16,384 | 128 | 2,050 → 2,486 | 90.4 → 90.5 | 16.2 → 13.4 | 18.9 → **16.1** |
| 6 | 32,768 | 128 | 2,052 → 2,485 | 167.3 → 165.4 | 95.5 → 78.9 | 100.6 → **83.9** |
| 6 | 32,768 | 4,096 | 2,061 → 2,461 | 228.3 → 228.3 | 95.0 → 79.7 | 203.2 → **187.7** |

Answers are not identical to the FP16 version. In 70 checkable tasks (facts in long Polish texts, sums over tables, tool calls, exact copying) FP16 solved 44 and 8 bits 43. Both missed only copying tasks. Next-token distributions move about three times further from the FP32 path than with FP16, with the same top token in 99.4% of positions against 99.6%. `NEMO_PREFILL_BITS=16` is closer to FP32 than FP16 and still faster, mostly on short prompts. [Method, limits and the 16-bit numbers](docs/NEMO-RX6700.md#integer-activations-for-prefill).

The sections below were measured with the FP16 prefill kernels.

### Balanced prefill for long prompts

Six clients each sent **32,768 fresh input tokens** and received **4,096
output tokens**. All six finished in **203.22 s** over local HTTP, including
the time to read the prompts. Their output streams overlapped for 104.28 s.

Two changes make this possible on six RX 6700 cards at 138 W each.

- **Capacity.** The scheduler places bounded requests together. The shared
  FP16 pool grew from 200,704 to **221,952 rows**, just enough for six
  reservations of 36,992 rows including alignment and guards. See the
  [row budget](docs/LANES.md#fp16-row-budget) for other output lengths.
- **Scheduling.** For [similar long prompts](docs/LANES.md#balancing-the-last-prompt-reads),
  the reader with the most input left goes next. It reads up to 8,192
  tokens at a time and leaves a short final step for each client. Once
  a client starts writing, reads are capped at 1,024 tokens. For the
  longest test this reduced read commands from 64 to 31.

**4,096-token shared limit → balanced prefill** on the same 221,952-row
pool and native engine. PP and TD are aggregate rates during prompt
processing and decoding respectively. Times include scheduling and local
HTTP. The 16K case has two runs per policy with pooled rates. Each 32K
cell is one burst with no prompt reuse.

| Clients | Input | Output | PP, tok/s | TD, tok/s | All done, s |
|---:|---:|---:|---:|---:|---:|
| 2 | 16,384 | 128 | 1,922.6 → 2,050.4 | 83.6 → 90.4 | 20.14–20.16 → **18.85–18.87** |
| 6 | 32,768 | 128 | 1,929.0 → 2,051.9 | 109.8 → 167.3 | 109.12 → **100.57** |
| 6 | 32,768 | 4,096 | 1,919.2 → 2,061.3 | 222.6 → 228.3 | 213.10 → **203.22** |

For 32K + 4K, the group finished **9.88 s sooner**. Median time to
first content fell from 105.42 to 95.04 s. The earliest response began
3.20 s later and the last began 10.40 s sooner. A client with a head
start can wait longer while other readers catch up. These tests used
requests sent together. With 128 output tokens, the longest pause within
a stream rose from 0.77 to 1.28 s.

[Full results](docs/NANO-FP16.md) include first-output ranges, the
plain 8,192-token trial, RAM replays, correctness checks and per-card
memory margins. Concurrent replies use the pipeline. Speculative
decoding runs only with a single active conversation.

### Earlier engine measurements, 200,704 rows

Six requests with **4,096 input and 4,096 output tokens each** went from 339.88 to 115.79 s of engine time. Aggregate decode rose from 75.2 to 239.2 tok/s. With long inputs and short replies, prompt processing can dominate. Six requests of 32,768 + 128 took 102.31 s with lanes, up from 100.89 s.

**Previous release (one request at a time) → lanes**, in tokens per second for all users together. PP measures fresh prompt processing and TD measures decoding. Column numbers give output tokens per request. A row covers the entire group. The serial baseline runs the same jobs one after another.

Six RX 6700 10 GB cards at 138 W each, Nano UD-Q4_K_XL, Q8_0 draft, temperature 0.7, 200,704 shared rows. Measured on 2026-12-29. A single conversation uses speculative decoding. Concurrent conversations share the pipeline.

#### 1,024 input tokens per request

| Requests | PP | TD 128 | TD 512 | TD 1,024 | TD 4,096 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,636 → 1,631 | 86.2 → 86.0 | 82.2 → 82.1 | 81.5 → 81.3 | 78.8 → 78.7 |
| 2 | 1,633 → 1,646 | 82.4 → 98.2 | 80.1 → 98.1 | 79.6 → 98.1 | 75.8 → 95.9 |
| 4 | 1,634 → 1,654 | 80.5 → 180.4 | 78.3 → 180.1 | 78.6 → 179.7 | 74.9 → 176.0 |
| 6 | 1,632 → 1,656 | 81.8 → 251.1 | 79.0 → 250.2 | 79.5 → 249.5 | 75.1 → 242.5 |

#### 4,096 input tokens per request

| Requests | PP | TD 128 | TD 512 | TD 1,024 | TD 4,096 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,891 → 1,889 | 79.1 → 78.9 | 82.0 → 81.8 | 66.2 → 83.1 | 73.0 → 76.4 |
| 2 | 1,881 → 1,879 | 80.8 → 86.7 | 80.8 → 93.0 | 71.0 → 94.1 | 74.1 → 94.2 |
| 4 | 1,877 → 1,215 | 77.8 → 174.7 | 80.7 → 174.7 | 74.3 → 174.7 | 74.3 → 173.2 |
| 6 | 1,876 → 1,881 | 79.7 → 240.0 | 79.9 → 240.1 | 75.1 → 240.1 | 75.2 → 239.2 |

One prompt in the four-request group took 6.95 s. The table keeps that pause. The reverse-order repeat measured **1,876 → 1,880 tok/s PP**. A separate 2.69 s pause during serial decoding affected the 1,024 and 4,096 output checkpoints.

#### 16,384 input tokens per request

| Requests | PP | TD 128 | TD 512 | TD 1,024 | TD 4,096 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2,193 → 2,191 | 83.8 → 83.6 | 78.3 → 78.1 | 76.6 → 76.4 | 79.9 → 79.7 |
| 2 | 2,193 → 2,019 | 80.2 → 93.4 | 77.3 → 93.5 | 75.8 → 93.5 | 77.3 → 91.4 |
| 4 | 2,193 → 2,020 | 79.7 → 171.5 | 76.7 → 171.6 | 75.7 → 171.6 | 76.1 → 171.4 |
| 6 | 2,193 → 2,020 | 79.8 → 234.4 | 76.7 → 234.7 | 76.3 → 234.7 | 76.5 → 234.5 |

#### 32,768 input tokens per request

| Requests | PP | TD 128 | TD 512 | TD 1,024 | TD 4,096 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2,154 → 2,157 | 78.6 → 78.5 | 78.9 → 79.2 | 76.9 → 77.2 | 77.6 → 77.7 |
| 2 | 2,157 → 1,988 | 75.5 → 92.9 | 76.6 → 92.9 | 75.6 → 93.0 | 78.2 → 93.0 |
| 4 | 2,159 → 1,988 | 78.2 → 170.3 | 77.5 → 170.2 | 75.5 → 170.1 | 77.4 → 170.1 |
| 6 | 2,159 → 1,986 | 78.2 → 232.2 | 77.7 → 232.3 | — | — |
| 6 (5+1) | 2,159 → 2,013 | — | — | 76.0 → 161.0 | 77.3 → 162.6 |

At 200,704 rows, six requests fit together through 512 output tokens with compact placement. At 1,024 and 4,096 the engine ran five, then one. Both phases include the sixth request. Dashes mark the unused layout for each budget.

#### Time until all six users have their complete answers

Reading and writing together, previous release → lanes:

| Prompt | 128 tokens | 512 tokens | 1K tokens | 4K tokens |
| ---: | ---: | ---: | ---: | ---: |
| 1K | 13 → 7 s | 43 → 16 s | 81 → 28 s | 331 → 105 s |
| 4K | 23 → 16 s | 52 → 26 s | 95 → 39 s | 340 → 116 s |
| 16K | 54 → 52 s | 85 → 62 s | 125 → 75 s | 366 → 153 s |
| 32K | 101 → 102 s | 131 → 112 s | 172 → 136 s | 409 → 249 s |

#### How to read the results

Across the 48 multi-request cases, aggregate TD increased in all 48. Total prompt and decode time fell in 42. The engine produced matching token IDs in 208 prefix comparisons and matching final states in all 52 comparable pairs. The four output lengths are checkpoints within a continuous run. The six-request 32K case used separate short and long runs.

These timings exclude HTTP scheduling and network overhead. In a separate HTTP check with the earlier allocator, six fresh 32,768 + 128 requests peaked at four active requests and took 118.17 s including queueing. With six fresh 4,096 + 128 requests all six streams overlapped and finished in 17.89 s. Replaying those prompts from cache took 5.45 s.

[Full comparison](docs/NANO-NATIVE.md) · [method and streaming delays](docs/NANO-PERFORMANCE.md) · [known limits](docs/LANES.md#known-limits) · [BC5 evaluation](docs/BC5.md)

### Single requests and cached prompts

2026-12-24, the profile in this repository: UD-Q4_K_XL with MTP Q8, six active prefill stages, 138 W per card. One HTTP request at a time on a loaded engine, with nothing cached, temperature 0 and low reasoning effort for prose and coding. Other light work was running on the host.

Long prompts, median of three runs:

| Prompt + answer | Prefill | Decode | Whole request |
| --- | ---: | ---: | ---: |
| 4,103 + 256 tokens | 1,628 tok/s | 70 tok/s | 6.2 s |
| 16,391 + 1,024 tokens | 2,118 tok/s | 72 tok/s | 22.0 s |

Decode depends on how well the draft model predicts the text. "Whole answer" includes the reasoning, which is slower than code. "Code only" is the part after it:

| Task | Runs | Whole answer | Code only |
| --- | ---: | ---: | ---: |
| Small edit, returning a 138-line file | 3 | 100 to 101 tok/s | 103 tok/s |
| Type hints and docstrings for that file | 4 | 87 to 92 tok/s | 95 to 102 tok/s (2 runs) |
| Bug fix in that file | 3 | 77 to 88 tok/s | 101 tok/s (1 run) |
| New module, 2,048 to 3,072 tokens, mostly reasoning | 3 | 78 tok/s | not reached |
| Polish prose, 700 tokens | 2 | 70 to 71 tok/s | |

On 2026-12-23, with four active stages and 129 W, the 16K request reached 1,834 tok/s prefill and took 23.5 s. Returning to a parked 16.7K conversation with a tool result then took 0.32 s to the first data instead of 9.4 s.

Several users at once, 2026-12-29, 400 tokens each, prompts already in the cache: 92 tok/s in total for two, 158 for four and 204 for six (40 to 42 per user). Fresh prompts share prefill throughput, so the group also pays the time to read them. See [lanes](docs/LANES.md).

## Build and run

You need a HIP runtime, Clang 21 with AMDGPU support, CMake and `libxxhash`. The adapter needs Python with `regex`.

```sh
CXX=/usr/lib/llvm-21/bin/clang++ cmake -S src/nemo -B build-rx -DNEMO_ARCH=gfx1031 -DNEMO_BUILD_RX_FDOT2=ON
cmake --build build-rx --target strata-nemo -j3

export NEMO_MTP_FILE=/models/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
source configs/nemo-rx6700x6.env
numactl --interleave=0,1 python3 -m serve.nemo \
  --model /models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --engine build-rx/strata-nemo --ctx 221952 --host 127.0.0.1 --port 18087
```

Keep the cards exclusive. The larger pool leaves about 50 MiB free on the tightest card. Measure the minimum per device on your setup. Lower `--ctx` to `200704` if headroom is insufficient. See the [limits for six requests](docs/LANES.md#fp16-row-budget). The API has no authentication by default. Keep it on localhost. The RAM cache holds up to 16 GiB and is lost on restart.

The profile selects 8-bit prefill. Remove the `NEMO_PREFILL_BITS` line for the FP16 path or set it to `16`.

[RX 6700 notes](docs/NEMO-RX6700.md) explain the switches and how they were tested. [RAM cache notes](docs/NEMO-X99-RAM.md) describe parking. Both record earlier experiments, so their settings can differ from the current profile.
