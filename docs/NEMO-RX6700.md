# NemoChonk Nano on RX 6700

This branch is based on 0FL01/GCNStrata at `aaf5fdb8735476f2767ac3ed8e02ee914475c8ab`. The port is scoped to the native `strata-nemo` text executable. It uses the HIP runtime and system compiler already on the host. The standalone build has no FetchContent or package installation.

## Build and validate the model

```sh
CXX=/usr/lib/llvm-21/bin/clang++ cmake -S src/nemo -B build-rx-tested -DNEMO_ARCH=gfx1031
cmake --build build-rx-tested --target strata-nemo
export NEMO_MTP_FILE=/models/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
export NEMO_MTP=1 NEMO_BRANCH=1 NEMO_SPLIT_HEAD=1
MODEL=/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
build-rx-tested/strata-nemo "$MODEL" 200704 --plan 6
```

The last command checks the GGUFs and prints a CPU-side estimate. It does not allocate GPU memory. Shards must have their standard suffixes and be in one directory. The firmware and runtime must expose real gfx1031 identities. No gfx override is needed. The older gfx906 build remains selectable with `-DNEMO_ARCH=gfx906`.

The model adapter understands the original mistral5 Nano layout and the llama.cpp nemochonk Nano export with Q8_0 matrices, MXFP4 expert banks and FP32 control weights. It checks geometry, vocabulary, per-file extents, duplicate names, each tensor shape and all expected types. It expands four dense sublayers, splits the combined GDP convolution and restores head-major ordering for K, V, beta and their convolution rows. It converts the folded residual and decay parameters to the input of the graph's existing nonlinearities. FP32 indexer rows use their own projection kernel. A separate MTP file must agree on tokenizer, output and embedding weights. Other GGUF architectures and quantization layouts are outside this adapter.

## Tested six-device profile

Use the environment above, then apply these variables to the native process. The six visible GPUs must be the RX 6700 cards in pipeline order. Start from an environment without other NEMO switches. Most switches use presence as the enable condition, even if set to zero.

```sh
export NEMO_WIDE=1 NEMO_MX_PLANE=1 NEMO_TOP1=1 NEMO_MX_BATCH=1 NEMO_BALANCE=1
export NEMO_DSA_FUSE=1 NEMO_GDP_FUSE=1 NEMO_CHAIN=1 NEMO_CHUNK=4096
export NEMO_PIPE_KV=1 NEMO_DSA_TILE=1 NEMO_DSA_MQA=4 NEMO_Q8_FAST=2
export NEMO_FORK=1 NEMO_CUTS=9,15,21,27,34
build-rx-tested/strata-nemo "$MODEL" 200704
```

The engine reads token IDs over stdin. `P` followed by input IDs submits a prompt. Send `C` for each `MORE` until the engine replies `OK`. `S 0 1 1 42` requests a greedy token, `R` resets and `Q` exits. To use the simpler two-token MTP profile, unset the extra switches from `NEMO_CHAIN` through `NEMO_CUTS` in the second block. The manual schedule leaves around 130 MiB free on the busiest device at startup on the tested host. Keep other GPU clients off these devices.

Omit `NEMO_CUTS` for automatic allocation. Estimates include weights, cache and the main workspace and exclude some transient buffers, context overhead and allocator rounding. The four equal vocabulary shards stay on devices 0–3 when split. The target uses all visible devices. By default the three-token schedule uses stages 0–2 for proposals and runs the remaining stages in sequence. See the four-stage option below. Use the regular head for fewer than four devices. Planning with fewer GPUs does not imply the model will fit.

## Card order

The first visible card runs stage 0, and the last one runs the final stage. `HIP_VISIBLE_DEVICES` sets the order. In engine messages, "GPU 0" means the first card in this list, not physical card 0.

The current profile uses `HIP_VISIBLE_DEVICES=3,4,5,1,2,0` on the tested host. Cards 0-2 belong to one processor and cards 3-5 to the other. The order keeps each group together, so the pipeline crosses between processors only once. Card 0 sits in a PCIe 3.0 x8 slot and logs corrected link errors, so it runs the last stage. It no longer runs stage 0, where the draft model and the optional Engram graft live.

On 2026-12-25 this order was compared with the default order at 138 W, in six alternating starts with nine requests each and greedy sampling:

| Mean | Default order | Current order |
| --- | --- | --- |
| Prose decode with MTP | 69.9 tok/s | 69.6 tok/s |
| Code decode with MTP | 78.7 tok/s | 78.5 tok/s |
| Prefill, 14.5K to 16.6K tokens | 2,081 tok/s | 2,089 tok/s |

Matching requests gave identical answers. The order did not make the engine faster and did not lower the total number of link errors. Errors rose from about 4,000 to 72,000 per start during the test without a change in speed on repeated requests.

The first requests after a start can be up to 7% slower. Send at least two full requests before measuring.

## Device checks and limits

```sh
/usr/lib/llvm-21/bin/clang++ -O3 -std=c++17 -x hip --offload-arch=gfx1031 -mwavefrontsize64 tools/nemo_oracle/wave64.hip -o build-rx-tested/wave64-test
build-rx-tested/wave64-test
```

On these GPUs, forcing wave64 alone yielded two incorrect half-wave reductions. The port exchanges values across 32-lane boundaries using wave-local LDS slots. The test covers all six devices, five workgroup sizes and several data types.

Leave `NEMO_Q8I` unset. Its kernels need more vector registers per workgroup than one compute unit of gfx1031 holds. The runtime reports this as invalid ISA. The RX build rejects the option before starting HIP. `NEMO_PREFILL_BITS` selects separate integer kernels that fit, see [below](#integer-activations-for-prefill). Leave `NEMO_DSA_RADIX` unset in this profile. One experiment combining radix selection, larger chunks and other options failed at 16K. Its precise cause was not isolated. The RX build now takes the general sparse selection path beyond 8192 instead of the large resident specialization. The upstream production JSON forces different options and was not qualified for this port.

The test used the native executable with network namespaces and read-only weights. No HTTP service was installed. A 200704-token allocation has been tested with prompts up to 16384 tokens. Full-window correctness and performance have not been established.

## Stage timings

Set `NEMO_STAGE_STATS=1` to write a profile line per prefill chunk to stderr. Times are seconds. `busy` is the stage worker wall time including handoffs and stream waits. `wait` counts time blocked on the previous stage. `fill` is the portion of `wait` spent waiting for the first tile of the chunk. The optional seventh column is the MTP KV worker on GPU 0. It can overlap the target stages. Do not sum the seven wall times to obtain total latency.

The `in`, `blocks` and `out` fields use HIP timestamps on the local stream of each target GPU for multi-row tiles. Input on GPU 0 includes embedding lookup. Output on the last GPU includes final normalization. The other transfers use pinned host buffers. Auxiliary streams, asynchronous work and host scheduling can affect the measurements. The event instrumentation is skipped when profiling is off.

For the 16K comparison, hold the cuts, model, 4096-token chunks, prompt IDs and sampling fixed. Load and warm the engine, send `R`, then measure the fresh prompt. In this revision unset `NEMO_MICRO` and `NEMO_MICRO=128` select the same tile size. The third arm uses `NEMO_MICRO=64`. Repeat the nominal winner without `NEMO_STAGE_STATS`.

## Optional RDNA2 dense projection experiment

The standard build leaves this extension out. A dedicated build uses a separate Wave32 translation unit for selected dense prefill shapes. Keep the main graph Wave64.

```sh
CXX=/usr/lib/llvm-21/bin/clang++ cmake -S src/nemo -B build-rx-fdot -DNEMO_ARCH=gfx1031 -DNEMO_BUILD_RX_FDOT2=ON
cmake --build build-rx-fdot --target strata-nemo
```

The experimental executable uses the normal Q8 path by default. It selects the new implementation only with `NEMO_FDOT2=1`, Q8 planes, exactly 128 rows, and one of the eleven pairs of dimensions in `rdna_dense.hip`. Other shapes keep the original dispatch. Activations and unpacked weights are converted to FP16 for the dot products with FP32 accumulation. Outputs may differ. The kernel does not handle single-token decoding or MXFP4 expert weights.

For the diagnostic A/B on this host use the same cuts and MTP configuration as above, with `NEMO_SERIAL_PREFILL=1 NEMO_MICRO=128`. Leave `NEMO_FDOT2` unset for A and set it to `1` for B. Presence of `NEMO_SERIAL_PREFILL` disables concurrent prefill workers, including the overlapping MTP KV worker. The target stages run in order, followed by the MTP KV pass. The split output head and decode retain their own scheduling. This mode is for functional checks and stage cost comparisons. Its throughput cannot establish performance under parallel loading.

The host unexpectedly restarted during a separate, instrumented parallel experiment with a narrower kernel on the last GPU. Cause unknown. Subsequent capped runs exercised the expanded feature in the native X99 launcher with three concurrent prefill workers. The engine requires an explicit build option and runtime switch. No HTTP service was enabled.

## Integer activations for prefill

`NEMO_PREFILL_BITS=8` or `16` replaces the FP16 path of `NEMO_FDOT2=1` for the same eleven matrix shapes. The engine leaves it off by default. The profile `configs/nemo-rx6700x6.env` selects 8 since 2026-12-30. It needs the `NEMO_BUILD_RX_FDOT2` build. The kernels are in `src/nemo/rdna_int8.hip`.

- The Q8_0 weights stay as they are. Each tile's activations are encoded once per matrix with one scale per 32 inputs. The dot products use `sdot4`.
- 8 bits need one dot product, 16 bits need two (high and low part). Accumulation is in FP32.
- Tiles of 16 to 128 rows qualify when the count is a multiple of 16. The FP16 path takes only full 128-row tiles, so short prompts gain most.
- Decoding, MTP decoding and the MXFP4 expert weights do not change.
- Each GPU stream reserves a 3.2 MiB buffer at startup.

### Register limit of gfx1031

A dispatch is refused when a workgroup needs more vector registers than one compute unit holds, although LLVM allows twice as many in WGP mode. ROCm 7.1 reports it as `HSA_STATUS_ERROR_INVALID_ISA`, the same status as for a wrong instruction set. The limits confirmed on two cards:

- Wave32: waves per workgroup / 2 × VGPRs per lane must not exceed 1024.
- Wave64: waves per workgroup / 2 × VGPRs per lane must not exceed 512.

Check the VGPR count of every new kernel in the code object metadata.

### Results on 2026-12-30

Six RX 6700, cap 138 W, one request, `NEMO_STAGE_LIMIT=6`, no lanes. Prefill in tok/s:

| Prompt tokens | FP16 | 8 bits | 16 bits |
| ---: | ---: | ---: | ---: |
| 16,384 | 2,359 | 2,866 (+21%) | 2,497 (+6%) |
| 4,096 | 2,030 | 2,517 (+24%) | 2,159 (+6%) |
| 1,000 | 1,208 | 2,054 (+70%) | 1,887 (+56%) |
| 300 | 811 | 1,076 (+33%) | 1,040 (+28%) |

Next-token distributions compared with the FP32 path, on the model's own greedy answers (17 prompts, 48 tokens each):

| | FP16 | 8 bits | 16 bits |
| --- | ---: | ---: | ---: |
| Mean KL divergence | 0.00042 | 0.00134 | 0.00016 |
| Same top token | 99.63% | 99.39% | 99.51% |

Outputs are not bit-exact with either older path. Score the model's own answers: on arbitrary user text the loss is 4 to 8 per token and the divergence is dominated by noise.

Seventy checkable tasks over HTTP with `NEMO_LANES=6`, six at a time, greedy, low effort, 391,589 prompt tokens in total, one run each:

| | FP16 | 8 bits | 16 bits |
| --- | ---: | ---: | ---: |
| Facts in long Polish text | 10 of 10 | 10 of 10 | 10 of 10 |
| Sums over a table | 12 of 12 | 12 of 12 | 12 of 12 |
| Tool calls after a long file | 9 of 9 | 9 of 9 | 9 of 9 |
| Ten exact lines from a long file | 13 of 39 | 12 of 39 | 13 of 39 |
| Same answer as FP16 | | 53 of 70 | 64 of 70 |
| Time for the set | 407 s | 337 s | 360 s |

The FP16 column is the service as it ran before the change, the other two are a fresh process of the new build. The model often misses the line numbers in the copying task, with every setting. 8 bits lost two of those tasks and won one, which this set cannot tell from chance. Free VRAM on the tightest card was 57 MiB with 8 bits and 61 MiB in the FP16 service.

### Full context, bursts and RAM

Checked before the release, on the installed build with 221,952 rows and six lanes:

- **209,297 tokens in one prompt**, with five facts between 3% and 97% of the text. Both versions returned all five. Prefill rose from 1,965 to 2,337 tok/s, the whole request took 91.3 instead of 108.4 s. The tightest card had 52 MiB free.
- **Cold bursts** with the harness, inputs and balanced policy of [the FP16 trial](NANO-FP16.md). One run per cell:

| Requests × input + output | PP, tok/s | TD, tok/s | Median first, s | Max gap, ms | All done, s |
|---|---:|---:|---:|---:|---:|
| 2 × 16,384 + 128 | 2,486.0 | 90.5 | 13.36 | 48.6 | 16.06 |
| 6 × 32,768 + 128 | 2,485.4 | 165.4 | 78.93 | 650.2 | 83.91 |
| 6 × 32,768 + 4,096 | 2,461.3 | 228.3 | 79.72 | 1,174.7 | 187.72 |

- **RAM replay** of the six 32,768-token inputs. All were restored in full without allocation failures and repeated their 128 output tokens. It took 5.77 s.
- The two bursts of 32,768 tokens ran in one process. Neither was compared with FP16 token by token, because the versions round differently.

### Checks

`tools/nemo_oracle/int8.hip` compares the kernels with their definition on the CPU, bit for bit. The lab build (`-DCMAKE_CXX_FLAGS=-DNEMO_RX_LAB=1`) adds two commands:

- `LAB_PREFILL fdot2 mask8 mask16` selects the path per matrix shape between prompts.
- `SCORE keep id...` returns the loss, the divergence from the kept reference and the top-1 agreement per token.

## Limiting simultaneous prefill work

`NEMO_STAGE_LIMIT` is optional. For a six-card run, values 2 through 5 bound the number of concurrent multi-row prefill workers. A worker first waits for data, then takes a FIFO ticket. It releases capacity after completing that tile. The overlapping draft KV worker also takes a slot. The layer cuts and weight residency do not change. The split output projection, model load and speculative decode have their own schedules. This variable does not set an electrical power limit.

Value 1 selects the diagnostic serial path. Unset the variable or set it to the number of GPUs to allow the full pipeline. `NEMO_SERIAL_PREFILL` still takes precedence if present. Stage timing counts time waiting for the preceding GPU separately from time queued for a slot. The slot queue is outside the busy and handoff wait counters. The CPU-only plan validates placement without starting a session.

The X99 power trials use the optional Wave32 build in `build-rx-power`, 4096-token chunks, 128-row tiles, the same six GPUs and an independently applied driver cap of 129 W per board. The lower-concurrency profile uses `NEMO_STAGE_LIMIT=3`. Sensor power averages do not measure PSU input or sub-sample spikes.

## Speculative decode on six RX 6700 boards

The following settings apply to the three-token schedule with `NEMO_MTP`, `NEMO_BRANCH`, `NEMO_SPLIT_HEAD` and `NEMO_CHAIN` enabled. Unlike many older switches, the boolean settings below parse literal `0` and `1`. They default to `0`.

- `NEMO_SPEC_GPUS` sets how many stages process the next proposal. Supported values are 3 (original) and 4. A separate target stage is required. The four-stage path adds two speculative banks per recurrent layer on GPU 3 and a slot buffer. On the X99 the extra memory fits with the same model cuts. The number of in-flight tokens is unchanged.
- `NEMO_PIPE_TAIL` defers a suffix of the last speculative stage until verification. Leave at least one block speculative. The default on three stages is five, clamped to the block count minus one. The default on four stages is zero. For cuts `9,15,21,27,34`, selecting four stages and a tail of two computes blocks 21–24 of GPU 3 in advance. A hit commits the speculative banks and completes blocks 25–26 before passing the token to GPU 4. A miss discards the banks and restarts the confirmed token on GPU 0. No weights move.
- `NEMO_DEFER_CHAIN=1` delays the second prediction during a pipeline restart until the verified token has left GPU 3. This avoids contention on GPU 3, which also owns part of the restart projection. It defaults to zero. Use with five or more devices.
- `NEMO_MTP_FULL=1` forces the draft projection to score all 262144 IDs. The default can use a 131072-ID subset during steady speculation. A token outside that subset switches drafting back to the full vocabulary for 64 tokens. Restarts and target verification always use the full vocabulary. Rewinding a prefix restores the draft vocabulary choice from its last 64 committed IDs.
- `NEMO_MTP_BACKOFF=1` enables the existing adaptive policy. Fewer than six accepted guesses per 16 checks pause drafting for 64 steps. Check both accepted tokens per output and overall throughput. Comparing acceptance percentages alone can hide a reduction in coverage.

The optional test build defines `NEMO_RX_LAB=1` at compile time. It accepts `LAB tail full backoff` on a clean speculative state after a prompt and `LAB_STATS` for counters and timings. Use `NEMO_CHAIN_TIMES=1` for timing and `NEMO_DRAFT_STATS=1` for per-request cumulative verified and accepted counts. Timing fields describe overlapping paths in milliseconds. Ordinary builds omit both LAB commands. Validate final settings with a fresh prompt and chain timing disabled.

The previous X99 launcher (b49b48c) selected `NEMO_PIPE_TAIL=0 NEMO_MTP_FULL=0 NEMO_MTP_BACKOFF=0`. For a fixed 16384-token input and 1024 greedy output tokens, the single-process comparison with chain timing off measured 58.59, 54.28, 53.75 and 59.59 tokens/s in order 0, 5, 5, 0. All four outputs matched, including 594 of 1023 accepted proposals. Both fresh baseline runs in separate processes had multi-second pauses. Treat the paired single-process comparison as the estimate of the scheduling gain. This is a local native profile. The standard engine default remains unchanged.

### Comparing depths and communication paths

Compile a separate binary with `-DCMAKE_CXX_FLAGS=-DNEMO_RX_LAB=1`. Start with `NEMO_SPEC_GPUS=4 NEMO_PIPE_TAIL=0`. After `P`/`C` finishes, use `LAB 0 0 0` to clear the tail and counters, `LAB_DEPTH devices distributed delay peers` to choose a configuration, and optionally `LAB tail 0 0` for a partial last stage. All switches require an empty speculative queue. Testing A/B after a prompt replay shares the same prefill. The capacity allocated at startup bounds `devices`. `distributed=1` tests four-way output scoring during restart. `delay=1` selects the deferred chained pick. With `NEMO_CHAIN_TIMES=1`, `LAB_RESTART` returns a count and mean cumulative times in ms for the six target stages, draft start, first pick, speculative prefix complete, second prediction start, second prediction complete, projection complete and step complete. Each timestamp is relative to the start of the restart schedule. Successive target differences include stream synchronization and host handoff. The first includes host task creation.

The peer test also requires `NEMO_LAB_P2P=1` at launch and `peers=1` after the prompt. Peer access is allowed only for adjacent pipeline devices with equal, known NUMA nodes and positive HIP capability checks. The sending device's single-row relay kernel writes directly into a 36 KiB slot allocated on the next GPU. Its existing stream synchronization precedes use by the receiver. Other edges use pinned host buffers. Read the `relay` lines at startup to see which direct mappings were prepared. The runtime flag selects whether they are used. Prefill, vocabulary projections and MTP hidden-state transfers retain host staging. All peer test commands and mappings are compiled out of ordinary binaries.

### Local X99 native selection, 2026-12-21

The native launcher now sets `NEMO_SPEC_GPUS=4 NEMO_PIPE_TAIL=2 NEMO_DEFER_CHAIN=1`, `NEMO_CHUNK=16384`, `NEMO_MICRO=128`, `NEMO_STAGE_LIMIT=3`, `NEMO_MTP_FULL=0 NEMO_MTP_BACKOFF=0` and `NEMO_FDOT2=1`. Keep the driver power cap at 129 W per device. The increased chunk reserves about 3 GiB of pinned host memory instead of 768 MiB. A full-size prompt can take longer to reach the next cancellation point.

Paired 16K prompt / 1024 greedy token decode averaged 58.51 → 66.33 tokens/s. Same-node peer writes averaged 66.82 tokens/s and won 15 of 31 matched segments, so the launcher retains host staging. Triplicate fresh 16K prefill medians at chunk sizes 4096, 8192 and 16384 were 1016, 1035 and 1094 tokens/s. One fresh 8K retrieval prefill dropped from 1028 to 972 tokens/s. The ordinary build matched tokens, per-step MTP counts and both state digests on six cases. A separate launcher check interrupted a 4096-token prompt after 3072 tokens, retried it, continued after 64 generated tokens, rolled back to the prompt, then reset and replayed from scratch. All checked output matched the old profile. The 200704-token capacity was allocated, with up to 16384 prompt tokens exercised in this series. The HTTP and RAM cache experiments remain separate.

### Scheduling within four active prefill slots

These optional settings are independent of the number of speculative stages. Both default to zero and take literal `0` or `1`. They leave the arithmetic, model, layer cuts and MTP vocabulary unchanged.

- `NEMO_TAIL_PRIORITY=1` gives the last target GPU first access to the next available slot once the preceding stage has supplied a tile. Other workers, including the MTP KV worker, retain ticket order. A running tile is never preempted and the tail consumes a slot as usual. The switch is relevant only when `NEMO_STAGE_LIMIT` bounds parallel work. The `NEMO_STAGE_STATS` line appends `queue` in seconds per worker. Time queued after the input arrived is separate from the `wait` for incoming data.
- `NEMO_EVENT_EDGES=1` is for the six-device three-token schedule with four speculative stages. On the target path GPU 5 waits on a GPU 4 event. For steady hits GPU 2 waits on a GPU 1 event on the speculative branch. Each pair is issued by one host thread in order. The second stage blocks until the stream is complete before publishing the branch. All other handoffs keep their previous ordering. The edge buffers are still pinned host memory. No peer access is enabled.

The local process is started under `numactl --interleave=0,1` on this two-node X99. This affects the child process only. Leave the six driver caps at 129 W and the prefill limit at four. Pairing these options with more devices, a different GPU order or another topology needs new measurements. Nothing here changes the separate D9 experiments or starts HTTP services.

The lab branch `experiment/x99-sched` retains the negative and exploratory trials. In its six-run comparison using interleaved allocations and event handoffs, the same fresh 16384-token prompt with 64 generated tokens reached about 1511 tokens/s with FIFO vs 1550 with final-stage priority. Separate matched 16384 + 1024 greedy decode averaged 69.57 vs 70.35 tokens/s without and with events under interleave. The small gain from events did not reproduce with the default memory policy. Rates include pauses. Interleaving reduced the number of process minor faults. Host-wide migration counters alone cannot identify the cause of the pauses.
