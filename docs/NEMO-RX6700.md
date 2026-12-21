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

Omit `NEMO_CUTS` for automatic allocation. Estimates include weights, cache and the main workspace and exclude some transient buffers, context overhead and allocator rounding. The four equal vocabulary shards stay on devices 0–3 when split. The target uses all visible devices. The three-token speculation schedule keeps stages 0–2 for proposals and runs the rest as a sequential tail. Use the regular head for fewer than four devices. Planning with fewer GPUs does not imply the model will fit.

## Device checks and limits

```sh
/usr/lib/llvm-21/bin/clang++ -O3 -std=c++17 -x hip --offload-arch=gfx1031 -mwavefrontsize64 tools/nemo_oracle/wave64.hip -o build-rx-tested/wave64-test
build-rx-tested/wave64-test
```

On these GPUs, forcing wave64 alone yielded two incorrect half-wave reductions. The port exchanges values across 32-lane boundaries using wave-local LDS slots. The test covers all six devices, five workgroup sizes and several data types.

Leave `NEMO_Q8I` unset. The original integer activation warmup aborted with invalid ISA, including a reduced-panel experiment. The RX build now rejects that option before starting HIP. Leave `NEMO_DSA_RADIX` unset in this profile. One experiment combining radix selection, larger chunks and other options failed at 16K. Its precise cause was not isolated. The RX build now takes the general sparse selection path beyond 8192 instead of the large resident specialization. The upstream production JSON forces different options and was not qualified for this port.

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

## Limiting simultaneous prefill work

`NEMO_STAGE_LIMIT` is optional. For a six-card run, values 2 through 5 bound the number of concurrent multi-row prefill workers. A worker first waits for data, then takes a FIFO ticket. It releases capacity after completing that tile. The overlapping draft KV worker also takes a slot. The layer cuts and weight residency do not change. The split output projection, model load and speculative decode have their own schedules. This variable does not set an electrical power limit.

Value 1 selects the diagnostic serial path. Unset the variable or set it to the number of GPUs to allow the full pipeline. `NEMO_SERIAL_PREFILL` still takes precedence if present. Stage timing counts time waiting for the preceding GPU separately from time queued for a slot. The slot queue is outside the busy and handoff wait counters. The CPU-only plan validates placement without starting a session.

The X99 power trials use the optional Wave32 build in `build-rx-power`, 4096-token chunks, 128-row tiles, the same six GPUs and an independently applied driver cap of 129 W per board. The lower-concurrency profile uses `NEMO_STAGE_LIMIT=3`. Sensor power averages do not measure PSU input or sub-sample spikes.

## Speculative decode on six RX 6700 boards

The following settings apply to the three-token schedule with `NEMO_MTP`, `NEMO_BRANCH`, `NEMO_SPLIT_HEAD` and `NEMO_CHAIN` enabled. Unlike many older switches, the two boolean settings below parse literal `0` and `1`. They default to `0`.

- `NEMO_PIPE_TAIL` sets the number of blocks on logical GPU 2 deferred to the verified token. It must leave at least one of that device's blocks on the speculative path. The default is five, clamped to the available block count minus one. With `NEMO_CUTS=9,15,21,27,34`, this device has six blocks. Zero processes all six on the proposed token. Once verified, the token continues directly on GPU 3. This preserves weight placement and prefill concurrency.
- `NEMO_MTP_FULL=1` forces the draft projection to score all 262144 IDs. The default can use a 131072-ID subset during steady speculation. A token outside that subset switches drafting back to the full vocabulary for 64 tokens. Restarts and target verification always use the full vocabulary. Rewinding a prefix restores the draft vocabulary choice from its last 64 committed IDs.
- `NEMO_MTP_BACKOFF=1` enables the existing adaptive policy. Fewer than six accepted guesses per 16 checks pause drafting for 64 steps. Check both accepted tokens per output and overall throughput. Comparing acceptance percentages alone can hide a reduction in coverage.

The optional test build defines `NEMO_RX_LAB=1` at compile time. It accepts `LAB tail full backoff` on a clean speculative state after a prompt and `LAB_STATS` for counters and timings. Use `NEMO_CHAIN_TIMES=1` for timing and `NEMO_DRAFT_STATS=1` for per-request cumulative verified and accepted counts. Timing fields describe overlapping paths in milliseconds. Ordinary builds omit both LAB commands. Validate final settings with a fresh prompt and chain timing disabled.

The X99 launcher selects `NEMO_PIPE_TAIL=0 NEMO_MTP_FULL=0 NEMO_MTP_BACKOFF=0`. For a fixed 16384-token input and 1024 greedy output tokens, the single-process comparison with chain timing off measured 58.59, 54.28, 53.75 and 59.59 tokens/s in order 0, 5, 5, 0. All four outputs matched, including 594 of 1023 accepted proposals. Both fresh baseline runs in separate processes had multi-second pauses. Treat the paired single-process comparison as the estimate of the scheduling gain. This is a local native profile. The standard engine default remains unchanged.
