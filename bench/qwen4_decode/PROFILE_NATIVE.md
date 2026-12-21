# Native Qwen4 benchmark

`profile_native.py` is the maintained full-model native diagnostic entry point.
It consumes actual rendered token IDs and reports native request accounting;
[the permanent AgentOps harness](../../tools/agentops/README.md) measures live
task correctness and TTCR separately. The profiler does not deploy, build,
render requests or acquire hardware ownership.

## Invocation

After obtaining exclusive use through the installed operational mechanism,
resolve the actual immutable inputs and run:

```sh
python3 bench/qwen4_decode/profile_native.py \
  --binary "$ELF" --elf-sha256 "$ELF_SHA256" --source-commit "$SOURCE_COMMIT" \
  --config "$CONFIG" --config-sha256 "$CONFIG_SHA256" \
  --corpus "$CORPUS" --corpus-sha256 "$CORPUS_SHA256" \
  --image "$GPU_IMAGE_DIGEST" \
  --mount "$DERIVED_MODEL_DIRECTORY" --mount "$ORIGINAL_MODEL_DIRECTORY" \
  --mount "$DFLASH_DIRECTORY" \
  --cache-semantics warm --out "$FRESH_OUTPUT_DIRECTORY"
```

Config paths are used unchanged. Each `--mount` binds the same absolute host
path read-only inside the container; include every directory needed by the
pack, trunk, original PLE GGUF and mixed DFlash weight siblings. The checked
amude e12 and Phase configurations use absolute host paths, so they need no
path rewriting. The caller owns stop/recovery and the existing shared GPU lock. The profiler
creates a unique container name; an installed wrapper may set `QWEN4_LAB_NAME`
to choose its own name. That optional name is not a lease. Container cleanup
checks an independent owner token; all
model/executable binds are read-only. Source commit, ELF, config, corpus and
image identity are recorded with every output. Inputs and native logs are
private; publish only reviewed summaries.

The preserved e12 and Phase configs include `--vision` for their historical
executables. Keep those exact pairs for their existing references. A new text-only executable
from cleanup main needs a separate config without the retired option and a
matching own-runtime corpus; do not edit the deployed reference in place.

## Warm input contract

Warm is the default. It requires the actual cache policy:
`--prompt-cache 6 --prompt-cache-every 16384 --conversation-cache-mib 0`,
root2048 (omitted or explicit), static PP4/PW0, adaptive DFlash2 and MICRO4.
INFO must resolve 350000 context, INT8 KV, 10240 resident experts and four
prefill stages. No output cap or row-selection shortcut is allowed for warm
sequences because it changes the state seen by later turns.

The frozen corpus is a JSON object with:

- `schema: "qwen4-warm-decode-profile-corpus-v1"`,
  `initial_cache_state: "empty"`, and `capture_sha256`.
- Exact `source_commit`, `elf_sha256` and `config_sha256` for that own capture;
  greedy sampling, top_k1, top_p1, seed1234, min_p0 and no penalties.
- At least two ordered rows containing `ids`, `cap`, `request_sha256`,
  little-endian `token_ids_sha256`, and `expected_observation` with
  `engine_generated`, `finish`, `reused_tokens` and `fresh_tokens`.

Add `output_ids_sha256` only when the capture actually contains native output
IDs. Retokenizing HTTP response text does not reconstruct those IDs. The first
clean arm supplies the measured own-runtime output reference when a native
output hash was not captured.

The default arms are **clean, timing, clean**, each with the complete sequence
in a fresh process. The first request is cold; later requests must reproduce
actual nonzero prefix reuse. Cold seed and warm continuation aggregates remain
separate. A changed arithmetic profile requires its own live capture; old
MMQ output identity is not a quality requirement.

## Diagnostics and limits

`--mode clean --mode phase --mode clean` enables the existing phase observer
only in the middle process, when the executable includes that support. It
records HC, mixer, routed expert, router, shared and head intervals for complete
sampled windows. The parser needs actual coverage of T2 and T3; insufficient
coverage is a refusal, not permission to relabel seed measurements as warm.
The instrumented build requires `STRATA_QWEN4_PHASE_TRACE=ON`. The phase arm
sets `STRATA_Q4_PHASE_TRACE_WARM_ONLY=1`: actual request boundaries keep prompt
work outside the decode census and reserve the bounded 48 samples per width
for requests with real nonzero prefix reuse. Cold decode windows remain in
the census. The reader verifies both total and eligible warm width counts.

Observer V6 partitions each QSA mixer into input quantization, key/value
projection and normalization, state append, query projection and norm/RoPE,
indexer query projection and norm/RoPE, score/top-k selection, KV resolution,
attention, output gating, output quantization and output projection. These
intervals sum to the existing mixer envelope and are not extra work to add to
the layer total. This detail uses the admitted single-stream batched native
norm/RoPE path; a phase run rejects a per-row fallback rather than assigning
its interleaved operations to misleading boundaries. Normal runs retain their
existing dispatch. The reader also accepts complete V4/V5 traces at their
original detail level. All operator intervals include diagnostic marker cost;
the clean brackets remain the throughput evidence.

Native `DONE` durations and emitted token counts determine pooled throughput.
With `STRATA_DFLASH2_TAP_CACHE=1`, the request-wide decode timer includes the
final accepted-row commit drain before live tap ownership is published. With
the flag absent or `0`, that drain remains after `decode_ms`. Native request
wall time includes it in both cases; `decode_timer_scope` records the effective
config's boundary. The width census covers verifier plus commit/emit,
excluding the initial window and drafter. Process-cumulative split counters
are differenced with their printed rounding uncertainty. Neither phase sums
nor native timings establish HTTP TTCR.

Only the diagnostic process receives observer variables. `VERIFY_PROFILE` is
incompatible with MICRO and is refused; the cross-device commit timer is also
excluded. The two clean arms retain drift evidence. Matched profiling arms
check their own outputs, finish and prefix accounting without imposing a
historical kernel reduction order on future arithmetic.

## GPU runtime timeline

`--mode clean --mode hc-capture --mode clean --hc-capture-width 2` collects the existing bounded HC
frames for layers 0/3/20/39 in the middle process, after four observed windows
at the selected width. Repeat separately with width 3. Capturing all widths is
invalid with split MICRO windows. It verifies the frame format and selected actual-width coverage, hashes the
private captures, and retains the same output/prefix checks. These are actual
verifier widths, not prefixes of a wider fixture. Copies and exports perturb
timing; this arm supplies inputs for component experiments, not speed claims.

Experimental `--mode clean --mode rocprof --mode clean` requests the available ROCProfiler v3
dispatch and memory-copy timeline in the middle process. The pinned
image must provide `/opt/rocm/bin/rocprofv3`; the profiler makes no installation
or driver changes. Only that arm receives a writable private trace directory.
It requires actual kernel records and hashes the raw CSV files. The same full
warm sequence, output/prefix checks and clean bracketing apply. Tracing overhead
and changed adaptive widths make these timelines diagnostic; do not report
their intervals as clean throughput or claim uncollected hardware counters.
Both runtime-trace and kernel/memory-only trials on the current four-GPU PP4
baseline timed out in handoff. No complete decode timeline was obtained; this
mode is not a supported observer for that runtime.

## Explicit cold diagnostics

`--cache-semantics cold` requires explicit cache0, adapt-every0 and PW0 and
sends ckpt0. This is a separate diagnostic condition and is never an acceptable
ordinary serving configuration. The corpus contains rows with `ids`, `cap` and
`request_sha256`; supplied input hashes are verified. A captured
`expected_observation.engine_generated` sets the frozen native cap.
`--screen-cap` and `--index` are available only for this explicit cold scope.

## Host verification

The retained tests exercise actual orchestration through host process doubles,
stdout/stderr framing, failure after DONE, STOP, all-owner state accounting,
full original caps, preserved child controls, warm-prefix counters, actual-width
census, cumulative rounding and clean bracketing. The extracted
`native_protocol.py` is the same tested process/protocol implementation, without
the old campaign and qualification CLI. These tests are CPU evidence; completed
hardware gates for an unchanged runtime need not be repeated for documentation
or tooling cleanup.
