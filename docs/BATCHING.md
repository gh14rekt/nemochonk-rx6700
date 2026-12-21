# Concurrent requests and session slots

Serving can queue requests and coordinate supported engine slots. Slot count, replica count, verifier width and pipeline windows describe different resources. The observed Qwen Stock T1 R3 and stored Inkling V8 profiles use one active server request; they do not qualify every concurrency setting.

## Configuration and resource accounting

Set concurrency explicitly in the server configuration and the corresponding engine arguments. Validate the selected engine's admission rather than copying an old setup recommendation. Multiple slots need their own session state and workspaces and may reduce expert residency. Multiple replicas duplicate their required model/state allocations. Extra GPUs do not automatically imply extra independent requests.

Native Qwen batching interacts with MTP, layer-split windows, prompt admission and adaptive expert placement. Inkling verification and DualTP have their own width and state contracts. Preserve ordinary/fallback paths when a requested combination or resource budget cannot use the optimized route. A requested flag is not evidence that a route actually executed.

## Correctness and lifecycle

For each admitted combination, compare raw IDs and committed state with the correct single-session/reference policy. Define which hashes cover committed data and which include scratch state. Test interleaved request arrival, restore/cache reuse, suffix handling, natural EOS, STOP/drain, partial cancellation and exception cleanup where the affected path supports them.

Do not return a buffer to a pool or free a session's storage while another stream or slot still references it. A view is not an owner. Adaptive placement can depend on timing, so deterministic checks fix that policy and record the actual placement.

## Measurement

Measure both client latency and useful throughput, with matched target/drafter, context, precision, cache state and residency. Keep per-request and aggregate results, including failed/refused arms. Additional batching is not an improvement if it reduces the intended interactive workload's performance.

Use [RESEARCH_RUNS](RESEARCH_RUNS.md), the engine's current protocol implementation, and [runtime configuration](RUNTIME_CONFIGURATION.md). Historical concurrency recipes and protocol examples remain in the prior guide; verify their source and compatibility before replaying them.

## Previous documentation

The [pre-cleanup guide](https://github.com/0FL01/GCNStrata/blob/3741f9681180e6f0061455b13ca86671a48146e5/docs/BATCHING.md) is retained in Git history. Its platform recipes, defaults and benchmark results describe that source revision and their original measurement conditions.
