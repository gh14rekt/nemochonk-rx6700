# VRAM control and the retained allocation paths

The native Qwen legacy segmented expert cache and elastic-KV wrapper were compile-time unavailable on gfx906. Their old `--kv-grow`, `--no-kv-grow`, `--vram-elastic` and `--vram-segment-mib` options have been retired with that caller graph. Native configurations must not keep pretending to enable them.

This retirement does not remove Inkling/poly's own dynamic KV/allocation code, its `VRAM` protocol, CPU vision's elastic process lifecycle, or the active C2/C3 direct-HIP phase-heap research. Similar words in their names do not make those mechanisms interchangeable.

## Inkling/poly protocol

`src/poly/main.cpp` handles `VRAM [reserve_mib]` between requests. A bare command returns to the reserve requested at startup. An explicit reserve must be a nonnegative integer within the protocol's bound. The engine rejects the operation while batch slots are writing.

For an admitted operation, the engine unfreezes expert placement, resizes the card caches and refreezes the resulting placement. `Engine::resize_card_cache` drains its stream and expert uploads before changing cache storage, then repopulates the cache and staging resources. A stage without GPU experts or MoE work has no expert cache to resize. Resource and runtime errors are reported as `ERR VRAM: ...`.

A successful protocol response reports `reserve_mib`, `expert_slots`, `expert_slots_full`, `expert_cache_mib`, `expert_cache_full_mib`, `vram_free_mib` and `prompt_chunk`. These are observed values after the operation, not a promise that every requested amount can be returned. Dense weights, KV/session state and other allocations have separate ownership.

## Serving API

`POST /v1/vram` accepts `{"reserve_mib": N}` or `null` for the startup reserve. The server validates the type, serializes the operation with active requests/control traffic and propagates the engine result or refusal. Authentication and the route's origin checks still apply. The model's reported capability determines whether an engine supports this operation; native Qwen no longer advertises the removed capability.

CPU vision `elastic` controls starting/stopping the encoder process around image use. It does not depend on the removed native GPU VMM path and remains valid in the observed Qwen vision configuration.

## Qualification boundary

The source protocol above is retained functionality. It is not a new performance or capacity qualification for every Inkling TP2/DualTP profile. Before changing its allocation strategy or using it in a deployment, verify actual device placement, allocation ownership, stream drain, output/state parity, STOP and cache reuse under the relevant profile. Do not use the endpoint to reclaim production memory for an unleased experiment.

The [historical native VMM guide](https://github.com/0FL01/GCNStrata/blob/3741f9681180e6f0061455b13ca86671a48146e5/docs/VRAM_ELASTIC.md) remains in Git history. [OPERATIONS](OPERATIONS.md) and [RESEARCH_RUNS](RESEARCH_RUNS.md) describe the current hardware and evidence contracts.
