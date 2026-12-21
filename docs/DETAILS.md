# Architecture and correctness boundaries

The active native `strata` product is Qwen4 text-first inference on gfx906. [The compact goal](goals/2026-12-09-qwen4-decode-frontier-gfx906.md) identifies current profiles; [Inkling](INKLING.md) is a separate `strata-poly` engine.

## Qwen4 dataflow

`src/program/` coordinates serving, generation and speculative execution. `src/core/` owns weights, layers, GDN/QSA and verification; `src/prefill/` owns bulk prompt execution. GPU kernels under `src/kernels/cuda/` are compiled as HIP through `include/strata/platform/hip_compat/`.

Selected PP4 partitions layers over four physical owners. Each owns persistent weights and state; all 10,240 experts remain resident. Dense/mixer work, routed experts, verifier work and drafter acceptance all contribute to single-stream latency. An isolated kernel gain is not a complete-model gain.

Keep allocation ownership, tensor extents, stream/event ordering and the lifetime of nonowning views coherent. A control may affect scheduling or memory even when a device helper is a no-op; inspect callers before removing it.

## Numerical and state semantics

Native arithmetic may differ from historical MMQ and use different reduction order or internal representation. The new target must be deterministic under its declared settings and commit only accepted speculative tokens. Rollback, STOP/reset and prefix restoration must recover the target's own compatible state.

A checkpoint belongs to a concrete model, tokenizer, numerical target and token frontier. A token LCP alone does not permit restoring recurrent state at an arbitrary position. Old SAVE layouts and old-target output IDs are not compatibility requirements. Existing serialized data must never be silently interpreted as a different incompatible state.

## Inputs and engines

Read target/drafter tensor metadata, all shards and actual consumers before removing quantization support. External GGUF type IDs must remain correctly decoded for retained inputs; a Q4-labelled model may contain F32, Q8 and other formats. Tokenizer preprocessing `qwen35` is valid for Qwen4Exp.

Shared GGML, quantization, tokenizer and platform code may also serve `strata-poly`. Keep that dependency closure while separating its historical behavior from Qwen4 release requirements.

[Runtime configuration](RUNTIME_CONFIGURATION.md), [multi-GPU ownership](MULTI_GPU.md) and [validation](TEST_REQUESTS.md) describe the remaining operational contracts.

## Cleanup dependency inventory

- The selected native closure is target weights/pack + IQ4_NL PLE + Q4_0 DFlash, PP4/MICRO verification, prefill, committed state and cache6 continuation. The header census is in [MODELS](MODELS.md).
- Shared HIP/platform, GGML/quantization and tokenizer code also has Inkling consumers; those dependencies remain. Cyclic Swift PP4 accepts CPU image embeddings. It keeps resident expert banks unchanged across image and text requests.
- Closed full-body/router/HC compositions, QSA-output ablation and legacy modality/Loop/Tree branches were retired by their measured negative results or withdrawn product requirement. Existing useful Phase/Front32/Coeff16/GDN QKV code remains separate from archived unfinished implementations.
- The native profiler used reusable protocol code stored under historical benchmark results. That code now lives in `bench/qwen4_decode/native_protocol.py`; generated results are no longer an executable dependency.
- Candidate-specific AgentOps/promotion controllers duplicated the permanent harness and installed lifecycle. The maintained routes now use `profile_native.py`, `tools/agentops/harness.py` and installed `stratactl` directly. Prefix-cache validation is a focused serving regression, not another task harness.
- External Docker health and log consumers require `deploy/healthcheck.py` and `logs.sh`. Installed e12 frontend mounts and frozen release ELFs remain intact independently of current source cleanup.
