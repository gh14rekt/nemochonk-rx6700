# Qwen4 prefill selection

The retained `STRATA_QSA_TOPK_PREFILL_COOP` control chooses the existing cooperative QSA prefill selection implementation. Unset or `0` uses the ordinary dispatcher; `1` requests the cooperative path. Actual admission and dispatch determine whether it executes.

The Qwen4 path requires the 40-layer geometry, GQA8, resident INT8 KV and context capacity 350000. Its admitted batch covers 1–256 queries, active-block count 7168–16385, score stride 87502, selection capacity 2051, four 128-wide index heads, block size four and top-k2048. Batches outside that scope use the retained general dispatcher.

`STRATA_TOPK_OLD` and `STRATA_TOPK_REG_MIN_BLOCKS` affect actual selection; inspect the configuration and callers before changing them. The cooperative path uses existing streams/buffers and does not create another model numerical profile. Decode and captured-graph callers remain their own consumers.

The old `STRATA_QWEN4_MTP_PREFILL_PIPE` completion scheduler and its snapshot/callback wrappers were retired with legacy native MTP prefill scheduling. They are not required for the selected DFlash text path. Do not copy their historical settings into a new config.

Prefill performance belongs to the real workload: cold and warm work differ. Use [the native profiler](../bench/qwen4_decode/PROFILE_NATIVE.md) for native accounting and [the permanent AgentOps harness](../tools/agentops/README.md) for actual task TTCR. Existing completed Phase cache6 state and capacity gates are linked in [the goal](goals/2026-12-09-qwen4-decode-frontier-gfx906.md).
