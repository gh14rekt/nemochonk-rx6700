# Goal map

## Active

[NemoChonk Nano, gfx906](2026-12-17-nemo-gfx906.md): native text-first inference, real 350K, correctness and AgentOps TTCR. See [ledger](ledger.md) for experiments.

## Swift rollback and previous frontier

[Qwen4 single-stream decode frontier](2026-12-09-qwen4-decode-frontier-gfx906.md): **≥200 generated tokens/s on correctly completed real AgentOps tasks**, four gfx906 GPUs, 350K context and working warm continuation.

The compact goal contains the production baseline, measured budget, unfinished implementations and closed directions. Read [HANDOVER](../HANDOVER.md) for current paths and the next executable task, and [the ledger](ledger.md) before choosing a hypothesis.

## Separate engine

[Inkling / strata-poly](../INKLING.md) is an existing independent engine. Its historical TP2/DualTP and V8 qualifications do not create Qwen4 compatibility obligations.

## History

Older goals, prefill campaigns and model/platform experiments are preserved in [Git at the reset base](https://github.com/0FL01/GCNStrata/tree/dbecb5fc255a3366f764f116ef84050ea7556628/docs/goals) and indexed in [EVIDENCE](../EVIDENCE.md). Their dated status labels do not establish current deployment or current work. The active tree intentionally has one Qwen4 execution context.
