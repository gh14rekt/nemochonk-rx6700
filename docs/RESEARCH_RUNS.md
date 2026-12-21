# Focused Qwen4 research

Read the [compact goal](goals/2026-12-09-qwen4-decode-frontier-gfx906.md) and [decision ledger](goals/ledger.md). Reuse the existing hardware roof, component budgets and completed gates. The active target is single-stream real-task decode and TTCR, not a larger campaign framework.

A useful comparison identifies source/ELF, target/drafter/tokenizer, tensor formats, resolved arguments/environment, context, sampling, cache policy and physical placement. Keep cold prefill, warm prefill, native decode and wall/TTCR separate. Preserve failed attempts and qualification limits.

Changed native arithmetic may change outputs. Judge the new target by coherent own state/rollback and unchanged task oracles, then measure its actual workload. When claiming a fixed-work component speedup, keep inputs and output work matched. Component gains and synthetic roofs are not model throughput.

Run native benchmarks through [the maintained entry point](../bench/qwen4_decode/README.md), live tasks through [the permanent harness](../tools/agentops/README.md), and deployment through [the existing control plane](OPERATIONS.md). No candidate-specific qualification controller is needed.

Hardware jobs must own their processes and close cleanly. Do not interrupt unrelated requests or infer exclusive ownership from an idle snapshot. Keep the known cache-enabled rollback ready. CPU compile/link and host tests can resolve source/dependency questions without claiming device execution.

Keep the current decision short. Store source in Git, retain meaningful raw evidence, and link old results through [EVIDENCE](EVIDENCE.md). Do not rebuild unchanged candidates or repeat completed gates solely to produce another receipt.
