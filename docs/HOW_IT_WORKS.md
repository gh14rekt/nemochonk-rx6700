# How Qwen4 executes

The maintained Qwen4 profile keeps all 10,240 experts on four gfx906 GPUs and partitions layers with PP4. Each generated token combines routed expert work with dense/mixer operations, GDN/QSA state and output projection. Prefill handles fresh input in bulk; decode advances a single conversation.

DFlash proposes tokens and the target verifies them. Only an accepted prefix becomes committed model state. Rejected proposals must roll back coherently, and STOP must leave a recoverable boundary. The owner permits new arithmetic; correctness is measured against the target's own semantics and unchanged real-task outcomes.

Long agent conversations benefit from checkpoints. The production policy keeps six prompt checkpoints, adds periodic checkpoints every 16,384 tokens and uses no host conversation parking. A continuation restores a compatible token frontier and processes the remainder. Actual HTTP cached-token accounting and native read/reuse counters must agree.

Single-stream performance depends on useful speculation, expert and non-expert compute, transfers and checkpoint work. Measure native generated tokens/s together with TTCR and warm prefill. The [current budget and candidate](goals/2026-12-09-qwen4-decode-frontier-gfx906.md) explain where the existing evidence points.

[Architecture](DETAILS.md) maps the source; [operations](OPERATIONS.md) identifies deployment. [Inkling / strata-poly](INKLING.md) has its own execution model and is separate from this Qwen4 context.
