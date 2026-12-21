# Qwen4 PP4 MICRO scheduling

The selected e12 release uses the existing PP4 MICRO path for already-proposed DFlash windows. It divides a known verifier window into contiguous groups; each owner runs its layer stage, publishes that group's handoff and lets the next owner begin.

The selected minimum-two-row policy uses one group for T1–3, two for T4–5, three for T6–7 and four for T8 when `STRATA_Q4_MICROPIPE=4`. It avoids the measured overhead of one-row groups. This path remains distinct from the closed Tree + MICRO experiment.

GDN preserves each layer's input history, QSA/PLE consume ordered rows, and final commit/head work uses the complete window. The same accepted prefix must be committed across owners. Publication fencing, bounded waits, cancellation and stream draining are correctness dependencies.

The selected configuration is ordinary all-resident PP4 with split10/20/30, DFlash PW0 and bounded verifier width. Read the actual e12 configuration for resolved controls. Historical source prototypes and initial slower grouping results are available [at the reset base](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/docs/QWEN4_MICRO_PIPELINE.md).

The [current goal](goals/2026-12-09-qwen4-decode-frontier-gfx906.md) records qualified e12 performance and pending arithmetic candidates. Scheduling changes need affected own-state/rollback/STOP and real task checks; old MMQ token equality is not a requirement for a new numerical target.
