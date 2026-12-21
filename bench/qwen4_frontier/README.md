# Qwen4 component fixtures

This directory retains HC/HPA, dense and QSA component probes plus their
independent host oracles and bounds/dispatch regression tests. CUDA-shaped
sources are compiled through the gfx906 HIP implementation. Component probes
are diagnostic inputs, not alternative model launch or deployment routes.

The single native benchmark entry point is
[../qwen4_decode/profile_native.py](../qwen4_decode/PROFILE_NATIVE.md).
Live tasks and own replay use [tools/agentops](../../tools/agentops/README.md).
Deployment uses the installed control plane described in
[operations](../../docs/OPERATIONS.md).

Candidate policy graphs, HTTP window controllers, promotion scripts, legacy
MTP profiling, closed MMQ variants and historical receipts have been removed
from the active tree. Their exact sources and results remain in Git through the
[evidence catalog](../../docs/EVIDENCE.md). No old exact-arithmetic requirement
is inherited by a new arithmetic implementation; each retained oracle checks
the scope stated by that component test.

Run the retained host tests with:

```sh
python3 -m unittest discover -s bench/qwen4_frontier -p 'test_*.py'
```

Hardware is already characterized. Consult the
[active goal](../../docs/goals/2026-12-09-qwen4-decode-frontier-gfx906.md)
for measured limits and closed directions before designing another probe.
