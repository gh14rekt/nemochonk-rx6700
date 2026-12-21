# Helper-device roles

The gfx906 product retains helper paths where Qwen or Inkling uses them. A “second GPU” is a role in a concrete placement profile, not a separate hardware backend or a universal acceleration switch.

For Qwen, distinguish layer owners, helper expert caches, peer-tier work and MTP/staging ownership. For Inkling, distinguish the target TP2 pair, DualTP stage weights, attention helpers and distributed head. These roles have different weight replication, peer transfers, synchronization and fallback requirements.

Use [MULTI_GPU](MULTI_GPU.md) and the actual profile's source/ELF/argv/env. Check per-device allocations and peer accessibility before enabling a helper. A retained fallback may be required for a shape, capacity or topology that the headline benchmark did not exercise.

Qualification covers deterministic output/state, resource refusal, STOP/drain and restore/cache reuse for the affected role. Keep helper capacity, model precision and context identical in a performance comparison. Historical extra-card experiments remain in immutable history; they are not setup recommendations.

## Previous documentation

The [pre-cleanup guide](https://github.com/0FL01/GCNStrata/blob/3741f9681180e6f0061455b13ca86671a48146e5/docs/SECOND_GPU.md) is retained in Git history. Its platform recipes, defaults and benchmark results describe that source revision and their original measurement conditions.
