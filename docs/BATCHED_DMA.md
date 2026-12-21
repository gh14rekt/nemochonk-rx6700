# Expert DMA helpers on gfx906

The retained gfx906 DMA helpers submit ordered `cudaMemcpyAsync` operations through the HIP compatibility mapping on the existing stream. The CUDA 13 batch-copy API and its host-alias cache were outside the gfx906 execution path and have been removed.

`STRATA_DMA_BATCH` remains a runtime control because native scheduling and adaptive-overlap admission read it outside the copy helper. A no-op device API does not make those host decisions unused. Preserve the getter's existing parsing/default semantics until its scheduling consumers and migration have an explicit replacement.

Source blobs must remain valid for the queued transfer, destinations must not race, and the readiness callback/event must follow the copies. Preserve pinned/mmap ownership, stream ordering and failure behavior; a successful enqueue does not mean the data can already be freed or reused.

Validation requires byte and cross-stream ordering checks on the actual gfx906 path, plus the affected integrated scheduling/placement workload. CPU source equivalence of the helper establishes that helper's simplification only. Historical batch-copy timing on another backend is not HIP performance evidence.

## Previous documentation

The [pre-cleanup guide](https://github.com/0FL01/GCNStrata/blob/3741f9681180e6f0061455b13ca86671a48146e5/docs/BATCHED_DMA.md) is retained in Git history. Its platform recipes, defaults and benchmark results describe that source revision and their original measurement conditions.
