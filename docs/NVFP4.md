# NVFP4 consumers

NVFP4 names a quantization representation, not a target model family or a GPU vendor requirement. The retained engines and CPU expert code keep their required generic NVFP4 support. Hardware-specific implementation files can be removed only when their dispatch and build closure excludes gfx906.

Inspect actual tensors and global/block scale handling before changing a native or poly loader. A retained model profile may use NVFP4 only in a subset or a fallback path; a runtime selector appearing in a stored configuration does not prove that the loaded tensors exercised it. Keep profile admission, execution traces and numerical results separate.

For a change, compare representation and scale application against the pinned GGML/source contract, then exercise the actual gfx906 route and the integrated retained model. Maintain coherent own-target arithmetic, speculative verification and session state; historical reduction order is not a compatibility requirement. [QUANTS](QUANTS.md) and [RESEARCH_RUNS](RESEARCH_RUNS.md) define the broader evidence requirements.

Historical vendor-specific throughput comparisons and download presets are available in the prior guide below. They are not a current gfx906 performance baseline or a recommended automatic conversion.

## Previous documentation

The [pre-cleanup guide](https://github.com/0FL01/GCNStrata/blob/3741f9681180e6f0061455b13ca86671a48146e5/docs/NVFP4.md) is retained in Git history. Its platform recipes, defaults and benchmark results describe that source revision and their original measurement conditions.
