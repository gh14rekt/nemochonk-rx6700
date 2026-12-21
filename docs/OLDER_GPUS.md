# GPU support boundary

GCNStrata's product target is gfx906 / Vega 20. The manual source build is documented in [AMD_HIP](AMD_HIP.md); installation and qualification are in [INSTALL](INSTALL.md) and [RESEARCH_RUNS](RESEARCH_RUNS.md).

The qualification reference is four 16 GiB gfx906 GPUs on Linux. A different card model, capacity, count, driver or topology requires its own measurements. Other GPU architectures are outside scope. CPU expert support and host tests remain because the retained gfx906 engines use them; they do not imply another GPU product path.

## Previous documentation

The [pre-cleanup guide](https://github.com/0FL01/GCNStrata/blob/3741f9681180e6f0061455b13ca86671a48146e5/docs/OLDER_GPUS.md) is retained in Git history. Its platform recipes, defaults and benchmark results describe that source revision and their original measurement conditions.
