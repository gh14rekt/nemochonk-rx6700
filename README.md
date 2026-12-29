# NemoChonk on six Radeon RX 6700

A native HIP engine that runs [Mistral 5 NemoChonk Nano 95B-A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) on six RX 6700 10 GB cards (RDNA2, gfx1031) in a dual-socket X99 machine. It serves up to six conversations at a time over an OpenAI-compatible HTTP API, with speculative decoding for a lone conversation and a cache of idle ones in host RAM.

This is a port of [GCNStrata](https://github.com/0FL01/GCNStrata) at `aaf5fdb8`, which targets the MI50 and is itself a fork of [Strata](https://github.com/Niko1221/Strata). Both are MIT licensed. See [LICENSE](LICENSE). The rest of the GCNStrata tree is unchanged and its other engines are not tested here.

## What the port adds

- gfx1031 support, a variable number of stages and sharded GGUF input
- Wave32 kernels for dense and MXFP4 expert projections during prefill
- a paired GDP recurrence kernel
- six pipeline stages with four of them speculating ahead
- parking of idle conversations in RAM, so that returning to one does not read it again
- [lanes](docs/LANES.md): several conversations at once, each on a different card of the pipeline

## Measured

2026-12-24, the profile in this repository: UD-Q4_K_XL with MTP Q8, six active prefill stages, 138 W per card. One HTTP request at a time on a loaded engine, with nothing cached, temperature 0 and low reasoning effort for prose and coding. Other light work was running on the host.

Long prompts, median of three runs:

| Prompt + answer | Prefill | Decode | Whole request |
| --- | ---: | ---: | ---: |
| 4,103 + 256 tokens | 1,628 tok/s | 70 tok/s | 6.2 s |
| 16,391 + 1,024 tokens | 2,118 tok/s | 72 tok/s | 22.0 s |

Decode depends on how well the draft model predicts the text. "Whole answer" includes the reasoning, which is slower than code. "Code only" is the part after it:

| Task | Runs | Whole answer | Code only |
| --- | ---: | ---: | ---: |
| Small edit, returning a 138-line file | 3 | 100 to 101 tok/s | 103 tok/s |
| Type hints and docstrings for that file | 4 | 87 to 92 tok/s | 95 to 102 tok/s (2 runs) |
| Bug fix in that file | 3 | 77 to 88 tok/s | 101 tok/s (1 run) |
| New module, 2,048 to 3,072 tokens, mostly reasoning | 3 | 78 tok/s | not reached |
| Polish prose, 700 tokens | 2 | 70 to 71 tok/s | |

On 2026-12-23, with four active stages and 129 W, the 16K request reached 1,834 tok/s prefill and took 23.5 s. Returning to a parked 16.7K conversation with a tool result then took 0.32 s to the first data instead of 9.4 s.

Several users at once, 2026-12-29, 400 tokens each, prompts already in the cache: 92 tok/s in total for two, 158 for four and 204 for six (40 to 42 per user). New prompts are read one after another, so they add their full prefill time. See [lanes](docs/LANES.md).

With new prompts of 4,096 tokens and answers of 4,096 tokens, six users finish in 116 s instead of 340 s one after another. For two users it is 91 s instead of 115 s, for four 108 s instead of 229 s. See [Nano performance](docs/NANO-PERFORMANCE.md) and the [known limits](docs/LANES.md#known-limits).

## Build and run

You need a HIP runtime, Clang 21 with AMDGPU support, CMake and `libxxhash`. The adapter needs Python with `regex`.

```sh
CXX=/usr/lib/llvm-21/bin/clang++ cmake -S src/nemo -B build-rx -DNEMO_ARCH=gfx1031 -DNEMO_BUILD_RX_FDOT2=ON
cmake --build build-rx --target strata-nemo -j3

export NEMO_MTP_FILE=/models/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
source configs/nemo-rx6700x6.env
numactl --interleave=0,1 python3 -m serve.nemo \
  --model /models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --engine build-rx/strata-nemo --ctx 200704 --host 127.0.0.1 --port 18087
```

The layer cuts leave little free VRAM, so keep other programs off the cards. The API has no authentication by default. Keep it on localhost. The RAM cache holds up to 16 GiB and is lost on restart.

[RX 6700 notes](docs/NEMO-RX6700.md) explain the switches and how they were tested. [RAM cache notes](docs/NEMO-X99-RAM.md) describe parking. Both record earlier experiments, so their settings can differ from the current profile.
