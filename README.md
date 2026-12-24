# NemoChonk on six Radeon RX 6700

A native HIP engine that runs [Mistral 5 NemoChonk Nano 95B-A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) on six RX 6700 10 GB cards (RDNA2, gfx1031) in a dual-socket X99 machine. It serves one generation at a time over an OpenAI-compatible HTTP API, with speculative decoding and a cache of idle conversations in host RAM.

This is a port of [GCNStrata](https://github.com/0FL01/GCNStrata) at `aaf5fdb8`, which targets the MI50 and is itself a fork of [Strata](https://github.com/Niko1221/Strata). Both are MIT licensed. See [LICENSE](LICENSE). The rest of the GCNStrata tree is unchanged and its other engines are not tested here.

## What the port adds

- gfx1031 support, a variable number of stages and sharded GGUF input
- Wave32 kernels for dense and MXFP4 expert projections during prefill
- a paired GDP recurrence kernel
- six pipeline stages with four of them speculating ahead
- parking of idle conversations in RAM, so that returning to one does not read it again

## Measured

2026-12-23, UD-Q4_K_XL with MTP Q8, one HTTP request on a loaded engine, 129 W per card and four active prefill stages:

| Prompt + answer | Prefill | Decode | Whole request |
| --- | ---: | ---: | ---: |
| 4,096 + 256 tokens | 1,625 tok/s | 66 tok/s | 6.4 s |
| 16,384 + 1,024 tokens | 1,834 tok/s | 70 tok/s | 23.5 s |

Returning to a parked 16.7K conversation with a tool result took 0.32 s to the first data instead of 9.4 s. The profile in this repository allows six active stages. It has no recorded comparison here yet.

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
