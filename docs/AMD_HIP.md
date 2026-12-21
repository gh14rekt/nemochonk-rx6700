# gfx906 HIP build

`STRATA_HIP_GFX906=ON` compiles the CUDA-shaped source graph as HIP through `include/strata/platform/hip_compat/`. The maintained device ISA is wave64 Vega20 / gfx906. CUDA runtime/BLAS names in this graph do not imply an NVIDIA-only path.

## Dependency and toolchain

GGML CPU code, quantization definitions and selected HIP MMQ instances use llama.cpp commit `3cf03257f219afbe7334045ff7c6a06ac68c627d`. CMake fetches it when `STRATA_GGML_DIR` is empty. Reuse a materialized checkout by passing its path and verify its commit.

The existing community gfx906 SDK has HIP `7.14.60850`, AMD clang `23.0.0git` and compiler path `/opt/rocm/core-7.14/lib/llvm/bin/clang++`. Its immutable SDK image is:

```text
mixa3607/rocm-gfx906@sha256:2dfc7673bc16a68ad1b3b72d4e9ec9304f335f8a41c037143e58f1541538b3ae
```

Those paths are specific to that SDK. Do not disguise another GPU architecture with an ISA override.

```sh
cmake -S . -B build-gfx906 \
  -DSTRATA_HIP_GFX906=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_GFX906_QWEN4_HC=ON \
  -DSTRATA_GGML_DIR=/absolute/path/llama.cpp \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-7.14/lib/llvm/bin/clang++ \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-gfx906 --target strata --parallel 2
```

Build `strata-poly` for shared dependency validation. Optional retained probe/test targets are independent of a production build; inspect the actual CMake options rather than importing a historical campaign's cache wholesale.

## Host ISA

The amude Xeon target supports AVX2/FMA/F16C/BMI2, not AVX-512. A build on a newer host must not inherit its `-march=native` features into a deployed artifact. Use the existing portable configuration when cross-building:

```text
-DSTRATA_PORTABLE=ON
-DGGML_AVX_VNNI=OFF
-DGGML_AVX512=OFF
-DGGML_AVX512_VBMI=OFF
-DGGML_AVX512_VNNI=OFF
-DGGML_AVX512_BF16=OFF
-DGGML_AMX_TILE=OFF
-DGGML_AMX_INT8=OFF
-DGGML_AMX_BF16=OFF
```

These are additional CMake arguments. Inspect resolved compile commands when changing host/toolchain; stale cache flags can survive a reconfigure.

## Evidence boundary

Record source/ELF, toolchain/library identity and meaningful build logs. Compile/link without GPU devices verifies source/dependency closure; it does not prove hardware execution or speed. The cleanup's build is intentionally distinct from the untouched e12 production and ready Phase candidate.

Native arithmetic may change reduction order and outputs. Promotion uses the new target's own correctness plus unchanged real AgentOps tasks; historical exact MMQ equality is not required. See [validation](TEST_REQUESTS.md) and [operations](OPERATIONS.md).
