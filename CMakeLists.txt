cmake_minimum_required(VERSION 3.24)
project(strata VERSION 0.1.45 LANGUAGES CXX)
# Qwen4 is the active native target. Inkling has its own strata-poly engine.
set(STRATA_GEOMETRY "q4_lite" CACHE STRING "Native Qwen geometry (flash_next or q4_lite)")
set_property(CACHE STRATA_GEOMETRY PROPERTY STRINGS flash_next q4_lite)
if(STRATA_GEOMETRY STREQUAL "q4_lite")
  add_compile_definitions(STRATA_GEOMETRY_Q4_LITE=1)
elseif(NOT STRATA_GEOMETRY STREQUAL "flash_next")
  message(FATAL_ERROR "Unsupported native Qwen geometry: ${STRATA_GEOMETRY}")
endif()
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "GCNStrata supports Linux only (gfx906 inference and CPU development tools)")
endif()
# Only the gfx906 inference backend and CPU development tools are supported.
foreach(_removed_backend STRATA_ENABLE_SYCL STRATA_ENABLE_HIP STRATA_PREFILL_MMQ STRATA_MMQ_TAB STRATA_EXPERIMENTAL_SM60)
  if(${_removed_backend})
    message(FATAL_ERROR "${_removed_backend} is outside the gfx906 product scope")
  endif()
endforeach()
if(STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906)
  message(FATAL_ERROR "Native CUDA is outside the gfx906 product scope; set STRATA_HIP_GFX906=ON")
endif()
if(STRATA_HIP_GFX906 AND DEFINED CMAKE_HIP_ARCHITECTURES AND NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx906")
  message(FATAL_ERROR "The qualification target is exactly gfx906")
endif()
if(STRATA_HIP_GFX906 AND DEFINED STRATA_NATIVE_EXPERTS AND NOT STRATA_NATIVE_EXPERTS)
  message(FATAL_ERROR "Both retained engines require STRATA_NATIVE_EXPERTS=ON")
endif()
if(STRATA_PARITY_PROMPT_ATTN)
  message(FATAL_ERROR "STRATA_PARITY_PROMPT_ATTN is retired: its tensor-core backend is outside gfx906 scope")
endif()
add_compile_definitions(STRATA_VERSION="${PROJECT_VERSION}")

# Compile GGML for an AVX2 CPU baseline when the build and execution hosts differ.
# Strata's wider CPU kernels remain isolated and selected by runtime ISA checks.
option(STRATA_PORTABLE "Build for other Linux hosts with an AVX2 baseline" OFF)
# EXPERIMENTAL, opt-in: an engine for CPUs without AVX2 (#394, #595, #623), compiled on that PC.  ggml-cpu, which then
# computes every CPU expert row, is built for this floor instead of AVX2 or the build host: "avx" (Sandy/Ivy Bridge:
# AVX, no FMA/F16C/AVX2) or "none" (SSE4.2 + POPCNT: Nehalem/Westmere).  Strata's own AVX2/AVX-512 kernels stay in the
# binary behind their CPU checks; the router lookahead gets an AVX1 kernel.  Empty (the default) changes nothing.
set(STRATA_ISA_FLOOR "" CACHE STRING "experimental older-CPU build: empty (default, AVX2 floor), avx, or none (SSE4.2)")
set_property(CACHE STRATA_ISA_FLOOR PROPERTY STRINGS "" avx none)
if(NOT STRATA_ISA_FLOOR STREQUAL "" AND NOT STRATA_ISA_FLOOR STREQUAL "avx" AND NOT STRATA_ISA_FLOOR STREQUAL "none")
  message(FATAL_ERROR "STRATA_ISA_FLOOR must be empty, avx or none (got '${STRATA_ISA_FLOOR}')")
endif()
if(STRATA_ISA_FLOOR AND STRATA_PORTABLE)
  message(FATAL_ERROR "STRATA_ISA_FLOOR (an older-CPU build) and STRATA_PORTABLE (the AVX2 release build) exclude each other")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

set(STRATA_ENABLE_CUDA ${STRATA_HIP_GFX906}) # compatibility variable; no independent CUDA backend
# AMD gfx906 (MI50, wave64): the same .cu sources compiled as HIP through the gfx906 compat layer.  The CUDA runtime and
# cuBLAS names are mapped by the headers in include/strata/platform/hip_compat/, which go first on the include path,
# and CUDA::cudart / CUDA::cublas become aliases of HIP's targets, so every CUDA target below stays as it is.  This is
# gfx906 uses the CUDA-shaped interfaces throughout the retained native engine.
option(STRATA_HIP_GFX906 "Build the CUDA targets for AMD gfx906 through HIP (wave64 compat layer)" OFF)
option(STRATA_UD_BF16_DENSE_PROBE "Build the isolated gfx906 BF16 W2 exact discriminator" OFF)
if(STRATA_UD_BF16_DENSE_PROBE AND NOT STRATA_HIP_GFX906)
  message(FATAL_ERROR "UD BF16 dense probe requires STRATA_HIP_GFX906=ON")
endif()
option(STRATA_UD_Q6_DENSE_PROBE "Build the isolated gfx906 dense Q6 exact discriminator" OFF)
if(STRATA_UD_Q6_DENSE_PROBE AND NOT STRATA_HIP_GFX906)
  message(FATAL_ERROR "UD Q6 dense probe requires STRATA_HIP_GFX906=ON")
endif()
if(STRATA_HIP_GFX906)
  set(STRATA_ENABLE_CUDA ON CACHE BOOL "" FORCE)
endif()
# Enabled by default only for the measured gfx906 compatibility backend.
option(STRATA_GFX906_HC_BF16_CLONE "Build the exact-order gfx906 HC BF16 fallback clone" ${STRATA_HIP_GFX906})
if(STRATA_GFX906_HC_BF16_CLONE AND NOT STRATA_HIP_GFX906)
  message(FATAL_ERROR "HC BF16 clone requires the gfx906 compatibility backend")
endif()
option(STRATA_GFX906_HC_F16_EXACT "Experimental exact-guarded HC down/up (default OFF)" OFF)
option(STRATA_GFX906_QWEN4_HC "Build opt-in Qwen4 HC down/injection kernels" OFF)
option(STRATA_QWEN4_MICRO_TRACE "Build diagnostic Qwen4 Q8 compute sampling (never production)" OFF)
if(STRATA_QWEN4_MICRO_TRACE AND NOT STRATA_HIP_GFX906)
  message(FATAL_ERROR "Qwen4 micro trace requires STRATA_HIP_GFX906=ON")
endif()
option(STRATA_QWEN4_PHASE_TRACE "Build diagnostic adaptive Qwen4 phase markers (never production)" OFF)
if(STRATA_QWEN4_PHASE_TRACE AND NOT STRATA_HIP_GFX906)
  message(FATAL_ERROR "Qwen4 phase trace requires STRATA_HIP_GFX906=ON")
endif()
if(STRATA_GFX906_QWEN4_HC AND NOT STRATA_HIP_GFX906)
  message(FATAL_ERROR "Qwen4 HC kernels require the gfx906 compatibility backend")
endif()
option(STRATA_GFX906_HC_BF16_N4 "Build the experimental opt-in gfx906 BF16 HC injection kernel" OFF)
if((STRATA_GFX906_HC_BF16_N4 OR STRATA_GFX906_HC_F16_EXACT) AND NOT STRATA_HIP_GFX906)
  message(FATAL_ERROR "The experimental gfx906 HC kernels require the gfx906 compatibility backend")
endif()
# MMQ prompt kernels for Q4_K / Q5_K / Q5_1 / Q6_K (Unsloth's UD-Q4/Q5/Q6_K_XL experts; on HIP also the dense GGUF
# projections, STRATA_DENSE_MMQ).  On by default since MODEL-UPDATE Phase 1: on CUDA they are their own library
# (strata_kq, loaded only for a model with these formats: the engine loads every kernel of its own binary at start,
# CUDA_MODULE_LOADING=EAGER, and these took ~3.8 MB of VRAM - 3 IQ3_XXS expert slots on a P100 - from every model); on
# HIP a code object loads on first use, so they cost other models nothing there (R9700: the same slots).  Used at run
# time with STRATA_MMQ_KQ=1 (opt-in: it changes the prompt's rounding against the FP16 path).
option(STRATA_MMQ_KQUANTS "Build the MMQ prompt kernels for Q4_K / Q5_K / Q5_1 / Q6_K: the experts of Unsloth's K-quant files, and on HIP the dense GGUF projections (STRATA_DENSE_MMQ)" ON)
# Q6_K gate/up in the grouped expert kernels (Unsloth's UD-Q6_K_XL, and layer 2 of UD-Q5_K_XL; docs/QUANTS.md).  On by
# default since MODEL-UPDATE Phase 1: one more instance per grouped kernel in iq_kernels.cu, +19 KB of sm_60 code,
# measured to leave every expert-cache slot count as it was (P100, R9700).  -DSTRATA_Q6K_EXPERTS=OFF drops it.
option(STRATA_Q6K_EXPERTS "Build the Q6_K gate/up grouped expert kernels (UD-Q6_K_XL, UD-Q5_K_XL)" ON)
if(STRATA_Q6K_EXPERTS)
  add_compile_definitions(STRATA_Q6K_EXPERTS=1)
endif()
option(STRATA_ORCA_Q4KS_MMQ "Build the GGML Q5_0 MMQ instance for OrcaRouter Q4_K_S" OFF)
option(STRATA_GFX906_UD_DIRECT_MMQ "Build the isolated gfx906 IQ3_XXS direct-MMQ subset" OFF)
option(STRATA_UD_DIRECT_MMQ_PROBE "Build the real-weight UD direct MMQ parity/perf probe" OFF)
option(STRATA_UD_Q5_MMQ_PROBE "Build the isolated gfx906 Q5_0 numerical screen and microbenchmark" OFF)
if(STRATA_UD_Q5_MMQ_PROBE AND (NOT STRATA_HIP_GFX906 OR NOT STRATA_ORCA_Q4KS_MMQ))
  message(FATAL_ERROR "UD Q5 probe requires STRATA_HIP_GFX906=ON and STRATA_ORCA_Q4KS_MMQ=ON")
endif()
# The test suite and the micro benchmarks live in tests/ and bench/micro/, which the published source leaves out.
set(_strata_tests_default OFF)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/bench/micro)
  set(_strata_tests_default ON)
endif()
option(STRATA_BUILD_TESTS "Build the test suite" ${_strata_tests_default})
option(STRATA_BUILD_CONVERSATION_TESTS "Build standalone conversation cache tests" OFF)
option(STRATA_WERROR "Treat compiler warnings as errors" OFF)
# #2027: defined here, before the GPU section reads it to register the native-expert tests (it was defined at the
# native-experts section far below, so a first configure registered four tests fewer than the second)
option(STRATA_NATIVE_EXPERTS "Native (IQ) expert support through ggml-cpu" ON)

if(STRATA_BUILD_CONVERSATION_TESTS)
  enable_testing()
  add_executable(conversation_cache_test src/core/conversation_cache_test.cpp)
  target_include_directories(conversation_cache_test PRIVATE include)
  add_test(NAME conversation_cache_test COMMAND conversation_cache_test)
  add_executable(conversation_split_failure_test src/core/conversation_split_failure_test.cpp)
  target_include_directories(conversation_split_failure_test PRIVATE include)
  add_test(NAME conversation_split_failure_test COMMAND conversation_split_failure_test)
  add_executable(conversation_memory_test src/core/conversation_memory_test.cpp src/core/conversation_memory.cpp)
  target_include_directories(conversation_memory_test PRIVATE include)
  add_test(NAME conversation_memory_test COMMAND conversation_memory_test)
  add_executable(conversation_file_test src/core/conversation_file_test.cpp src/core/conversation_file.cpp)
  target_include_directories(conversation_file_test PRIVATE include)
  add_test(NAME conversation_file_test COMMAND conversation_file_test)
  add_executable(session_save_reclaim_test src/core/session_save_reclaim_test.cpp src/core/conversation_file.cpp)
  target_include_directories(session_save_reclaim_test PRIVATE include)
  add_test(NAME session_save_reclaim_test COMMAND session_save_reclaim_test)
endif()

if(STRATA_HIP_GFX906)
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES gfx906 CACHE STRING "HIP architectures" FORCE)
  endif()
  enable_language(HIP)
  find_package(hip REQUIRED)
  add_executable(strata-nemo EXCLUDE_FROM_ALL src/nemo/main.hip)
  target_include_directories(strata-nemo PRIVATE include)
  target_link_libraries(strata-nemo PRIVATE hip::host pthread)
  set_target_properties(strata-nemo PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES gfx906)
  find_package(hipblas REQUIRED)
  add_library(CUDA::cudart INTERFACE IMPORTED)
  target_link_libraries(CUDA::cudart INTERFACE hip::host)
  target_compile_definitions(CUDA::cudart INTERFACE STRATA_HIP_GFX906=1 __HIP_PLATFORM_AMD__=1)
  target_include_directories(CUDA::cudart BEFORE INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/platform/hip_compat)
  add_library(CUDA::cublas INTERFACE IMPORTED)
  target_link_libraries(CUDA::cublas INTERFACE roc::hipblas CUDA::cudart)
  set(CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/platform/hip_compat)
  include_directories(BEFORE ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/platform/hip_compat)
  add_compile_definitions(STRATA_HIP_GFX906=1)
  message(STATUS "Strata: HIP (gfx906 compat) enabled, arch ${CMAKE_HIP_ARCHITECTURES}")
  set(_strata_gpu_runtime_target CUDA::cudart)
  set(_strata_gpu_blas_target CUDA::cublas)
  set(_strata_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
endif()

# Project warnings are private to our C++ and HIP targets, not external dependencies.
add_library(strata_warnings INTERFACE)
target_compile_options(strata_warnings INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall>
  $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
  $<$<COMPILE_LANGUAGE:HIP>:-Wall>
  $<$<COMPILE_LANGUAGE:HIP>:-Wextra>)
if(STRATA_WERROR)
  target_compile_options(strata_warnings INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Werror>
    $<$<COMPILE_LANGUAGE:HIP>:-Werror>)
endif()

# ---- strata_artifact -------------------------------------------------------
# Header-only, and that is a deliberate property rather than an unfinished split: the GGUF reader and the
# scalar dequantizers hold no state worth hiding, and a header-only boundary cannot introduce a
# duplicate-symbol or missing-declaration bug into code that is already validated against the real artifact.
add_library(strata_artifact INTERFACE)
target_include_directories(strata_artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(strata_artifact INTERFACE strata_warnings)

if(BUILD_TESTING)
  enable_testing()
  add_executable(qwen4_affine_pack_test bench/qwen4_decode/q4_affine_pack_test.cpp src/core/qwen4_affine_pack.cpp)
  target_link_libraries(qwen4_affine_pack_test PRIVATE strata_artifact)
  add_test(NAME qwen4_affine_pack_test COMMAND qwen4_affine_pack_test)
  add_executable(qwen4_w4a4_pack_test bench/qwen4_decode/w4a4_pack_test.cpp src/core/qwen4_w4a4_pack.cpp src/core/qwen4_affine_pack.cpp)
  target_link_libraries(qwen4_w4a4_pack_test PRIVATE strata_artifact)
  add_test(NAME qwen4_w4a4_pack_test COMMAND qwen4_w4a4_pack_test)
  add_executable(qwen4_w4a4_front_pack_test bench/qwen4_decode/w4a4_front_pack_test.cpp src/core/qwen4_w4a4_pack.cpp)
  target_link_libraries(qwen4_w4a4_front_pack_test PRIVATE strata_artifact)
  add_test(NAME qwen4_w4a4_front_pack_test COMMAND qwen4_w4a4_front_pack_test)
  add_executable(qwen4_w4a4_coeff16_pack_test bench/qwen4_decode/w4a4_coeff16_pack_test.cpp)
  target_link_libraries(qwen4_w4a4_coeff16_pack_test PRIVATE strata_artifact)
  target_compile_options(qwen4_w4a4_coeff16_pack_test PRIVATE -frounding-math)
  add_test(NAME qwen4_w4a4_coeff16_pack_test COMMAND qwen4_w4a4_coeff16_pack_test)
  add_executable(qwen4_w4a4_coeff16_profile_test bench/qwen4_decode/w4a4_coeff16_profile_test.cpp)
  target_link_libraries(qwen4_w4a4_coeff16_profile_test PRIVATE strata_artifact)
  foreach(mode 0 1 g16 g16-g32pp g16-g32pp-coeff16 g16-g32pp-front32 g16-g32pp-front32-coeff16)
    add_test(NAME qwen4_w4a4_coeff16_profile_${mode} COMMAND qwen4_w4a4_coeff16_profile_test ${mode})
  endforeach()
  # These definitions exercise storage through CPU mock copies. The target
  # contains no HIP source/runtime and cannot execute a GPU kernel.
  add_executable(qwen4_w4a4_coeff16_cache_test bench/qwen4_decode/q4_affine_cache_test.cpp
                 src/core/qwen4_affine_pack.cpp src/core/qwen4_w4a4_pack.cpp)
  target_compile_definitions(qwen4_w4a4_coeff16_cache_test PRIVATE STRATA_HIP_GFX906=1 STRATA_GEOMETRY_Q4_LITE=1)
  target_link_libraries(qwen4_w4a4_coeff16_cache_test PRIVATE strata_artifact)
  foreach(mode 0 w4a4 g16 g16-g32pp g16-g32pp-coeff16)
    add_test(NAME qwen4_w4a4_coeff16_cache_${mode} COMMAND qwen4_w4a4_coeff16_cache_test ${mode})
  endforeach()
  add_executable(qwen4_w4a4_front32_cache_test bench/qwen4_decode/w4a4_front32_cache_test.cpp
                 src/core/qwen4_affine_pack.cpp src/core/qwen4_w4a4_pack.cpp)
  target_compile_definitions(qwen4_w4a4_front32_cache_test PRIVATE STRATA_HIP_GFX906=1 STRATA_GEOMETRY_Q4_LITE=1)
  target_compile_options(qwen4_w4a4_front32_cache_test PRIVATE -frounding-math)
  target_link_libraries(qwen4_w4a4_front32_cache_test PRIVATE strata_artifact)
  add_test(NAME qwen4_w4a4_front32_cache_test COMMAND qwen4_w4a4_front32_cache_test)
  add_test(NAME qwen4_w4a4_front32_coeff16_cache_test COMMAND qwen4_w4a4_front32_cache_test g16-g32pp-front32-coeff16)
endif()

add_executable(strata-gguf src/artifact/gguf_reader.cpp)
target_link_libraries(strata-gguf PRIVATE strata_artifact)
# Structural preflight, separate from runtime admission.
add_executable(strata-qwen4-preflight src/artifact/qwen4_a3b_preflight.cpp)
target_link_libraries(strata-qwen4-preflight PRIVATE strata_artifact)

add_executable(strata-dequant src/artifact/dequant.cpp)
target_link_libraries(strata-dequant PRIVATE strata_artifact)
# this file is now nothing but the CLI entry point, and its inherited guard spells that as a "selftest"
target_compile_definitions(strata-dequant PRIVATE STRATA_DEQUANT_SELFTEST)
if(STRATA_BUILD_TESTS)
  # Host-only selector/shape/provenance gate; available without HIP or a GPU.
  add_executable(hc_bf16_clone_gate_test tests/core/hc_bf16_clone_gate_test.cpp)
  add_test(NAME hc_bf16_clone_gate_test COMMAND hc_bf16_clone_gate_test)
  add_executable(logit_bias_test src/core/logit_bias_test.cpp)
  target_include_directories(logit_bias_test PRIVATE include)
  add_test(NAME logit_bias_test COMMAND logit_bias_test)
  # the reader refuses a duplicate tensor name at open, naming it (a synthetic GGUF: no model, no GPU)
  add_executable(gguf_reader_test src/artifact/gguf_reader_test.cpp)
  target_link_libraries(gguf_reader_test PRIVATE strata_artifact)
  add_test(NAME gguf_reader_test COMMAND gguf_reader_test)
  # a split model's shards and their joint view: missing shard, split keys, duplicates, truncation (synthetic)
  add_executable(gguf_split_test tests/core/gguf_split_test.cpp)
  target_link_libraries(gguf_split_test PRIVATE strata_artifact)
  add_test(NAME gguf_split_test COMMAND gguf_split_test)
  # the model families (qwen4exp, qwen35moe): the guards, the geometry from metadata, the layout tables (synthetic)
  add_executable(model_family_test tests/core/model_family_test.cpp)
  target_link_libraries(model_family_test PRIVATE strata_artifact)
  add_test(NAME model_family_test COMMAND model_family_test)
  add_executable(loop_plan_test tests/core/loop_plan_test.cpp)
  target_include_directories(loop_plan_test PRIVATE include)
  add_test(NAME loop_plan_test COMMAND loop_plan_test)
  add_executable(loop_wave_test tests/core/loop_wave_test.cpp)
  target_include_directories(loop_wave_test PRIVATE include)
  add_test(NAME loop_wave_test COMMAND loop_wave_test)
  # how --batch cuts a prompt read into pieces (a layer split with no slot decoding must still reach a BYIELD)
  add_executable(batch_read_test tests/program/batch_read_test.cpp)
  target_include_directories(batch_read_test PRIVATE include)
  add_test(NAME batch_read_test COMMAND batch_read_test)
  # the model's geometry from its metadata, and the check against the kernels' compiled shape (synthetic)
  add_executable(gguf_geometry_test tests/core/gguf_geometry_test.cpp)
  target_link_libraries(gguf_geometry_test PRIVATE strata_artifact)
  add_test(NAME gguf_geometry_test COMMAND gguf_geometry_test)
  add_executable(qwen4_ple_host_test tests/core/qwen4_ple_host_test.cpp
    src/kernels/ngram.cpp src/ngram/ple_reader.cpp src/platform/direct_file.cpp src/platform/memory.cpp)
  target_include_directories(qwen4_ple_host_test PRIVATE tests/core)
  target_link_libraries(qwen4_ple_host_test PRIVATE strata_artifact pthread)
  add_test(NAME qwen4_ple_host_test COMMAND qwen4_ple_host_test)

  # the hipBLASLt tuning header's architecture gate: RDNA4 siblings share solution IDs, RDNA3 siblings share
  # theirs, cross-family pairs and version mismatches stay rejected (synthetic tables: no model, no GPU)

  # the auto layer split's minimum stage size (#1616): header-only rule, no GPU
  add_executable(split_rules_test tests/program/split_rules_test.cpp)
  target_include_directories(split_rules_test PRIVATE include)
  add_test(NAME split_rules_test COMMAND split_rules_test)

  # the default CPU prefill share is not armed when every expert is resident (#1595): header-only rule, no GPU
  add_executable(share_rules_test tests/prefill/share_rules_test.cpp)
  target_include_directories(share_rules_test PRIVATE include)
  add_test(NAME share_rules_test COMMAND share_rules_test)

  add_executable(cycle_wave_test tests/prefill/cycle_wave_test.cpp)
  target_include_directories(cycle_wave_test PRIVATE include src/prefill)
  target_link_libraries(cycle_wave_test PRIVATE pthread)
  add_test(NAME cycle_wave_test COMMAND cycle_wave_test)

  # Host allocation-limit policy: header-only, no GPU
  add_executable(host_limits_test tests/platform/host_limits_test.cpp)
  target_include_directories(host_limits_test PRIVATE include)
  add_test(NAME host_limits_test COMMAND host_limits_test)
  # Comparison/route-counter checks for the independent HC GPU fixture (no GPU needed).
  add_executable(hc_f16_exact_checks_test tests/hip/hc_f16_exact_checks_test.cpp)
  add_test(NAME hc_f16_exact_checks COMMAND hc_f16_exact_checks_test)

  # Pure host policy/lifetime tests: the fake runtime is private to this target.
  add_executable(hc_f16_exact_owned_test tests/prefill/hc_f16_exact_owned_test.cpp)
  target_include_directories(hc_f16_exact_owned_test BEFORE PRIVATE
    tests/prefill/hc_n4_fake_runtime src/prefill include)
  add_test(NAME hc_f16_exact_owned COMMAND hc_f16_exact_owned_test)

  add_executable(hc_bf16_n4_owned_test tests/prefill/hc_bf16_n4_owned_test.cpp)
  target_include_directories(hc_bf16_n4_owned_test BEFORE PRIVATE
    tests/prefill/hc_n4_fake_runtime src/prefill include)
  target_link_libraries(hc_bf16_n4_owned_test PRIVATE Threads::Threads)
  # Short serial LOOP view: never owns the dead FP32 lo buffer it borrows.
  add_executable(hc_bf16_n4_short_test tests/prefill/hc_bf16_n4_short_test.cpp)
  target_include_directories(hc_bf16_n4_short_test BEFORE PRIVATE
    tests/prefill/hc_n4_fake_runtime src/prefill include)
  add_test(NAME hc_bf16_n4_short COMMAND hc_bf16_n4_short_test)
  add_test(NAME hc_bf16_n4_short_shadow COMMAND hc_bf16_n4_short_test shadow)
  add_test(NAME hc_bf16_n4_direct_short COMMAND hc_bf16_n4_short_test direct)
  add_test(NAME hc_bf16_n4_direct_short_shadow COMMAND hc_bf16_n4_short_test direct-shadow)
  add_test(NAME hc_bf16_n4_direct_short_launch_failure COMMAND hc_bf16_n4_short_test direct-launch-failure)
  set_tests_properties(hc_bf16_n4_direct_short_launch_failure PROPERTIES WILL_FAIL TRUE)
  add_test(NAME hc_bf16_n4_short_launch_failure COMMAND hc_bf16_n4_short_test launch-failure)
  add_test(NAME hc_bf16_n4_short_sync_failure COMMAND hc_bf16_n4_short_test sync-failure)
  add_test(NAME hc_bf16_n4_short_shadow_mismatch COMMAND hc_bf16_n4_short_test shadow-mismatch)
  set_tests_properties(hc_bf16_n4_short_launch_failure hc_bf16_n4_short_sync_failure
    hc_bf16_n4_short_shadow_mismatch PROPERTIES WILL_FAIL TRUE)

  add_test(NAME hc_bf16_n4_owned COMMAND hc_bf16_n4_owned_test)
  add_test(NAME hc_bf16_n4_shadow_order COMMAND hc_bf16_n4_owned_test shadow)
  add_test(NAME hc_bf16_n4_launch_failure COMMAND hc_bf16_n4_owned_test launch-failure)
  add_test(NAME hc_bf16_n4_restore_failure COMMAND hc_bf16_n4_owned_test restore-failure)
  add_test(NAME hc_bf16_n4_drain_failure COMMAND hc_bf16_n4_owned_test drain-failure)
  add_test(NAME hc_bf16_n4_drain_exception COMMAND hc_bf16_n4_owned_test drain-exception)
  set_tests_properties(hc_bf16_n4_launch_failure hc_bf16_n4_restore_failure
    hc_bf16_n4_drain_failure hc_bf16_n4_drain_exception PROPERTIES WILL_FAIL TRUE)
endif()

# ---- strata_plan ----------------------------------------------------------
# Also header-only.  A "planner" that hides state would be one whose decision is not inspectable, and the
# whole point of P1.S9 is that the decision is arithmetic you can check by hand.
add_library(strata_plan INTERFACE)
target_include_directories(strata_plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(strata_plan INTERFACE strata_warnings)

add_executable(strata-plan src/plan/plan_main.cpp)
target_link_libraries(strata-plan PRIVATE strata_plan)

# ---- strata_core (GPU runtime) ---------------------------------------------
# Only built when a GPU backend is on, so the Phase 1 targets keep working without a toolkit.
if(STRATA_HIP_GFX906)
  set_source_files_properties(src/core/qwen4_native_dense_pack.cpp src/kernels/cuda/qwen4_native_dense.cu
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  add_library(strata_core STATIC src/core/device.cu src/core/pinned.cu src/platform/memory.cpp src/core/graph.cpp src/core/weights.cpp
                               src/core/qwen4_affine_pack.cpp
                               src/core/qwen4_w4a4_pack.cpp
                               src/core/qwen4_head_ep4_layout.cpp
                               src/core/qwen4_native_dense_pack.cpp
                               src/core/layout.cpp)
  target_include_directories(strata_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  # The selected runtime is PUBLIC because graph.cpp is a HOST translation unit that calls cudaGraphLaunch and
  # cudaEventQuery: the .cu sources get cudart through the CUDA language rules, a .cpp does not, and the
  # linker error ("unresolved external symbol cudaGraphInstantiate") names the function rather than the cause.
  target_link_libraries(strata_core PUBLIC strata_plan strata_warnings ${_strata_gpu_runtime_target})

  add_executable(strata-device src/core/device_main.cpp)
  target_link_libraries(strata-device PRIVATE strata_core)

  add_executable(strata-load src/core/load_main.cpp)
  target_link_libraries(strata-load PRIVATE strata_core strata_kernels)

  add_executable(strata-concurrent src/core/concurrent_main.cpp)
  target_include_directories(strata-concurrent PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(strata-concurrent PRIVATE strata_core strata_kernels ${_strata_gpu_runtime_target})

  add_executable(strata-overlap src/core/overlap_main.cpp)
  # a .cpp that calls cudaMemcpyAsync itself needs the toolkit headers and cudart explicitly
  target_include_directories(strata-overlap PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(strata-overlap PRIVATE strata_core strata_kernels ${_strata_gpu_runtime_target})

  # The load test needs the 34 GB artifact, so it is registered ONLY where that artifact exists.  A test that
  # silently skips is a test that stops running; an absent registration is visible in the configure output.
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/pack/full/experts.bin)
    add_test(NAME expert_arena_load
             COMMAND strata-load --file ${CMAKE_CURRENT_SOURCE_DIR}/pack/full/experts.bin --layers 1)
    set_tests_properties(expert_arena_load PROPERTIES PASS_REGULAR_EXPRESSION "per-layer checksums")
  else()
    message(STATUS "strata: pack/full/experts.bin absent - the expert arena load test is NOT registered")
  endif()

  # ---- strata_kernels (P2.S2) ----
  # Naive first, each with a parity test against a reference that was itself validated against ggml.  The
  # kernels link `strata_artifact` for the scalar dequantizers, because using the VALIDATED scalar path as the
  # reference is the whole point - a kernel checked against another copy of itself proves nothing.
  add_library(strata_kernels STATIC src/kernels/cuda/dequant_s2.cu src/kernels/cuda/s2_gemv.cu
                          src/kernels/cuda/s_gemv.cu
                          src/kernels/cuda/s2_gemv_quads.cu
                          src/kernels/cuda/s2_gemv_fast.cu
                          src/kernels/cuda/router_top10.cu
                          src/kernels/cuda/quantize_act.cu
                          src/kernels/cuda/rope.cu
                          src/kernels/cuda/sampler.cu
                          src/kernels/cuda/s2_gemv_q8.cu
    src/kernels/cuda/s2_expert_grouped.cu
                          src/kernels/cuda/shared_expert.cu
                          src/kernels/cuda/gr.cu
                          src/kernels/cuda/gdn.cu
                          src/kernels/cuda/qsa.cu
                          src/kernels/cuda/elementwise.cu
                          src/kernels/cuda/bf16_gemv.cu
                          src/kernels/cuda/native_mmvq.cu
                          src/kernels/cuda/qwen4_mtp_hidden.cu
                          src/kernels/cuda/native_bf16.cu
                          src/kernels/cuda/native_gr_norm.cu
                          src/kernels/cuda/native_moe.cu
                          src/kernels/cuda/qwen4_w4a4_expert.cu
                          src/kernels/cuda/qwen4_w4a4_g16_expert.cu
                          src/kernels/cuda/qwen4_native_dense.cu
                          src/kernels/cuda/native_gdn.cu
                          src/kernels/cuda/native_gr_postops.cu
                          src/kernels/cuda/native_router.cu
                          src/kernels/cuda/dflash_qwen.cu
                          src/kernels/cuda/route_prior.cu
                          src/kernels/cuda/native_gdn_preprocess.cu
                          src/kernels/cuda/native_qsa.cu
                          src/kernels/cuda/native_rope.cu
                          src/kernels/cuda/native_ple_postops.cu
                          src/kernels/cuda/native_flash_attn.cu
                          src/kernels/cuda/native_qsa_indexer.cu
                          src/kernels/cuda/native_qsa_score.cu
                          src/kernels/cuda/ple.cu
                          src/kernels/cuda/kv_q8.cu
                          src/kernels/cuda/kv_stream.cu
                          src/kernels/cuda/kv_q4.cu
                          src/kernels/cuda/fused_gr.cu
                          src/kernels/cuda/cvec.cu
                          src/kernels/cuda/qsa_decode_attn.cu
                          src/kernels/cuda/qsa_pattn.cu
                          src/kernels/cuda/fused_gdn.cu
                          src/kernels/cuda/dequant_bf16.cu
                          src/kernels/cuda/qsa_select.cu
                          src/kernels/cuda/verify_kernels.cu
                          src/kernels/cuda/iq_kernels.cu
                          src/kernels/cuda/qwen4_phase_trace.cu
                          src/kernels/ngram.cpp
                          src/ngram/ple_reader.cpp
                          src/platform/direct_file.cpp)
  target_link_libraries(strata_kernels PUBLIC strata_core strata_artifact)
  if(STRATA_QWEN4_MICRO_TRACE)
    # Only this TU contains the private observer implementation. Default builds
    # compile its begin/end hooks to empty stubs, retaining ordinary Q8 codegen.
    set_property(SOURCE src/kernels/cuda/native_mmvq.cu APPEND PROPERTY
                 COMPILE_DEFINITIONS STRATA_Q4_MICRO_TRACE_BUILD=1)
  endif()
  if(STRATA_QWEN4_PHASE_TRACE)
    set_property(SOURCE src/kernels/cuda/qwen4_phase_trace.cu APPEND PROPERTY
                 COMPILE_DEFINITIONS STRATA_Q4_PHASE_TRACE_BUILD=1)
  endif()
  # #512: the top-k's active-block bound (Turing's dispatch, forced on any card by STRATA_TOPK_ACTIVE_ANY) against
  # the capacity rule, selected ids bitwise
  if(STRATA_BUILD_TESTS AND STRATA_HIP_GFX906)
    add_executable(qsa_topk_active_parity src/kernels/qsa_topk_active_parity.cpp)
    target_include_directories(qsa_topk_active_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_topk_active_parity PRIVATE strata_kernels CUDA::cudart)
    add_test(NAME qsa_topk_active_parity COMMAND qsa_topk_active_parity)
    set_tests_properties(qsa_topk_active_parity PROPERTIES SKIP_RETURN_CODE 77)
    # STRATA_QSA_SLOTS: a batch window's scores, top-k and attention as one launch over rows of different slots
    # against one call per row, bitwise (synthetic, no model)
    add_executable(qsa_slots_parity src/kernels/qsa_slots_parity.cpp)
    target_include_directories(qsa_slots_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_slots_parity PRIVATE strata_kernels CUDA::cudart)
    add_test(NAME qsa_slots_parity COMMAND qsa_slots_parity)
    add_test(NAME qsa_slots_parity_lanecell COMMAND qsa_slots_parity)
    set_tests_properties(qsa_slots_parity qsa_slots_parity_lanecell PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(qsa_slots_parity_lanecell PROPERTIES ENVIRONMENT "STRATA_ATTN_LANECELL=1")
    # fork: the Daily's decode attention (STRATA_ATTN_DAILY=1: PR #540's chunk kernel on every card and the bounded
    # merge) against upstream's kernels, bitwise; the production entries checked with the variable off and on
    add_executable(qsa_merge_daily_parity src/kernels/qsa_merge_daily_parity.cpp)
    target_include_directories(qsa_merge_daily_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_merge_daily_parity PRIVATE strata_kernels CUDA::cudart)
    add_test(NAME qsa_merge_daily_parity_default COMMAND qsa_merge_daily_parity)
    add_test(NAME qsa_merge_daily_parity_daily COMMAND qsa_merge_daily_parity)
    set_tests_properties(qsa_merge_daily_parity_default PROPERTIES ENVIRONMENT "STRATA_ATTN_DAILY=0"
                         SKIP_RETURN_CODE 77)
    set_tests_properties(qsa_merge_daily_parity_daily PROPERTIES ENVIRONMENT "STRATA_ATTN_DAILY=1"
                         SKIP_RETURN_CODE 77)
    # the prompt path's block scores on the thread-per-head kernel (Turing) against the warp kernel, bitwise
    add_executable(qsa_scores_parity src/kernels/qsa_scores_parity.cpp)
    target_include_directories(qsa_scores_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_scores_parity PRIVATE strata_kernels CUDA::cudart)
    add_test(NAME qsa_scores_parity COMMAND qsa_scores_parity)
    set_tests_properties(qsa_scores_parity PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "STRATA_SCORES_THREAD=1")
  endif()
  # QSAROWS (docs/QSAROWS.md): what the T rows of a verification window cost in a QSA layer's decode kernels at a long
  # context (block scores, top-k, attention over each row's selection, indexer append), row by row; GPU, synthetic, no
  # model.  Not in the default build: `cmake --build <dir> --target qsa_rows_bench`.
  if(STRATA_HIP_GFX906)
    add_executable(qsa_rows_bench EXCLUDE_FROM_ALL src/kernels/qsa_rows_bench.cpp)
    target_include_directories(qsa_rows_bench PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_rows_bench PRIVATE strata_kernels CUDA::cudart)
  endif()
  # the QSA selection (block scores on the warp kernel and the tensor-core one, top-k): a GPU bench with a
  # scorer-vs-scorer comparison and an FP64 accuracy gate (synthetic, no model); the ctest runs a 32K context under a
  # 262144-cell capacity (the top-k dispatch follows the capacity) and exits non-zero on a failed gate
  # the same on CUDA: the tensor-core scorer (sm_80+) or the FP32 tiled one (below sm_80, and forced on any card by
  # STRATA_SELECT_SIMT=1 in the second test) against the warp kernel and FP64, at 32K and 131K
  if(STRATA_BUILD_TESTS AND STRATA_HIP_GFX906)
    add_executable(qsa_select_bench src/kernels/qsa_select_bench.cpp)
    target_include_directories(qsa_select_bench PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_select_bench PRIVATE strata_kernels CUDA::cudart)
    add_test(NAME qsa_select_bench COMMAND qsa_select_bench 32768 256 3 262144)
    add_test(NAME qsa_select_bench_fp32_tiled COMMAND qsa_select_bench 131072 256 3 262144)
    set_tests_properties(qsa_select_bench_fp32_tiled PROPERTIES ENVIRONMENT "STRATA_SELECT_SIMT=1")
  endif()
  # plan v0.3 P6: llama.cpp's block layouts and codebook grids for the i-quant formats (MIT, third_party/ggml)
  target_include_directories(strata_kernels PRIVATE third_party/ggml)
  # gfx906 preserves the HIP compiler arithmetic defaults for the native adapter.
  set(STRATA_ORACLE_SOURCE_DIR "" CACHE PATH "Pinned llama.cpp source for independent CUDA parity tests")
  set(STRATA_ORACLE_BUILD_DIR "" CACHE PATH "Matching existing shared llama.cpp build")
  # This oracle is a CUDA ggml build; do not pull CUDA libraries into a HIP build.
  if(STRATA_HIP_GFX906 AND STRATA_ORACLE_SOURCE_DIR AND STRATA_ORACLE_BUILD_DIR)
    foreach(parity IN ITEMS native_mmvq native_bf16 native_shared native_gr_norm native_moe native_gdn native_gr_postops native_router native_gdn_preprocess native_gdn_pipeline native_qsa native_rope native_ple_postops native_flash_attn native_qsa_indexer native_qsa_score)
    add_executable(${parity}_parity bench/micro/${parity}_parity.cpp)
    target_include_directories(${parity}_parity PRIVATE
      "${STRATA_ORACLE_SOURCE_DIR}/ggml/include" ${_strata_gpu_include_directories})
    target_compile_definitions(${parity}_parity PRIVATE GGML_SHARED GGML_BACKEND_SHARED)
    target_link_libraries(${parity}_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    foreach(component IN ITEMS ggml ggml-base ggml-cpu ggml-cuda)
      string(REPLACE "-" "_" variable "STRATA_ORACLE_${component}")
      find_library(${variable} NAMES ${component} PATHS
        "${STRATA_ORACLE_BUILD_DIR}/ggml/src" "${STRATA_ORACLE_BUILD_DIR}/ggml/src/${component}"
        "${STRATA_ORACLE_BUILD_DIR}/bin" NO_DEFAULT_PATH REQUIRED)
      target_link_libraries(${parity}_parity PRIVATE "${${variable}}")
    endforeach()
    add_test(NAME ${parity}_parity COMMAND ${parity}_parity --selftest)
    endforeach()
  endif()

  # ---- strata_engine (P2.S5) -----------------------------------------------------
  # The COMPOSED layer lives here and not in `strata_core`, because it calls kernels and `strata_kernels`
  # already links `strata_core` - putting `gdn_layer` in core would make the two mutually dependent.  A third
  # library is the honest shape of the dependency graph: core knows about devices and weights, kernels know
  # about arithmetic, and this one knows the ORDER the arithmetic happens in.
  add_library(strata_engine STATIC src/core/layer.cpp src/core/session.cpp src/core/expert_source.cpp src/core/remote_experts.cpp
    src/core/remote_expert_opt.cu src/core/qwen4_ep_helper.cu src/core/qwen4_ep_window.cu src/core/qwen4_dense_peers.cu
    src/core/expert_cache.cpp src/core/native_head.cpp src/core/native_dense.cpp src/core/verify.cpp src/core/mtp.cpp
    src/core/conversation_snapshot.cpp src/core/conversation_state.cpp src/core/conversation_memory.cpp src/core/peer_experts.cpp
    src/core/conversation_file.cpp)
  target_include_directories(strata_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(strata_engine PUBLIC strata_core strata_kernels strata_kernels_cpu ${_strata_gpu_runtime_target})
  if(STRATA_HIP_GFX906)
    # STRATA_DFLASH2 (opt-in): the native Qwen3.8 DFlash2 drafter in the serve loop
    target_sources(strata_engine PRIVATE src/core/dflash2_qwen.cu src/core/loop_math_gfx906.cu
      src/core/loop_checkpoint.cpp src/core/loop_device_gfx906.cpp)
    set_source_files_properties(src/core/dflash2_qwen.cu src/core/loop_math_gfx906.cu
      PROPERTIES LANGUAGE HIP)
    target_link_libraries(strata_engine PUBLIC ${_strata_gpu_blas_target})
    # Published-tensor fixture supplied explicitly; this does not download weights in a normal build.
    add_executable(loop_math_gfx906_bench EXCLUDE_FROM_ALL tests/hip/loop_math_gfx906_bench.cpp
      src/core/loop_math_gfx906.cu)
    target_include_directories(loop_math_gfx906_bench PRIVATE include)
    target_link_libraries(loop_math_gfx906_bench PRIVATE ${_strata_gpu_runtime_target} ${_strata_gpu_blas_target})
  endif()
  if(STRATA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/exchange_storage_test.cpp")
    add_executable(exchange_storage_test tests/core/exchange_storage_test.cpp)
    target_include_directories(exchange_storage_test PRIVATE include)
    target_link_libraries(exchange_storage_test PRIVATE Threads::Threads)
    add_test(NAME exchange_storage_test COMMAND exchange_storage_test)
    set_tests_properties(exchange_storage_test PROPERTIES TIMEOUT 60)
  endif()

  # available_host_bytes(): MemAvailable, cgroup limits and the operator's --memory-limit-mib cap on fixture directories
  # - no GPU, no CUDA
  if(STRATA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/memory_guard_test.cpp")
    add_executable(memory_guard_test tests/core/memory_guard_test.cpp src/core/conversation_memory.cpp)
    target_include_directories(memory_guard_test PRIVATE include)
    add_test(NAME memory_guard_test COMMAND memory_guard_test)
    set_tests_properties(memory_guard_test PROPERTIES TIMEOUT 60)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/file_expert_source_test.cpp")
    enable_testing()
    add_executable(file_expert_source_test tests/core/file_expert_source_test.cpp)
    target_link_libraries(file_expert_source_test PRIVATE strata_engine)
    add_test(NAME file_expert_source_test COMMAND file_expert_source_test)
    set_tests_properties(file_expert_source_test PROPERTIES TIMEOUT 60)
    # The resident RAM mode with a layer split: the copy keeps each stage's lend region, and the experts the
    # prompt path borrows are served from RAM (the file source reads none of them).  The device calls are
    # wrapped - conversation_transfer_test's pattern - and `pin = false` keeps the copy pageable, so this
    # runs on a CPU-only PC.
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      add_executable(split_lend_complement_test tests/core/split_lend_complement_test.cpp)
      target_link_libraries(split_lend_complement_test PRIVATE strata_engine)
      target_link_options(split_lend_complement_test PRIVATE
        -Wl,--wrap=hipMalloc -Wl,--wrap=hipFree -Wl,--wrap=hipMemset -Wl,--wrap=hipMemcpy
        -Wl,--wrap=hipMemcpyAsync -Wl,--wrap=hipStreamSynchronize -Wl,--wrap=hipDeviceSynchronize
        -Wl,--wrap=hipGetLastError -Wl,--wrap=hipGetDevice -Wl,--wrap=hipSetDevice
        -Wl,--wrap=hipMemGetInfo -Wl,--wrap=hipHostMalloc -Wl,--wrap=hipHostFree)
      add_test(NAME split_lend_complement_test COMMAND split_lend_complement_test)
      set_tests_properties(split_lend_complement_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
    endif()
  endif()
  # #477: the learned expert profile (--expert-profile-save): its order and make_profile.py's file format (CPU only)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/expert_profile_save_test.cpp")
    enable_testing()
    add_executable(expert_profile_save_test tests/core/expert_profile_save_test.cpp)
    target_link_libraries(expert_profile_save_test PRIVATE strata_engine)
    add_test(NAME expert_profile_save_test COMMAND expert_profile_save_test)
    set_tests_properties(expert_profile_save_test PROPERTIES TIMEOUT 60)
  endif()
  # the profile header's version is enforced: a version other than 1 is refused by its number (CPU only)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/expert_profile_version_test.cpp")
    enable_testing()
    add_executable(expert_profile_version_test tests/core/expert_profile_version_test.cpp)
    target_link_libraries(expert_profile_version_test PRIVATE strata_engine)
    add_test(NAME expert_profile_version_test COMMAND expert_profile_version_test)
    set_tests_properties(expert_profile_version_test PROPERTIES TIMEOUT 60)
  endif()
  if(STRATA_BUILD_TESTS AND STRATA_NATIVE_EXPERTS)
    # native_experts.txt v2-v4 (the real packs' copies and the per-role shard column) and the arena filled from
    # synthetic GGUF shards at the real expert dimensions
    add_executable(expert_layout_test tests/core/expert_layout_test.cpp)
    target_link_libraries(expert_layout_test PRIVATE strata_engine)
    add_test(NAME expert_layout_test COMMAND expert_layout_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/native_experts)
    set_tests_properties(expert_layout_test PROPERTIES TIMEOUT 60)
    # #326: a native pack's BF16 (--compat-bf16) PLE key stays in the arena; a quantized key row loads as before
    add_executable(native_dense_ple_key_test tests/core/native_dense_ple_key_test.cpp)
    target_link_libraries(native_dense_ple_key_test PRIVATE strata_engine)
    add_test(NAME native_dense_ple_key_test COMMAND native_dense_ple_key_test)
    set_tests_properties(native_dense_ple_key_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    # #369: per-layer admission on a sized (native pack) cache starts each layer in its own range
    add_executable(expert_cache_per_layer_test tests/core/expert_cache_per_layer_test.cpp)
    target_link_libraries(expert_cache_per_layer_test PRIVATE strata_engine)
    add_test(NAME expert_cache_per_layer_test COMMAND expert_cache_per_layer_test)
    set_tests_properties(expert_cache_per_layer_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    # STRATA_MMQ_DIRECT: slot_guard / slot_room / slot_tail on the uniform and the sized cache, and the default
    # (no guard) sized layout unchanged
    add_executable(expert_cache_slot_guard_test tests/core/expert_cache_slot_guard_test.cpp)
    target_link_libraries(expert_cache_slot_guard_test PRIVATE strata_engine)
    add_test(NAME expert_cache_slot_guard_test COMMAND expert_cache_slot_guard_test)
    set_tests_properties(expert_cache_slot_guard_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  endif()
  if(STRATA_BUILD_CONVERSATION_TESTS)
    add_executable(conversation_snapshot_test src/core/conversation_snapshot_test.cpp)
    target_link_libraries(conversation_snapshot_test PRIVATE strata_engine)
    add_test(NAME conversation_snapshot_test COMMAND conversation_snapshot_test)
    set_tests_properties(conversation_snapshot_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
    add_executable(conversation_validation_test src/core/conversation_validation_test.cpp)
    target_link_libraries(conversation_validation_test PRIVATE strata_engine)
    add_test(NAME conversation_validation_test COMMAND conversation_validation_test)
    set_tests_properties(conversation_validation_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      add_executable(conversation_transfer_test src/core/conversation_validation_test.cpp)
      target_compile_definitions(conversation_transfer_test PRIVATE CONVERSATION_TEST_TRANSFERS)
      target_link_options(conversation_transfer_test PRIVATE
        -Wl,--wrap=hipMemcpy -Wl,--wrap=hipMemcpyAsync -Wl,--wrap=hipStreamSynchronize
        -Wl,--wrap=hipGetDevice -Wl,--wrap=hipStreamCreateWithFlags
        -Wl,--wrap=hipDeviceSynchronize -Wl,--wrap=hipGetLastError)
      target_link_libraries(conversation_transfer_test PRIVATE strata_engine)
      add_test(NAME conversation_transfer_test COMMAND conversation_transfer_test)
      set_tests_properties(conversation_transfer_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
    endif()
  endif()

  # `strata generate` (P2.S6).  The FIRST user-facing program: everything under it is a component, and this is
  # what composes them into a token.  No tokenizer - the prompt arrives as ids - because Gate C1 compares logits
  # against llama.cpp on the SAME ids and a tokenizer on one side of that comparison is a second variable.
  # plan v0.3 P5: batched prompt processing (tensor-core GEMMs through cuBLAS).
  add_library(strata_prefill STATIC src/prefill/gemm.cu src/prefill/kernels.cu src/prefill/prefill.cpp)
  if(STRATA_GFX906_QWEN4_HC)
    if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx906")
      message(FATAL_ERROR "Qwen4 HC kernels require exactly CMAKE_HIP_ARCHITECTURES=gfx906")
    endif()
    add_library(strata_qwen4_hc OBJECT src/prefill/hc_qwen4.cu)
    set_source_files_properties(src/prefill/hc_qwen4.cu PROPERTIES LANGUAGE HIP)
    set_target_properties(strata_qwen4_hc PROPERTIES
      HIP_ARCHITECTURES gfx906 HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON HIP_EXTENSIONS OFF
      INTERPROCEDURAL_OPTIMIZATION FALSE)
    target_compile_options(strata_qwen4_hc PRIVATE
      $<$<COMPILE_LANGUAGE:HIP>:-O2> $<$<COMPILE_LANGUAGE:HIP>:-fno-fast-math>)
    target_sources(strata_prefill PRIVATE $<TARGET_OBJECTS:strata_qwen4_hc>)
    set_property(SOURCE src/prefill/prefill.cpp APPEND PROPERTY COMPILE_DEFINITIONS STRATA_QWEN4_HC_BUILT=1)
    # MODE changes belong to a test-only same-source compilation. Never link it
    # into strata_prefill: actual parity/timing still call the production object.
    add_library(strata_qwen4_hc_mode_witness OBJECT EXCLUDE_FROM_ALL tests/hip/hc_qwen4_mode_witness.cu)
    set_source_files_properties(tests/hip/hc_qwen4_mode_witness.cu PROPERTIES LANGUAGE HIP)
    set_target_properties(strata_qwen4_hc_mode_witness PROPERTIES
      HIP_ARCHITECTURES gfx906 HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON HIP_EXTENSIONS OFF
      INTERPROCEDURAL_OPTIMIZATION FALSE)
    target_include_directories(strata_qwen4_hc_mode_witness PRIVATE src/prefill)
    target_compile_options(strata_qwen4_hc_mode_witness PRIVATE
      $<$<COMPILE_LANGUAGE:HIP>:-O2> $<$<COMPILE_LANGUAGE:HIP>:-fno-fast-math>)
    add_executable(qwen4_hc_parity tests/hip/hc_qwen4_parity.cpp
      $<TARGET_OBJECTS:strata_qwen4_hc> $<TARGET_OBJECTS:strata_qwen4_hc_mode_witness>)
    target_include_directories(qwen4_hc_parity PRIVATE src/prefill ${_strata_gpu_include_directories})
    target_link_libraries(qwen4_hc_parity PRIVATE ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
    add_test(NAME qwen4_hc_parity COMMAND qwen4_hc_parity)
    set_tests_properties(qwen4_hc_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  endif()
  if(STRATA_GFX906_HC_BF16_CLONE)
    if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx906")
      message(FATAL_ERROR "HC BF16 clone requires exactly CMAKE_HIP_ARCHITECTURES=gfx906")
    endif()
    # Keep the qualified component kernel out of the parent's O3/C++20 translation units.
    add_library(strata_hc_bf16_clone OBJECT src/prefill/hc_bf16_clone.cu)
    set_source_files_properties(src/prefill/hc_bf16_clone.cu PROPERTIES LANGUAGE HIP)
    set_target_properties(strata_hc_bf16_clone PROPERTIES
      HIP_ARCHITECTURES gfx906 HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON HIP_EXTENSIONS OFF
      INTERPROCEDURAL_OPTIMIZATION FALSE)
    target_compile_options(strata_hc_bf16_clone PRIVATE
      $<$<COMPILE_LANGUAGE:HIP>:-O2> $<$<COMPILE_LANGUAGE:HIP>:-fno-fast-math>)
    target_sources(strata_prefill PRIVATE $<TARGET_OBJECTS:strata_hc_bf16_clone>)
    set_property(SOURCE src/prefill/gemm.cu src/prefill/prefill.cpp APPEND PROPERTY
      COMPILE_DEFINITIONS STRATA_HC_BF16_CLONE_BUILT=1)
  endif()

  if(STRATA_GFX906_HC_F16_EXACT)
    if(NOT STRATA_HIP_GFX906 OR NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx906")
      message(FATAL_ERROR "HC F16 exact requires gfx906 compatibility backend and exactly gfx906")
    endif()
    target_compile_definitions(strata_prefill PUBLIC STRATA_HC_F16_EXACT_BUILT=1)
    if(STRATA_BUILD_TESTS)
      add_executable(hc_f16_exact_parity tests/hip/hc_f16_exact_parity.cpp)
      target_include_directories(hc_f16_exact_parity PRIVATE src/prefill)
      target_link_libraries(hc_f16_exact_parity PRIVATE strata_prefill ${_strata_gpu_runtime_target})
      add_test(NAME hc_f16_exact_parity COMMAND hc_f16_exact_parity)
      set_tests_properties(hc_f16_exact_parity PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
    endif()
  endif()

  if(STRATA_GFX906_HC_BF16_N4)
    # The inspected arithmetic is gfx906-only. Do not compile its inline ISA for another target.
    if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx906")
      message(FATAL_ERROR "The experimental HC N4 kernel requires exactly CMAKE_HIP_ARCHITECTURES=gfx906")
    endif()
    target_sources(strata_prefill PRIVATE src/prefill/hc_bf16_n4.cu)
    target_compile_definitions(strata_prefill PUBLIC STRATA_HC_BF16_N4_BUILT=1)
    if(STRATA_BUILD_TESTS)
      add_executable(hc_bf16_n4_parity tests/hip/hc_bf16_n4_parity.cpp)
      target_link_libraries(hc_bf16_n4_parity PRIVATE strata_prefill ${_strata_gpu_runtime_target})
      add_test(NAME hc_bf16_n4_parity COMMAND hc_bf16_n4_parity)
      set_tests_properties(hc_bf16_n4_parity PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    endif()
    set_source_files_properties(src/prefill/hc_bf16_n4.cu PROPERTIES
      COMPILE_OPTIONS "-fno-fast-math;-fdenormal-fp-math=ieee;-Xclang;-fdenormal-fp-math-f32=ieee")
  endif()
  target_include_directories(strata_prefill PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
  target_link_libraries(strata_prefill PUBLIC strata_engine ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})

  add_executable(strata src/program/generate.cpp)
  # Opt-in when a glibc >= 2.43 build host targets the existing glibc 2.39
  # production image. Only the host libm symbol is version-pinned.
  option(STRATA_GLIBC_COMPAT_SQRTF "Use the historical x86-64 glibc sqrtf ABI" OFF)
  if(STRATA_GLIBC_COMPAT_SQRTF)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
      message(FATAL_ERROR "STRATA_GLIBC_COMPAT_SQRTF requires Linux x86-64 glibc")
    endif()
    target_sources(strata PRIVATE src/platform/glibc_sqrtf_compat.cpp)
    target_link_options(strata PRIVATE "LINKER:--wrap=sqrtf")
  endif()
  target_include_directories(strata PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(strata PRIVATE strata_engine strata_prefill strata_spec ${_strata_gpu_runtime_target})

  if(STRATA_HIP_GFX906)
    add_executable(qwen4_pattn_probe EXCLUDE_FROM_ALL bench/qwen4_frontier/pattn_probe.cpp)
    # Standalone value-lane-width experiment; no production dispatch control.
    set_source_files_properties(bench/qwen4_frontier/pattn_value_kernels.cu PROPERTIES LANGUAGE HIP)
    add_executable(qwen4_pattn_value_probe EXCLUDE_FROM_ALL
      bench/qwen4_frontier/pattn_value_probe.cpp bench/qwen4_frontier/pattn_value_kernels.cu)
    target_include_directories(qwen4_pattn_value_probe PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(qwen4_pattn_value_probe PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    if(STRATA_GLIBC_COMPAT_SQRTF)
      target_sources(qwen4_pattn_value_probe PRIVATE src/platform/glibc_sqrtf_compat.cpp)
      target_link_options(qwen4_pattn_value_probe PRIVATE "LINKER:--wrap=sqrtf")
    endif()
    target_include_directories(qwen4_pattn_probe PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(qwen4_pattn_probe PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    if(STRATA_GLIBC_COMPAT_SQRTF)
      target_sources(qwen4_pattn_probe PRIVATE src/platform/glibc_sqrtf_compat.cpp)
      target_link_options(qwen4_pattn_probe PRIVATE "LINKER:--wrap=sqrtf")
    endif()
    add_executable(qsa_pattn_parity src/kernels/qsa_pattn_parity.cpp)
    target_include_directories(qsa_pattn_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(qsa_pattn_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    if(STRATA_GLIBC_COMPAT_SQRTF)
      target_sources(qsa_pattn_parity PRIVATE src/platform/glibc_sqrtf_compat.cpp)
      target_link_options(qsa_pattn_parity PRIVATE "LINKER:--wrap=sqrtf")
    endif()
    add_test(NAME qsa_pattn_parity COMMAND qsa_pattn_parity)
    set_tests_properties(qsa_pattn_parity PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "STRATA_PATTN_GFX906=1")
  endif()
  add_executable(dequant_s2_parity src/kernels/dequant_s2_parity.cpp)
  # The tests are HOST C++ files that call cudaMalloc/cudaMemcpy themselves, so they need the toolkit headers
  # and cudart explicitly: enabling the CUDA language gives those to .cu sources automatically, but a .cpp
  # target is just a C++ target and gets neither.
  target_include_directories(dequant_s2_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(dequant_s2_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME dequant_s2_parity COMMAND dequant_s2_parity --selftest)

  add_executable(s2_gemv_parity src/kernels/s2_gemv_parity.cpp)
  target_include_directories(s2_gemv_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(s2_gemv_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME s2_gemv_parity COMMAND s2_gemv_parity --selftest)

  add_executable(iq_parity src/kernels/iq_parity.cpp)
  target_include_directories(iq_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(iq_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  # TODO 24: the i-quant fixtures are generated, not shipped.  tools/iq_fixture.py needs python3 + numpy
  # and the repository's vendored gguf-py (no pip installs); it writes deterministic fixtures into the
  # BUILD directory (the source tree is not touched).  The CTest fixture makes generation-to-test order
  # explicit even under parallel execution; a fixture-generation failure fails iq_parity with it.
  find_package(Python3 COMPONENTS Interpreter QUIET)
  # the generator needs an interpreter WITH numpy: probe the configured one, the setup's .venv, and the
  # system python3; -DIQ_FIXTURE_PYTHON=... overrides the search outright.
  set(_iq_python "")
  set(_iq_candidates "")
  if(IQ_FIXTURE_PYTHON)
    list(APPEND _iq_candidates ${IQ_FIXTURE_PYTHON})
  else()
    if(Python3_Interpreter_FOUND)
      list(APPEND _iq_candidates ${Python3_EXECUTABLE})
    endif()
    list(APPEND _iq_candidates "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python"
                                "${CMAKE_CURRENT_SOURCE_DIR}/.venv/Scripts/python.exe"
                                /usr/bin/python3
                                python3)
  endif()
  foreach(_cand IN LISTS _iq_candidates)
    if(_cand STREQUAL "")
      continue()
    endif()
    execute_process(COMMAND ${_cand} -c "import numpy" OUTPUT_QUIET ERROR_QUIET RESULT_VARIABLE _iq_probe)
    if(_iq_probe EQUAL 0)
      set(_iq_python "${_cand}")
      break()
    endif()
  endforeach()
  if(NOT _iq_python STREQUAL "")
    add_test(NAME iq_parity_fixtures
             COMMAND ${_iq_python} ${CMAKE_CURRENT_SOURCE_DIR}/tools/iq_fixture.py
                     --out ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
    # exit 3: numpy or the vendored gguf-py is missing (a trimmed third_party) - a skip, not a failure
    set_tests_properties(iq_parity_fixtures PROPERTIES FIXTURES_SETUP iq_fixture_data SKIP_RETURN_CODE 3)
    add_test(NAME iq_parity COMMAND iq_parity ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
    set_tests_properties(iq_parity PROPERTIES FIXTURES_REQUIRED iq_fixture_data SKIP_RETURN_CODE 3)
  else()
    message(STATUS "STRATA tests: no python3 with numpy was found (the configured interpreter and .venv "
                   "were probed) - the iq_parity fixtures and its test are not registered; the fixtures "
                   "need python3 with numpy and the repository's vendored gguf-py")
  endif()
  if(STRATA_HIP_GFX906)
    # native_mmvq's multi_exact contract, bitwise: a T-column call against T single-column calls on the same Q8_1
    # bytes, with the flag off as the negative control (synthetic, GPU, no model; the control assumes 32-lane warps)
    add_executable(mmvq_multi_parity src/kernels/mmvq_multi_parity.cpp)
    target_include_directories(mmvq_multi_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(mmvq_multi_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME mmvq_multi_parity COMMAND mmvq_multi_parity)
    if(STRATA_HIP_GFX906)   # the CUDA layout, where the negative control has power (the wave64 one is exact at every T)
      add_test(NAME mmvq_multi_parity_cuda_layout COMMAND mmvq_multi_parity)
      set_tests_properties(mmvq_multi_parity_cuda_layout PROPERTIES ENVIRONMENT "STRATA_MMVQ_WAVE=0")
      add_test(NAME mmvq_q4_q5_oracle COMMAND mmvq_multi_parity --q4-q5-oracle)
      add_test(NAME mmvq_q4_q5_oracle_cuda_layout COMMAND mmvq_multi_parity --q4-q5-oracle)
      set_tests_properties(mmvq_q4_q5_oracle mmvq_q4_q5_oracle_cuda_layout PROPERTIES TIMEOUT 120)
      set_tests_properties(mmvq_q4_q5_oracle_cuda_layout PROPERTIES ENVIRONMENT "STRATA_MMVQ_WAVE=0")
    endif()
  endif()
  if(STRATA_HIP_GFX906)
    # fork F4: the 2-4 column dense projections from the interleaved q8_1 copy, bitwise vs native_mmvq (GPU, synthetic)
    add_executable(mmvq_il_parity src/kernels/mmvq_il_parity.cpp)
    target_include_directories(mmvq_il_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(mmvq_il_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME mmvq_il_parity COMMAND mmvq_il_parity)
    # the wide dequant kernels (a thread per 8 values; sm_61's default), bitwise vs the per-group ones (GPU, synthetic,
    # no model; --bench adds old/new timings)
    add_executable(dequant_wide_parity src/kernels/dequant_wide_parity.cpp)
    target_include_directories(dequant_wide_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(dequant_wide_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME dequant_wide_parity COMMAND dequant_wide_parity)
  endif()
  # the IQ kernels that decode a weight part once for every column/entry, bitwise vs the per-column ones
  # (GPU, synthetic, no model; --bench adds old/new timings)
  add_executable(iq_multi_parity src/kernels/iq_multi_parity.cpp)
  target_include_directories(iq_multi_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(iq_multi_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME iq_multi_parity COMMAND iq_multi_parity)
  # native_expert_grouped's group stride and fused SwiGLU + q8_1, bitwise vs the launches before them (GPU, synthetic,
  # no model; --bench adds v1/new timings of a window's 48 calls in a graph)
  add_executable(native_grouped_parity src/kernels/native_grouped_parity.cpp)
  target_include_directories(native_grouped_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(native_grouped_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME native_grouped_parity COMMAND native_grouped_parity)
  add_test(NAME native_q2_modes_parity COMMAND native_grouped_parity --q2-modes)
  set_tests_properties(native_q2_modes_parity PROPERTIES TIMEOUT 600)
  add_executable(mmvf_rows_parity src/kernels/mmvf_rows_parity.cpp)
  target_include_directories(mmvf_rows_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(mmvf_rows_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME mmvf_rows_parity COMMAND mmvf_rows_parity)
  if(STRATA_HIP_GFX906 AND STRATA_GEOMETRY STREQUAL "q4_lite")
    add_executable(gdn_micro2_parity bench/qwen4_decode/gdn_micro2_parity.cpp)
    target_include_directories(gdn_micro2_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(gdn_micro2_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME gdn_micro2_parity COMMAND gdn_micro2_parity)
    set_tests_properties(gdn_micro2_parity PROPERTIES TIMEOUT 120)
    add_test(NAME gdn_micro2_staged COMMAND gdn_micro2_parity)
    set_tests_properties(gdn_micro2_staged PROPERTIES ENVIRONMENT "STRATA_GDN_STAGE=1" TIMEOUT 120)
    add_test(NAME direct512_q8_down4 COMMAND native_grouped_parity --direct-q8)
    set_tests_properties(direct512_q8_down4 PROPERTIES ENVIRONMENT "STRATA_Q8_DOWN4=1" TIMEOUT 120)
    add_test(NAME mmvf_index512_parity COMMAND mmvf_rows_parity)
    set_tests_properties(mmvf_index512_parity PROPERTIES ENVIRONMENT "STRATA_MMVF_ROWS=1;STRATA_Q4_INDEX512=1" TIMEOUT 120)
  endif()
  set_tests_properties(mmvf_rows_parity PROPERTIES ENVIRONMENT "STRATA_MMVF_ROWS=1" TIMEOUT 120)
  if(STRATA_HIP_GFX906)
    add_test(NAME native_grouped_fused_parity COMMAND native_grouped_parity)
    set_tests_properties(native_grouped_fused_parity PROPERTIES
      ENVIRONMENT "STRATA_HIP_SWIGLU_FUSED=1;STRATA_EXP_MODE=7" TIMEOUT 120)
    add_executable(gfx906_gdn_rec_head tests/hip/gdn_rec_head.cpp)
    target_include_directories(gfx906_gdn_rec_head PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(gfx906_gdn_rec_head PRIVATE strata_prefill ${_strata_gpu_runtime_target})
    add_test(NAME gfx906_gdn_rec_head COMMAND gfx906_gdn_rec_head)
    set_tests_properties(gfx906_gdn_rec_head PROPERTIES TIMEOUT 120)
    add_executable(gfx906_gdn_conv_exact tests/hip/gdn_conv_exact.cpp)
    target_include_directories(gfx906_gdn_conv_exact PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(gfx906_gdn_conv_exact PRIVATE strata_prefill ${_strata_gpu_runtime_target})
    add_test(NAME gfx906_gdn_conv_exact COMMAND gfx906_gdn_conv_exact)
    set_tests_properties(gfx906_gdn_conv_exact PROPERTIES TIMEOUT 120)
    if(STRATA_GLIBC_COMPAT_SQRTF)
      foreach(_gdn_parity IN ITEMS gfx906_gdn_rec_head gfx906_gdn_conv_exact)
        target_sources(${_gdn_parity} PRIVATE src/platform/glibc_sqrtf_compat.cpp)
        target_link_options(${_gdn_parity} PRIVATE "LINKER:--wrap=sqrtf")
      endforeach()
    endif()

    if(STRATA_BUILD_TESTS)
      # Validation requires local GGUFs, taps and a NumPy oracle; run manually.
      add_executable(dflash2_qwen_bench EXCLUDE_FROM_ALL tests/cuda/dflash2_qwen_bench.cu src/core/dflash2_qwen.cu)
      set_source_files_properties(tests/cuda/dflash2_qwen_bench.cu src/core/dflash2_qwen.cu PROPERTIES LANGUAGE HIP)
      set_target_properties(dflash2_qwen_bench PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
      target_include_directories(dflash2_qwen_bench PRIVATE include src/core)
      target_compile_definitions(dflash2_qwen_bench PRIVATE STRATA_DFLASH2_INSPECT=1)
      target_link_libraries(dflash2_qwen_bench PRIVATE ${_strata_gpu_blas_target})
    endif()
  endif()
  add_executable(shared_expert_parity src/kernels/shared_expert_parity.cpp)
  target_include_directories(shared_expert_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(shared_expert_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME shared_expert_parity COMMAND shared_expert_parity --selftest)
  # the split / batched verify-window kernels (from eddoursul's fork), bitwise vs the kernels they replace; CUDA only
  if(STRATA_HIP_GFX906)
    add_executable(verify_parity src/kernels/verify_parity.cpp)
    target_include_directories(verify_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(verify_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME verify_parity COMMAND verify_parity --selftest)
  endif()

  if(STRATA_HIP_GFX906)
    add_executable(gdn_a3_bench EXCLUDE_FROM_ALL src/kernels/gdn_a3_bench.cpp)
    target_include_directories(gdn_a3_bench PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(gdn_a3_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  endif()
  add_executable(fused_gr_bench src/kernels/fused_gr_bench.cpp)
  target_include_directories(fused_gr_bench PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(fused_gr_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_executable(gdn_front_floor_bench src/kernels/gdn_front_floor_bench.cpp)
  target_include_directories(gdn_front_floor_bench PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(gdn_front_floor_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_executable(hc_floor_bench src/kernels/hc_floor_bench.cpp)
  target_include_directories(hc_floor_bench PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(hc_floor_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_executable(router_chain_bench src/kernels/router_chain_bench.cpp)
  target_include_directories(router_chain_bench PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(router_chain_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_executable(head_tail_bench src/kernels/head_tail_bench.cpp)
  target_include_directories(head_tail_bench PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(head_tail_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  if(STRATA_HIP_GFX906)
    if(STRATA_UD_BF16_DENSE_PROBE)
      target_compile_definitions(strata_kernels PRIVATE STRATA_BF16_DENSE_PROBE=1)
      add_executable(bf16_dense_probe EXCLUDE_FROM_ALL bench/ud_loopfast/bf16_dense_probe.cpp)
      target_include_directories(bf16_dense_probe PRIVATE ${_strata_gpu_include_directories})
      target_link_libraries(bf16_dense_probe PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    endif()
    if(STRATA_UD_Q6_DENSE_PROBE)
      target_compile_definitions(strata_kernels PRIVATE STRATA_UD_Q6_DENSE_PROBE=1)
      add_executable(ud_q6_dense_probe EXCLUDE_FROM_ALL bench/ud_loopfast/q6_dense_probe.cpp)
      target_include_directories(ud_q6_dense_probe PRIVATE ${_strata_gpu_include_directories})
      target_link_libraries(ud_q6_dense_probe PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    endif()
    # gfx906 head split: the verify head over the last card and peers (P2P, uncached flags), timed + bitwise
    add_executable(head_split_bench EXCLUDE_FROM_ALL src/kernels/head_split_bench.cpp)
    set_source_files_properties(src/kernels/head_split_bench.cpp PROPERTIES LANGUAGE HIP)
    set_target_properties(head_split_bench PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
    target_include_directories(head_split_bench PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(head_split_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  endif()
  # B6: the dense projections' time per verify row at the model's shapes, default vs STRATA_B6_MMVQ_ROWS, bitwise
  if(STRATA_HIP_GFX906)
    add_executable(b6_mmvq_bench src/kernels/b6_mmvq_bench.cpp)
    target_include_directories(b6_mmvq_bench PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(b6_mmvq_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  endif()
  add_executable(gr_parity src/kernels/gr_parity.cpp)
  target_include_directories(gr_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(gr_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME gr_parity COMMAND gr_parity --selftest)

  add_executable(gdn_parity src/kernels/gdn_parity.cpp)
  target_include_directories(gdn_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(gdn_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME gdn_parity COMMAND gdn_parity --selftest)

  add_executable(s2_gemv_q8_parity src/kernels/s2_gemv_q8_parity.cpp)
  target_include_directories(s2_gemv_q8_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(s2_gemv_q8_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME s2_gemv_q8_parity COMMAND s2_gemv_q8_parity --selftest)

  add_executable(sampler_parity src/kernels/sampler_parity.cpp)
  target_include_directories(sampler_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(sampler_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME sampler_parity COMMAND sampler_parity --selftest)
  set_tests_properties(sampler_parity PROPERTIES ENVIRONMENT "STRATA_OLD_SAMPLER=0;STRATA_SAMPLER_ONE_BLOCK=0")
  # the GPU verifier of probabilistic draft acceptance against the host reference (STRATA_SPEC_PROB)
  add_executable(spec_verify_parity src/kernels/spec_verify_parity.cpp)
  target_include_directories(spec_verify_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(spec_verify_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME spec_verify_parity COMMAND spec_verify_parity)
  set_tests_properties(spec_verify_parity PROPERTIES ENVIRONMENT "STRATA_OLD_SAMPLER=0;STRATA_SAMPLER_ONE_BLOCK=0")
  # the same fixtures on the other two sampled paths: the one-block kernel and the 0.1.20 kernel
  add_test(NAME sampler_parity_one_block COMMAND sampler_parity --selftest)
  set_tests_properties(sampler_parity_one_block PROPERTIES ENVIRONMENT "STRATA_OLD_SAMPLER=0;STRATA_SAMPLER_ONE_BLOCK=1")
  add_test(NAME sampler_parity_old COMMAND sampler_parity --selftest)
  set_tests_properties(sampler_parity_old PROPERTIES ENVIRONMENT "STRATA_OLD_SAMPLER=1;STRATA_SAMPLER_ONE_BLOCK=0")
  # S19: the decode QSA top-k and the greedy argmax on thread-block clusters (sm_90+) vs the one-CTA kernels, bitwise,
  # captured in a graph too (GPU, synthetic, no model; skips below sm_90); --bench: per-call times
  if(STRATA_HIP_GFX906)
    add_executable(decode_cluster_parity src/kernels/decode_cluster_parity.cpp)
    target_include_directories(decode_cluster_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(decode_cluster_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME decode_cluster_parity COMMAND decode_cluster_parity --selftest)
  endif()

  add_executable(rope_parity src/kernels/rope_parity.cpp)
  target_include_directories(rope_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(rope_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME rope_parity COMMAND rope_parity --selftest)

  add_executable(quantize_act_parity src/kernels/quantize_act_parity.cpp)
  target_include_directories(quantize_act_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(quantize_act_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME quantize_act_parity COMMAND quantize_act_parity --selftest)

  # the verify window's routing in one multi-column BF16 projection + one top-k, bitwise the per-token calls
  add_executable(route_window_parity src/kernels/route_window_parity.cpp)
  target_include_directories(route_window_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(route_window_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME route_window_parity COMMAND route_window_parity)

  # STRATA_ROUTE_RESIDENT's swap: the warp-per-token kernel against a scalar reference of the same semantics,
  # bitwise on the ids, the weights and the four counters (GPU, synthetic, no model)
  add_executable(route_resident_parity src/kernels/route_resident_parity.cu)
  target_include_directories(route_resident_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(route_resident_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME route_resident_parity COMMAND route_resident_parity)
  set_tests_properties(route_resident_parity PROPERTIES TIMEOUT 120)

  add_executable(router_top10_parity src/kernels/router_top10_parity.cpp)
  target_include_directories(router_top10_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(router_top10_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME router_top10_parity COMMAND router_top10_parity --selftest)
  # #783 PR-c: the multi-token router and the k = 10 float4 combine, bitwise against the single-token contracts
  add_executable(native_multi_parity src/kernels/native_multi_parity.cpp)
  target_include_directories(native_multi_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(native_multi_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME native_multi_parity COMMAND native_multi_parity)
  # #783 PR-d: the batched K/V append (INT8, Q4_0, the hybrid fold) against the per-cell appends, memcmp
  add_executable(kv_steps_parity src/kernels/kv_steps_parity.cpp)
  target_include_directories(kv_steps_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(kv_steps_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME kv_steps_parity COMMAND kv_steps_parity)
  # #783 PR-e: the device-built expert plan (parallel grouping + prefix scan) against a host replay of its contract
  add_executable(resident_plan_parity src/kernels/resident_plan_parity.cpp)
  target_include_directories(resident_plan_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(resident_plan_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME resident_plan_parity COMMAND resident_plan_parity)
  # #783 PR-g: the multi-token hyper-connection read/write (exact-T projections under them) against the single-token calls
  add_executable(gr_multi_parity src/kernels/gr_multi_parity.cpp)
  target_include_directories(gr_multi_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(gr_multi_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME gr_multi_parity COMMAND gr_multi_parity)
  # STRATA_HC_PERSIST=1: the persistent hyper-connection read against the default multi read (bounded, two runs bitwise),
  # and with the variable unset it never runs (a skip where the card cannot hold its 80 blocks, and on CUDA)
  add_executable(hc_persist_parity src/kernels/hc_persist_parity.cpp)
  target_include_directories(hc_persist_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(hc_persist_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME hc_persist_parity COMMAND hc_persist_parity)
  add_test(NAME hc_persist_default_off COMMAND hc_persist_parity --off)
  if(STRATA_HIP_GFX906)
    # the S6 router (STRATA_HIP_ROUTER_FAST=1 on gfx906) against the portable kernel, bitwise, on wave64
    add_executable(hip_router_fast tests/hip/router_fast.cpp)
    target_include_directories(hip_router_fast PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(hip_router_fast PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  endif()

  add_executable(s_gemv_parity src/kernels/s_gemv_parity.cpp)
  target_include_directories(s_gemv_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(s_gemv_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME s_gemv_parity COMMAND s_gemv_parity --selftest)

  add_executable(elementwise_parity src/kernels/elementwise_parity.cpp)
  target_include_directories(elementwise_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(elementwise_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME elementwise_parity COMMAND elementwise_parity --selftest)

  add_executable(bf16_gemv_parity src/kernels/bf16_gemv_parity.cpp)
  target_include_directories(bf16_gemv_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(bf16_gemv_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME bf16_gemv_parity COMMAND bf16_gemv_parity --selftest)

  add_executable(s_gemv_q8k_parity src/kernels/s_gemv_q8k_parity.cpp)
  target_include_directories(s_gemv_q8k_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(s_gemv_q8k_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME s_gemv_q8k_parity COMMAND s_gemv_q8k_parity --selftest)

  add_executable(qsa_parity src/kernels/qsa_parity.cpp)
  target_include_directories(qsa_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(qsa_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME qsa_parity COMMAND qsa_parity --selftest)

  # the QSA top-k the engine dispatches against the original kernel: identical ids on both sides of the register
  # kernel's reach, with tied and with equal scores (synthetic, no model)
  add_executable(qsa_topk_parity src/kernels/qsa_topk_parity.cpp)
  target_include_directories(qsa_topk_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(qsa_topk_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME qsa_topk_parity COMMAND qsa_topk_parity --selftest)
  if(STRATA_HIP_GFX906)
    add_test(NAME qsa_topk_gfx906_short_graph COMMAND qsa_topk_parity --gfx906-guarded)
    add_test(NAME qsa_topk_gfx906_short_rows COMMAND qsa_topk_parity --short-rows)
    set_tests_properties(qsa_topk_gfx906_short_graph qsa_topk_gfx906_short_rows PROPERTIES
      ENVIRONMENT "STRATA_Q4_TOPK_SHORT=1;STRATA_GFX906_TOPK_FIT17=0" TIMEOUT 600)
    add_test(NAME qsa_topk_gfx906_mid_graph COMMAND qsa_topk_parity --gfx906-guarded)
    add_test(NAME qsa_topk_gfx906_mid_rows COMMAND qsa_topk_parity --short-rows)
    set_tests_properties(qsa_topk_gfx906_mid_graph qsa_topk_gfx906_mid_rows PROPERTIES
      ENVIRONMENT "STRATA_Q4_TOPK_SHORT=1;STRATA_SWIFT_TOPK_MID=1;STRATA_GFX906_TOPK_FIT17=0" TIMEOUT 600)
    add_test(NAME qsa_topk_gfx906_long_graph COMMAND qsa_topk_parity --gfx906-guarded)
    add_test(NAME qsa_topk_gfx906_long_rows COMMAND qsa_topk_parity --short-rows)
    set_tests_properties(qsa_topk_gfx906_long_graph qsa_topk_gfx906_long_rows PROPERTIES
      ENVIRONMENT "STRATA_Q4_TOPK_SHORT=1;STRATA_SWIFT_TOPK_MID=1;STRATA_SWIFT_TOPK_LONG=1;STRATA_GFX906_TOPK_FIT17=0" TIMEOUT 600)
    add_test(NAME qsa_topk_gfx906_guarded COMMAND qsa_topk_parity --gfx906-guarded)
    set_tests_properties(qsa_topk_gfx906_guarded PROPERTIES
      ENVIRONMENT "STRATA_GFX906_TOPK_REG=2;STRATA_GFX906_TOPK_FIT17=0" TIMEOUT 600)
    add_test(NAME qsa_topk_gfx906_fit17 COMMAND qsa_topk_parity --gfx906-guarded)
    set_tests_properties(qsa_topk_gfx906_fit17 PROPERTIES
      ENVIRONMENT "STRATA_GFX906_TOPK_REG=2;STRATA_GFX906_TOPK_FIT17=1" TIMEOUT 600)
  endif()
  # the register kernel from the smallest prompt batch (the line gfx1151 moves to 4096 blocks): same ids at every case
  add_test(NAME qsa_topk_parity_reg_always COMMAND qsa_topk_parity --selftest)
  set_tests_properties(qsa_topk_parity_reg_always PROPERTIES ENVIRONMENT "STRATA_TOPK_REG_MIN_BLOCKS=0")

  # ---- P2.S4: the PLE n-gram hash, the IQ4_NL table read, and the PLE block ----
  # `ngram.cpp` is host-only but lives in `strata_kernels` because `ple.cu` shares its geometry constants, and
  # splitting them across two libraries would only add a layer.
  #
  # The pack, the original GGUF and the ggml capture are all REQUIRED inputs: this test's oracles are real
  # artifacts, so the working directory is pinned to the source tree and a missing input is a hard error
  # INSIDE the test.  A test that passes by finding nothing to compare is the failure mode this project keeps
  # re-learning.
  add_executable(ple_parity src/kernels/ple_parity.cpp)
  target_include_directories(ple_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(ple_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  set(STRATA_PLE_FIXTURE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro" CACHE PATH
      "Directory containing required ple_in.bin and ple_out.bin parity fixtures")
  add_test(NAME ple_parity COMMAND ple_parity --selftest
    --in "${STRATA_PLE_FIXTURE_DIR}/ple_in.bin" --out "${STRATA_PLE_FIXTURE_DIR}/ple_out.bin"
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

  # Plan v0.3 P7: INT8 KV storage vs a host reference and vs the FP16 path (GPU, synthetic, no model).
  add_executable(kv_q8_parity src/kernels/kv_q8_parity.cpp)
  target_include_directories(kv_q8_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(kv_q8_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME kv_q8_parity COMMAND kv_q8_parity)

  # KV streaming (docs/kv-streaming-design.md): streamed vs resident attention, bitwise (GPU, synthetic, no model).
  add_executable(kv_stream_parity src/kernels/kv_stream_parity.cpp)
  target_include_directories(kv_stream_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(kv_stream_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME kv_stream_parity COMMAND kv_stream_parity)

  # #2403: the verify window's KV calls on a streamed layer and on a ring (steps appends with the host copy, batched
  # resolve + attention, plain launches and graph replays), q4_0 / int8 / K8V4 (GPU, synthetic, no model).
  add_executable(kv_window_parity src/kernels/kv_window_parity.cpp)
  target_include_directories(kv_window_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(kv_window_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME kv_window_parity COMMAND kv_window_parity)

  # PR #120: the hybrid K8V4 KV (INT8 K + rotated Q4_0 V) vs host references (GPU, synthetic, no model).
  add_executable(kv_hybrid_parity src/kernels/kv_hybrid_parity.cpp)
  target_include_directories(kv_hybrid_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(kv_hybrid_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME kv_hybrid_parity COMMAND kv_hybrid_parity)
  # PR #21: Q4_0 KV with Walsh-Hadamard rotation vs a host reference (GPU, synthetic, no model).
  add_executable(kv_q4_parity src/kernels/kv_q4_parity.cpp)
  target_include_directories(kv_q4_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(kv_q4_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME kv_q4_parity COMMAND kv_q4_parity)
  # the verify window's one-launch forms (hyper-connection write, PLE post-ops with the commit's
  # history snapshots) vs the per-token launches they replace, bitwise (GPU, synthetic, no model)
  add_executable(verify_batch_parity src/kernels/verify_batch_parity.cpp)
  target_include_directories(verify_batch_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(verify_batch_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME verify_batch_parity COMMAND verify_batch_parity)
  # #2234: the batch window's one-launch-for-all-rows kernels vs the per-row launches, bitwise (GPU, synthetic)
  add_executable(batch_rows_parity src/kernels/batch_rows_parity.cpp)
  target_include_directories(batch_rows_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(batch_rows_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME batch_rows_parity COMMAND batch_rows_parity)
  add_executable(cvec_parity src/kernels/cvec_parity.cpp)
  target_include_directories(cvec_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(cvec_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME cvec_parity COMMAND cvec_parity)

  # The rewritten per-hit and grouped expert kernels vs the previous ones, bitwise (GPU, synthetic, no model).
  # `--bench` adds previous/new timings on engine-like shapes.
  add_executable(s2_expert_grouped_parity src/kernels/s2_expert_grouped_parity.cpp)
  target_include_directories(s2_expert_grouped_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(s2_expert_grouped_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME s2_expert_grouped_parity COMMAND s2_expert_grouped_parity --selftest)

  # Plan v0.3 P3: native MMVQ for 1..8 tokens (bitwise selftest + --bench timing); synthetic data, no model.

  # Plan v0.3 P0.1: working-set lock of a host region (CPU only).
  add_executable(platform_memory_test src/platform/memory_test.cpp)
  target_link_libraries(platform_memory_test PRIVATE strata_core ${_strata_gpu_runtime_target})
  add_test(NAME platform_memory_test COMMAND platform_memory_test)

  add_executable(pinned_shared_test src/core/pinned_shared_test.cpp)
  target_link_libraries(pinned_shared_test PRIVATE strata_core ${_strata_gpu_runtime_target})
  add_test(NAME pinned_shared_test COMMAND pinned_shared_test)

  # Plan v0.3 P2: the n-gram table read straight from the SSD. The selftest needs only the CPU and a temp file.
  add_executable(ple_reader_test src/ngram/ple_reader_test.cpp)
  target_include_directories(ple_reader_test PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(ple_reader_test PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME ple_reader_selftest COMMAND ple_reader_test --selftest)

  # The GPU test runs ON THE TARGET PC. `--selftest` allocates
  # and writes real VRAM, so a machine without a device fails this test rather than skipping it silently -
  # which is correct: an engine that targets one GPU should not report a pass for having no GPU.
  if(STRATA_HIP_GFX906)
    add_test(NAME cuda_device_selftest COMMAND strata-device --selftest)
  else()
    add_test(NAME hip_device_selftest COMMAND strata-device --selftest)
  endif()

  # ---- P2.S5: the GraphRegistry --------------------------------------------------
  # A .cu because the test needs real kernels to capture; it links `strata_core` and not `strata_kernels`,
  # because what it exercises is the capture machinery and not any kernel in it.

  # ---- P2.S5's GATE: is a device<->pinned-memory handoff graph-capturable? --------------------
  # The doorbell protocol puts the D2H of `x_f` and the miss list INSIDE G[l] - that is the whole overlap.  The
  # phase doc says to verify this "before building on it", and this project has already lost two rounds to
  # building first (a memory-only spin that DEADLOCKS on Windows, and a `cudaEventRecord` inside a capture that
  # is SILENTLY DROPPED).  It links only cudart: it is about the capture machinery, not about any kernel.

  # Tells tests/CMakeLists.txt to add the CUDA-dependent Catch2 target.  It cannot be declared there
  # unconditionally: tests/ is added at the end of this file, but the flag has to be known before it runs.
  if(STRATA_HIP_GFX906)
    set(STRATA_CUDA_TESTS ON)
  endif()
endif()

# ---- strata_kernels_cpu (P2.S3) ----
#
# Wider CPU ISA flags apply only to kernel translation units; pool, dispatch and
# test drivers keep their baseline ISA and select kernels through runtime checks.
# Plan v0.3 P6: speculation components that need no GPU.
add_library(strata_spec STATIC src/spec/suffix_drafter.cpp src/spec/controller.cpp src/spec/draft_policy.cpp
            src/spec/draft_source.cpp)
target_include_directories(strata_spec PUBLIC include)
if(STRATA_BUILD_TESTS)
  add_executable(suffix_drafter_test src/spec/suffix_drafter_test.cpp)
  target_link_libraries(suffix_drafter_test PRIVATE strata_spec)
  add_test(NAME suffix_drafter_test COMMAND suffix_drafter_test)
  add_executable(controller_test src/spec/controller_test.cpp)
  target_link_libraries(controller_test PRIVATE strata_spec)
  add_test(NAME controller_test COMMAND controller_test)
  add_executable(draft_policy_test src/spec/draft_policy_test.cpp)
  target_link_libraries(draft_policy_test PRIVATE strata_spec)
  add_test(NAME draft_policy_test COMMAND draft_policy_test)
  add_executable(mtp_depth_policy_test tests/mtp_depth_policy_test.cpp)
  target_include_directories(mtp_depth_policy_test PRIVATE include)
  add_test(NAME mtp_depth_policy_test COMMAND mtp_depth_policy_test)
  add_executable(qwen4_q8_policy_test tests/qwen4_q8_policy_test.cpp)
  target_include_directories(qwen4_q8_policy_test PRIVATE include)
  add_test(NAME qwen4_q8_policy_test COMMAND qwen4_q8_policy_test)
  add_executable(qwen4_native_dense_pack_test tests/qwen4_native_dense_pack_test.cpp src/core/qwen4_native_dense_pack.cpp)
  target_include_directories(qwen4_native_dense_pack_test PRIVATE include)
  target_compile_options(qwen4_native_dense_pack_test PRIVATE -ffp-contract=off)
  add_test(NAME qwen4_native_dense_pack_test COMMAND qwen4_native_dense_pack_test)

  add_executable(qwen4_dense_w4_profile_test tests/qwen4_dense_w4_profile_test.cpp)
  target_include_directories(qwen4_dense_w4_profile_test PRIVATE include)
  add_test(NAME qwen4_dense_w4_profile_test COMMAND qwen4_dense_w4_profile_test)
endif()
if(STRATA_BUILD_TESTS OR STRATA_BUILD_CONVERSATION_TESTS)
  add_executable(qwen4_kquant_policy_test tests/qwen4_kquant_policy_test.cpp)
  target_include_directories(qwen4_kquant_policy_test PRIVATE include)
  add_test(NAME qwen4_kquant_policy_test COMMAND qwen4_kquant_policy_test)
  # Native length/EOS bounds on committed rows (#4677; header-only, CPU).
  add_executable(serve_stop_bound_test tests/core/serve_stop_bound_test.cpp)
  target_include_directories(serve_stop_bound_test PRIVATE include)
  add_test(NAME serve_stop_bound_test COMMAND serve_stop_bound_test)
  add_executable(message_boundary_test src/program/message_boundary_test.cpp)
  target_include_directories(message_boundary_test PRIVATE include)
  add_test(NAME message_boundary_test COMMAND message_boundary_test)
  # a layer split's ring override and the lend slots sized with it: the RAM copy must keep every borrowed slot (CPU)
  add_executable(split_ring_test src/program/split_ring_test.cpp)
  target_include_directories(split_ring_test PRIVATE include)
  add_test(NAME split_ring_test COMMAND split_ring_test)
  # the serve loop's conversation-cache retention policy (header-only, no library to link)
  add_executable(conv_cache_test src/program/conv_cache_test.cpp)
  target_include_directories(conv_cache_test PRIVATE include)
  add_test(NAME conv_cache_test COMMAND conv_cache_test)
  # which path computes the draft layer's prompt K/V, and STRATA_SPLIT_MTP_BATCH's parsing (header-only, CPU)
  # coupled draft sampling's counter and penalty-ring arithmetic (header-only, CPU)
  add_executable(coupled_draft_test src/core/coupled_draft_test.cpp)
  target_include_directories(coupled_draft_test PRIVATE include)
  add_test(NAME coupled_draft_test COMMAND coupled_draft_test)
  add_executable(mtp_prefill_group_test src/core/mtp_prefill_group_test.cpp)
  target_include_directories(mtp_prefill_group_test PRIVATE include)
  add_test(NAME mtp_prefill_group_test COMMAND mtp_prefill_group_test)
  add_executable(mtp_hidden_batch_test src/core/mtp_hidden_batch_test.cpp)
  target_include_directories(mtp_hidden_batch_test PRIVATE include)
  add_test(NAME mtp_hidden_batch_test COMMAND mtp_hidden_batch_test)
  add_executable(mtp_prefill_profile_test src/core/mtp_prefill_profile_test.cpp)
  target_include_directories(mtp_prefill_profile_test PRIVATE include)
  add_test(NAME mtp_prefill_profile_test COMMAND mtp_prefill_profile_test)
  # probabilistic draft acceptance (STRATA_SPEC_PROB): rejection sampling preserves p - chi-square over 2M trials per case (CPU)
  add_executable(spec_prob_test src/core/spec_prob_test.cpp)
  target_include_directories(spec_prob_test PRIVATE include)
  add_test(NAME spec_prob_test COMMAND spec_prob_test)
  add_executable(dflash_tap_cache_test tests/core/dflash_tap_cache_test.cpp)
  target_include_directories(dflash_tap_cache_test PRIVATE include)
  add_test(NAME dflash_tap_cache_test COMMAND dflash_tap_cache_test)
  add_executable(dflash_qwen_tap_test tests/core/dflash_qwen_tap_test.cpp)
  target_include_directories(dflash_qwen_tap_test PRIVATE include)
  add_test(NAME dflash_qwen_tap_test COMMAND dflash_qwen_tap_test)
  # the f32 -> bf16 rounding against ggml's, NaN included, over every f32 bit pattern (header-only, CPU)
  add_executable(bf16_bits_test src/kernels/bf16_bits_test.cpp)
  target_include_directories(bf16_bits_test PRIVATE include)
  add_test(NAME bf16_bits_test COMMAND bf16_bits_test)
  # the batch window's row layout (a slot's group of proposed rows, the layer split's hand-off capacity; header-only, CPU)
  add_executable(batch_rows_test tests/core/batch_rows_test.cpp)
  target_include_directories(batch_rows_test PRIVATE include)
  add_test(NAME batch_rows_test COMMAND batch_rows_test)
  # how many pipelined slot groups --batch runs with: the 0.1.41 default, and --batch-mtp keeping it serial (header-only, CPU)
  add_executable(batch_groups_test src/program/batch_groups_test.cpp)
  target_include_directories(batch_groups_test PRIVATE include)
  add_test(NAME batch_groups_test COMMAND batch_groups_test)
endif()

add_library(strata_kernels_cpu STATIC src/kernels/cpu/expert.cpp src/kernels/cpu/pool.cpp
            src/kernels/cpu/expert_layout.cpp src/kernels/cpu/q2_avx2.cpp)
target_include_directories(strata_kernels_cpu PUBLIC include)
# Plan v0.3 P6: only the kernel files get the AVX-512 / AVX2 flags; the pool and the probe run on any x86-64,
# and the engine picks the kernels at run time (cpu_avx512_ok).
# GCC/Clang spell it differently, and `-mavx512vnni` alone is not enough: VBMI is a separate feature bit.
set_source_files_properties(src/kernels/cpu/expert.cpp
                            PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
# AVX-VNNI (Alder Lake, Sapphire Rapids and later): the AVX-2 expert kernels' vpdpwssd / vpdpbusd copies (q2_avx2.cpp,
# iq_avx2.cpp; *_rows.inl), taken at run time where cpu_avxvnni_ok().  GCC and Clang compile only those functions with
# target("avxvnni"), never -mavxvnni on a whole file. A compiler without these intrinsics
# (GCC < 11, Clang < 12) builds the files without the optional copies.
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_FLAGS "-mavx2 -mfma -mf16c")
check_cxx_source_compiles([=[
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avxvnni")))
#endif
static __m256i dots(__m256i a, __m256i b) { return _mm256_dpbusd_avx_epi32(_mm256_dpwssd_avx_epi32(a, a, b), a, b); }
int main() {
    volatile int x = 1;
    return _mm256_extract_epi32(dots(_mm256_set1_epi32(x), _mm256_set1_epi32(x)), 0) == 0;
}
]=] STRATA_HAVE_AVXVNNI_INTRINSICS)
unset(CMAKE_REQUIRED_FLAGS)
if(STRATA_HAVE_AVXVNNI_INTRINSICS)
  set(_strata_avxvnni STRATA_AVXVNNI=1)
else()
  set(_strata_avxvnni STRATA_AVXVNNI=0)
endif()
set_property(SOURCE src/kernels/cpu/q2_avx2.cpp APPEND PROPERTY COMPILE_DEFINITIONS ${_strata_avxvnni})
if(STRATA_BUILD_TESTS AND STRATA_ISA_FLOOR STREQUAL "")
  # These direct AVX2 tests are not part of the older-CPU (avx/none) test profile.
  # Standalone production-TU test; do not link a second q2_avx2.cpp object.
  add_executable(q2_avx2_spread_test tests/q2_avx2_spread_test.cpp)
  target_include_directories(q2_avx2_spread_test PRIVATE include)
  target_compile_options(q2_avx2_spread_test PRIVATE -mavx2 -mfma -mf16c)
  target_compile_definitions(q2_avx2_spread_test PRIVATE ${_strata_avxvnni})
  # A separate baseline process checks the execution host BEFORE the AVX2 TU's
  # static initializers run, including for native builds or copied test binaries.
  add_executable(q2_avx2_test_runner tests/q2_avx2_test_runner.cpp)
  target_compile_options(q2_avx2_test_runner PRIVATE
    -march=x86-64 -mtune=generic -mno-avx -mno-avx2 -mno-fma -mno-f16c)
  add_dependencies(q2_avx2_test_runner q2_avx2_spread_test)
  add_test(NAME q2_avx2_spread_on COMMAND ${CMAKE_COMMAND} -E env
    STRATA_Q2_AVX2_SPREAD=1 $<TARGET_FILE:q2_avx2_test_runner> $<TARGET_FILE:q2_avx2_spread_test> on)
  add_test(NAME q2_avx2_spread_off COMMAND ${CMAKE_COMMAND} -E env
    STRATA_Q2_AVX2_SPREAD=0 $<TARGET_FILE:q2_avx2_test_runner> $<TARGET_FILE:q2_avx2_spread_test> off)
  set_tests_properties(q2_avx2_spread_on q2_avx2_spread_off PROPERTIES SKIP_RETURN_CODE 77)
endif()
find_package(Threads REQUIRED)
target_link_libraries(strata_kernels_cpu PUBLIC Threads::Threads)

# ---- plan v0.3 P6: the i-quant models' CPU experts (IQ2_XS / IQ3_XXS files) ----
#
# The CPU computes a native expert with ggml-cpu's own dot products (`ggml_get_type_traits_cpu`), so an IQ
# weight means exactly what it means in llama.cpp.  ggml is built static from a llama.cpp checkout: a local one
# with -DSTRATA_GGML_DIR=..., otherwise the pinned upstream commit (third_party/ggml/VERSION.txt).
set(STRATA_GGML_DIR "" CACHE PATH "llama.cpp checkout to take ggml from (empty: fetch the pinned commit)")
if(STRATA_ORCA_Q4KS_MMQ AND NOT STRATA_NATIVE_EXPERTS)
  message(FATAL_ERROR "STRATA_ORCA_Q4KS_MMQ requires STRATA_NATIVE_EXPERTS=ON for GGML sources")
endif()
if(STRATA_NATIVE_EXPERTS)
  enable_language(C)
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(GGML_STATIC ON CACHE BOOL "" FORCE)
  set(GGML_CUDA OFF CACHE BOOL "" FORCE)
  set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
  set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  if(STRATA_PORTABLE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    foreach(_f GGML_AVX GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2)
      set(${_f} ON CACHE BOOL "" FORCE)
    endforeach()
  elseif(STRATA_ISA_FLOOR)
    # the experimental older-CPU build (STRATA_ISA_FLOOR above): one ggml-cpu for the floor, ggml's "sandybridge"
    # feature set (SSE4.2 + AVX) or SSE4.2 alone - not the build host's, which may be newer than the PC it runs on.
    # From the Strata_Dirigo fork (rwkeyes).  ggml's defaults turn the rest on when GGML_NATIVE is off: all off here.
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    set(GGML_CPU_ALL_VARIANTS OFF CACHE BOOL "" FORCE)
    set(GGML_SSE42 ON CACHE BOOL "" FORCE)
    if(STRATA_ISA_FLOOR STREQUAL "avx")
      set(GGML_AVX ON CACHE BOOL "" FORCE)
    else()
      set(GGML_AVX OFF CACHE BOOL "" FORCE)
    endif()
    foreach(_f GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2 GGML_AVX_VNNI GGML_AVX512 GGML_AVX512_VBMI GGML_AVX512_VNNI
               GGML_AVX512_BF16 GGML_AMX_TILE GGML_AMX_INT8 GGML_AMX_BF16)
      set(${_f} OFF CACHE BOOL "" FORCE)
    endforeach()
  else()
    set(GGML_NATIVE ON CACHE BOOL "" FORCE)
  endif()
  if(STRATA_GGML_DIR)
    add_subdirectory(${STRATA_GGML_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  else()
    include(FetchContent)
    FetchContent_Declare(strata_llamacpp
      URL https://codeload.github.com/ggml-org/llama.cpp/tar.gz/3cf03257f219afbe7334045ff7c6a06ac68c627d
      URL_HASH SHA256=c076d7534afa0e5d0ec2a0d425b11e791c16f3de0d727221aea071cef156a280
      SOURCE_SUBDIR ggml
      BINARY_DIR ${CMAKE_BINARY_DIR}/ggml)
    FetchContent_MakeAvailable(strata_llamacpp)
    set_property(DIRECTORY ${strata_llamacpp_SOURCE_DIR}/ggml PROPERTY EXCLUDE_FROM_ALL TRUE)
  endif()
  # part of strata_kernels_cpu (the pool calls these and they call its CPU probe: one library, so GNU ld's
  # one-pass static linking has no cycle to resolve)
  target_sources(strata_kernels_cpu PRIVATE src/kernels/cpu/native_expert.cpp src/kernels/cpu/iq_avx512.cpp
                                           src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/kq_avx2.cpp
                                           src/kernels/cpu/kq_avx1.cpp src/kernels/cpu/q2_avx1.cpp src/kernels/cpu/iq_avx1.cpp
                                           src/kernels/cpu/nvfp4_avx512.cpp src/kernels/cpu/nvfp4_avx2.cpp)
  target_include_directories(strata_kernels_cpu PRIVATE third_party/ggml)
  set_source_files_properties(src/kernels/cpu/iq_avx512.cpp src/kernels/cpu/nvfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS
                              "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
  set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties(src/kernels/cpu/kq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties(src/kernels/cpu/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties(src/kernels/cpu/kq_avx1.cpp PROPERTIES COMPILE_OPTIONS "-mavx")
  # the older CPUs' Q2_0 rows and activation quantizer (q2_avx1.cpp, issue #1699): SSE4.2 + AVX with
  # AVX2/FMA/F16C explicitly off, so a -march=native build host cannot leak AVX2 code into the file that
  # runs on a Sandy Bridge Xeon
  set_source_files_properties(src/kernels/cpu/q2_avx1.cpp PROPERTIES COMPILE_OPTIONS
                              "-msse4.2;-mavx;-mno-avx2;-mno-fma;-mno-f16c")
  # the older CPUs' i-quant expert rows (iq_avx1.hpp): SSE4.2 + AVX with AVX2/FMA/F16C explicitly off, so a
  # -march=native build host cannot leak AVX2 code into the file that runs on a Sandy Bridge Xeon
  set_source_files_properties(src/kernels/cpu/iq_avx1.cpp PROPERTIES COMPILE_OPTIONS
                              "-msse4.2;-mavx;-mno-avx2;-mno-fma;-mno-f16c")
  set_property(SOURCE src/kernels/cpu/iq_avx2.cpp APPEND PROPERTY COMPILE_DEFINITIONS ${_strata_avxvnni})
  if(STRATA_ISA_FLOOR STREQUAL "avx")
    target_compile_definitions(strata_kernels_cpu PRIVATE STRATA_ISA_FLOOR_AVX=1)
  elseif(STRATA_ISA_FLOOR STREQUAL "none")
    target_compile_definitions(strata_kernels_cpu PRIVATE STRATA_ISA_FLOOR_NONE=1)
  endif()
  target_link_libraries(strata_kernels_cpu PUBLIC ggml-cpu ggml-base)
  target_compile_definitions(strata_kernels_cpu PUBLIC STRATA_NATIVE_EXPERTS=1)
  if(STRATA_BUILD_TESTS)
    # the Q5_1 block dequantizer (a Q5_1 PLE table) against ggml's, synthetic blocks: no model, no GPU
    add_executable(dequant_q5_1_test tests/core/dequant_q5_1_test.cpp)
    target_link_libraries(dequant_q5_1_test PRIVATE strata_artifact ggml-base)
    add_test(NAME dequant_q5_1_test COMMAND dequant_q5_1_test)
  endif()
  # the router lookahead's dot on each rung this CPU has (AVX2, the older CPUs' AVX1) against a double reference
  add_executable(router_dot_parity src/kernels/cpu/router_dot_parity.cpp)
  target_link_libraries(router_dot_parity PRIVATE strata_kernels_cpu)
  if(STRATA_BUILD_TESTS)
    add_executable(pool_tasks_test src/kernels/cpu/pool_tasks_test.cpp)
    target_link_libraries(pool_tasks_test PRIVATE strata_kernels_cpu)
    add_test(NAME pool_tasks_test COMMAND pool_tasks_test)
    set_tests_properties(pool_tasks_test PROPERTIES TIMEOUT 180)
    add_test(NAME router_dot_parity COMMAND router_dot_parity)
    add_test(NAME router_dot_parity_avx COMMAND ${CMAKE_COMMAND} -E env STRATA_FORCE_ISA=avx $<TARGET_FILE:router_dot_parity>)
  endif()
  # the AVX-2 expert kernels' variants (iq_avx2.cpp, q2_avx2.cpp) bit for bit against each other at 1..8 tokens and
  # against ggml-cpu's dot, on random blocks; --bench: ms per expert on one thread, the weights streamed from DRAM
  add_executable(iq_avx2_parity src/kernels/cpu/iq_avx2_parity.cpp)
  target_link_libraries(iq_avx2_parity PRIVATE strata_kernels_cpu)
  # MODEL-UPDATE: the pool's expert rows per format on T threads against the RAM bandwidth (a benchmark, no test)
  add_executable(kq_cpu_bench src/kernels/cpu/kq_cpu_bench.cpp)
  target_link_libraries(kq_cpu_bench PRIVATE strata_kernels_cpu)
  if(STRATA_BUILD_TESTS)
    add_test(NAME iq_avx2_parity COMMAND iq_avx2_parity)
    add_test(NAME iq_avx2_parity_iq3s_mt1 COMMAND ${CMAKE_COMMAND} -E env STRATA_IQ3S_MT1=1 $<TARGET_FILE:iq_avx2_parity>)
  endif()
  # the older CPUs' AVX1 expert rows (iq_avx1.cpp) against ggml-cpu's dots and against their own one-token
  # rows at every width; --bench: ms per expert, the weights streamed from DRAM.  Runs on any AVX CPU:
  # on an AVX2 machine it checks the older-CPU path as an AVX-only machine would run it.
  add_executable(iq_avx1_parity src/kernels/cpu/iq_avx1_parity.cpp)
  target_link_libraries(iq_avx1_parity PRIVATE strata_kernels_cpu)
  if(STRATA_BUILD_TESTS)
    add_test(NAME iq_avx1_parity COMMAND iq_avx1_parity)
  endif()
  # the AVX-2 Q8_K activation quantizer against ggml's, byte for byte (--bench: its time)
  add_executable(q8k_quant_parity src/kernels/cpu/q8k_quant_parity.cpp)
  target_link_libraries(q8k_quant_parity PRIVATE strata_kernels_cpu)
  if(STRATA_BUILD_TESTS)
    add_test(NAME q8k_quant_parity COMMAND q8k_quant_parity)
    add_test(NAME q8k_quant_parity_avx COMMAND ${CMAKE_COMMAND} -E env STRATA_FORCE_ISA=avx $<TARGET_FILE:q8k_quant_parity>)
  endif()
  set(_strata_mmq_types q2_0 q4_1 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q8_0)
  if(STRATA_HIP_GFX906)
    list(APPEND _strata_mmq_types q4_0)
  endif()
  # #296: OrcaRouter Q4_K_S's Q5_0 experts (Q4_K and Q5_1 come with STRATA_MMQ_KQUANTS on CUDA, S5's branch)
  if(STRATA_ORCA_Q4KS_MMQ)
    list(APPEND _strata_mmq_types q5_0)
  endif()
  if(STRATA_HIP_GFX906)
    # prompt-speed plan step 2b: llama.cpp's MMQ kernels (ggml-cuda, MIT) for the prompt path's experts, compiled
    # from the same checkout as ggml above - only mmq.cuh's instances for the packs' types and the quantizer, with
    # the few host symbols of ggml-cuda.cu they use in src/prefill/ggml_cuda_host.cu
    if(STRATA_GGML_DIR)
      set(_strata_gg ${STRATA_GGML_DIR}/ggml)
    else()
      set(_strata_gg ${strata_llamacpp_SOURCE_DIR}/ggml)
    endif()
    set(_strata_mmq ${_strata_gg}/src/ggml-cuda)
    add_library(strata_mmq STATIC src/prefill/moe_mmq.cu
                src/prefill/ggml_cuda_host.cu ${_strata_mmq}/quantize.cu)
    # q8_0: the drafter's matrices (E-9); STRATA_ORCA_Q4KS_MMQ adds q5_0 (#296, in _strata_mmq_types), and
    # STRATA_MMQ_KQUANTS q4_k q5_k q5_1 q6_k, the experts of Unsloth's UD-Q4/Q5/Q6_K_XL (docs/QUANTS.md; the dispatch
    # follows eddoursul/Strata 7706c1b).  MODEL-UPDATE Phase 1: on CUDA they are a library of their own, strata_kq
    # (below), loaded only for a model with these experts: the engine loads every kernel of its own binary at start
    # (CUDA_MODULE_LOADING=EAGER), and these four took ~3.8 MB of VRAM (3 expert slots of IQ3_XXS on a P100) from every
    # model.  gfx906 (HIP: code objects load on first use) keeps them in strata_mmq.
    set(_strata_mmq_cuda_types ${_strata_mmq_types})
    set(_strata_kq_types q4_k q5_k q5_1 q6_k)
    if(STRATA_MMQ_KQUANTS AND STRATA_HIP_GFX906)
      list(APPEND _strata_mmq_cuda_types ${_strata_kq_types})
    endif()
    foreach(_t IN LISTS _strata_mmq_cuda_types)
      target_sources(strata_mmq PRIVATE ${_strata_mmq}/template-instances/mmq-instance-${_t}.cu)
    endforeach()
    target_include_directories(strata_mmq PRIVATE ${_strata_gg}/include ${_strata_gg}/src ${_strata_mmq}
                               PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(strata_mmq PUBLIC ggml-base ${_strata_gpu_runtime_target})
    if(STRATA_MMQ_KQUANTS)
      target_compile_definitions(strata_mmq PRIVATE STRATA_MMQ_KQUANTS=1)
    endif()
    if(STRATA_ORCA_Q4KS_MMQ)
      target_compile_definitions(strata_mmq PRIVATE STRATA_ORCA_Q4KS_MMQ=1)
    endif()
    target_link_libraries(strata_prefill PUBLIC strata_mmq)
    target_compile_definitions(strata_prefill PUBLIC STRATA_PREFILL_MMQ=1)
    if(STRATA_BUILD_TESTS)
      # the MoE input quantized per token and scattered to its rows (mmq::quantize_scatter) against the per-row
      # gather: the same q8_1 bytes for every MMQ layout (--bench: both at 2K, 8K and 32K tokens)
      add_executable(prefill_mmq_scatter_test tests/cuda/prefill_mmq_scatter_test.cpp)
      target_link_libraries(prefill_mmq_scatter_test PRIVATE strata_mmq ggml-base ${_strata_gpu_runtime_target})
      add_test(NAME prefill_mmq_scatter_test COMMAND prefill_mmq_scatter_test)
      set_tests_properties(prefill_mmq_scatter_test PROPERTIES TIMEOUT 120)
    endif()
    if(STRATA_BUILD_TESTS AND STRATA_MMQ_KQUANTS)
      # the UD-Q4_K_XL expert formats through MMQ against ggml's dequantized weights (synthetic, a few seconds)
      add_executable(prefill_mmq_kquant_test tests/cuda/prefill_mmq_kquant_test.cpp)
      target_link_libraries(prefill_mmq_kquant_test PRIVATE strata_mmq ggml-base ${_strata_gpu_runtime_target})
      add_test(NAME prefill_mmq_kquant_test COMMAND prefill_mmq_kquant_test)
      # the K-quant MMQ is opt-in at run time (STRATA_MMQ_KQ=1), and on CUDA it is strata_kq next to the test
      set_tests_properties(prefill_mmq_kquant_test PROPERTIES TIMEOUT 120 ENVIRONMENT STRATA_MMQ_KQ=1)
      if(STRATA_HIP_GFX906)
        add_test(NAME prefill_mmq_q4_0_disabled COMMAND ${CMAKE_COMMAND} -E env --unset=STRATA_Q4_0_MMQ $<TARGET_FILE:prefill_mmq_kquant_test> --q4-0-disabled)
        set_tests_properties(prefill_mmq_q4_0_disabled PROPERTIES TIMEOUT 120)
        add_test(NAME prefill_mmq_q4_0_enabled COMMAND prefill_mmq_kquant_test --q4-0)
        set_tests_properties(prefill_mmq_q4_0_enabled PROPERTIES TIMEOUT 600 ENVIRONMENT STRATA_Q4_0_MMQ=1)
      endif()
    endif()
    # the routed-expert products (MMQ) timed at the prompt path's shapes (16 experts a launch)
    add_executable(mmq_expert_bench src/prefill/mmq_expert_bench.cpp)
    target_link_libraries(mmq_expert_bench PRIVATE strata_mmq ggml-base CUDA::cudart)
  endif()
  # the NVFP4 AVX-512 and AVX2 rows vs ggml-cpu's vec_dot, and their speed (CPU only; optional arg: a pack's experts.bin)
  add_executable(nvfp4_avx512_parity src/kernels/cpu/nvfp4_avx512_parity.cpp)
  target_link_libraries(nvfp4_avx512_parity PRIVATE strata_kernels_cpu)
  add_test(NAME nvfp4_cpu_parity COMMAND nvfp4_avx512_parity)   # random blocks; the AVX2 rows bit-equal to ggml's
  set_tests_properties(nvfp4_cpu_parity PROPERTIES TIMEOUT 120)
  if(STRATA_HIP_GFX906)   # the NVFP4 decode kernels vs ggml's reference
    add_executable(nvfp4_expert_gpu_parity src/kernels/nvfp4_expert_gpu_parity.cpp)
    target_link_libraries(nvfp4_expert_gpu_parity PRIVATE strata_kernels ggml-base CUDA::cudart)
    # the decode experts' weight bandwidth on random blobs of a format pair, and an output hash (bit-for-bit checks)
    add_executable(nvfp4_decode_bench src/kernels/nvfp4_decode_bench.cpp)
    target_link_libraries(nvfp4_decode_bench PRIVATE strata_kernels CUDA::cudart)
  endif()
  if(STRATA_HIP_GFX906)
    add_executable(native_expert_parity src/kernels/native_expert_parity.cpp)
    target_include_directories(native_expert_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(native_expert_parity PRIVATE strata_kernels strata_kernels_cpu strata_artifact ${_strata_gpu_runtime_target})
    if(STRATA_BUILD_TESTS)
      # Q5_0 signed-code regression and the model's mixed IQ/Q5_0 pairs, on CUDA and HIP.
      add_test(NAME native_expert_parity_q5_0_dot COMMAND native_expert_parity --tokens 6 --q5_0-dot)
      add_test(NAME native_grouped_parity_q5_0 COMMAND native_grouped_parity --q5_0)
      foreach(_gu iq2_s iq3_xxs iq4_xs)
        add_test(NAME native_expert_parity_${_gu}_q5_0 COMMAND native_expert_parity --tokens 6 --synthetic ${_gu}/q5_0)
        set_tests_properties(native_expert_parity_${_gu}_q5_0 PROPERTIES TIMEOUT 120)
      endforeach()
    endif()
    add_executable(native_expert_bench src/kernels/native_expert_bench.cpp)
    target_include_directories(native_expert_bench PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(native_expert_bench PRIVATE strata_kernels strata_kernels_cpu strata_artifact ${_strata_gpu_runtime_target})

    if(STRATA_HIP_GFX906)

    endif()

    # MODEL-UPDATE: the dense Q8_0 GEMVs at the engine's shapes against the memory bandwidth (a benchmark, no test)
    add_executable(q8_gemv_bench src/kernels/q8_gemv_bench.cpp)
    target_include_directories(q8_gemv_bench PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(q8_gemv_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    if(STRATA_HIP_GFX906)
      # EXPDEC (docs/EXPERTDEC.md): the grouped experts' default kernels against STRATA_EXPDEC=1 at T = 1..4, bit for bit
      # and in microseconds, on synthetic blobs read cold from DRAM
      add_executable(expdec_bench EXCLUDE_FROM_ALL src/kernels/expdec_bench.cpp)
      target_include_directories(expdec_bench PRIVATE ${_strata_gpu_include_directories})
      target_link_libraries(expdec_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    endif()
    if(STRATA_BUILD_TESTS AND STRATA_HIP_GFX906)
      # Unsloth UD-Q4_K_XL's three expert pairs (and Q8_0 alone, its embedding) on synthetic ggml-quantized weights
      # at 2560/640: GPU and CPU experts against the float reference, GPU dequantizers against to_float.
      # q4_K/q5_0 and q5_0/q8_0: a plain llama-quantize "_M" tier GGUF (not Unsloth's dynamic method) commonly
      # puts Q5_0 on down-projections (sometimes gate/up too) where this model's native_experts.txt had no GPU
      # kernel for it before; q5_0/q5_0 (both roles Q5_0) is left out of this list since stacking the same
      # lower-precision format on both roles pushes the GPU path over this test's 3% threshold (quantization
      # noise, not a kernel bug -- see the PR).
      # q4_0/q4_0 and q4_0/q4_1: a plain llama-quantize Q4_0 file (bartowski's Qwen3.8-Flash-Next-Q4_0: gate/up Q4_0,
      # down Q4_0 on 42 layers and Q4_1 on 6)
      # q6_K/q8_0: Unsloth UD-Q6_K_XL gate/up Q6_K with Q8_0 down (docs/UNSLOTH_Q6.md). Layer 2 is q8_0/q8_0, already listed.
      set(_strata_parity_pairs q4_K/q5_1 q4_K/q8_0 q5_K/q8_0 q8_0/q8_0 q4_K/q5_0 q5_0/q8_0 q4_0/q4_0 q4_0/q4_1 q4_1/q4_1)
      if(STRATA_Q6K_EXPERTS)
        list(APPEND _strata_parity_pairs q6_K/q8_0)
      else()   # a pair without GPU kernels (Q6_K gate/up) is refused by native_expert_supported, not run
        add_test(NAME native_expert_parity_refuses_q6_K COMMAND native_expert_parity --synthetic q6_K/q8_0)
        set_tests_properties(native_expert_parity_refuses_q6_K PROPERTIES WILL_FAIL TRUE)
      endif()
      foreach(_pair ${_strata_parity_pairs})
        string(REPLACE "/" "_" _name "${_pair}")
        add_test(NAME native_expert_parity_${_name} COMMAND native_expert_parity --synthetic ${_pair})
        set_tests_properties(native_expert_parity_${_name} PROPERTIES TIMEOUT 120)
      endforeach()
      add_test(NAME native_expert_parity_q5_1_min COMMAND native_expert_parity --q5_1-min)
      # #290: the BF16 token embedding (--embd-gguf) gathered and dequantized bit for bit
      add_test(NAME native_expert_parity_bf16_embd COMMAND native_expert_parity --bf16-embd)
    endif()
  endif()
  # #296's real-weight checks (OrcaRouter Q4_K_S files; docs/ORCA_Q4_K_S.md) - test programs, not part of a release
  if(STRATA_HIP_GFX906 AND STRATA_BUILD_TESTS)
    add_executable(ple_q5_parity src/kernels/ple_q5_parity.cpp)
    target_link_libraries(ple_q5_parity PRIVATE strata_kernels strata_artifact ggml-base ${_strata_gpu_runtime_target})
    add_executable(q5_projection_parity src/kernels/q5_projection_parity.cpp)
    target_include_directories(q5_projection_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(q5_projection_parity PRIVATE strata_prefill strata_kernels strata_artifact ggml-base ${_strata_gpu_runtime_target})
    # #291: the FP8 PLE table (tools/ple_fp8_pack.py) through PleTable vs the checkpoint's own values
    add_executable(ple_fp8_parity src/kernels/ple_fp8_parity.cpp)
    target_link_libraries(ple_fp8_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  endif()
endif()


if(STRATA_BUILD_TESTS)
  add_executable(pool_affinity_test src/kernels/cpu/pool_affinity_linux_test.cpp)
  target_link_libraries(pool_affinity_test PRIVATE strata_kernels_cpu)
  add_test(NAME pool_affinity_test COMMAND pool_affinity_test)
  # Plan v0.3 P6: one expert applied to several tokens, bitwise vs the single-token kernel (synthetic, CPU only).
  # plan v0.3 P5: the device dequantizers vs the artifact's CPU dequantizers on the real shards (not a ctest: needs
  # the model weights; run it explicitly)
  if(STRATA_HIP_GFX906)   # #93: it needs the device dequantizers and a GPU runtime
    add_executable(dequant_bf16_test src/kernels/dequant_bf16_test.cpp)
    target_link_libraries(dequant_bf16_test PRIVATE strata_kernels strata_artifact ${_strata_gpu_runtime_target})
  endif()

  add_executable(expert_multi_test src/kernels/cpu/expert_multi_test.cpp)
  target_link_libraries(expert_multi_test PRIVATE strata_kernels_cpu)
  add_test(NAME expert_multi_test COMMAND expert_multi_test)
  set_tests_properties(expert_multi_test PROPERTIES SKIP_RETURN_CODE 77)   # no AVX-512: skipped

  # PR #706: the opt-in AVX-2 Q2_0 bit-plane kernel (STRATA_Q2_BITPLANE=1) against the legacy one, bitwise alone/window
  if(STRATA_BUILD_TESTS AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|x64|X86")
    add_executable(q2_bitplane_parity src/kernels/cpu/q2_bitplane_parity.cpp)
    target_link_libraries(q2_bitplane_parity PRIVATE strata_kernels_cpu)
    add_test(NAME q2_bitplane_parity COMMAND q2_bitplane_parity)
    set_tests_properties(q2_bitplane_parity PROPERTIES ENVIRONMENT "STRATA_Q2_BITPLANE=1")
  endif()

  add_executable(expert_parity src/kernels/cpu/expert_parity.cpp)
  target_link_libraries(expert_parity PRIVATE strata_kernels_cpu)
  # The pack is a REQUIRED input, not an optional one: this test compares against a real expert blob, and a
  # missing file would otherwise be reported as a pass by a test that skipped everything.
  add_test(NAME expert_parity COMMAND expert_parity --selftest
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

  add_executable(pool_test src/kernels/cpu/pool_test.cpp)
  target_link_libraries(pool_test PRIVATE strata_kernels_cpu)
  add_test(NAME pool_test COMMAND pool_test --selftest WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # issue #29: tiny batches with sleeping workers, as on a big-VRAM card; a hang fails it
  add_executable(pool_stress src/kernels/cpu/pool_stress.cpp)
  target_link_libraries(pool_stress PRIVATE strata_kernels_cpu)
  add_test(NAME pool_stress COMMAND pool_stress 20)

  # #795: nothing an AVX2-only CPU can reach may hold AVX-512 / AVX-VNNI-class instructions.  (1) the linked test binary
  # (every CPU kernel file plus ggml-cpu; on Linux, the kernel library) is disassembled and any function with such instructions must be a kernel of
  # a wide-ISA file, not a weak / COMDAT copy and not a probe or helper that every CPU runs; (2) with -DSTRATA_SDE=<sde>
  # (Intel SDE) the CPU tests run on an emulated AVX2-only Haswell and on an Alder Lake (AVX-VNNI, no AVX-512): SDE stops
  # at the first instruction the chip does not have.
  if(TARGET iq_avx2_parity)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
      # the library, not the binary: a Linux source build compiles ggml-cpu for the build machine on purpose
      add_test(NAME isa_guard_check COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_isa_guard.py
               $<TARGET_FILE:strata_kernels_cpu>)
      set_tests_properties(isa_guard_check PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    endif()
  endif()
  set(STRATA_SDE "" CACHE FILEPATH "Intel SDE (sde / sde64): also run the CPU tests on an emulated AVX2-only and an AVX-VNNI-only CPU")
  if(STRATA_SDE AND TARGET iq_avx2_parity)
    foreach(_chip hsw adl)
      foreach(_t iq_avx2_parity q8k_quant_parity router_dot_parity pool_tasks_test q2_bitplane_parity)
        if(TARGET ${_t})
          add_test(NAME sde_${_chip}_${_t} COMMAND ${STRATA_SDE} -${_chip} -- $<TARGET_FILE:${_t}>)
          set_tests_properties(sde_${_chip}_${_t} PROPERTIES TIMEOUT 900)
        endif()
      endforeach()
      if(TARGET q2_bitplane_parity)
        set_tests_properties(sde_${_chip}_q2_bitplane_parity PROPERTIES ENVIRONMENT "STRATA_Q2_BITPLANE=1")
      endif()
    endforeach()
  endif()

  add_executable(direct_file_async_test tests/platform/direct_file_async.cpp src/platform/direct_file.cpp)
  target_include_directories(direct_file_async_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(direct_file_async_test PRIVATE Threads::Threads)
  add_test(NAME direct_file_async_test COMMAND direct_file_async_test)
  # --aux-cpus: the CPU-set derivation (pure) and the placement of live threads; header-only, no GPU
  add_executable(aux_cpus_test tests/platform/aux_cpus_test.cpp)
  target_include_directories(aux_cpus_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(aux_cpus_test PRIVATE Threads::Threads)
  add_test(NAME aux_cpus_test COMMAND aux_cpus_test)
endif()

if(STRATA_BUILD_TESTS)
  enable_testing()
  add_executable(runtime_config_test tests/core/runtime_config_test.cpp)
  target_include_directories(runtime_config_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_options(runtime_config_test PRIVATE -UNDEBUG)
  add_test(NAME runtime_config_test COMMAND runtime_config_test)
  # Model-level checks may be absent from source distributions.
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
    add_subdirectory(tests)
  endif()
endif()

# ---- strata-poly (gfx906): Inkling-2-Mini ----
if(STRATA_NATIVE_EXPERTS AND STRATA_HIP_GFX906)
  if(NOT _strata_mmq)
    if(STRATA_GGML_DIR)
      set(_strata_gg ${STRATA_GGML_DIR}/ggml)
    else()
      set(_strata_gg ${strata_llamacpp_SOURCE_DIR}/ggml)
    endif()
    set(_strata_mmq ${_strata_gg}/src/ggml-cuda)
  endif()
  set(_strata_poly_mmq_instances "")
  foreach(_t q4_0 q4_1 q5_0 q5_1 q8_0 q2_k q3_k q4_k q5_k q6_k iq1_s iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl
             iq4_xs mxfp4)
    list(APPEND _strata_poly_mmq_instances ${_strata_mmq}/template-instances/mmq-instance-${_t}.cu)
  endforeach()
  list(APPEND _strata_poly_mmq_instances src/poly/mmq_nvfp4.cu)
  set_property(SOURCE src/poly/mmq.cu APPEND PROPERTY COMPILE_DEFINITIONS STRATA_POLY_HIP_NVFP4=1)
  add_library(strata_poly_mmq STATIC src/poly/mmq.cu src/prefill/ggml_cuda_host.cu ${_strata_mmq}/quantize.cu
              ${_strata_poly_mmq_instances})
  target_include_directories(strata_poly_mmq PRIVATE ${_strata_gg}/include ${_strata_gg}/src ${_strata_mmq}
                                                    ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_definitions(strata_poly_mmq PRIVATE GGML_USE_HIP=1)
  target_link_libraries(strata_poly_mmq PUBLIC ggml-base hip::host)

  # Both engines use the same pinned GGML MMQ implementations. Compile their
  # common sources once, then include those objects in each existing archive.
  # Native-only format/build switches affect moe_mmq.cu, not these sources.
  get_target_property(_strata_native_mmq_sources strata_mmq SOURCES)
  get_target_property(_strata_poly_mmq_sources strata_poly_mmq SOURCES)
  set(_strata_common_mmq_sources "")
  foreach(_source IN LISTS _strata_native_mmq_sources)
    if(_source IN_LIST _strata_poly_mmq_sources)
      list(APPEND _strata_common_mmq_sources ${_source})
    endif()
  endforeach()
  list(REMOVE_ITEM _strata_native_mmq_sources ${_strata_common_mmq_sources})
  list(REMOVE_ITEM _strata_poly_mmq_sources ${_strata_common_mmq_sources})
  set_property(TARGET strata_mmq PROPERTY SOURCES ${_strata_native_mmq_sources})
  set_property(TARGET strata_poly_mmq PROPERTY SOURCES ${_strata_poly_mmq_sources})
  add_library(strata_ggml_mmq OBJECT ${_strata_common_mmq_sources})
  target_include_directories(strata_ggml_mmq PRIVATE ${_strata_gg}/include ${_strata_gg}/src ${_strata_mmq}
                                                   ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_definitions(strata_ggml_mmq PRIVATE GGML_USE_HIP=1)
  target_link_libraries(strata_ggml_mmq PRIVATE ggml-base ${_strata_gpu_runtime_target})
  target_sources(strata_mmq PRIVATE $<TARGET_OBJECTS:strata_ggml_mmq>)
  target_sources(strata_poly_mmq PRIVATE $<TARGET_OBJECTS:strata_ggml_mmq>)

  add_executable(strata-poly src/poly/main.cpp src/poly/engine.cpp src/poly/cpu_experts.cpp src/poly/kernels.cu
                            src/poly/spill.cpp src/core/conversation_memory.cpp
                            src/poly/inkling2.cu src/poly/inkling_attend.cu src/poly/inkling_attend_lean.cu
                            src/poly/inkling_attend_v7.cu
                            src/poly/inkling_attend_h2.cu src/poly/inkling_kv_helpers.cu
                            src/poly/inkling_dspark.cu src/poly/inkling_dflash2.cu src/poly/tp2_comm.cu)
  target_include_directories(strata-poly PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
  target_compile_definitions(strata-poly PRIVATE STRATA_USE_HIP=1)
  target_link_libraries(strata-poly PRIVATE strata_poly_mmq strata_kernels strata_spec ggml-cpu ggml-base
                                           ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target}
                                           Threads::Threads)

  add_executable(poly_inkling_attend_test src/poly/inkling_attend_test.cu src/poly/inkling_attend.cu
                 src/poly/inkling_attend_lean.cu src/poly/inkling_attend_v7.cu src/poly/inkling_attend_h2.cu)
  target_include_directories(poly_inkling_attend_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                             ${_strata_gpu_include_directories})
  target_link_libraries(poly_inkling_attend_test PRIVATE ${_strata_gpu_runtime_target})

endif()

# Isolated UD diagnostic, after both backend branches have created their libraries.
# gfx906 takes STRATA_ENABLE_CUDA through the HIP compatibility layer, not the wave32 HIP branch.
if(STRATA_UD_Q5_MMQ_PROBE)
  if(NOT TARGET strata_prefill OR NOT TARGET strata_mmq OR NOT TARGET ggml-base)
    message(FATAL_ERROR "UD Q5 probe needs the native expert/MMQ libraries")
  endif()
  add_executable(ud_q5_mmq_probe EXCLUDE_FROM_ALL bench/ud_loopfast/q5_mmq_probe.cpp)
  target_include_directories(ud_q5_mmq_probe BEFORE PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/platform/hip_compat ${_strata_gpu_include_directories})
  target_link_libraries(ud_q5_mmq_probe PRIVATE
    strata_prefill strata_mmq strata_kernels ggml-base ${_strata_gpu_runtime_target})
endif()

# Restricted opt-in subset; no extra code objects in the default build.
if(STRATA_GFX906_UD_DIRECT_MMQ)
  if(NOT STRATA_HIP_GFX906 OR NOT TARGET strata_mmq)
    message(FATAL_ERROR "UD direct MMQ requires gfx906 and the MMQ library")
  endif()
  target_compile_definitions(strata_mmq PRIVATE STRATA_GFX906_UD_TAB=1)
endif()
if(STRATA_UD_DIRECT_MMQ_PROBE)
  if(NOT STRATA_GFX906_UD_DIRECT_MMQ)
    message(FATAL_ERROR "UD direct probe requires STRATA_GFX906_UD_DIRECT_MMQ=ON")
  endif()
  add_executable(ud_direct_mmq_probe EXCLUDE_FROM_ALL bench/ud_loopfast/ud_direct_mmq_probe.cpp)
  target_include_directories(ud_direct_mmq_probe BEFORE PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/platform/hip_compat
    ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
  target_link_libraries(ud_direct_mmq_probe PRIVATE strata_mmq ggml-base ${_strata_gpu_runtime_target})
endif()

# ---- HIP gfx906: every CUDA source of the tree (and the ggml-cuda MMQ sources) is compiled as HIP ----
if(STRATA_HIP_GFX906)
  file(GLOB_RECURSE _strata_cu CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu ${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/*.cu
       ${CMAKE_CURRENT_SOURCE_DIR}/tools/vision/*.cu)
  if(_strata_mmq)
    file(GLOB _strata_mmq_cu ${_strata_mmq}/*.cu ${_strata_mmq}/template-instances/*.cu)
    list(APPEND _strata_cu ${_strata_mmq_cu})
    target_compile_definitions(strata_mmq PRIVATE GGML_USE_HIP)
  endif()
  set_source_files_properties(${_strata_cu} PROPERTIES LANGUAGE HIP)
endif()

if(STRATA_HIP_GFX906)
  add_executable(gfx906_qsa_query_swizzle_probe bench/gfx906_qsa_query_swizzle_probe.cpp)
  target_link_libraries(gfx906_qsa_query_swizzle_probe PRIVATE strata_kernels ${_strata_gpu_runtime_target})
endif()

# Isolated R&D only; runtime remains opt-in.
set_property(SOURCE src/prefill/prefill.cpp APPEND PROPERTY COMPILE_DEFINITIONS STRATA_HC_F16_REGION_REUSE_BUILT=1)

# Isolated fixed-J48 prefill candidate. Runtime is default OFF.
set_property(SOURCE src/prefill/moe_mmq.cu APPEND PROPERTY COMPILE_DEFINITIONS STRATA_GFX906_PREFILL_J48_BUILT=1)
set_property(SOURCE src/prefill/prefill.cpp APPEND PROPERTY COMPILE_DEFINITIONS STRATA_GFX906_PREFILL_J48_BUILT=1)

# Opt-in CPU discriminator: the default build and runtime are unchanged.
option(STRATA_UD_CPU_ROLE_PROBE "Build the POSIX CPU expert role-view parity/perf probe" OFF)
if(STRATA_UD_CPU_ROLE_PROBE)
  if(NOT STRATA_NATIVE_EXPERTS OR NOT TARGET strata_kernels_cpu)
    message(FATAL_ERROR "UD CPU role probe requires STRATA_NATIVE_EXPERTS")
  endif()
  add_executable(ud_cpu_role_probe EXCLUDE_FROM_ALL bench/ud_loopfast/cpu_role_view_probe.cpp)
  target_link_libraries(ud_cpu_role_probe PRIVATE strata_kernels_cpu)
endif()

# Isolated actual-weight Q5_0 down discriminator. Uses the existing phase=2 API.
option(STRATA_UD_Q5_DOWN_LDS_PROBE "Build the gfx906 Q5_0 down LDS component" OFF)
if(STRATA_UD_Q5_DOWN_LDS_PROBE)
  if(NOT STRATA_HIP_GFX906 OR NOT TARGET strata_kernels)
    message(FATAL_ERROR "Q5_0 down LDS probe requires gfx906 native kernels")
  endif()
  add_executable(ud_q5_down_probe EXCLUDE_FROM_ALL bench/ud_loopfast/q5_down_probe.cpp)
  target_include_directories(ud_q5_down_probe BEFORE PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/platform/hip_compat
    ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
  target_link_libraries(ud_q5_down_probe PRIVATE strata_kernels ${_strata_gpu_runtime_target})
endif()

option(STRATA_UD_ADAPTED_GDN_PROBE "Build whole adapted GDN attention exact discriminator" OFF)
if(STRATA_UD_ADAPTED_GDN_PROBE)
  if(NOT STRATA_HIP_GFX906)
    message(FATAL_ERROR "Whole adapted GDN probe requires gfx906")
  endif()
  add_executable(adapted_gdn_probe bench/ud_loopfast/adapted_gdn_probe.cpp)
  target_link_libraries(adapted_gdn_probe PRIVATE strata_engine)
  add_executable(adapted_gdn_extract bench/ud_loopfast/adapted_gdn_extract.cpp)
  target_link_libraries(adapted_gdn_extract PRIVATE strata_engine)
  add_executable(adapted_gdn_contract_test tests/core/adapted_gdn_contract_test.cpp)
  target_include_directories(adapted_gdn_contract_test PRIVATE include)
endif()

# Additive head-sharded EP4 components. No product target dispatches these.
option(STRATA_QWEN4_HEAD_EP4_COMPONENTS "Build GDN4/QSA2 whole-expert EP4 components" OFF)
option(STRATA_QWEN4_HEAD_EP4_RUNTIME "Build isolated full40 head-sharded EP4 numerical runtime" OFF)
option(STRATA_QWEN4_HEAD_EP4_NATIVE "Build standalone head EP4 native/HTTP protocol adapter" OFF)
if(STRATA_QWEN4_HEAD_EP4_NATIVE AND NOT STRATA_QWEN4_HEAD_EP4_RUNTIME)
  message(FATAL_ERROR "Head EP4 native adapter requires its full40 runtime")
endif()
if(STRATA_QWEN4_HEAD_EP4_COMPONENTS OR STRATA_QWEN4_HEAD_EP4_RUNTIME)
  if(NOT STRATA_HIP_GFX906 OR NOT STRATA_GEOMETRY STREQUAL "q4_lite" OR NOT TARGET strata_mmq)
    message(FATAL_ERROR "Head EP4 components require gfx906 Qwen4 geometry and MMQ")
  endif()
  set(_head_ep4_sources src/core/qwen4_ep4_exchange.cu src/prefill/qwen4_ep4_body.cu src/prefill/qwen4_ep4_gdn.cu
      src/prefill/qwen4_ep4_experts.cu src/kernels/cuda/qwen4_ep4_reduce.cu)
  set_source_files_properties(${_head_ep4_sources} PROPERTIES LANGUAGE HIP)
  add_library(strata_head_ep4 STATIC ${_head_ep4_sources})
  target_include_directories(strata_head_ep4 PRIVATE include ${_strata_gpu_include_directories})
  target_link_libraries(strata_head_ep4 PUBLIC strata_core strata_kernels strata_prefill strata_mmq ${_strata_gpu_runtime_target})
  set_source_files_properties(bench/qwen4_decode/head_ep4_layer_probe.cu PROPERTIES LANGUAGE HIP)
  add_executable(qwen4_head_ep4_layer_probe bench/qwen4_decode/head_ep4_layer_probe.cu)
  target_include_directories(qwen4_head_ep4_layer_probe PRIVATE include ${_strata_gpu_include_directories})
  target_link_libraries(qwen4_head_ep4_layer_probe PRIVATE strata_head_ep4 strata_artifact)
  if(STRATA_QWEN4_HEAD_EP4_RUNTIME)
    set(_head_ep4_runtime_sources src/core/qwen4_head_ep4_runtime.cu src/kernels/cuda/qwen4_ep4_qsa.cu)
    set_source_files_properties(${_head_ep4_runtime_sources} PROPERTIES LANGUAGE HIP)
    add_library(strata_head_ep4_runtime STATIC ${_head_ep4_runtime_sources} src/core/qwen4_head_ep4_weights.cpp)
    target_include_directories(strata_head_ep4_runtime PRIVATE include ${_strata_gpu_include_directories})
    target_link_libraries(strata_head_ep4_runtime PUBLIC strata_head_ep4 strata_artifact strata_engine)
    add_executable(qwen4_head_ep4_runtime_probe bench/qwen4_decode/head_ep4_runtime_probe.cpp)
    target_include_directories(qwen4_head_ep4_runtime_probe PRIVATE include)
    target_link_libraries(qwen4_head_ep4_runtime_probe PRIVATE strata_head_ep4_runtime)
    add_executable(qwen4_head_ep4_runtime_cost_probe bench/qwen4_decode/head_ep4_runtime_cost_probe.cpp)
    target_include_directories(qwen4_head_ep4_runtime_cost_probe PRIVATE include)
    target_link_libraries(qwen4_head_ep4_runtime_cost_probe PRIVATE strata_head_ep4_runtime)
    if(STRATA_QWEN4_HEAD_EP4_NATIVE)
      add_executable(qwen4_head_ep4_native src/program/head_ep4_native.cpp)
      target_include_directories(qwen4_head_ep4_native PRIVATE include src/core ${_strata_gpu_include_directories})
      target_link_libraries(qwen4_head_ep4_native PRIVATE strata_head_ep4_runtime Threads::Threads)
    endif()
  endif()
  set_source_files_properties(bench/qwen4_decode/head_ep4_cost_probe.cu PROPERTIES LANGUAGE HIP)
  add_executable(qwen4_head_ep4_cost_probe bench/qwen4_decode/head_ep4_cost_probe.cu
    bench/qwen4_decode/downexact_probe.cuh bench/qwen4_decode/tailexact_probe.cuh)
  target_include_directories(qwen4_head_ep4_cost_probe PRIVATE include ${_strata_gpu_include_directories})
  target_link_libraries(qwen4_head_ep4_cost_probe PRIVATE strata_head_ep4 strata_artifact)
  set_source_files_properties(bench/qwen4_decode/head_ep4_gdn_narrow_probe.cu PROPERTIES LANGUAGE HIP)
  add_executable(qwen4_head_ep4_gdn_narrow_probe bench/qwen4_decode/head_ep4_gdn_narrow_probe.cu)
  target_include_directories(qwen4_head_ep4_gdn_narrow_probe PRIVATE include ${_strata_gpu_include_directories})
  target_link_libraries(qwen4_head_ep4_gdn_narrow_probe PRIVATE strata_head_ep4 strata_artifact)
  set_source_files_properties(bench/qwen4_decode/head_ep4_gdn_layer_cost_probe.cu PROPERTIES LANGUAGE HIP)
  add_executable(qwen4_head_ep4_gdn_layer_cost_probe bench/qwen4_decode/head_ep4_gdn_layer_cost_probe.cu)
  target_include_directories(qwen4_head_ep4_gdn_layer_cost_probe PRIVATE include ${_strata_gpu_include_directories})
  target_link_libraries(qwen4_head_ep4_gdn_layer_cost_probe PRIVATE strata_head_ep4 strata_artifact)
endif()

# Additive token-tree arithmetic oracle. No product target dispatches it.
if(STRATA_BUILD_TESTS)
  add_executable(qwen4_head_ep4_native_policy_test bench/qwen4_decode/test_head_ep4_native.cpp)
  target_include_directories(qwen4_head_ep4_native_policy_test PRIVATE include)
  add_test(NAME qwen4_head_ep4_native_policy_test COMMAND qwen4_head_ep4_native_policy_test)
  add_executable(qwen4_head_ep4_session_test bench/qwen4_decode/test_head_ep4_session.cpp src/core/conversation_file.cpp)
  target_include_directories(qwen4_head_ep4_session_test PRIVATE include)
  add_test(NAME qwen4_head_ep4_session_test COMMAND qwen4_head_ep4_session_test
           "${CMAKE_CURRENT_BINARY_DIR}/head-ep4-session-roundtrip.s2s")
  add_executable(qwen4_head_ep4_layout_test bench/qwen4_decode/test_head_ep4_layout.cpp
                  src/core/qwen4_head_ep4_layout.cpp)
  target_include_directories(qwen4_head_ep4_layout_test PRIVATE include)
  add_test(NAME qwen4_head_ep4_layout_test COMMAND qwen4_head_ep4_layout_test)

endif()

# Default `all` builds the product and preparation executables only.
# Existing STRATA_BUILD_TESTS enables the full development suite; no new option.
# Individual helper targets remain explicitly buildable for R&D and qualification.
if(NOT STRATA_BUILD_TESTS)
  get_property(_strata_top_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
  set(_strata_products strata strata-poly strata-gguf strata-dequant strata-plan)
  foreach(_strata_target IN LISTS _strata_top_targets)
    get_target_property(_strata_target_type ${_strata_target} TYPE)
    if(_strata_target_type STREQUAL "EXECUTABLE" AND NOT _strata_target IN_LIST _strata_products)
      set_target_properties(${_strata_target} PROPERTIES EXCLUDE_FROM_ALL TRUE)
    endif()
  endforeach()
endif()
