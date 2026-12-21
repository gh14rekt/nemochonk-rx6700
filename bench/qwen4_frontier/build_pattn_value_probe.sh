#!/bin/sh
# Isolated standalone build only. Caller supplies a frozen source tree and owns
# source/ELF/toolchain binding and the hardware lease. No runtime or GPU launch.
set -eu
test "$#" -ge 2 && test "$#" -le 3
probe_source=$(CDPATH= cd -- "$1" && pwd)
probe_build=$2
probe_hipcc=${3:-hipcc}
test ! -e "$probe_build"
mkdir "$probe_build"
probe_build=$(CDPATH= cd -- "$probe_build" && pwd)
"$probe_hipcc" --version > "$probe_build/compiler.txt"
for probe_unit in qsa_pattn pattn_value_kernels; do
 if test "$probe_unit" = qsa_pattn; then
  probe_file=$probe_source/src/kernels/cuda/qsa_pattn.cu
 else
  probe_file=$probe_source/bench/qwen4_frontier/pattn_value_kernels.cu
 fi
 "$probe_hipcc" -x hip -std=c++17 -O3 -DNDEBUG --offload-arch=gfx906 \
  -DSTRATA_GEOMETRY_Q4_LITE=1 -DSTRATA_HIP_GFX906=1 -D__HIP_PLATFORM_AMD__=1 \
  -I"$probe_source/include/strata/platform/hip_compat" -I"$probe_source/include" \
  -c "$probe_file" -o "$probe_build/$probe_unit.o"
done
# HIP mode also supplies the SDK headers for this host-only translation unit.
# hipcc -x c++ does not do that for all relocatable ROCm installations.
"$probe_hipcc" -x hip --offload-arch=gfx906 -std=c++17 -O3 -DNDEBUG \
 -DSTRATA_GEOMETRY_Q4_LITE=1 -DSTRATA_HIP_GFX906=1 -D__HIP_PLATFORM_AMD__=1 \
 -I"$probe_source/include/strata/platform/hip_compat" -I"$probe_source/include" \
 -c "$probe_source/bench/qwen4_frontier/pattn_value_probe.cpp" -o "$probe_build/host.o"
c++ -std=c++17 -O3 -DNDEBUG -c "$probe_source/src/platform/glibc_sqrtf_compat.cpp" -o "$probe_build/sqrtf.o"
"$probe_hipcc" --offload-arch=gfx906 "$probe_build/qsa_pattn.o" "$probe_build/pattn_value_kernels.o" \
 "$probe_build/host.o" "$probe_build/sqrtf.o" -Wl,--wrap=sqrtf -o "$probe_build/qwen4_pattn_value_probe"
sha256sum "$probe_build/qwen4_pattn_value_probe" > "$probe_build/elf.sha256"
