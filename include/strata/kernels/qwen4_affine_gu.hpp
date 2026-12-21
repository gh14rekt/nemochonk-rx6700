#pragma once

#include "strata/kernels/iq_kernels.hpp"
#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::kernels {

// Q4_K affine host conversion and grouped output layout shared by W4A4.
// Original quantization IDs retain their source format.
constexpr int kQwen4AffineN = 2048;
constexpr int kQwen4AffineFf = 512;
constexpr int kQwen4AffineRows = 1024; // gate rows, then up rows
constexpr int kQwen4AffineGroups = 64;
constexpr size_t kQwen4AffineCodeOffset = 0;
constexpr size_t kQwen4AffineAOffset = 1048576;
constexpr size_t kQwen4AffineBOffset = 1310720;
constexpr size_t kQwen4AffineSumOffset = 1572864;
constexpr size_t kQwen4AffineGuBytes = 1703936;
constexpr size_t kQwen4AffineOriginalGuBytes = 1179648;
static_assert(kQwen4AffineGuBytes-kQwen4AffineOriginalGuBytes == 524288);

// One expert's GU bank, four SoA planes, all offsets divisible by256:
// uint32 codes[1024,64,4], float a[1024,64], float b[1024,64],
// int16 sum_c[1024,64]. Each word packs eight consecutive signed 4-bit values
// c=q-8 (low nibble is the earliest K position). a=d*scale,
// b=round(round(8*a)-round(dmin*min)); sum_c is the exact sum of32 c codes.
// This pure CPU packer reads original native GU bytes and writes only the new
// GU plane. The owner appends the unchanged original down bytes separately.
// Source and destination must not overlap. It requires the complete original
// blob/layout and an exact-size GU destination, and reports errors explicitly.
bool qwen4_affine_pack_gu_v1(const void* original_blob, size_t source_bytes,
                           const NativeExpertLayout& original,
                           void* packed_gu, size_t packed_bytes,
                           std::string& error);

// Runtime [packedGU | unchanged original down]. This validates original
// Q4_K GU/Q5_K down geometry and returns the affine host layout used while preparing W4A4 banks.
// It does not change original quantization IDs.
bool qwen4_affine_runtime_layout(const NativeExpertLayout& original,
                                NativeExpertLayout& runtime) noexcept;

// Separate planes: gate/up base pointers, row_stride512,column_stride1.
// Native MMQ prefill GU: gate=GU,up=GU+512,row_stride1024,column_stride1.
// Element-interleaved layout: gate=GU,up=GU+1,row_stride1024,column_stride2.
// Strides count floats. All written elements must be disjoint; input/bank and
// output cannot alias. GU output row is the grouped entry index, not ent_dst.
struct Qwen4AffineGuOutput {
    float* gate = nullptr;
    float* up = nullptr;
    int64_t row_stride = 512;
    int column_stride = 1;
};

} // namespace strata::kernels
