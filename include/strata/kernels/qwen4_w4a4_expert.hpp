#pragma once

#include "strata/kernels/qwen4_affine_gu.hpp"
#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::kernels {

// Numerical profile qwen4-expert-affine-w4a4-midpoint-v1. The input model
// remains original Q4_K GU/Q5_K down, N2048/FF512 (layers8..31 of the retained
// target). Both matrix products consume signed-nibble activations, including
// prompt execution. No old-arithmetic wide fallback is part of this target.
constexpr const char* kQwen4W4A4Math = "qwen4-expert-affine-w4a4-midpoint-v1";
constexpr size_t kQwen4W4A4GuCodeBytes = 1048576;
constexpr size_t kQwen4W4A4GuAOffset = 1048576;
constexpr size_t kQwen4W4A4GuBOffset = 1310720;
constexpr size_t kQwen4W4A4GuBytes = 1572864;
constexpr size_t kQwen4W4A4DownCodeBytes = 524288;
constexpr size_t kQwen4W4A4DownAOffset = 524288;
constexpr size_t kQwen4W4A4DownBOffset = 655360;
constexpr size_t kQwen4W4A4DownBytes = 786432;
constexpr size_t kQwen4W4A4ExpertBytes = kQwen4W4A4GuBytes+kQwen4W4A4DownBytes;
constexpr size_t kQwen4W4A4OriginalExpertBytes = 1900544;
static_assert(kQwen4W4A4ExpertBytes-kQwen4W4A4OriginalExpertBytes==458752);

// One matrix: uint32 codes[rows,K/32,4], followed by float a and float b
// [rows,K/32]. Words pack eight consecutive signed nibbles, earliest K in the
// low nibble. GU has1024 rows, gate then up; down has2048 rows. All offsets are
// multiples of256. GU uses c=q4-8, a=RN(d*scale),
// b=RN(RN(8*a)-RN(dmin*min)). Down uses c=floor(q5/2)-8,
// a4=RN(2*a), b4=RN(RN(16.5*a)-RN(dmin*min)). Thus the new down's integer
// representative is2*floor(q5/2)+0.5, not the original Q5 value. This weight
// change and both A4 activations are explicit parts of the new target.
// Exact original geometry/extents, finite block scales, disjoint source/dest,
// and little-endian storage are required. No source bytes are modified.
bool qwen4_w4a4_pack_expert_v1(const void* original, size_t original_bytes,
                             const NativeExpertLayout& original_layout,
                             void* packed, size_t packed_bytes,
                             std::string& error);

// Experimental extension of Phase to the front-eight original IQ4_XS/Q5_K
// layers. The middle retains v1 packing; layers 32..39 retain original
// Q5_K/Q6_K. Runtime selection is explicit and default-off; quality is separate.
inline constexpr char kQwen4W4A4Front32Math[] = "qwen4-expert-phase-front32-iq4xs-affine16-v1";
inline constexpr char kQwen4W4A4Front32Coeff16Math[] = "qwen4-expert-phase-front32-coeff16-rne-v1";
inline constexpr size_t kQwen4W4A4Iq4XsGuRoleBytes = 557056;
inline constexpr size_t kQwen4W4A4Iq4XsExpertBytes = 1835008;

bool qwen4_w4a4_front32_source_layout(int layer, const NativeExpertLayout& original) noexcept;

// IQ4_XS codebook [-127,113] is mapped once to 16 equally spaced levels
// -127+16*q using nearest-even on (lut+127)/16. For the signed nibble q-8,
// a=16*dl and b=dl, with the original signed IQ4_XS group32 scale dl.
// This is an explicitly lossy new target, not a byte reinterpretation.
// Reject wrong layer/geometry/nonfinite input without modifying destination.
bool qwen4_w4a4_pack_front32_expert(int layer, const void* original, size_t original_bytes,
                                  const NativeExpertLayout& original_layout,
                                  void* packed, size_t packed_bytes, std::string& error);

// Finite A4 quantization, independently per32 original FP32 values:
// d=RN(max(abs(x))/7); q=clamp(RNE(x/d),-7,7). If d==0, q=d=0.
// The FP32 d is stored without conversion to fp16; sum is exact int16 sum(q).
// SoA: uint32 codes[capacity,K/32,4], float d[capacity,K/32],
// int16 sum[capacity,K/32]. Exactly1408B perN2048 row or352B perFF512 row,
// allocation rounded to256. Every prepared pointer must be16-byte aligned.
constexpr size_t qwen4_w4a4_activation_bytes(int capacity,int columns) noexcept {
    return capacity>0 && capacity<=65535 && (columns==2048 || columns==512)
        ? (size_t(capacity)*(size_t(columns)/2+size_t(columns/32)*6)+255)&~size_t(255) : 0;
}
struct Qwen4W4A4ActivationView {
    uint32_t* codes=nullptr;
    float* scale=nullptr;
    int16_t* sum=nullptr;
    int capacity=0;
    int groups=0;
};
inline Qwen4W4A4ActivationView qwen4_w4a4_activation_view(void* buffer,int capacity,int columns) noexcept {
    if(!buffer || !qwen4_w4a4_activation_bytes(capacity,columns))return {};
    auto* p=static_cast<uint8_t*>(buffer);const size_t count=size_t(capacity)*(columns/32);
    return {reinterpret_cast<uint32_t*>(p),reinterpret_cast<float*>(p+count*16),
            reinterpret_cast<int16_t*>(p+count*20),capacity,columns/32};
}

bool qwen4_w4a4_prepare_f32(const float* input,int rows,int columns,
                          void* prepared,int capacity,void* stream);

// Plans keep native first-seen/group-sorted contiguous entries. All bank
// pointers address the beginning of the new complete expert blob. Caps bound
// launches;1..256 groups and1..65535 entries. ent_tok=null means row=entry;
// otherwise it maps each grouped entry to the original input token row.
// Caller admits a valid plan, disjoint live allocations and finite input.
// Invalid-plan early returns are not an error-reporting/commit protocol.
// GU: logical32 lanes own one output row, group lane then lane+32, XOR
// reduction16,8,4,2,1. Down: logical16 lanes own a row, one group per lane,
// XOR8,4,2,1. Each group uses exact DOT8(c,q), then
// RN(d*FMA(a,float(dot),RN(b*sum(q)))); additions are explicit RN.
// Output GU uses the existing stride-only descriptor; it has no arithmetic
// identity itself. Output parts have row_stride>=2048; ent_dst=null is identity.
bool qwen4_w4a4_gu_grouped(const unsigned long long* group_ptr,
                          const int32_t* group_start,const int32_t* n_groups,
                          const int32_t* ent_tok,int cap_groups,int cap_entries,
                          const void* prepared,int activation_capacity,
                          Qwen4AffineGuOutput output,void* stream);
bool qwen4_w4a4_swiglu_grouped(Qwen4AffineGuOutput gu,
                              const int32_t* group_start,const int32_t* n_groups,
                              int cap_entries,void* hidden_prepared,void* stream);
bool qwen4_w4a4_down_grouped(const unsigned long long* group_ptr,
                            const int32_t* group_start,const int32_t* n_groups,
                            const int32_t* ent_dst,int cap_groups,int cap_entries,
                            const void* hidden_prepared,float* parts,
                            int64_t row_stride,void* stream);

// Experimental bulk dataflow: four activation rows shared by the output-row
// warps of a CTA. Per-row arithmetic/layout are unchanged. The W4A4 runtime
// uses this only for prompt slices T>=16; verifier/decode keep the narrow path.
bool qwen4_w4a4_gu_grouped_bulk4(const unsigned long long*,const int32_t*,const int32_t*,
                               const int32_t*,int,int,const void*,int,Qwen4AffineGuOutput,void*);
bool qwen4_w4a4_down_grouped_bulk4(const unsigned long long*,const int32_t*,const int32_t*,
                                 const int32_t*,int,int,const void*,float*,int64_t,void*);

} // namespace strata::kernels
