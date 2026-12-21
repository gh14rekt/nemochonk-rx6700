#pragma once
#include "strata/kernels/qwen4_w4a4_expert.hpp"
namespace strata::kernels {
// Numerical successor: unchanged W4 midpoint weight payload, A4 scales/sums
// independently per16 values. Four DOT8 operations per32 weight values remain.
constexpr const char* kQwen4W4A4G16Math="qwen4-expert-affine-w4a4-g16-midpoint-v2";
// SoA: uint32 codes[capacity,K/16,2], float scale[capacity,K/16],
// int16 sum[capacity,K/16].1792B/N2048 row,448B/FF512 row, rounded to256.
constexpr size_t qwen4_w4a4_g16_activation_bytes(int capacity,int columns) noexcept {
    return capacity>0 && capacity<=65535 && (columns==2048 || columns==512)
        ? (size_t(capacity)*(size_t(columns)/2+size_t(columns/16)*6)+255)&~size_t(255) : 0;
}
struct Qwen4W4A4G16ActivationView {
    uint32_t* codes=nullptr;
    float* scale=nullptr;
    int16_t* sum=nullptr;
    int capacity=0;
    int groups=0;
};
inline Qwen4W4A4G16ActivationView qwen4_w4a4_g16_activation_view(void* buffer,int capacity,int columns) noexcept {
    if(!buffer || !qwen4_w4a4_g16_activation_bytes(capacity,columns))return {};
    auto* p=static_cast<uint8_t*>(buffer);const size_t count=size_t(capacity)*(columns/16);
    return {reinterpret_cast<uint32_t*>(p),reinterpret_cast<float*>(p+count*8),
            reinterpret_cast<int16_t*>(p+count*12),capacity,columns/16};
}

bool qwen4_w4a4_g16_prepare_f32(const float* input,int rows,int columns,
                          void* prepared,int capacity,void* stream);

// Plans keep native first-seen/group-sorted contiguous entries. All bank
// pointers address the beginning of the new complete expert blob. Caps bound
// launches;1..256 groups and1..65535 entries. ent_tok=null means row=entry;
// otherwise it maps each grouped entry to the original input token row.
// Caller admits a valid plan, disjoint live allocations and finite input.
// Invalid-plan early returns are not an error-reporting/commit protocol.
// Weight groups retain32 values, original affine coefficients and row XOR
// order. Each group sums two16-value DOT8 affine partials with independent
// FP32 activation scales and exact integer sums; additions are explicit RN.
// Output GU uses the existing stride-only descriptor; it has no arithmetic
// identity itself. Output parts have row_stride>=2048; ent_dst=null is identity.
bool qwen4_w4a4_g16_gu_grouped(const unsigned long long* group_ptr,
                          const int32_t* group_start,const int32_t* n_groups,
                          const int32_t* ent_tok,int cap_groups,int cap_entries,
                          const void* prepared,int activation_capacity,
                          Qwen4AffineGuOutput output,void* stream);
bool qwen4_w4a4_g16_swiglu_grouped(Qwen4AffineGuOutput gu,
                              const int32_t* group_start,const int32_t* n_groups,
                              int cap_entries,void* hidden_prepared,void* stream);
bool qwen4_w4a4_g16_down_grouped(const unsigned long long* group_ptr,
                            const int32_t* group_start,const int32_t* n_groups,
                            const int32_t* ent_dst,int cap_groups,int cap_entries,
                            const void* hidden_prepared,float* parts,
                            int64_t row_stride,void* stream);

// Experimental bulk dataflow: four activation rows shared by the output-row
// warps of a CTA. Per-row arithmetic/layout are unchanged. The W4A4 runtime
// uses this only for prompt slices T>=16; verifier/decode keep the narrow path.
bool qwen4_w4a4_g16_gu_grouped_bulk4(const unsigned long long*,const int32_t*,const int32_t*,
                               const int32_t*,int,int,const void*,int,Qwen4AffineGuOutput,void*);
bool qwen4_w4a4_g16_down_grouped_bulk4(const unsigned long long*,const int32_t*,const int32_t*,
                                 const int32_t*,int,int,const void*,float*,int64_t,void*);

} // namespace strata::kernels
