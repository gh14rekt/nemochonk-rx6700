#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::kernels {

// Research numerical targets qwen4-dense-sym-w4a{4,8}-v1. Original Q8_0
// weights are requantized per32 to signed[-7,7]. FP32 scales and int16 code
// sums accompany packed signed nibbles. No original MMQ parity is implied.
struct Qwen4DenseW4Layout {
    size_t groups=0, scale_offset=0, sum_offset=0, bytes=0;
};
inline Qwen4DenseW4Layout qwen4_dense_w4_layout(int k,int m) {
    if((k!=2048 && k!=4096) || m<1 || m>8192)return {};
    const size_t groups=size_t(k/32)*m;
    return {groups,16*groups,20*groups,22*groups};
}
inline size_t qwen4_dense_activation_bytes(int k,int rows,int bits) {
    if((k!=2048 && k!=4096) || rows<1 || rows>4096 || (bits!=4 && bits!=8))return 0;
    return size_t(k/32)*rows*(bits==8?36:20);
}

// Exact input/output extents and disjoint storage are mandatory. The original
// source is never edited. Each weight code uses integer nearest-even rounding
// of 7*q/max_abs(q); the scale is RN(half_d * RN(max_abs(q)/7)).
bool qwen4_dense_pack_w4(const void* q8_0,size_t source_bytes,int k,int m,
                        void* out,size_t out_bytes,std::string& error);

// Direct original activations, not an inherited Q8_1 image. Both modes clamp
// finite input magnitude at65504 before maxabs. A8 uses round-away Q8 codes
// and a half scale; A4 has nearest-even codes and an FP32 scale.
// Storage: packed high/signed-A4 words, A8 low words when present, FP32 scales.
bool qwen4_dense_prepare_f32(const float* x,int k,int rows,int bits,void* out,void* stream);
bool qwen4_dense_prepare_f16(const uint16_t* x,int k,int rows,int bits,void* out,void* stream);

// Explicit prompt arithmetic for qwen4-dense-w4a8-decode-w4f16-prefill-v1:
// expand this SAME W4 bank to row-major FP16 as RN16(RN32(scale * code)),
// then consume with the selected FP16-input/FP32-output GEMM. There is no
// original-Q8 fallback. The caller admits finite FP16-convertible weights
// and owns k*m*2 output bytes, disjoint from the exact packed bank extent.
bool qwen4_dense_w4_dequant_f16(const void* weights,uint16_t* out,
                               int k,int m,void* stream);
// Same-ELF scalar dataflow control for the component experiment.
bool qwen4_dense_w4_dequant_f16_scalar(const void* weights,uint16_t* out,
                                      int k,int m,void* stream);

// tile=0: T1..8, weights reused by all tokens of a logical32-lane row.
// tile=4: T1..8, full prepared activations staged once per CTA; fixed K.
// tile=5: T1..8, original narrow dataflow with an inspected 32-VGPR floor.
// tile=6: T1..8, shared narrow dataflow with the same 32-VGPR floor.
// tile=16: T1..4096, sixteen rows of activations reused in LDS, K32-group
// chunks. All entries use the same lane accumulation/XOR reduction order.
// Output row-major [T, ldy], m active values per row. Partial M/T tiles are
// supported; the caller owns the exact packed/activation extents above.
bool qwen4_dense_w4_mm(const void* weights,const void* prepared,float* out,
                      int k,int m,int rows,int ldy,int bits,int tile,void* stream);

} // namespace strata::kernels
