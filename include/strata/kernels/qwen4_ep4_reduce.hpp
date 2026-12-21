#pragma once
#include <cstdint>
namespace strata::kernels {
inline constexpr const char* kQwen4EP4LocalMath="qwen4-ep4-top8-firstmul-fma-v1";
inline constexpr const char* kQwen4EP4ReduceMath="qwen4-ep4-f32-pairtree-v1";
// Element strides. Down outputs are unweighted [T][8][2048] original slots.
// Only slots with valid ids[t,s] in [0,256) and ids[t,s]%4==rank are read.
// Other slots may be stale/uninitialized. First owned product RN32, subsequent
// owned products FMA32 in ascending original slot order; empty ranks write +0.
// N=2048, T=1..512. No shared expert enters this operation.
struct Qwen4EP4Top8Strides {
 int64_t part_slot=2048, part_token=8*2048;
 int64_t probability_token=8, id_token=8, output_token=2048;
};
bool qwen4_ep4_accumulate_top8(const float* unweighted_parts,
 const float* probabilities,const int32_t* expert_ids,float* output,
 int tokens,int rank,Qwen4EP4Top8Strides strides,void* stream);
// Host scalar pointers, not a device array. Inactive mask bits contribute +0
// without reading their pointer (including stale nonnull pointers).
// QSA2 mask=0110; GDN4/MoE mask=1111. RN32 tree ((p0+p1)+(p2+p3)).
// Caller adds shared output exactly once AFTER this tree.
// Output disjoint from active inputs. Strides in float elements. N=2048,T=1..512.
// Both APIs require an ordered nonnull stream; no allocation/sync/peer management.
bool qwen4_ep4_reduce4(const float* p0,const float* p1,const float* p2,
 const float* p3,unsigned active_mask,float* output,int tokens,
 int64_t input_token_stride,int64_t output_token_stride,void* stream);
}
