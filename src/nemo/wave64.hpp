#pragma once
#include <hip/hip_runtime.h>

// gfx1031 in wave64 mode: DS_BPERMUTE addresses only the current 32-lane
// half. A 64-wide HIP shuffle therefore silently loses the other half.
// Keep the original reduction order. Only exchanges that can cross halves
// need LDS. Each wave owns disjoint slots, including in divergent workgroups.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1031__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-pragma"
#if __AMDGCN_WAVEFRONT_SIZE != 64
#error "Compile the Nemo graph with -mwavefrontsize64"
#endif
#pragma clang diagnostic pop
#endif
namespace nemo_wave {
#if defined(__gfx1031__)
__device__ __forceinline__ unsigned word(unsigned v,unsigned other) {
    __shared__ volatile unsigned scratch[1024];
    const unsigned i=threadIdx.x; // Nemo uses 1D workgroups
    scratch[i]=v;
    __builtin_amdgcn_wave_barrier();
    unsigned r=scratch[(i&~63u)+other];
    __builtin_amdgcn_wave_barrier();
    return r;
}
template<class T> __device__ __forceinline__ T fetch(T value,unsigned other) {
    static_assert(sizeof(T)==4 || sizeof(T)==8);
    unsigned bits[sizeof(T)/4];
    __builtin_memcpy(bits,&value,sizeof(value));
#pragma unroll
    for (unsigned i=0;i<sizeof(T)/4;++i) bits[i]=word(bits[i],other);
    __builtin_memcpy(&value,bits,sizeof(value));
    return value;
}
#endif
template<class T> __device__ __forceinline__ T exchange(T x,int mask,int width) {
#if defined(__gfx1031__)
    if (width==64 && mask==32) return fetch(x,(threadIdx.x&63)^32);
#endif
    return __shfl_xor(x,mask,width);
}
template<class T> __device__ __forceinline__ T down(T x,unsigned delta,int width) {
#if defined(__gfx1031__)
    const unsigned lane=threadIdx.x&63;
    if (width==64) return fetch(x,lane+delta<64?lane+delta:lane);
#endif
    return __shfl_down(x,delta,width);
}
template<class T> __device__ __forceinline__ T up(T x,unsigned delta,int width) {
#if defined(__gfx1031__)
    const unsigned lane=threadIdx.x&63;
    if (width==64) return fetch(x,lane>=delta?lane-delta:lane);
#endif
    return __shfl_up(x,delta,width);
}
}
