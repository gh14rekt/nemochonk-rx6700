#pragma once
// gfx906-only prototype: retain the mode reader and all external admission semantics.
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
namespace strata::core {
inline int dma_batch_mode(int default_mode = 0) {
    static const int mode = [default_mode] {
        const char* e = std::getenv("STRATA_DMA_BATCH");
        return e != nullptr && e[0] != '\0' ? std::atoi(e) : default_mode;
    }();
    return mode;
}
inline cudaError_t copy_blobs(void* const* dst, const void* const* src, const size_t* bytes, size_t n,
                              cudaStream_t stream, int batch_mode) {
    (void) batch_mode;
    for (size_t i=0;i<n;++i) {
        const auto e=cudaMemcpyAsync(dst[i],src[i],bytes[i],cudaMemcpyHostToDevice,stream);
        if(e!=cudaSuccess) return e;
    }
    return cudaSuccess;
}
inline cudaError_t copy_expert_blobs(uint8_t* dst, const uint8_t* const* src, int n, size_t bytes,
                                     cudaStream_t stream, int batch_mode) {
    (void) batch_mode;
    for(int i=0;i<n;++i) {
        const auto e=cudaMemcpyAsync(dst+(size_t)i*bytes,src[i],bytes,cudaMemcpyHostToDevice,stream);
        if(e!=cudaSuccess) return e;
    }
    return cudaSuccess;
}
}
