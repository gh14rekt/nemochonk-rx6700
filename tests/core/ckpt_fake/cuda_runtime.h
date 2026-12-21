#pragma once
// Only for resident_checkpoint_test.cpp. No DMA API provided.
#include <cstdlib>
using cudaStream_t = void*;
using cudaEvent_t = void*;
using cudaError_t = int;
constexpr int cudaSuccess = 0, cudaStreamNonBlocking = 1;
inline int device = 0;
inline size_t available = (size_t(512) << 20) + 1000000;
inline int sync_status = 0;
inline int sync_count = 0;
inline int cudaGetDevice(int* d) { *d = device; return 0; }
inline int cudaSetDevice(int d) { device = d; return 0; }
inline int cudaMemGetInfo(size_t* f, size_t* t) { *t = *f = available; return 0; }
inline int cudaMalloc(void** p, size_t n) { *p = std::malloc(n); return !*p; }
inline int cudaFree(void* p) { std::free(p); return 0; }
inline int cudaStreamCreateWithFlags(void** p, int flags) { *p = &device; return flags != cudaStreamNonBlocking; }
inline int cudaStreamDestroy(void*) { return 0; }
inline int cudaStreamSynchronize(void*) { ++sync_count; return sync_status; }
inline int cudaDeviceSynchronize() { return 0; }
using cudaGraphExec_t = void*;
