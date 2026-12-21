// src/kernels/gdn_front_floor_bench.cpp - Floor60: the installed GDN front projection (qkv 2048 -> 8192 and z 2048 ->
// 4096, Q8_0, one or two q8_1 activation rows) as the engine launches it, in a graph over rotating cold weight copies,
// with an output hash so STRATA_FLOOR_FRONT_MAP variants can be checked bitwise.  Needs STRATA_GDN_FRONT_DPP=1.
//
//     build/gdn_front_floor_bench [cold sets] [graph calls]
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(1); } }

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int cold = argc > 1 ? std::atoi(argv[1]) : 8, calls = argc > 2 ? std::atoi(argv[2]) : 48;
    const size_t qkv_b = (size_t) 8192 * 64 * 34, z_b = (size_t) 4096 * 64 * 34, x_b = (size_t) 2 * 64 * 36;
    std::mt19937 rng(5);
    std::vector<uint8_t> hq(qkv_b), hz(z_b), hx(x_b);
    auto fill_q80 = [&](std::vector<uint8_t>& v) {
        for (size_t b = 0; b < v.size() / 34; ++b) {
            const uint16_t d = 0x2000 + (rng() & 0x3ff);   // fp16 scales around 2^-7
            std::memcpy(&v[b * 34], &d, 2);
            for (int i = 0; i < 32; ++i) v[b * 34 + 2 + i] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
        }
    };
    fill_q80(hq); fill_q80(hz);
    for (size_t b = 0; b < hx.size() / 36; ++b) {
        const uint16_t d = 0x2400 + (rng() & 0x3ff), sm = 0x3c00;
        std::memcpy(&hx[b * 36], &d, 2); std::memcpy(&hx[b * 36 + 2], &sm, 2);
        for (int i = 0; i < 32; ++i) hx[b * 36 + 4 + i] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
    }
    std::vector<void*> cq(cold), cz(cold);
    for (int c = 0; c < cold; ++c) {
        ck(cudaMalloc(&cq[c], qkv_b), "malloc"); ck(cudaMalloc(&cz[c], z_b), "malloc");
        ck(cudaMemcpy(cq[c], hq.data(), qkv_b, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(cz[c], hz.data(), z_b, cudaMemcpyHostToDevice), "copy");
    }
    void* dx; float *dqkv, *dz;
    ck(cudaMalloc(&dx, x_b), "malloc"); ck(cudaMalloc((void**) &dqkv, 2 * 8192 * 4), "malloc"); ck(cudaMalloc((void**) &dz, 2 * 4096 * 4), "malloc");
    ck(cudaMemcpy(dx, hx.data(), x_b, cudaMemcpyHostToDevice), "copy");
    cudaStream_t s; ck(cudaStreamCreate(&s), "stream");
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int cols = 1; cols <= 2; ++cols) {
        cudaGraph_t g; cudaGraphExec_t ge;
        ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture");
        bool ok = true;
        for (int i = 0; i < calls; ++i) ok &= K::native_gdn_front(cq[i % cold], cz[i % cold], dx, dqkv, dz, cols, s);
        ck(cudaStreamEndCapture(s, &g), "end"); ck(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "inst");
        if (!ok) { std::printf("native_gdn_front refused\n"); return 1; }
        std::vector<double> us;
        for (int r = 0; r < 12; ++r) {
            cudaEventRecord(e0, s); ck(cudaGraphLaunch(ge, s), "launch"); cudaEventRecord(e1, s); ck(cudaEventSynchronize(e1), "sync");
            float ms; cudaEventElapsedTime(&ms, e0, e1); if (r >= 2) us.push_back(1e3 * ms / calls);
        }
        std::sort(us.begin(), us.end());
        std::vector<float> o(2 * 8192 + 2 * 4096);
        ck(cudaMemcpy(o.data(), dqkv, 2 * 8192 * 4, cudaMemcpyDeviceToHost), "copy");
        ck(cudaMemcpy(o.data() + 2 * 8192, dz, 2 * 4096 * 4, cudaMemcpyDeviceToHost), "copy");
        unsigned long long h = 1469598103934665603ull;
        for (size_t i = 0; i < (size_t) cols * 8192; ++i) { uint32_t u; std::memcpy(&u, &o[i], 4); h = (h ^ u) * 1099511628211ull; }
        for (size_t i = 0; i < (size_t) cols * 4096; ++i) { uint32_t u; std::memcpy(&u, &o[2 * 8192 + i], 4); h = (h ^ u) * 1099511628211ull; }
        const double mb = (qkv_b + z_b) / 1e6;
        std::printf("cols %d: %.2f us per front (%.1f MB, %.0f GB/s) hash %016llx\n", cols, us[us.size() / 2], mb, mb * 1e3 / us[us.size() / 2], h);
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    }
    return 0;
}
