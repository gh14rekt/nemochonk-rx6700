// src/kernels/hc_floor_bench.cpp - Floor60 P1: the hyper-connection read exactly as the installed engine launches it
// (STRATA_HC5_Q8 Tile32 forward/direct at T2, the one-kernel read at T1), timed inside a HIP graph over rotating
// cold weight copies, and - in a STRATA_HCPROF build - split per block from realtime stamps inside the kernel.
//
//     build/hc_floor_bench [cold sets] [graph calls] [profiled calls]
#include "strata/kernels/fused_gr.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;
#ifdef STRATA_HCPROF
namespace strata::kernels { void fused_gr_hcprof_read(unsigned long long* host, int n); }
#endif

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "hc_floor_bench %s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}
static uint16_t bf16(float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16); }
static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size() / 2]; }

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int cold = argc > 1 ? std::atoi(argv[1]) : 16, calls = argc > 2 ? std::atoi(argv[2]) : 64;
    const int prof = argc > 3 ? std::atoi(argv[3]) : 64;
    // the installed flags (swift-qwen4-35b-a3b-q8-orca3-vision-cache6-20261214-eos-v2.json); STRATA_HC_SPLIT unset = kHcOne
    if (!std::getenv("FLOOR_KEEP_ENV")) {
        setenv("STRATA_HC5_Q8", "1", 1); setenv("STRATA_HC_FORWARD_DIRECT", "1", 1); setenv("STRATA_HC_ONE_UPT", "1", 1);
        unsetenv("STRATA_HC_SPLIT");
    }
    K::fused_gr_check();
    const int N = strata::core::kCompiledGeometry.n_embd, HC = strata::core::kCompiledGeometry.hc;
    const int D = N * HC, LR = strata::core::kCompiledGeometry.hc_lr, TM = K::kFusedGrMaxT;
    std::printf("geometry N=%d HC=%d LR=%d cold=%d calls=%d\n", N, HC, LR, cold, calls);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> R((size_t) TM * D), bo((size_t) TM * N), inj((size_t) TM * HC), wn(D);
    for (auto& x : R) x = nd(rng);
    for (auto& x : bo) x = 0.5f * nd(rng);
    for (auto& x : inj) x = nd(rng);
    for (auto& x : wn) x = 1.f + 0.3f * nd(rng);
    std::vector<uint16_t> wd((size_t) LR * D), wu((size_t) D * LR), wi((size_t) HC * D);
    for (auto& x : wd) x = bf16(0.02f * nd(rng));
    for (auto& x : wu) x = bf16(0.05f * nd(rng));
    for (auto& x : wi) x = bf16(0.02f * nd(rng));
    float *dR, *dbo, *dinj, *dxn, *dlo, *drs, *dio, *dmix;
    unsigned* dsy;
    uint8_t* dqm;
    ck(cudaMalloc((void**) &dR, R.size() * 4), "malloc");
    ck(cudaMalloc((void**) &dbo, bo.size() * 4), "malloc");
    ck(cudaMalloc((void**) &dinj, inj.size() * 4), "malloc");
    ck(cudaMalloc((void**) &dxn, (size_t) TM * D * 4), "malloc");
    ck(cudaMalloc((void**) &dsy, K::kFusedGrSyncWords * 4), "malloc");
    ck(cudaMemset(dsy, 0, K::kFusedGrSyncWords * 4), "memset");
    ck(cudaMalloc((void**) &dlo, (size_t) TM * LR * 4), "malloc");
    ck(cudaMalloc((void**) &drs, (size_t) TM * HC * 4), "malloc");
    ck(cudaMalloc((void**) &dio, (size_t) TM * HC * 4), "malloc");
    ck(cudaMalloc((void**) &dmix, (size_t) TM * N * 4), "malloc");
    ck(cudaMalloc((void**) &dqm, (size_t) TM * (N / 32) * 36), "malloc");
    ck(cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dbo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dinj, inj.data(), inj.size() * 4, cudaMemcpyHostToDevice), "copy");
    std::vector<uint16_t*> cwd(cold), cwu(cold), cwi(cold), cpd(cold, nullptr), cpi(cold, nullptr);
    const bool pad = std::getenv("FLOOR_PAD") && std::getenv("FLOOR_PAD")[0] == '1';
    std::vector<float*> cwn(cold);
    for (int c = 0; c < cold; ++c) {
        ck(cudaMalloc((void**) &cwd[c], wd.size() * 2), "malloc");
        ck(cudaMalloc((void**) &cwu[c], wu.size() * 2), "malloc");
        ck(cudaMalloc((void**) &cwi[c], wi.size() * 2), "malloc");
        ck(cudaMalloc((void**) &cwn[c], wn.size() * 4), "malloc");
        ck(cudaMemcpy(cwu[c], wu.data(), wu.size() * 2, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(cwn[c], wn.data(), wn.size() * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(cwd[c], wd.data(), wd.size() * 2, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(cwi[c], wi.data(), wi.size() * 2, cudaMemcpyHostToDevice), "copy");
        if (pad) {   // the STRATA_HC_PAD layout: rows at D + 128 elements
            ck(cudaMalloc((void**) &cpd[c], (size_t) LR * (D + 128) * 2), "malloc");
            ck(cudaMalloc((void**) &cpi[c], (size_t) HC * (D + 128) * 2), "malloc");
            ck(cudaMemcpy2D(cpd[c], (D + 128) * 2, cwd[c], D * 2, D * 2, LR, cudaMemcpyDeviceToDevice), "copy2d");
            ck(cudaMemcpy2D(cpi[c], (D + 128) * 2, cwi[c], D * 2, D * 2, HC, cudaMemcpyDeviceToDevice), "copy2d");
        }
    }
    int wall = 0;
    hipDeviceGetAttribute(&wall, hipDeviceAttributeWallClockRate, 0);
    std::printf("wall clock %d kHz\n", wall);
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    std::vector<K::FusedGrArgs> as((size_t) cold * TM);
    for (int T = 1; T <= 3; ++T) {
        const bool q8 = T == 2;   // the engine hands Tile32 both q8_1 destinations (STRATA_QFUSE_HC=0 otherwise)
        for (int c = 0; c < cold; ++c)
            for (int t = 0; t < T; ++t) {
                K::FusedGrArgs& a = as[(size_t) c * TM + t];
                a = K::FusedGrArgs();
                a.R = dR + (size_t) t * D; a.R_out = dR + (size_t) t * D; a.apply = true;
                a.bo_prev = dbo + (size_t) t * N; a.inj_prev = dinj + (size_t) t * HC;
                a.w_norm = cwn[c]; a.w_down = cwd[c]; a.w_up = cwu[c]; a.w_inject = cwi[c];
                a.w_down_pad = cpd[c]; a.w_inject_pad = cpi[c];
                a.lo = dlo + (size_t) t * LR; a.rs = drs + (size_t) t * HC;
                a.inject_out = dio + (size_t) t * HC; a.mixed = dmix + (size_t) t * N;
                if (q8) a.q8_mixed = dqm + (size_t) t * (N / 32) * 36;
            }
        cudaGraph_t g;
        cudaGraphExec_t ge;
        bool qfused = false;
        ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture");
        for (int i = 0; i < calls; ++i)
            qfused = K::fused_gr_read_multi(&as[(size_t) (i % cold) * TM], T, dxn, s, nullptr, 0, dsy);
        ck(cudaStreamEndCapture(s, &g), "end capture");
        ck(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "instantiate");
        std::vector<double> us;
        for (int r = 0; r < 12; ++r) {
            cudaEventRecord(e0, s);
            ck(cudaGraphLaunch(ge, s), "launch");
            cudaEventRecord(e1, s);
            ck(cudaEventSynchronize(e1), "sync");
            float ms;
            cudaEventElapsedTime(&ms, e0, e1);
            if (r >= 2) us.push_back(1e3 * ms / calls);
        }
        std::printf("T %d graph cold: %.2f us/read (q8_1 fused %d)\n", T, med(us), (int) qfused);
        {   // output identity: one eager read from fresh R, FNV-1a over every output (compare across STRATA_HC_PRE runs)
            unsigned long long h = 1469598103934665603ull;
            for (int rep = 0; rep < 3; ++rep) {
                ck(cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice), "copy");
                ck(cudaMemset(dlo, 0xff, (size_t) TM * LR * 4), "memset"); ck(cudaMemset(drs, 0xff, (size_t) TM * HC * 4), "memset");
                ck(cudaMemset(dio, 0xff, (size_t) TM * HC * 4), "memset"); ck(cudaMemset(dmix, 0xff, (size_t) TM * N * 4), "memset");
                ck(cudaMemset(dqm, 0xff, (size_t) TM * (N / 32) * 36), "memset");
                K::fused_gr_read_multi(&as[(size_t) (rep % cold) * TM], T, dxn, s, nullptr, 0, dsy);
                ck(cudaStreamSynchronize(s), "sync");
                std::vector<unsigned char> o((size_t) T * (D + LR + 2 * HC + N) * 4 + (size_t) T * (N / 32) * 36);
                unsigned char* p = o.data();
                ck(cudaMemcpy(p, dR, (size_t) T * D * 4, cudaMemcpyDeviceToHost), "copy"); p += (size_t) T * D * 4;
                ck(cudaMemcpy(p, dlo, (size_t) T * LR * 4, cudaMemcpyDeviceToHost), "copy"); p += (size_t) T * LR * 4;
                ck(cudaMemcpy(p, drs, (size_t) T * HC * 4, cudaMemcpyDeviceToHost), "copy"); p += (size_t) T * HC * 4;
                ck(cudaMemcpy(p, dio, (size_t) T * HC * 4, cudaMemcpyDeviceToHost), "copy"); p += (size_t) T * HC * 4;
                ck(cudaMemcpy(p, dmix, (size_t) T * N * 4, cudaMemcpyDeviceToHost), "copy"); p += (size_t) T * N * 4;
                ck(cudaMemcpy(p, dqm, (size_t) T * (N / 32) * 36, cudaMemcpyDeviceToHost), "copy");
                if (!q8) std::memset(p, 0, (size_t) T * (N / 32) * 36);
                for (unsigned char c : o) h = (h ^ c) * 1099511628211ull;
            }
            std::printf("T %d output hash %016llx\n", T, h);
        }
        cudaGraphExecDestroy(ge);
        cudaGraphDestroy(g);
#ifdef STRATA_HCPROF
        // eager single reads, the stamps of the last one each time
        const int ONE_ND = LR / 8 + 1;
        std::vector<double> span, norm, dwait, dend, uwait, uend, disp;
        std::vector<unsigned long long> st(512 * 5);
        int nb = 0;
        for (int i = 0; i < prof; ++i) {
            K::fused_gr_read_multi(&as[(size_t) (i % cold) * TM], T, dxn, s, nullptr, 0, dsy);
            ck(cudaStreamSynchronize(s), "sync");
            K::fused_gr_hcprof_read(st.data(), 512 * 5);
            // the launch geometry: Tile32 (ONE_ND + 64) x 2 at T2, (ONE_ND + 128) x T otherwise
            nb = T == 2 ? (ONE_ND + N / 32) * 2 : (ONE_ND + N / 16) * T;
            if (T == 2 && std::getenv("FLOOR_NB2")) nb = std::atoi(std::getenv("FLOOR_NB2"));
            unsigned long long t0 = ~0ull, tmax = 0;
            for (int b = 0; b < nb; ++b) t0 = std::min(t0, st[b * 5]);
            const double tick = 1e3 / wall;   // us per tick
            double n1 = 0, dw = 0, de = 0, uw = 0, ue = 0, d0 = 0;
            std::vector<double> dws, uws;
            for (int b = 0; b < nb; ++b) {
                const unsigned long long* p = &st[b * 5];
                d0 = std::max(d0, (p[0] - t0) * tick);
                const int down_blocks = (T == 2 && std::getenv("FLOOR_NB2")) ? ONE_ND : ONE_ND * T;
                if (b < down_blocks) {
                    if (b % ONE_ND < HC && b < HC * T) n1 = std::max(n1, (p[1] - t0) * tick);
                    dws.push_back((p[2] - t0) * tick);
                    de = std::max(de, (p[3] - t0) * tick);
                } else {
                    uws.push_back((p[2] - t0) * tick);
                    ue = std::max(ue, (p[3] - t0) * tick);
                }
                for (int k = 0; k < 5; ++k) if (p[k] >= t0 && p[k] - t0 < 100000000ull) tmax = std::max(tmax, p[k]);
            }
            dw = med(dws); uw = med(uws);
            if (i >= 4) {
                span.push_back((tmax - t0) * tick); norm.push_back(n1); dwait.push_back(dw); dend.push_back(de);
                uwait.push_back(uw); uend.push_back(ue); disp.push_back(d0);
            }
        }
        std::printf("T %d stamps (%d blocks, us from first block start): last block start %.2f | norm signalled %.2f | "
                    "down released (median) %.2f | down done (last) %.2f | up released (median) %.2f | up done (last) %.2f | "
                    "span %.2f\n", T, nb, med(disp), med(norm), med(dwait), med(dend), med(uwait), med(uend), med(span));
#endif
    }
    return 0;
}
