// Isolated opt-in extension of the gfx906 rectangular MoE scheduler.
// Arithmetic, shared layout and tile choice come from the same pinned mmq.cuh
// as gathered MMQ. This first discriminator covers IQ3_XXS GU + IQ4_NL/Q5_0 D.
// No new cache-slot guard; only the last 128 down rows use compact scratch.
struct UdDownTabs { WeightTab body, last128; };

bool ud_tab_requested() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MMQ_DIRECT_UD");
        return v && std::strcmp(v, "1") == 0;
    }();
    return on;
}

bool ud_tab_has_type(int t) {
    if (!ud_tab_requested()) return false;
    if (t != GGML_TYPE_IQ3_XXS && t != GGML_TYPE_IQ4_NL
#if defined(STRATA_ORCA_Q4KS_MMQ)
        && t != GGML_TYPE_Q5_0
#endif
        ) return false;
    const auto& info = ggml_cuda_info();
    for (int id = 0; id < info.device_count; ++id) {
        const auto& d = info.devices[id];
        if (d.cc != GGML_CUDA_CC_VEGA20 || d.warp_size != 64) return false;
        bool any = false;
        for (int j = 8; j <= 128; j += 8) {
            const auto c = ggml_cuda_mmq_get_config((ggml_type)t, j, false, d.cc);
            if (c.type == GGML_TYPE_COUNT || mmq_get_nbytes_shared(c, d.cc) > d.smpbo) continue;
            any = true;
            if (j > 64 || j == 56 || c.J != j || (c.I != 64 && c.I != 128) ||
                c.K_vram != 256 || (c.nthreads != 256 && c.nthreads != 512) ||
                c.sram_layout != GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0 || c.stream_k || c.fallback)
                return false;
        }
        if (!any) return false;
    }
    return info.device_count > 0;
}

template<ggml_type T, int J, typename Tabs>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(T, J, false), ggml_cuda_mmq_get_occupancy(T, J, false))
__global__ void gfx906_ud_tab(Tabs tab, const int* xq, const int32_t* bounds,
                              const int32_t* ids, float* dst, int bpr,
                              int total, int rows, int ld) {
    constexpr int I = ggml_cuda_mmq_get_I(T, J, false);
    static_assert(I == 64 || I == 128);
    static_assert(ggml_cuda_mmq_get_K_vram(T, J, false) == 256);
    static_assert(!ggml_cuda_mmq_get_stream_k(T, J, false));
    const int z = blockIdx.z, i = blockIdx.x * I;
    const int start = bounds[z] + (int)blockIdx.y * J;
    const int left = bounds[z + 1] - start;
    if (left <= 0) return;
    extern __shared__ int out_ids[];
    const int lane = threadIdx.y * 64 + threadIdx.x;
    if (lane < J) out_ids[lane] = lane < left ? ids[start + lane] : 0;
    __syncthreads();
    int offset = i * bpr;
    const void* weight;
    if constexpr (std::is_same_v<Tabs, UdDownTabs>) {
        const bool last = blockIdx.x + 1 == gridDim.x;
        weight = last ? tab.last128.p[z] : tab.body.p[z];
        // The shadow contains 128 rows independently of the chosen I.
        // An I64 final tile starts at the second half of that shadow.
        if (last) offset = (128 - I) * bpr;
    } else {
        weight = tab.p[z];
    }
    mul_mat_q_process_tile<T, J, false, false>((const char*)weight, offset,
        xq + start * (sizeof(block_q8_1_mmq) / sizeof(int)), out_ids, dst + i,
        nullptr, nullptr, bpr, total, ld, rows - i - 1, left - 1, 0, bpr);
}

template<ggml_type T, typename Tabs>
void run_ud_tab(const mmq_args& a, const Tabs& tab, cudaStream_t s) {
    const auto& d = ggml_cuda_info().devices[ggml_cuda_get_device()];
    int best = 0, ntiles = INT_MAX;
    size_t shared = 0;
    // Same first-minimum selector as mul_mat_q_switch_J. Do not force I64.
    for (int j = 8; j <= 128 && ntiles > 1; j += 8) {
        const auto c = ggml_cuda_mmq_get_config(T, j, false, d.cc);
        if (c.type == GGML_TYPE_COUNT) continue;
        const size_t bytes = mmq_get_nbytes_shared(c, d.cc);
        const int n = (a.ncols_opt + c.J - 1) / c.J;
        if (bytes <= d.smpbo && n < ntiles) { best = j; ntiles = n; shared = bytes; }
    }
    GGML_ASSERT(best > 0 && a.nrows_x % 128 == 0 && a.ids_dst && a.expert_bounds);
    auto launch = [&]<int J>() {
        const auto c = ggml_cuda_mmq_get_config(T, J, false, d.cc);
        const dim3 grid(a.nrows_x / c.I, (a.ncols_max + J - 1) / J, a.nchannels_y);
        const dim3 threads(64, c.nthreads / 64);
        gfx906_ud_tab<T, J><<<grid, threads, shared, s>>>(tab, a.y, a.expert_bounds,
            a.ids_dst, a.dst, a.stride_row_x, a.ncols_y, a.nrows_x, a.nrows_dst);
    };
#define UD_TAB(J) case J: launch.template operator()<J>(); break
    switch (best) {
        UD_TAB(8); UD_TAB(16); UD_TAB(24); UD_TAB(32); UD_TAB(40); UD_TAB(48); UD_TAB(64);
        default: GGML_ABORT("unexpected gfx906 UD pointer-table tile");
    }
#undef UD_TAB
}
