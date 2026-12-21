// Native Qwen4 resident pointer tables. The numerical tile body and its J
// selector are the same pinned GGML MMQ implementation as the gathered arm.
// K is 2048 or 512, so no tile reads beyond a matrix; no cache guard/shadow.
struct Qwen4TilePlan {
    int prefix[kGatherGroupMax + 1] = {};
    int n = 0;
    bool compact = false;
};
template<ggml_type T, int J>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(T, J, false), ggml_cuda_mmq_get_occupancy(T, J, false))
__global__ void gfx906_qwen4_tab(WeightTab tab, Qwen4TilePlan plan, const int* xq, const int32_t* bounds,
                               const int32_t* ids, float* dst, int bpr,
                               int total, int rows, int ld) {
    constexpr int I = ggml_cuda_mmq_get_I(T, J, false);
    static_assert(I == 64 || I == 128);
    static_assert(ggml_cuda_mmq_get_K_vram(T, J, false) == 256);
    static_assert(!ggml_cuda_mmq_get_stream_k(T, J, false));
    int z = blockIdx.z, jt = blockIdx.y;
    if (plan.compact) {
        int lo = 0, hi = plan.n - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (plan.prefix[mid] <= jt) lo = mid; else hi = mid - 1;
        }
        z = lo;
        jt -= plan.prefix[z];
    }
    const int i = blockIdx.x * I;
    const int start = bounds[z] + jt * J;
    const int left = bounds[z + 1] - start;
    if (left <= 0) return;
    extern __shared__ int out_ids[];
    const int lane = threadIdx.y * 64 + threadIdx.x;
    if (lane < J) out_ids[lane] = lane < left ? ids[start + lane] : 0;
    __syncthreads();
    mul_mat_q_process_tile<T, J, false, false>((const char*)tab.p[z], i * bpr,
        xq + start * (sizeof(block_q8_1_mmq) / sizeof(int)), out_ids, dst + i,
        nullptr, nullptr, bpr, total, ld, rows - i - 1, left - 1, 0, bpr);
}

bool qwen4_tab_type(int type) {
    return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
           type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ4_XS;
}

bool qwen4_tab_config(int type, int64_t rows, int64_t cols) {
    if (!qwen4_tab_type(type) || !((rows == 1024 && cols == 2048) ||
                                 (rows == 2048 && cols == 512))) return false;
    const auto& info = ggml_cuda_info();
    if (info.device_count <= 0) return false;
    for (int id = 0; id < info.device_count; ++id) {
        const auto& d = info.devices[id];
        if (d.cc != GGML_CUDA_CC_VEGA20 || d.warp_size != 64) return false;
        bool any = false;
        for (int j = 8; j <= 128; j += 8) {
            const auto c = ggml_cuda_mmq_get_config((ggml_type)type, j, false, d.cc);
            if (c.type == GGML_TYPE_COUNT || mmq_get_nbytes_shared(c, d.cc) > d.smpbo) continue;
            any = true;
            // Q8_0 also has four wide, non-fallback GCN tiles. Verify the
            // pinned launch geometry before either direct or sorted use.
            if (type == GGML_TYPE_Q8_0 && (c.type != type || c.I != 128 ||
                c.nthreads != (j == 16 ? 256 : 512) || c.occupancy != 2 ||
                c.sram_layout != GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0)) return false;
            if ((j > 64 && (type != GGML_TYPE_Q8_0 || j % 16)) || j == 56 || c.J != j || (c.I != 64 && c.I != 128) ||
                c.K_vram != 256 || (c.nthreads != 256 && c.nthreads != 512) ||
                c.stream_k || c.fallback || rows % c.I || cols % c.K_vram) return false;
        }
        if (!any) return false;
    }
    return true;
}

template<ggml_type T>
void run_qwen4_tab(const mmq_args& a, const WeightTab& tab, const int32_t* host_bounds,
                   LaunchReceipt* receipt, cudaStream_t s) {
    const auto& d = ggml_cuda_info().devices[ggml_cuda_get_device()];
    int best = 0, ntiles = INT_MAX;
    size_t shared = 0;
    // Exactly the first-minimum ncols_opt selector of mul_mat_q_switch_J.
    for (int j = 8; j <= 128 && ntiles > 1; j += 8) {
        const auto c = ggml_cuda_mmq_get_config(T, j, false, d.cc);
        if (c.type == GGML_TYPE_COUNT) continue;
        const size_t bytes = mmq_get_nbytes_shared(c, d.cc);
        const int n = (a.ncols_opt + c.J - 1) / c.J;
        if (bytes <= d.smpbo && n < ntiles) { best = j; ntiles = n; shared = bytes; }
    }
    GGML_ASSERT(best > 0);
    Qwen4TilePlan plan;
    plan.n = a.nchannels_y;
    plan.compact = qwen4_compact_requested();
    if (plan.compact) {
        GGML_ASSERT(host_bounds && plan.n > 0 && plan.n <= kGatherGroupMax);
        for (int z = 0; z < plan.n; ++z) {
            const int rows = host_bounds[z + 1] - host_bounds[z];
            GGML_ASSERT(rows >= 0 && rows <= a.ncols_max);
            plan.prefix[z + 1] = plan.prefix[z] + (rows + best - 1) / best;
        }
        GGML_ASSERT(plan.prefix[plan.n] > 0);
    }
    auto launch = [&]<int J>() {
        const auto c = ggml_cuda_mmq_get_config(T, J, false, d.cc);
        const dim3 grid(a.nrows_x / c.I,
            plan.compact ? plan.prefix[plan.n] : (a.ncols_max + J - 1) / J,
            plan.compact ? 1 : a.nchannels_y);
        const dim3 threads(64, c.nthreads / 64);
        gfx906_qwen4_tab<T, J><<<grid, threads, shared, s>>>(tab, plan, a.y, a.expert_bounds,
            a.ids_dst, a.dst, a.stride_row_x, a.ncols_y, a.nrows_x, a.nrows_dst);
        if (receipt) {
            // Read only the caller's host mirror. No diagnostic GPU work or
            // synchronization; aggregate these after each owner chunk.
            GGML_ASSERT(host_bounds);
            uint64_t useful_columns = 0;
            for (int z = 0; z < plan.n; ++z) {
                const int rows = host_bounds[z + 1] - host_bounds[z];
                GGML_ASSERT(rows >= 0 && rows <= a.ncols_max);
                useful_columns += (rows + J - 1) / J;
            }
            receipt->i = c.I; receipt->j = J; receipt->threads = c.nthreads;
            receipt->compact = plan.compact; receipt->shared_bytes = shared;
            receipt->ctas = (uint64_t)grid.x * grid.y * grid.z;
            receipt->rectangular_ctas = (uint64_t)grid.x * ((a.ncols_max + J - 1) / J) * plan.n;
            receipt->useful_ctas = (uint64_t)grid.x * useful_columns;
        }
    };
#define QWEN4_TAB(J) case J: launch.template operator()<J>(); break
    if constexpr (T == GGML_TYPE_Q8_0) {
        if (best > 64) {
            switch (best) {
                QWEN4_TAB(80); QWEN4_TAB(96); QWEN4_TAB(112); QWEN4_TAB(128);
                default: GGML_ABORT("unexpected gfx906 Qwen4 Q8 pointer-table width");
            }
            return;
        }
    }
    switch (best) {
        QWEN4_TAB(8); QWEN4_TAB(16); QWEN4_TAB(24); QWEN4_TAB(32);
        QWEN4_TAB(40); QWEN4_TAB(48); QWEN4_TAB(64);
        default: GGML_ABORT("unexpected gfx906 Qwen4 pointer-table tile");
    }
#undef QWEN4_TAB
}
