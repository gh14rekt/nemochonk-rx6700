// Whole-layer launch coalescing of the measured Qwen4 bucket prototype. The
// pinned mul_mat_q_process_tile body, per-original-group I/J and K order stay.
// Included in moe_mmq.cu's anonymous namespace, only for native gfx906 resident experts.
using Qwen4BucketPlan = detail::Qwen4BucketPlan;
using Qwen4BucketSet = detail::Qwen4BucketSet;

static_assert(sizeof(block_q8_0) == 34);
static_assert(sizeof(block_q8_1_mmq) == 144);
static_assert(sizeof(block_q4_K) == 144 && sizeof(block_q5_K) == 176 && sizeof(block_q6_K) == 210);
static_assert(sizeof(block_iq4_xs) == 136);

template<ggml_type T, int J>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(T,J,false),ggml_cuda_mmq_get_occupancy(T,J,false))
__global__ void gfx906_qwen4_bucket(Qwen4BucketPlan plan, const int* xq, const int32_t* bounds,
                                   const int32_t* ids, float* dst, int bpr, int total, int rows, int ld) {
    constexpr int I = ggml_cuda_mmq_get_I(T,J,false);
    static_assert(I == 64 || I == 128);
    static_assert(ggml_cuda_mmq_get_K_vram(T,J,false) == 256);
    static_assert(!ggml_cuda_mmq_get_stream_k(T,J,false));
    int lo = 0, hi = plan.n - 1;
    const int column = blockIdx.y;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (plan.prefix[mid] <= column) lo = mid; else hi = mid - 1;
    }
    const int e = plan.expert[lo];
    const int start = bounds[e] + (column - plan.prefix[lo]) * J;
    const int left = bounds[e + 1] - start;
    if (left <= 0) return;
    const int i = blockIdx.x * I;
    extern __shared__ int out_ids[];
    const int lane = threadIdx.y * 64 + threadIdx.x;
    if (lane < J) out_ids[lane] = lane < left ? ids[start + lane] : 0;
    __syncthreads();
    mul_mat_q_process_tile<T,J,false,false>((const char*)plan.weights[lo],i*bpr,
        xq + start * (sizeof(block_q8_1_mmq)/sizeof(int)),out_ids,dst+i,
        nullptr,nullptr,bpr,total,ld,rows-i-1,left-1,0,bpr);
}

LaunchReceipt qwen4_bucket_select(int type, int rows, int cc, size_t smpbo) {
    LaunchReceipt result;
    int tiles = INT_MAX;
    // The same first-minimum selector as run_qwen4_tab; no I64 or tile hint.
    for (int j = 8; j <= 128 && tiles > 1; j += 8) {
        const auto c = ggml_cuda_mmq_get_config((ggml_type)type,j,false,cc);
        if (c.type == GGML_TYPE_COUNT) continue;
        const size_t shared = mmq_get_nbytes_shared(c,cc);
        const int n = (rows + c.J - 1)/c.J;
        if (shared > smpbo || n >= tiles) continue;
        if (c.J != j || c.K_vram != 256 || c.stream_k || c.fallback) return {};
        result.i = c.I; result.j = j; result.threads = c.nthreads; result.shared_bytes = shared;
        tiles = n;
    }
    return result;
}

template<ggml_type T, int J>
void launch_qwen4_bucket(const Qwen4BucketRequest& r, bool down, const Qwen4BucketPlan& plan,
                          Qwen4BucketLaunch& receipt, cudaStream_t stream) {
    // The three-argument constexpr helpers are device-only. The host selector
    // already validated this exact type/J configuration before either product.
    const int I = receipt.tile.i;
    const int nth = receipt.tile.threads;
    const Product p = detail::qwen4_bucket_product(r,down);
    const dim3 grid(p.w_rows/I,plan.prefix[plan.n],1), threads(64,nth/64);
    gfx906_qwen4_bucket<T,J><<<grid,threads,receipt.tile.shared_bytes,stream>>>(
        plan,(const int*)p.xq,p.bounds,p.ids,p.dst,
        p.w_cols/ggml_blck_size(T),p.total_rows,p.w_rows,p.ld_dst);
    ck(cudaGetLastError(), "Qwen4 bucket launch");
    // Filled only after this exact launch was submitted successfully.
    receipt.launches = 1;
}

template<ggml_type T>
void launch_qwen4_bucket_set(const Qwen4BucketRequest& r, bool down, Qwen4BucketSet& set, cudaStream_t stream) {
    for (int wi = 0; wi < kQwen4BucketWidths; ++wi) if (set.plans[wi].n) {
#define QWEN4_BUCKET(J) case J: launch_qwen4_bucket<T,J>(r,down,set.plans[wi],set.launch[wi],stream); break
        if constexpr (T == GGML_TYPE_Q8_0) {
            if (detail::qwen4_bucket_widths[wi] > 64) {
                switch (detail::qwen4_bucket_widths[wi]) {
                    QWEN4_BUCKET(80); QWEN4_BUCKET(96); QWEN4_BUCKET(112); QWEN4_BUCKET(128);
                    default: GGML_ABORT("unexpected gfx906 Qwen4 Q8 bucket width");
                }
                continue;
            }
        }
        switch (detail::qwen4_bucket_widths[wi]) {
            QWEN4_BUCKET(8); QWEN4_BUCKET(16); QWEN4_BUCKET(24); QWEN4_BUCKET(32);
            QWEN4_BUCKET(40); QWEN4_BUCKET(48); QWEN4_BUCKET(64);
            default: GGML_ABORT("unexpected Qwen4 bucket width after preflight");
        }
#undef QWEN4_BUCKET
    }
}

void launch_qwen4_bucket_type(const Qwen4BucketRequest& r, bool down, Qwen4BucketSet& set, cudaStream_t stream) {
    switch (down ? r.down_type : r.gu_type) {
        case GGML_TYPE_Q8_0: launch_qwen4_bucket_set<GGML_TYPE_Q8_0>(r,down,set,stream); break;
        case GGML_TYPE_Q4_K: launch_qwen4_bucket_set<GGML_TYPE_Q4_K>(r,down,set,stream); break;
        case GGML_TYPE_Q5_K: launch_qwen4_bucket_set<GGML_TYPE_Q5_K>(r,down,set,stream); break;
        case GGML_TYPE_Q6_K: launch_qwen4_bucket_set<GGML_TYPE_Q6_K>(r,down,set,stream); break;
        case GGML_TYPE_IQ4_XS: launch_qwen4_bucket_set<GGML_TYPE_IQ4_XS>(r,down,set,stream); break;
        default: GGML_ABORT("unexpected Qwen4 bucket type after preflight");
    }
}
