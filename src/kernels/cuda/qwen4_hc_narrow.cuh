// Included inside strata::kernels after the unchanged norm/up kernels.
// Explicit component variants and a default-off measured down-only policy.
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
namespace {
static_assert(N == 2048 && HC == 4 && LR == 256);

template<int T, int BT, int TILE>
__device__ __forceinline__ void q4_hc_stage(const GrMulti& m, int h, float4* dst) {
    for (int i = int(threadIdx.x); i < T * (TILE / 4); i += BT) {
        const int token = i / (TILE / 4), part = i % (TILE / 4);
        const float* src = m.xn + size_t(token) * D + size_t(h) * TILE + part * 4;
        // The same planar float4 layout as stage_htile, including its bank
        // mapping; only the tile extent and cooperating block size differ.
        dst[size_t(token) * (TILE / 4) + (part & 1) * (TILE / 8) + (part >> 1)] =
            *reinterpret_cast<const float4*>(src);
    }
}

template<int T, int BT, int TILE>
__global__ void __launch_bounds__(BT) q4_hc_down_rows_kernel(GrMulti m) {
    static_assert(BT == 64 || BT == 128);
    static_assert(TILE % 256 == 0 && D % TILE == 0);
    constexpr int W = BT / 32, Q = TILE / 256, NTILES = D / TILE;
    extern __shared__ __align__(16) float4 tiles[];
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    const int global_row = int(blockIdx.x) * W + warp;
    const bool inject = global_row >= LR;
    const int row = inject ? global_row - LR : global_row;
    const bool active = global_row < LR + HC && (!inject || m.a[0].w_inject);
    const uint16_t* matrix = inject && active ? m.a[0].w_inject : m.a[0].w_down;
    const auto* weights = reinterpret_cast<const uint4*>(matrix + size_t(active ? row : 0) * D);
    constexpr size_t buffer = size_t(T) * (TILE / 4);
    uint4 current[Q], next[Q];
    float acc[T] = {};
    if (active) {
#pragma unroll
        for (int q = 0; q < Q; ++q) current[q] = __ldg(weights + lane + 32 * q);
    }
    q4_hc_stage<T,BT,TILE>(m, 0, tiles);
    q4_hc_stage<T,BT,TILE>(m, 1, tiles + buffer);
#pragma unroll 1
    for (int h = 0; h < NTILES; ++h) {
        if (active && h + 1 < NTILES) {
#pragma unroll
            for (int q = 0; q < Q; ++q)
                next[q] = __ldg(weights + (h + 1) * (TILE / 8) + lane + 32 * q);
        }
        __syncthreads();
        const float4* tile = tiles + (h & 1) * buffer;
        if (active) {
#pragma unroll
            for (int q = 0; q < Q; ++q) {
                const int chunk = lane + 32 * q;
                const Bf16x8 w = unpack8(current[q]);
#pragma unroll
                for (int token = 0; token < T; ++token) {
                    const float4* x = tile + size_t(token) * (TILE / 4);
                    // h/q still visits lane, lane+32, lane+64, ... in order.
                    // Each term is the same eight ordered FMAs as staged down.
                    acc[token] += dot8u(w, x[chunk], x[TILE / 8 + chunk]);
                }
            }
        }
        __syncthreads();
        if (h + 2 < NTILES) q4_hc_stage<T,BT,TILE>(m, h + 2, tiles + (h & 1) * buffer);
        if (active && h + 1 < NTILES) {
#pragma unroll
            for (int q = 0; q < Q; ++q) current[q] = next[q];
        }
    }
    if (!active) return;
#pragma unroll
    for (int token = 0; token < T; ++token) {
        const float sum = warp_sum(acc[token]);
        if (lane == token) {
            if (inject) m.a[token].inject_out[row] = sum;
            else {
                const float x = sum / float(HC);
                m.a[token].lo[row] = x / (1.0f + __expf(-x));
            }
        }
    }
}

template<int BT, int TILE>
void q4_hc_down_rows(const GrMulti& m, cudaStream_t stream) {
    const unsigned blocks = unsigned((LR + HC + BT / 32 - 1) / (BT / 32));
    const size_t lds = size_t(2 * m.T * TILE) * sizeof(float);
#define Q4_HC_CASE(T) case T: q4_hc_down_rows_kernel<T,BT,TILE><<<blocks,BT,lds,stream>>>(m); break
    switch (m.T) {
        Q4_HC_CASE(1); Q4_HC_CASE(2); Q4_HC_CASE(3); Q4_HC_CASE(4);
        Q4_HC_CASE(5); Q4_HC_CASE(6); Q4_HC_CASE(7); Q4_HC_CASE(8);
    }
#undef Q4_HC_CASE
}

// Separate the activation-staging cost from row/CTA geometry. Every output
// retains one logical warp and the original h/q K order. Independent token
// groups are interleaved in the CTA index so nearby CTAs can reuse the same
// immutable weight rows through the cache; no cache residency is assumed.
template<int T, int TOKENS, int PREFETCH_CHUNKS>
__global__ void __launch_bounds__(128) q4_hc_down_direct_kernel(GrMulti m) {
    static_assert(T >= 1 && T <= 8 && TOKENS >= 1 && TOKENS <= T);
    static_assert(PREFETCH_CHUNKS == 1 || PREFETCH_CHUNKS == 4);
    constexpr int BT = 128, W = BT / 32, GROUPS = (T + TOKENS - 1) / TOKENS;
    // A one-chunk prefetch retains the same32 ordered per-lane chunk sums,
    // but prevents four unrolled chunks from extending activation lifetimes.
    // This path has no staging barriers, so smaller register tiles do not
    // repeat the activation-staging work of rejected variants1/2.
    constexpr int Q = PREFETCH_CHUNKS, TILE = 256 * Q, NTILES = D / TILE;
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    const int global_row = (int(blockIdx.x) / GROUPS) * W + warp;
    const int first_token = (int(blockIdx.x) % GROUPS) * TOKENS;
    const bool inject = global_row >= LR;
    const int row = inject ? global_row - LR : global_row;
    const bool active = global_row < LR + HC && (!inject || m.a[0].w_inject);
    if (!active) return;
    const uint16_t* matrix = inject ? m.a[0].w_inject : m.a[0].w_down;
    const auto* weights = reinterpret_cast<const uint4*>(matrix + size_t(row) * D);
    uint4 current[Q], next[Q];
    float acc[TOKENS] = {};
#pragma unroll
    for (int q = 0; q < Q; ++q) current[q] = __ldg(weights + lane + 32 * q);
#pragma unroll 1
    for (int h = 0; h < NTILES; ++h) {
        if (h + 1 < NTILES) {
#pragma unroll
            for (int q = 0; q < Q; ++q)
                next[q] = __ldg(weights + (h + 1) * (TILE / 8) + lane + 32 * q);
        }
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            const int chunk = h * (TILE / 8) + lane + 32 * q;
            const Bf16x8 w = unpack8(current[q]);
#pragma unroll
            for (int local_token = 0; local_token < TOKENS; ++local_token) {
                const int token = first_token + local_token;
                if (token < T) {
                    const float* x = m.xn + size_t(token) * D + chunk * 8;
                    acc[local_token] += dot8u_ptr(w, x);
                }
            }
        }
        if (h + 1 < NTILES) {
#pragma unroll
            for (int q = 0; q < Q; ++q) current[q] = next[q];
        }
    }
#pragma unroll
    for (int local_token = 0; local_token < TOKENS; ++local_token) {
        const int token = first_token + local_token;
        if (token < T) {
            const float sum = warp_sum(acc[local_token]);
            if (lane == local_token) {
                if (inject) m.a[token].inject_out[row] = sum;
                else {
                    const float x = sum / float(HC);
                    m.a[token].lo[row] = x / (1.0f + __expf(-x));
                }
            }
        }
    }
}

template<int MAX_TOKENS, int PREFETCH_CHUNKS = 4>
void q4_hc_down_direct(const GrMulti& m, cudaStream_t stream) {
    constexpr unsigned row_blocks = unsigned((LR + HC + 3) / 4);
#define Q4_HC_DIRECT_CASE(T) case T: { \
    constexpr int tokens = T < MAX_TOKENS ? T : MAX_TOKENS; \
    q4_hc_down_direct_kernel<T,tokens,PREFETCH_CHUNKS><<<row_blocks * ((T + tokens - 1) / tokens),128,0,stream>>>(m); \
    break; }
    switch (m.T) {
        Q4_HC_DIRECT_CASE(1); Q4_HC_DIRECT_CASE(2); Q4_HC_DIRECT_CASE(3); Q4_HC_DIRECT_CASE(4);
        Q4_HC_DIRECT_CASE(5); Q4_HC_DIRECT_CASE(6); Q4_HC_DIRECT_CASE(7); Q4_HC_DIRECT_CASE(8);
    }
#undef Q4_HC_DIRECT_CASE
}

// The checked up body assigns two rows serially to each eight-lane group.
// Here one group owns one row: all weight rows are still read once, while
// twice as many CTAs expose independent work and shorten epilogue lifetimes.
// Every row keeps its original four dot8 terms and xor8 reduction tree.
__global__ void __launch_bounds__(256) q4_hc_up_rows_kernel(GrMulti m) {
    constexpr int COLS = 8;
    static_assert(LR == 256 && HC * COLS == 32);
    __shared__ __align__(16) float lo[kFusedGrMaxT][LR];
    __shared__ float g[kFusedGrMaxT][HC][COLS];
    const int thread = int(threadIdx.x), lane = thread & 7, group = thread >> 3;
    const int T = m.T, d0 = int(blockIdx.x) * COLS;
    const int c = group / COLS, col = group % COLS, index = c * N + d0 + col;
    const auto* weights = reinterpret_cast<const uint4*>(m.a[0].w_up + size_t(index) * LR);
    uint4 w[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) w[q] = __ldg(weights + lane + 8 * q);
    float rv = 0.0f, wn = 0.0f, rs = 0.0f, bo = 0.0f, injection = 0.0f;
    const bool apply = lane < T && m.a[lane < T ? lane : 0].apply;
    if (lane < T) {
        const auto& a = m.a[lane];
        rv = a.R[index]; wn = a.w_norm[index]; rs = a.rs[c];
        if (apply) { bo = a.bo_prev[d0 + col]; injection = a.inj_prev[c]; }
    }
    for (int i = thread; i < T * LR; i += 256) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
    float mine = 0.0f;
#pragma unroll
    for (int token = 0; token < kFusedGrMaxT; ++token) {
        if (token >= T) break;
        const float* x = lo[token];
        const float p0 = dot8(w[0], x + lane * 8);
        const float p1 = dot8(w[1], x + (lane + 8) * 8);
        const float p2 = dot8(w[2], x + (lane + 16) * 8);
        const float p3 = dot8(w[3], x + (lane + 24) * 8);
        const float sum = xor8((p0 + p2) + (p1 + p3));
        if (lane == token) mine = sum;
    }
    if (lane < T) {
        float x0 = rv;
        if (apply) {
            x0 = fmaf(bo, 2.0f * sigmoidf_(injection / float(HC)), x0);
            m.a[lane].R_out[index] = x0;
        }
        const float x = x0 * wn * rs;
        g[lane][c][col] = x * sigmoidf_(mine);
    }
    __syncthreads();
    for (int i = thread; i < T * COLS; i += 256) {
        const int token = i / COLS, col = i % COLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[token][c][col];
        m.a[token].mixed[d0 + col] = sum / float(HC);
    }
}

bool q4_hc_direct_down(const GrMulti& m, cudaStream_t stream) {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_Q4_HC_DIRECT");
        if (!value || std::strcmp(value, "0") == 0) return false;
        if (std::strcmp(value, "1") != 0) {
            std::fprintf(stderr, "STRATA_Q4_HC_DIRECT expects exactly 0 or 1\n");
            std::exit(1);
        }
        // Preserve explicit alternate read/tiling experiments. GR_V3,
        // GR_SPLIT, Q8 and chunk4 already take their established paths first.
        for (const char* name : {"STRATA_HC_SPLIT", "STRATA_GR_DOWN_TG",
                "STRATA_GR_DOWN_MAX4", "STRATA_NO_MULTI_GR"})
            if (std::getenv(name)) return false;
        return true;
    }();
    const int selected = qwen4_hc_direct_variant(m.T);
    if (!enabled || !selected || !stream || !m.xn) return false;
    for (int t = 0; t < m.T; ++t) {
        const auto& a = m.a[t];
        // The actual frame gate covered ordinary layer reads with injection.
        // The final mixer and all quantized/fused-Q8 forms retain stock code.
        if (!a.w_down || !a.w_up || !a.w_inject || !a.inject_out || a.q8_down ||
            a.q8_up || a.q8_inject || a.s_down || a.s_up || a.q8_mixed) return false;
    }
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) return false;
    static std::atomic<unsigned> capability[64]{};
    unsigned supported = capability[device].load(std::memory_order_relaxed);
    if (!supported) {
        cudaDeviceProp prop{};
        supported = cudaGetDeviceProperties(&prop, device) == cudaSuccess &&
                    prop.warpSize == 64 && gfx_arch_is(prop.gcnArchName, "gfx906") ? 2 : 1;
        capability[device].store(supported, std::memory_order_relaxed);
    }
    if (supported != 2) return false;
    static std::atomic<unsigned long long> reported{0};
    const unsigned long long bit = 1ull << device;
    if (!(reported.fetch_or(bit, std::memory_order_relaxed) & bit))
        std::fprintf(stderr, "strata hc: STRATA_Q4_HC_DIRECT=1 active on device%d, T5/7 direct-pairs Q4; T6/8 Q1; row-parallel up; T1-4 stock\n", device);
    if (selected == 6) q4_hc_down_direct<2,4>(m, stream);
    else q4_hc_down_direct<2,1>(m, stream);
    return true;
}

// Reached only after the full-window down admission in launch_multi. No
// second flag/device decision can select a different half of the chain.
void q4_hc_direct_up(const GrMulti& m, cudaStream_t stream) {
    q4_hc_up_rows_kernel<<<N/8,256,0,stream>>>(m);
}
} // namespace
#endif

bool fused_gr_qwen4_narrow_with_sync(const FusedGrArgs* a, int n_tok, float* xn_scratch,
                                    int variant, void* stream, unsigned* hc_sync) {
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
    if (!a || !xn_scratch || !stream || n_tok < 1 || n_tok > 8 ||
        !((variant >= 1 && variant <= 8) || (variant == 10 && n_tok >= 5) ||
          (variant == 11 && n_tok <= 4 && hc_sync))) return false;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess || prop.warpSize != 64 ||
        !gfx_arch_is(prop.gcnArchName, "gfx906")) return false;
    GrMulti m{};m.T=n_tok;m.xn=xn_scratch;m.sync=hc_sync;
    for (int t=0;t<n_tok;++t) {
        const auto& x=a[t];
        if (!x.R || !x.w_norm || !x.w_down || !x.w_up || !x.lo || !x.rs || !x.mixed ||
            (x.w_inject && !x.inject_out) || (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) ||
            x.q8_down || x.q8_up || x.q8_inject || x.s_down || x.s_up || x.q8_mixed ||
            x.w_down!=a[0].w_down || x.w_up!=a[0].w_up || x.w_inject!=a[0].w_inject || x.w_norm!=a[0].w_norm)
            return false;
        m.a[t]=x;
    }
    const auto s=static_cast<cudaStream_t>(stream);
    if (variant == 11) {
        // Compile the existing one-kernel norm/down body without its up
        // branch. Its per-token dot8/K/XOR order and recycled counters stay
        // intact; the next node owns the canonical row-parallel up body.
        switch (n_tok) {
            case 1: launch_one_t<1>(m,false,s); break;
            case 2: launch_one_t<2>(m,false,s); break;
            case 3: launch_one_t<3>(m,false,s); break;
            case 4: launch_one_t<4>(m,false,s); break;
        }
        q4_hc_up_rows_kernel<<<N/8,256,0,s>>>(m);
        return true;
    }
    gr_norm_split_fast_kernel<<<dim3(unsigned(n_tok),HC),THREADS,0,s>>>(m);
    const int down_variant = variant == 10 ? qwen4_hc_direct_variant(n_tok) : variant;
    switch (down_variant) {
        case 1: q4_hc_down_rows<128,512>(m,s); break;
        case 2: q4_hc_down_rows<64,256>(m,s); break;
        case 3: q4_hc_down_rows<128,1024>(m,s); break;
        case 4: q4_hc_down_rows<64,1024>(m,s); break;
        case 5: q4_hc_down_direct<8>(m,s); break;
        case 6: q4_hc_down_direct<2>(m,s); break;
        case 7: q4_hc_down_direct<8,1>(m,s); break;
        case 8: q4_hc_down_direct<2,1>(m,s); break;
    }
    if (variant == 10) q4_hc_up_rows_kernel<<<N/8,256,0,s>>>(m);
    else gr_up_fast_kernel<<<UPM_BLOCKS,THREADS,0,s>>>(m);
    return true;
#else
    (void)a;(void)n_tok;(void)xn_scratch;(void)variant;(void)stream;(void)hc_sync;return false;
#endif
}

bool fused_gr_qwen4_narrow(const FusedGrArgs* a, int n_tok, float* xn_scratch,
                           int variant, void* stream) {
    return fused_gr_qwen4_narrow_with_sync(a,n_tok,xn_scratch,variant,stream,nullptr);
}
