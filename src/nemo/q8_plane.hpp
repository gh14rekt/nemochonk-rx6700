// Included inside nemo after QBlock. Layout: all signed bytes, then all
// original half scales. Both planes use the same row grouping, no padding.
namespace plane_detail {
using Octet = signed char __attribute__((ext_vector_type(8)));
using Inputs = float __attribute__((ext_vector_type(8), aligned(16)));

// A lane consumes one aligned 16-byte vector. Four adjacent lanes share
// one 32-bit scale pair. Offsets below count octets per original row.
using Pair = signed char __attribute__((ext_vector_type(16)));
static_assert(sizeof(Pair) == 16 && alignof(Pair) >= 16 && sizeof(__half) == 2);

__host__ __device__ inline const uint32_t* scale_tail(const Pair* q, int rows, int cols) {
    return reinterpret_cast<const uint32_t*>(q + (rows/2)*cols);
}

__global__ void split_pairs(const QBlock* src, Pair* q, uint32_t* d,
                            int blocks_per_row, int pairs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    int first = i + (i / blocks_per_row) * blocks_per_row;
    const QBlock& a = src[first];
    const QBlock& b = src[first + blocks_per_row];
    const __half scales[2] = {a.d, b.d};
    __builtin_memcpy(d+i, scales, sizeof(uint32_t));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        Octet lo, hi;
        __builtin_memcpy(&lo, a.q + 8*j, 8);
        __builtin_memcpy(&hi, b.q + 8*j, 8);
        Pair v;
        v.lo = lo;
        v.hi = hi;
        q[4*i+j] = v;
    }
}

template<int Rows>
__device__ __forceinline__ void load_pairs(const Pair* q, const uint32_t* d,
        int n, int row, int k, Octet (&v)[Rows], __half (&scale)[Rows]) {
    static_assert(Rows % 2 == 0);
#pragma unroll
    for (int r = 0; r < Rows; r += 2) {
        int i = ((row+r)/2)*n + k;
        Pair w = q[i];
        uint32_t s = d[i/4];
        v[r] = w.lo;
        v[r+1] = w.hi;
        __builtin_memcpy(scale+r, &s, sizeof(s));
    }
}

// Same eight products per lane, scale FMA and wave tree as q8_rows.
// One row pair per wave.
__device__ __forceinline__ void project_rows(const Pair* __restrict__ q,
        const uint32_t* __restrict__ d, const Inputs* __restrict__ x,
        float* __restrict__ y, int n, int row) {
    int lane = threadIdx.x % 64;
    float acc[2] = {};
#pragma unroll 2
    for (int k = lane; k < n; k += 64) {
        Inputs a = x[k];
        Octet weights[2];
        __half scales[2];
        load_pairs(q, d, n, row, k, weights, scales);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            Octet v = weights[r];
            float dot = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) dot = fmaf(float(v[j]), a[j], dot);
            acc[r] = fmaf(__half2float(scales[r]), dot, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        for (int delta = 32; delta; delta >>= 1)
            acc[r] += nemo_wave::down(acc[r], delta, 64);
        if (!lane) y[row+r] = acc[r];
    }
}

__global__ void rows(const Pair* __restrict__ q, const uint32_t* __restrict__ d,
                     const Inputs* __restrict__ x, float* __restrict__ y, int n, int out) {
    int row = (blockIdx.x * 4 + threadIdx.x / 64) * 2;
    if (row >= out) return;
    project_rows(q, d, x, y, n, row);
}

const int fast_mode = [] {
    const char* mode = std::getenv("NEMO_Q8_FAST");
    if (!mode || !mode[0] || mode[1]) return 0;
    return mode[0] == '2' ? 2 : mode[0] == '1' ? 1 : 0;
}();

// gfx906: wave64, four 16-lane DPP rows. Only the low half of each
// successive group feeds lane zero. Let LLVM schedule DPP hazards.
__device__ __forceinline__ float reduce_first(float v) {
    v += nemo_wave::down(v,32,64);
    v += nemo_wave::down(v,16,64);
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x128,15,15,false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x104,15,15,false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0x4e,15,15,false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v),0xb1,15,15,false));
    return v;
}

template<int Rows>
__device__ __forceinline__ void store_tile(float (&acc)[Rows], float* y, int row, int lane) {
#pragma unroll
    for (int r = 0; r < Rows; ++r) acc[r] = reduce_first(acc[r]);
    if (!lane) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) y[row+r] = acc[r];
    }
}

// Four rows per wave. Keep the lookahead in raw form: no conversions
// dependent on the new VMEM reads until the previous stripe is consumed.
struct Stripe {
    Inputs a;
    Octet v[4];
    __half scale[4];
};

template<int N, bool Shared=false>
__device__ __forceinline__ Stripe fetch_stripe(const Pair* q, const uint32_t* d,
        const Inputs* x, const Inputs* sx, int k) {
    Stripe p;
    if constexpr (Shared) p.a = sx[k];
    else p.a = x[k];
    load_pairs(q, d, N, 0, k, p.v, p.scale);
    return p;
}

template<int N, bool Shared=false>
__device__ __forceinline__ void stream_four_rows(const Pair* __restrict__ q,
        const uint32_t* __restrict__ d, const Inputs* __restrict__ x,
        float* __restrict__ y, int base, const Inputs* sx=nullptr) {
    static_assert(N == 384 || N == 512 || N == 1536);
    const int lane = threadIdx.x % 64;
    const int row = base + 4 * __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    q += (row/2)*N;
    d += (row/2)*(N/4);
    float acc[4] = {};
    Stripe current = fetch_stripe<N,Shared>(q, d, x, sx, lane);
#pragma unroll
    for (int k = 0; k < N; k += 64) {
        Stripe next;
        if (k + 64 < N) next = fetch_stripe<N,Shared>(q, d, x, sx, lane + k + 64);
        // Bound the scheduling window to two stripes. Not a waitcnt or
        // a workgroup barrier: the next stripe can still be in flight.
        __builtin_amdgcn_sched_barrier(0);
        float dot[4] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int r = 0; r < 4; ++r)
                dot[r] = fmaf(float(current.v[r][j]), current.a[j], dot[r]);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r)
            acc[r] = fmaf(__half2float(current.scale[r]), dot[r], acc[r]);
        if (k + 128 < N) __builtin_amdgcn_sched_barrier(0);
        if (k + 64 < N) current = next;
    }
    store_tile(acc, y, row, lane);
}

template<int N>
__global__ void __launch_bounds__(256) streamed(const Pair* q, const uint32_t* d,
        const Inputs* x, float* y) {
    stream_four_rows<N>(q, d, x, y, blockIdx.x * 16);
}

template<int N>
__global__ void __launch_bounds__(256) streamed_shared(const Pair* q, const uint32_t* d,
        const Inputs* x, float* y) {
    __shared__ Inputs sx[N];
    for (int i = threadIdx.x; i < N; i += 256) sx[i] = x[i];
    __syncthreads();
    stream_four_rows<N,true>(q, d, x, y, blockIdx.x * 16, sx);
}

// Full tiles only. Trade two K steps x two rows for one x four: same
// four independent dot chains, half the X loads but fewer waves per grid.
template<int Rows, int Steps>
__global__ void __launch_bounds__(256) tiled(const Pair* __restrict__ q,
        const uint32_t* __restrict__ d, const Inputs* __restrict__ x,
        float* __restrict__ y, int n) {
    const int row = (blockIdx.x*4 + threadIdx.x/64)*Rows, lane = threadIdx.x%64;
    float acc[Rows] = {};
    for (int base = 0; base < n; base += 64*Steps) {
        Inputs a[Steps];
        Octet weights[Steps][Rows];
        float scales[Steps][Rows], dot[Steps][Rows] = {};
#pragma unroll
        for (int t = 0; t < Steps; ++t) {
            int k = base + 64*t;
            a[t] = x[k+lane];
            __half scale[Rows];
            load_pairs(q, d, n, row, k+lane, weights[t], scale);
#pragma unroll
            for (int r = 0; r < Rows; ++r) scales[t][r] = __half2float(scale[r]);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int t = 0; t < Steps; ++t) {
#pragma unroll
                for (int r = 0; r < Rows; ++r)
                    dot[t][r] = fmaf(float(weights[t][r][j]), a[t][j], dot[t][r]);
            }
        }
#pragma unroll
        for (int t = 0; t < Steps; ++t) {
#pragma unroll
            for (int r = 0; r < Rows; ++r)
                acc[r] = fmaf(scales[t][r], dot[t][r], acc[r]);
        }
    }
    store_tile(acc, y, row, lane);
}
} // namespace plane_detail

void repack_plane(void* gpu_raw, size_t bytes, size_t in, size_t out) {
    using namespace plane_detail;
    // All device offsets fit signed int, including the unsplit vocabulary.
    const size_t blocks = bytes / sizeof(QBlock);
    if (!in || in%32 || !out || out%2 || bytes%sizeof(QBlock) ||
        blocks > INT_MAX/4 || blocks%out || blocks/out != in/32)
        throw std::runtime_error("invalid paired Q8 extent");
    // Never split a row pair between staging copies.
    const size_t stride = 2*(in/32);
    size_t chunk = std::min(blocks, size_t(65536));
    chunk -= chunk % stride;
    if (!chunk) throw std::runtime_error("Q8 row pair exceeds staging buffer");
    void* tmp = nullptr;
    HIP_OK(hipMalloc(&tmp, chunk*sizeof(QBlock) + blocks*sizeof(__half)));
    std::unique_ptr<void, decltype(&hipFree)> guard(tmp, &hipFree);
    auto* staging = static_cast<QBlock*>(tmp);
    auto* scales = reinterpret_cast<uint32_t*>(staging + chunk);
    auto* q = static_cast<Pair*>(gpu_raw);
    // Forward compaction never touches the next chunk. Delay the scale tail
    // until its source has been consumed (48 MiB + 2.125 MiB peak for LM).
    for (size_t i = 0; i < blocks; i += chunk) {
        int count = int(std::min(chunk, blocks-i));
        HIP_OK(hipMemcpy(staging, static_cast<QBlock*>(gpu_raw)+i,
                         count*sizeof(QBlock), hipMemcpyDeviceToDevice));
        split_pairs<<<(count/2+255)/256,256>>>(staging, q+2*i, scales+i/2, int(in/32), count/2);
        HIP_OK(hipGetLastError());
    }
    HIP_OK(hipMemcpy(q+2*blocks, scales, blocks*sizeof(__half), hipMemcpyDeviceToDevice));
}

void q8_plane(const void* w, const float* x, float* y, int in, int out, hipStream_t s) {
    using namespace plane_detail;
    auto* q = static_cast<const Pair*>(w);
    auto* d = scale_tail(q, out, in/8);
    auto* a = reinterpret_cast<const Inputs*>(x);
    if (fast_mode && out >= 128 && !(out%8) && !(in%1024)) {
        if (fast_mode == 2 && out >= 3072 && !(out%16)) {
            if (in == 3072)
                streamed_shared<3072/8><<<out/16,256,0,s>>>(q,d,a,y);
            else if (in == 4096)
                streamed_shared<4096/8><<<out/16,256,0,s>>>(q,d,a,y);
            else if (in == 12288)
                streamed<12288/8><<<out/16,256,0,s>>>(q,d,a,y);
            else
                tiled<4,1><<<out/16,256,0,s>>>(q,d,a,y,in/8);
        } else {
            tiled<2,2><<<out/8,256,0,s>>>(q,d,a,y,in/8);
        }
        return;
    }
    rows<<<(out+7)/8,256,0,s>>>(q,d,a,y,in/8,out);
}
