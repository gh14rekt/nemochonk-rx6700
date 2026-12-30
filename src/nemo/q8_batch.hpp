// Included inside nemo after q8_plane.hpp. Same Q8 planes, no activation packing.
namespace batch_detail {
using plane_detail::Inputs;
using plane_detail::Octet;
using plane_detail::Pair;
using Quad = float __attribute__((ext_vector_type(4)));

const bool use_dpp = [] {
    const char* mode = std::getenv("NEMO_Q8_DPP");
    return mode && std::string(mode) == "1";
}();

// Each wave shares its weight octets across Tokens. Four waves reuse one
// 512-column X panel; eight waves alternate two panels for 16x8 tiles.
enum class Tile { Guarded, DoubleBuffered, Expand768 };

template<Tile Mode>
constexpr bool double_buffered = Mode == Tile::DoubleBuffered || Mode == Tile::Expand768;

// Reduce-scatter of all Tokens x Rows sums through the same butterfly as
// plane_detail::reduce_first (partners at lane distance 32,16,8,4,2,1), so
// every sum is bitwise equal. Value k ends in lanes with (lane >> 2) == k.
template<int D, int H, int V>
__device__ __forceinline__ void scatter_level(float (&v)[V], int lane) {
    const bool upper = lane & D;
#pragma unroll
    for (int i = 0; i < H; ++i) {
        const float send = upper ? v[i] : v[i+H], keep = upper ? v[i+H] : v[i];
        v[i] = keep + nemo_wave::exchange(send, D, 64);
    }
}

template<int V>
__device__ __forceinline__ float scatter_reduce(float (&v)[V], int lane) {
    static_assert(V == 16);
    scatter_level<32, 8>(v, lane);
    scatter_level<16, 4>(v, lane);
    scatter_level<8, 2>(v, lane);
    scatter_level<4, 1>(v, lane);
    float x = v[0];
    x += nemo_wave::exchange(x, 2, 64);
    x += nemo_wave::exchange(x, 1, 64);
    return x;
}

template<bool Dpp, Tile Mode, bool PartialTokens = false>
__global__ void __launch_bounds__(double_buffered<Mode> ? 512 : 256)
project(const Pair* __restrict__ q,
        const uint32_t* __restrict__ d, const Inputs* __restrict__ x,
        float* __restrict__ y, int cols, int out, int n) {
    constexpr bool Full = Mode == Tile::DoubleBuffered;
    constexpr bool buffered = double_buffered<Mode>;
    constexpr int Waves = buffered ? 8 : 4;
    constexpr int Tokens = Waves, Rows = 2;
    // MoE expand has full row tiles, but K = 512 + 256.
    // All lanes publish the tail; only lanes 0..31 add to their sums.
    if constexpr (Mode == Tile::Expand768) cols = 768 / 8;
    __shared__ Quad panels[buffered ? 2 : 1][Tokens][2][64];
    const int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    const int owner = buffered ? __builtin_amdgcn_readfirstlane(wave) : wave;
    const int row = (blockIdx.x * Waves + owner) * Rows;
    const int first = blockIdx.y * Tokens;
    float acc[Tokens][Rows] = {};

    for (int base = 0; base < cols; base += 64) {
        // Publishing panel i also retires readers of panel i-1 before reuse.
        auto& panel = panels[buffered ? ((base / 64) & 1) : 0];
        const int k = base + lane;
        Octet weights[Rows];
        float scales[Rows];
        // Guarded waves outside the matrix must still publish their panel.
        if (Full || (k < cols && row < out)) {
            __half scale[Rows];
            plane_detail::load_pairs(q, d, cols, row, k, weights, scale);
#pragma unroll
            for (int r = 0; r < Rows; ++r) scales[r] = __half2float(scale[r]);
        }
        if constexpr (buffered) {
            // One wave loads one token as two contiguous 1 KiB spans.
            // Even/odd lanes supply lo/hi; skew hi by 4 quads (16 banks).
            // Spare waves must publish a valid panel and reach every barrier.
            const int t = PartialTokens && first + wave >= n ? first : first + wave;
            const Quad* src = reinterpret_cast<const Quad*>(x + t*cols + base);
            const Quad left = src[lane];
            Quad right;
            if (Full || base == 0) right = src[lane+64];
            const int half_id = lane & 1;
            const int slot = (lane >> 1) ^ (half_id << 2);
            panel[wave][half_id][slot] = left;
            if (Full || base == 0) panel[wave][half_id][slot+32] = right;
        } else {
            // Issue X loads before waiting for readers of the old panel.
            const int t = first + wave;
            const Inputs a = t < n && k < cols ? x[t*cols+k] : Inputs{};
            if (base) __syncthreads();
            panel[wave][0][lane] = a.lo;
            panel[wave][1][lane] = a.hi;
        }
        __syncthreads();
        if (!Full && (k >= cols || row >= out)) continue;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            Inputs v;
            v.lo = panel[t][0][lane];
            v.hi = panel[t][1][buffered ? (lane ^ 4) : lane];
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                float dot = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    dot = fmaf(float(weights[r][j]), v[j], dot);
                acc[t][r] = fmaf(scales[r], dot, acc[t][r]);
            }
        }
    }
    if constexpr (Full && Dpp) {
        float v[Tokens*Rows];
#pragma unroll
        for (int t = 0; t < Tokens; ++t)
#pragma unroll
            for (int r = 0; r < Rows; ++r) v[t*Rows+r] = acc[t][r];
        const float sum = scatter_reduce(v, lane);
        const int t = lane >> 3, r = (lane >> 2) & 1;
        if (!(lane & 3) && (!PartialTokens || first+t < n)) y[(first+t)*out + row+r] = sum;
        return;
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if ((PartialTokens || !Full) && first+t >= n) continue;
            if (!Full && row >= out) continue;
            float sum = acc[t][r];
            if constexpr (Dpp) {
                sum = plane_detail::reduce_first(sum);
            } else {
                for (int delta = 32; delta; delta >>= 1)
                    sum += nemo_wave::down(sum, delta, 64);
            }
            if (!lane) y[(first+t)*out + row+r] = sum;
        }
    }
}

} // namespace batch_detail

// Packed planes only. In raw Q8 mode the scheduler runs scalar q8() per token.
void q8_batch(const void* w, const float* x, float* y, int in, int out, int n, hipStream_t s) {
    using namespace batch_detail;
    if (q8i::enabled) return q8i::project(w, x, y, in, out, n, s);
    if (n == 1) return q8_plane(w,x,y,in,out,s);
#if defined(NEMO_RX_FDOT2)
    if ((prefill_int8 || prefill_int16) && ::try_dense_int8(w,x,y,in,out,n,prefill_int8,prefill_int16,s)) {
        HIP_OK(hipGetLastError());
        return;
    }
    // Only selected dense matrices in a full prefill tile are eligible.
    if (prefill_fdot && ::try_dense_fdot(w,x,y,in,out,n,s)) {
        HIP_OK(hipGetLastError());
        return;
    }
#endif
    const int cols = in/8;
    auto* q = static_cast<const Pair*>(w);
    auto* d = plane_detail::scale_tail(q, out, cols);
    auto* a = reinterpret_cast<const Inputs*>(x);
    if (n >= 8 && out >= 128 && out%16 == 0) {
        const dim3 grid(out/16,(n+7)/8);
        if (in%512 == 0) {
            if (n%8)
                project<true,Tile::DoubleBuffered,true><<<grid,512,0,s>>>(q,d,a,y,cols,out,n);
            else
                project<true,Tile::DoubleBuffered><<<grid,512,0,s>>>(q,d,a,y,cols,out,n);
            return;
        }
        if (in == 768 && out == 3072) {
            if (n%8)
                project<true,Tile::Expand768,true><<<grid,512,0,s>>>(q,d,a,y,cols,out,n);
            else
                project<true,Tile::Expand768><<<grid,512,0,s>>>(q,d,a,y,cols,out,n);
            return;
        }
    }
    const dim3 grid((out+7)/8,(n+3)/4);
    if (use_dpp) project<true,Tile::Guarded><<<grid,256,0,s>>>(q,d,a,y,cols,out,n);
    else project<false,Tile::Guarded><<<grid,256,0,s>>>(q,d,a,y,cols,out,n);
}
