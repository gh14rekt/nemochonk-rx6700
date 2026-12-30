// Dense Q8_0 prefill projections with integer activations (sdot4) on gfx1031, wave32.
//
// The weights stay in the row-pair planes of q8_plane.hpp. The activations of a tile are encoded once per call,
// one scale per 32 inputs: m = max|x|, q = rne(x * (top/m)), scale m/top. 8 bits: top = 127, one dot per row and
// token, larger error than the FP16 path in rdna_dense.hip. 16 bits: top = 32639, q = 256*high + low with both parts
// in -128..127, two dots, smaller error than FP16. Decoding and expert weights never come here.
//
// gfx1031 refuses a dispatch whose workgroup needs more vector registers than one compute unit holds, although the
// compiler allows twice as many in WGP mode. The runtime reports that as HSA_STATUS_ERROR_INVALID_ISA. For wave32:
// waves / 2 * registers <= 1024. Check a new kernel before use.
#include <hip/hip_runtime.h>
#include <cmath>
#include <mutex>
#include <vector>
namespace dense_int8 {
using H2 = _Float16 __attribute__((ext_vector_type(2)));
using F4 = float __attribute__((ext_vector_type(4)));
using I4 = int __attribute__((ext_vector_type(4)));

// Codes first (eight words per block, 16 bits: all high parts, then all low parts), then one scale per block.
template<bool Wide>
__global__ void __launch_bounds__(256) encode(const F4* __restrict__ x, int* __restrict__ a, int blocks) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= blocks * 8) return;
    const F4 v = x[i];
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int d = 4; d; d >>= 1) m = fmaxf(m, __shfl_xor(m, d, 32));
    constexpr float top = Wide ? 32639.f : 127.f;
    const float inv = m > 0.f ? top / m : 0.f;
    unsigned h = 0, low = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = int(nearbyintf(v[j] * inv));
        if constexpr (Wide) {
            low |= (unsigned(q) & 255u) << (8 * j);
            h |= (unsigned((q + 128) >> 8) & 255u) << (8 * j);
        } else h |= (unsigned(q) & 255u) << (8 * j);
    }
    a[i] = int(h);
    if constexpr (Wide) a[8 * blocks + i] = int(low);
    if (!(i & 7)) reinterpret_cast<float*>(a + (Wide ? 16 : 8) * blocks)[i / 8] = m / top;
}

// Sum over 32 lanes with partners 16, 8, 4, 2, 1. Lane l ends up with element l.
template<int H>
__device__ __forceinline__ float scatter(float* v, int l) {
    if constexpr (H > 1) {
#pragma unroll
        for (int i = 0; i < H / 2; ++i) {
            const bool b = l & (H / 2);
            const float send = b ? v[i] : v[i + H / 2];
            v[i] = (b ? v[i + H / 2] : v[i]) + __shfl_xor(send, H / 2, 32);
        }
        return scatter<H / 2>(v, l);
    } else return v[0];
}

// Each lane owns every 32nd block and keeps the sums of four rows and sixteen tokens. One 64-byte load is one block
// of both rows of a pair. Eight lane groups of a workgroup share the encoded activations.
constexpr int tokens = 16, pairs = 2, rows = 2 * pairs;
template<bool Full, bool Wide> // Full=false: the block count is not a multiple of 32
__global__ void __launch_bounds__(256)
project(const I4* __restrict__ w, const H2* __restrict__ d, const I4* __restrict__ a, const float* __restrict__ as,
        float* __restrict__ y, int B, int N, int low) {
    constexpr int parts = Wide ? 2 : 1, G = 32, U = rows * tokens, H = tokens * G;
    static_assert(U % G == 0 && H % 256 == 0);
    __shared__ I4 x0[parts][H], x1[parts][H];
    __shared__ float xs[H];
    const int id = threadIdx.x, l = id % G, pair = (blockIdx.x * 8 + id / G) * pairs, first = blockIdx.y * tokens;
    float sum[U] = {};
#pragma unroll 1
    for (int b = 0; b < B; b += G) {
        const bool valid = Full || b + l < B;
        I4 c[pairs][4];
        H2 s[pairs];
#pragma unroll
        for (int p = 0; p < pairs; ++p) {
            const int j = (pair + p) * B + (valid ? b + l : 0);
#pragma unroll
            for (int q = 0; q < 4; ++q) c[p][q] = w[4 * j + q];
            s[p] = valid ? d[j] : H2{};
        }
#pragma unroll
        for (int j = 0; j < H / 256; ++j) {
            const int i = id + j * 256, k = (first + i / G) * B + (valid ? b + l : 0);
#pragma unroll
            for (int e = 0; e < parts; ++e) {
                x0[e][i] = a[2 * (k + e * low)];
                x1[e][i] = a[2 * (k + e * low) + 1];
            }
            xs[i] = as[k];
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < tokens; ++t) {
            const float z = xs[t * G + l];
            int e[pairs][2] = {};
#pragma unroll
            for (int f = 0; f < parts; ++f) {
                const I4 u = x0[f][t * G + l], v = x1[f][t * G + l];
#pragma unroll
                for (int p = 0; p < pairs; ++p)
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        int& i = e[p][r];
                        if (f) i <<= 8;
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const I4& h = q < 2 ? u : v;
                            i = __builtin_amdgcn_sdot4(c[p][q][2 * r], h[2 * (q & 1)], i, false);
                            i = __builtin_amdgcn_sdot4(c[p][q][2 * r + 1], h[2 * (q & 1) + 1], i, false);
                        }
                    }
            }
#pragma unroll
            for (int p = 0; p < pairs; ++p)
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    float& o = sum[t * rows + 2 * p + r];
                    o = fmaf(float(e[p][r]), float(r ? s[p].y : s[p].x) * z, o);
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int q = 0; q < U / G; ++q) {
        const float z = scatter<G>(sum + q * G, l);
        const int i = q * G + l;
        y[(first + i / rows) * N + 2 * pair + i % rows] = z;
    }
}

// One buffer per stream: kernels of a stream run in order.
struct Buffer { hipStream_t stream; int* data; };
static std::mutex lock;
static std::vector<Buffer> buffers;
constexpr int max_tokens = 128, max_blocks = 12288 / 32;
}

// Allocate before the first request. Returns false when the card has no room.
bool dense_int8_reserve(hipStream_t s) {
    using namespace dense_int8;
    std::lock_guard<std::mutex> guard(lock);
    for (auto& b : buffers) if (b.stream == s) return true;
    int* p = nullptr;
    if (hipMalloc(&p, size_t(max_tokens) * max_blocks * 68) != hipSuccess) return false;
    buffers.push_back({s, p});
    return true;
}

// Bit i of a mask enables shape i, 16 bits before 8 bits. Strict list: the large matrices of GDP, attention, FFN and the shared expert.
bool try_dense_int8(const void* weights, const float* x, float* y, int in, int out, int n, unsigned mask8, unsigned mask16, hipStream_t s) {
    using namespace dense_int8;
    static constexpr int shapes[][2] = {{3072, 3072}, {3072, 9216}, {3072, 4608}, {3072, 1536}, {1536, 3072}, // GDP
        {3072, 4096}, {4096, 3072},                                                                            // attention, shared
        {3072, 12288}, {12288, 3072}, {3072, 768}, {768, 3072}};                                              // dense FFN, latent
    if (n < tokens || n > max_tokens || n % tokens) return false;
    int i = 0;
    while (i < int(sizeof(shapes) / sizeof(shapes[0])) && !(shapes[i][0] == in && shapes[i][1] == out)) ++i;
    if (i == int(sizeof(shapes) / sizeof(shapes[0])) || !((mask8 | mask16) >> i & 1)) return false;
    const bool wide = mask16 >> i & 1;
    int* a = nullptr;
    {
        std::lock_guard<std::mutex> guard(lock);
        for (auto& b : buffers) if (b.stream == s) a = b.data;
    }
    if (!a) return false;
    const int B = in / 32, blocks = n * B;
    const auto* scales = reinterpret_cast<const H2*>(static_cast<const unsigned char*>(weights) + size_t(in) * out);
    (wide ? encode<true> : encode<false>)<<<(blocks * 8 + 255) / 256, 256, 0, s>>>(reinterpret_cast<const F4*>(x), a, blocks);
    auto kernel = wide ? (B % 32 ? project<false, true> : project<true, true>)
                       : (B % 32 ? project<false, false> : project<true, false>);
    kernel<<<dim3(out / (8 * rows), n / tokens), 256, 0, s>>>(
        static_cast<const I4*>(weights), scales, reinterpret_cast<const I4*>(a),
        reinterpret_cast<const float*>(a + (wide ? 16 : 8) * blocks), y, B, out, blocks);
    return true;
}
