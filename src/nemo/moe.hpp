#pragma once

// Included inside namespace nemo. Fixed Nano MC-MXFP4-Q8_0 GGUF layout.
namespace moe_detail {
constexpr int embed = 3072, dense = 12288, latent = 768, hidden = 4096;
constexpr int experts = 512, picks = 10, batch_capacity = max_rows;

__device__ __forceinline__ float sum_wave(float v) {
#pragma unroll
    for (int d = 32; d; d >>= 1) v += nemo_wave::exchange(v, d, 64);
    return v;
}

__device__ __forceinline__ float activate(float v) {
    float a = 16.f * tanhf(fmaxf(v, 0.f) * (1.f / 16.f));
    return a * a;
}

__global__ void activate_rows(float* h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    h[i] = activate(h[i]);
}

// activate(up projection) in the single-token epilogue (elementwise on each
// output row); otherwise the separate activate_rows pass.
struct Activated {
    __device__ static float out(float v) { return activate(v); }
};
inline void activated_up(const void* w, const float* x, float* h, int in, int out, hipStream_t s) {
    if (q8i::project_out<Activated>(w, x, h, in, out, s)) return;
    q8(w, x, h, in, out, s);
    activate_rows<<<out/256, 256, 0, s>>>(h);
    HIP_OK(hipGetLastError());
}

#include "gate.hpp"

// Router rows are BF16-exact in the GGUF (low 16 bits zero); storing the high
// halves and widening on load reads half the bytes with identical values,
// so every reduction below is unchanged.
template<bool Bf16> __device__ __forceinline__ float gate_at(const float* g, int i) {
    if constexpr (Bf16) return __uint_as_float(unsigned(reinterpret_cast<const unsigned short*>(g)[i]) << 16);
    else return g[i];
}
template<bool Bf16> __device__ __forceinline__ gate_detail::Quad gate_quad(const float* g, int i) {
    if constexpr (Bf16) {
        const ushort4 h = reinterpret_cast<const ushort4*>(g)[i];
        return gate_detail::Quad{__uint_as_float(unsigned(h.x) << 16), __uint_as_float(unsigned(h.y) << 16),
                                 __uint_as_float(unsigned(h.z) << 16), __uint_as_float(unsigned(h.w) << 16)};
    } else return reinterpret_cast<const gate_detail::Quad*>(g)[i];
}

// One wave per raw FP32 router row. Both inputs have 16-byte aligned
// bases and strides. Vectorize adjacent threads, not successive FMA terms.
template<bool Bf16>
__global__ void gate_logits(const float* __restrict__ gate, const float* __restrict__ x,
                            float* __restrict__ logits) {
    using gate_detail::Quad;
    int lane = threadIdx.x;
    const float* w = gate + (Bf16 ? blockIdx.x * embed / 2 : blockIdx.x * embed);
    const auto* v = reinterpret_cast<const Quad*>(x + blockIdx.y * embed);
    Quad a = {}, b = {};
#pragma unroll
    for (int j = 0; j < embed / 512; ++j) {
        int i = j * 128 + lane;
        Quad wa = gate_quad<Bf16>(w, i), wb = gate_quad<Bf16>(w, i+64), xa = v[i], xb = v[i+64];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            a[c] = fmaf(wa[c], xa[c], a[c]);
            b[c] = fmaf(wb[c], xb[c], b[c]);
        }
    }
    float result = gate_detail::reduce_quads(a + b);
    if (!lane) logits[blockIdx.y * experts + blockIdx.x] = result;
}

// Reuse each router weight across four tokens and each input across four
// experts. Keep gate_logits' two independent FMA chains and both reductions.
const bool gate_tile = std::getenv("NEMO_GATE_TILE") != nullptr;
constexpr int gate_side = 4;
// Sweep tokens within a 32-expert stripe (384 KiB of F32) on gfx906.
constexpr int gate_stripe = 32 / gate_side;
static_assert(experts % (gate_stripe*gate_side) == 0);

template<bool Striped, bool Bf16>
__global__ void gate_logits_tile(const float* gate, const float* x, float* logits, int n) {
    constexpr int side = gate_side;
    static_assert(experts % side == 0);
    __shared__ float partial[side*side][4];
    int t = threadIdx.x, first = blockIdx.y * side;
    int base = (blockIdx.x + (Striped ? blockIdx.z * gate_stripe : 0)) * side;
    float acc[2][side][side] = {};
#pragma unroll 1
    for (int j = 0; j < embed / 512; ++j) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int i = j * 512 + h * 256 + t;
            float w[side], v[side];
#pragma unroll
            for (int r = 0; r < side; ++r) {
                w[r] = gate_at<Bf16>(gate, (base+r)*embed + i);
                // Duplicate a valid input for discarded tail outputs only.
                v[r] = x[(first+r < n ? first+r : first)*embed + i];
            }
#pragma unroll
            for (int a = 0; a < side; ++a) {
#pragma unroll
                for (int b = 0; b < side; ++b)
                    acc[h][a][b] = fmaf(w[b], v[a], acc[h][a][b]);
            }
        }
    }
#pragma unroll
    for (int a = 0; a < side; ++a) {
#pragma unroll
        for (int b = 0; b < side; ++b) {
            // Only lane zero is consumed; DPP preserves its XOR tree.
            float pair = acc[0][a][b] + acc[1][a][b];
            float v = Striped ? gate_detail::reduce(pair) : sum_wave(pair);
            if (!(t & 63)) partial[a*side+b][t >> 6] = v;
        }
    }
    __syncthreads();
    if (t < side*side && first+t/side < n) {
        const float* p = partial[t];
        logits[(first+t/side)*experts + base+t%side] = (p[0]+p[1]) + (p[2]+p[3]);
    }
}

// One wave, eight candidates per lane. Bias only affects selection; resolve
// equal scores toward the smaller expert id, also across different lanes.
// Coherent: the logits were just written by other CTAs of the same kernel;
// read them from L2 (bypassing a possibly stale L1).
template<bool Coherent>
__device__ __forceinline__ float read_logit(const float* p) {
    if constexpr (Coherent)
        return __uint_as_float(__hip_atomic_load(reinterpret_cast<const unsigned*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
    else return *p;
}
template<bool Coherent>
__device__ __forceinline__ void select_row(const float* logits, const float* bias, int* ids, float* weights, int lane) {
    // Contiguous ownership makes the first winning lane the lowest ID
    // group. Keep IDs out of the cross-lane max reduction entirely.
    static_assert(experts == 64 * 8);
    using gate_detail::Quad;
    float score[8];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        Quad l;
        if constexpr (Coherent) {
#pragma unroll
            for (int i = 0; i < 4; ++i) l[i] = read_logit<true>(logits + 4*(2*lane+j) + i);
        } else l = reinterpret_cast<const Quad*>(logits)[2*lane+j];
        Quad b = reinterpret_cast<const Quad*>(bias)[2*lane+j];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            score[4*j+i] = 1.f / (1.f + expf(-l[i])) + b[i];
    }
    int selected = 0;
#pragma unroll 1
    for (int k = 0; k < picks; ++k) {
        float lo = fmaxf(fmaxf(score[0], score[1]), fmaxf(score[2], score[3]));
        float hi = fmaxf(fmaxf(score[4], score[5]), fmaxf(score[6], score[7]));
        float best = fmaxf(lo, hi);
        int slot = 7;
#pragma unroll
        for (int i = 6; i >= 0; --i)
            if (score[i] == best) slot = i;
        float top = gate_detail::wave_max(best);
        // A last-lane sentinel keeps readlane in range even for all NaNs.
        int owner = __ffsll(__ballot(best == top) | (1ull << 63)) - 1;
        int id = __builtin_amdgcn_readlane(8*lane + slot, owner);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (id == 8*lane+i) score[i] = -__builtin_inff();
        if (lane == k) selected = id;
    }
    // One coalesced ID store and one logit gather for all ten winners.
    float logw = 0.f;
    if (lane < picks) { ids[lane] = selected; logw = read_logit<Coherent>(logits + selected); }
    // Stable normalization even if every selected sigmoid would underflow.
    logw = fminf(logw, 0.f) - log1pf(expf(-fabsf(logw)));
    float mx = lane < picks ? logw : -__builtin_inff();
#pragma unroll
    for (int d = 8; d; d >>= 1) mx = fmaxf(mx, nemo_wave::exchange(mx, d, 64));
    float w = lane < picks ? expf(logw - mx) : 0.f;
    float total = sum_wave(w);
    if (lane < picks) weights[lane] = 3.16f * w / total;
}

__global__ void select_experts(const float* logits, const float* bias, int* ids, float* weights) {
    select_row<false>(logits + blockIdx.x * experts, bias, ids + blockIdx.x * picks,
                      weights + blockIdx.x * picks, threadIdx.x);
}

// Single-token raw FP32 router: one wave per expert exactly as gate_logits,
// four experts per CTA; the last CTA to finish selects the experts.
template<bool Bf16>
__global__ void __launch_bounds__(256)
route_raw(const float* __restrict__ gate, const float* __restrict__ x, float* logits,
          const float* __restrict__ bias, int* ids, float* weights, unsigned* counter) {
    using gate_detail::Quad;
    __shared__ bool last;
    __shared__ Quad sx[embed / 4];
    const int t = threadIdx.x, lane = t & 63, expert = blockIdx.x * 4 + (t >> 6);
    const float* w = gate + (Bf16 ? expert * embed / 2 : expert * embed);
    const auto* v = reinterpret_cast<const Quad*>(x);
    for (int i = t; i < embed / 4; i += 256) sx[i] = v[i];
    __syncthreads();
    Quad a = {}, b = {};
#pragma unroll
    for (int j = 0; j < embed / 512; ++j) {
        int i = j * 128 + lane;
        Quad wa = gate_quad<Bf16>(w, i), wb = gate_quad<Bf16>(w, i+64), xa = sx[i], xb = sx[i+64];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            a[c] = fmaf(wa[c], xa[c], a[c]);
            b[c] = fmaf(wb[c], xb[c], b[c]);
        }
    }
    float result = gate_detail::reduce_quads(a + b);
    if (!lane) logits[expert] = result;
    __threadfence();
    __syncthreads();
    if (!t) last = atomicAdd(counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (t < 64) select_row<true>(logits, bias, ids, weights, t);
    if (!t) *counter = 0;
}

// Single-token router: E experts per CTA reuse one gather of x (each expert
// keeps gate_detail::logits' FMA chains and reduction tree); the last CTA to
// finish selects the experts. counter is zero between launches.
template<bool Compact, int E>
__global__ void __launch_bounds__(256)
route_logits(const float* __restrict__ gate, const float* __restrict__ x, float* logits,
             const float* __restrict__ bias, int* ids, float* weights, unsigned* counter) {
    using gate_detail::Quad;
    __shared__ float partial[E][4];
    __shared__ bool last;
    const int t = threadIdx.x, base = blockIdx.x * E;
    Quad v[3], g[E][3];
#pragma unroll
    for (int e = 0; e < E; ++e)
#pragma unroll
        for (int j = 0; j < 3; ++j) g[e][j] = gate_detail::read_gate<Compact>(gate, ((base+e)*3+j)*256+t);
#pragma unroll
    for (int j = 0; j < 3; ++j) v[j] = gate_detail::gather(x, j*1024+t);
#pragma unroll
    for (int e = 0; e < E; ++e) {
        float a = 0, b = 0;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const Quad w = g[e][j];
            a = fmaf(w[0], v[j][0], a);
            b = fmaf(w[1], v[j][1], b);
            a = fmaf(w[2], v[j][2], a);
            b = fmaf(w[3], v[j][3], b);
        }
        const float r = gate_detail::reduce(a + b);
        if (!(t & 63)) partial[e][t >> 6] = r;
    }
    __syncthreads();
    if (t < E) {
        const float* p = partial[t];
        logits[base+t] = (p[0]+p[1]) + (p[2]+p[3]);
    }
    __threadfence();
    __syncthreads();
    if (!t) last = atomicAdd(counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (t < 64) select_row<true>(logits, bias, ids, weights, t);
    if (!t) *counter = 0;
}
// Each byte indexes the magnitude table with bits 0..2; bit 3 selects
// two's-complement negative. GGUF E2M1 * 2 = {0,1,2,3,4,6,8,12}.
__device__ __forceinline__ unsigned decode4(unsigned q) {
    unsigned idx = q & 0x07070707u;
    unsigned pos = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, idx);
    unsigned neg = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, idx);
    return __builtin_amdgcn_perm(neg, pos, 0x03020100u | ((q >> 1) & 0x04040404u));
}

// Two signed base-254 digits give an activation error <= maxabs/64516
// (apart from FP rounding). Even the worst 32-element dot fits 24 bits.
// Raw benchmark control: two digits and one scale per activation block.
struct Packed {
    unsigned hi[8], lo[8];
    float scale;
};

using Words = unsigned __attribute__((ext_vector_type(4)));
constexpr int bank_blocks = experts * hidden * (latent / 32);
const bool mx_plane = std::getenv("NEMO_MX_PLANE") != nullptr;

__global__ void split_mx(const unsigned char* src, Words* payload, unsigned char* exponents) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    exponents[i] = src[17*i];
    __builtin_memcpy(payload+i, src+17*i+1, 16);
}

const void* load_bank(Layer& l, const char* name) {
    const void* bank = l.get(name);
    if (!mx_plane) return bank;
    if (l.model.bytes(l.prefix + name) != size_t(bank_blocks)*17)
        throw std::runtime_error("invalid MXFP4 bank size");
    // Layer::get owns a fresh writable device copy. Borrow the idle batch
    // workspace during construction: 48 MiB exponents + 12.75 MiB staging.
    constexpr int chunk = bank_blocks / 64;
    static_assert(bank_blocks % chunk == 0 && chunk % 256 == 0);
    auto* raw = static_cast<unsigned char*>(const_cast<void*>(bank));
    auto* scales = reinterpret_cast<unsigned char*>(l.workspace((bank_blocks + 17*chunk)/4));
    auto* tmp = scales + bank_blocks;
    // Compact forward. Once the gap spans a payload chunk, read directly.
    for (int i = 0; i < bank_blocks; i += chunk) {
        auto* src = raw + 17*i;
        if (i < 16*chunk) {
            HIP_OK(hipMemcpyAsync(tmp, src, 17*chunk, hipMemcpyDeviceToDevice, nullptr));
            src = tmp;
        }
        split_mx<<<chunk/256, 256>>>(src, reinterpret_cast<Words*>(raw)+i, scales+i);
        HIP_OK(hipGetLastError());
    }
    HIP_OK(hipMemcpy(raw + 16*bank_blocks, scales, bank_blocks, hipMemcpyDeviceToDevice));
    return bank;
}

// Same byte budget as Packed. Adjacent project lanes read adjacent 16B
// vectors in each of four planes (hi halves, then lo halves).
template<int Blocks> struct ActivationRow {
    Words digit[4][Blocks];
    float scale[Blocks];
};

// NEMO_MX_A8=1: single-digit expert activations (low base-254 digit forced to
// zero in pack, so every consumer computes the same integer sums). Hot
// kernels skip the all-zero second sdot4 chain via their Single template.
const bool mx_a8 = [] { const char* m = std::getenv("NEMO_MX_A8"); return m && m[0] == '1' && !m[1]; }();
template<int Blocks, bool plane>
__global__ void pack(const float* x, Packed* dst, int single) {
    int i = blockIdx.x * 64 + threadIdx.x;
    float v = x[i], m = fabsf(v);
#pragma unroll
    for (int d = 16; d; d >>= 1) m = fmaxf(m, nemo_wave::exchange(m, d, 64));
    float z = m > 0.f ? v * (127.f / m) : 0.f;
    float h = nearbyintf(z);
    int l = single ? 0 : int(nearbyintf((z - h) * 254.f));
    int shift = 8 * (i & 3);
    unsigned a = (unsigned(int(h)) & 255u) << shift;
    unsigned b = (unsigned(l) & 255u) << shift;
#pragma unroll
    for (int d = 2; d; d >>= 1) {
        a |= nemo_wave::exchange(a, d, 64);
        b |= nemo_wave::exchange(b, d, 64);
    }
    if constexpr (plane) {
        using Row = ActivationRow<Blocks>;
        static_assert(sizeof(Row) == Blocks * sizeof(Packed));
        auto& row = reinterpret_cast<Row*>(dst)[i / (32*Blocks)];
        int col = (i / 32) % Blocks;
        if (!(i & 3)) {
            int half = (i / 16) & 1, word = (i / 4) & 3;
            reinterpret_cast<unsigned*>(&row.digit[half][col])[word] = a;
            reinterpret_cast<unsigned*>(&row.digit[half+2][col])[word] = b;
        }
        if (!(i & 31)) row.scale[col] = m / (127.f * 254.f);
        return;
    }
    if (!(i & 3)) {
        dst[i/32].hi[(i/4) & 7] = a;
        dst[i/32].lo[(i/4) & 7] = b;
    }
    if (!(i & 31)) dst[i/32].scale = m / (127.f * 254.f);
}

template<int Blocks, bool plane>
__device__ __forceinline__ float block_dot(const void* weights, int wi, const float* x,
                                          const Packed* packed, int input, int b) {
    auto* raw = static_cast<const unsigned char*>(weights);
    unsigned e;
    Words payload;
    if constexpr (plane) {
        e = raw[16*bank_blocks + wi];
        payload = static_cast<const Words*>(weights)[wi];
    } else {
        e = raw[17*wi];
        __builtin_memcpy(&payload, raw + 17*wi + 1, 16);
    }
    float scale = __uint_as_float(e ? e << 23 : 0x00400000u);
    // Low nibble j pairs with high j+16.
#ifdef NEMO_MOE_FP32
    (void)packed;
    float dot = 0.f;
#else
    (void)x;
    Words digits[4];
    float factor;
    if constexpr (plane) {
        const auto& row = reinterpret_cast<const ActivationRow<Blocks>*>(packed)[input];
#pragma unroll
        for (int j = 0; j < 4; ++j) digits[j] = row.digit[j][b];
        factor = row.scale[b];
    } else {
        factor = packed[input*Blocks+b].scale;
    }
    int hi = 0, lo = 0;
#endif
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        unsigned q = decode4(payload[j & 3] >> (j >= 4 ? 4 : 0));
#ifdef NEMO_MOE_FP32
#pragma unroll
        for (int r = 0; r < 4; ++r)
            dot = fmaf(float((signed char)(q >> (8*r))), x[(input*Blocks+b)*32 + j*4 + r], dot);
#else
        if constexpr (plane) {
            hi = __builtin_amdgcn_sdot4(q, digits[j/4][j&3], hi, false);
            lo = __builtin_amdgcn_sdot4(q, digits[2+j/4][j&3], lo, false);
        } else {
            hi = __builtin_amdgcn_sdot4(q, packed[input*Blocks+b].hi[j], hi, false);
            lo = __builtin_amdgcn_sdot4(q, packed[input*Blocks+b].lo[j], lo, false);
        }
#endif
    }
#ifndef NEMO_MOE_FP32
    float dot = float(hi * 254 + lo) * factor;
#endif
    return scale * (0.5f * dot);
}

// Up: 8 lanes x 3 blocks. Down: 64 lanes x 2 blocks. Each grid.y slice
// processes one chosen expert, grid.z indexes tokens. The up projection
// shares one latent input across all picks; down reads one input per pick.
template<bool up, bool plane>
__global__ void project(const void* weights, const int* ids, const float* x,
                        const Packed* packed, float* y) {
    constexpr int rows = up ? hidden : latent, blocks = (up ? latent : hidden) / 32;
    constexpr int lanes = up ? 8 : 64;
    int k = blockIdx.z * picks + blockIdx.y;
    int input = up ? int(blockIdx.z) : k;
    int lane = threadIdx.x % lanes;
    int row = (blockIdx.x * 128 + threadIdx.x) / lanes;
    int base = (ids[k] * rows + row) * blocks;
    float v = 0.f;
#pragma unroll
    for (int j = 0; j < blocks / lanes; ++j) {
        int b = lane + j * lanes;
        v += block_dot<blocks, plane>(weights, base+b, x, packed, input, b);
    }
#pragma unroll
    for (int d = lanes/2; d; d >>= 1) v += nemo_wave::exchange(v, d, 64);
    if (lane == 0) y[k*rows + row] = up ? activate(v) : v;
}

#ifndef NEMO_MOE_FP32
// One token, split MX bank only. Keep the two projections separate so the
// activated FP32 row goes through exactly the same base-254 pack as prefill.
// A CTA stages the 68-byte activation blocks once for 32 Up or 8 Down rows.
// Each lane reuses one LDS read across two independent output rows.
namespace mx_single {
// Two independent V_PERMs (the XOR identity from df222218, not its 4x2
// batch tile). Selectors 8..11 sign-fill, 12 gives zero, 13..15 give FF.
// Pre-complement the active table bytes to cancel the inactive table.
__device__ __forceinline__ unsigned unpack(unsigned q) {
    unsigned i = q & 0x0f0f0f0fu;
    unsigned p = __builtin_amdgcn_perm(0xf3f7f904u, 0x030201ffu, i);
    unsigned n = __builtin_amdgcn_perm(0x0b0705fcu, 0x0201ff00u, i ^ 0x08080808u);
    return p ^ n;
}

// Only the first lane of each 8- or 64-lane group stores a result. The
// live lanes use the same descending XOR tree as project, including XOR4
// in both octets of each DPP row.
template<int Lanes>
__device__ __forceinline__ float reduce(float v) {
    if constexpr (Lanes == 64) {
        v += nemo_wave::exchange(v, 32, 64);
        v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (16 << 10) | 31));
        v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 15, 15, false));
    }
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x104, 15, 15, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 15, 15, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 15, 15, false));
    return v;
}

template<bool Up>
constexpr int threads = Up ? 128 : 256;
template<bool Up>
constexpr int tile = 2 * threads<Up> / (Up ? 8 : 64);

template<bool Up, bool Single = false>
__global__ void project_rows(const Words* __restrict__ bank, const int* __restrict__ ids,
                             const Packed* __restrict__ packed, float* __restrict__ y) {
    constexpr int rows = Up ? hidden : latent, blocks = (Up ? latent : hidden)/32;
    constexpr int lanes = Up ? 8 : 64, steps = blocks/lanes;
    static_assert(rows % tile<Up> == 0 && blocks % lanes == 0);
    using Panel = ActivationRow<blocks>;
    __shared__ Panel panel;
    int t = threadIdx.x, k = blockIdx.y;
    int lane = t % lanes, row = blockIdx.x * tile<Up> + 2*(t / lanes);
    int base = (ids[k]*rows + row)*blocks + lane;
    const auto& src = reinterpret_cast<const Panel*>(packed)[Up ? 0 : k];
    const auto* scales = reinterpret_cast<const unsigned char*>(bank + bank_blocks);

    // Keep input loads independent of the expert ID. Defer the LDS writes
    // until the streaming payload and exponent loads have been issued.
    Words first, second;
    float activation_scale;
    int plane = t/blocks, col = t%blocks;
    if constexpr (Up) {
        static_assert(threads<true> >= 4*latent/32);
        if (t < 4*blocks) first = src.digit[plane][col];
    } else {
        static_assert(threads<false> == 2*hidden/32);
        first = src.digit[plane][col];
        second = src.digit[plane+2][col];
    }
    if (t < blocks) activation_scale = src.scale[t];

    Words w[steps][2];
    unsigned e[steps][2];
#pragma unroll
    for (int j = 0; j < steps; ++j) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int i = base + r*blocks + j*lanes;
            w[j][r] = bank[i];
            e[j][r] = scales[i];
        }
    }
    __builtin_amdgcn_sched_barrier(0);
    if (t < 4*blocks) panel.digit[plane][col] = first;
    if constexpr (!Up) panel.digit[plane+2][col] = second;
    if (t < blocks) panel.scale[t] = activation_scale;
    __syncthreads();
    float v[2] = {};
#pragma unroll
    for (int j = 0; j < steps; ++j) {
        int b = lane + j*lanes;
        Words digit[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) digit[p] = panel.digit[p][b];
        float factor = panel.scale[b];
        int hi[2] = {}, lo[2] = {};
#pragma unroll
        for (int q = 0; q < 8; ++q) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                unsigned a = unpack(w[j][r][q&3] >> (q >= 4 ? 4 : 0));
                hi[r] = __builtin_amdgcn_sdot4(a, digit[q/4][q&3], hi[r], false);
                if constexpr (!Single) lo[r] = __builtin_amdgcn_sdot4(a, digit[2+q/4][q&3], lo[r], false);
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            unsigned exponent = e[j][r];
            float scale = __uint_as_float(exponent ? exponent << 23 : 0x00400000u);
            float dot = float(hi[r]*254 + lo[r]) * factor;
            v[r] += scale * (0.5f * dot);
        }
        if (j+1 < steps) __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) v[r] = reduce<lanes>(v[r]);
    if (!lane) {
#pragma unroll
        for (int r = 0; r < 2; ++r) y[k*rows + row+r] = Up ? activate(v[r]) : v[r];
    }
}
} // namespace mx_single
#endif

template<bool plane>
void project_pair(const void* up, const void* down, const int* ids, const float* z,
                  Packed* p, float* h, float* rows, int n, hipStream_t s) {
#ifndef NEMO_MOE_FP32
    pack<latent/32, plane><<<n*latent/64, 64, 0, s>>>(z, p, mx_a8);
    HIP_OK(hipGetLastError());
    if (plane && n == 1) {
        auto kernel = mx_a8 ? mx_single::project_rows<true, true> : mx_single::project_rows<true, false>;
        kernel<<<dim3(hidden/mx_single::tile<true>, picks), mx_single::threads<true>, 0, s>>>(
            static_cast<const Words*>(up), ids, p, h);
    } else
#endif
    {
        project<true, plane><<<dim3(hidden/16, picks, n), 128, 0, s>>>(up, ids, z, p, h);
    }
    HIP_OK(hipGetLastError());
#ifndef NEMO_MOE_FP32
    pack<hidden/32, plane><<<n*picks*hidden/64, 64, 0, s>>>(h, p, mx_a8);
    HIP_OK(hipGetLastError());
    if (plane && n == 1) {
        auto kernel = mx_a8 ? mx_single::project_rows<false, true> : mx_single::project_rows<false, false>;
        kernel<<<dim3(latent/mx_single::tile<false>, picks), mx_single::threads<false>, 0, s>>>(
            static_cast<const Words*>(down), ids, p, rows);
    } else
#endif
    {
        project<false, plane><<<dim3(latent/2, picks, n), 128, 0, s>>>(down, ids, h, p, rows);
    }
    HIP_OK(hipGetLastError());
}

__global__ void mix_norm(const float* rows, const float* weights, const float* norm, float* out) {
    __shared__ float partial[4];
    int t = threadIdx.x;
    rows += blockIdx.x * picks * latent;
    weights += blockIdx.x * picks;
    out += blockIdx.x * latent;
    float v[3] = {};
#pragma unroll
    for (int k = 0; k < picks; ++k) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
            v[j] = fmaf(weights[k], rows[k*latent + j*256 + t], v[j]);
    }
    float ss = sum_wave(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    if (!(t & 63)) partial[t >> 6] = ss;
    __syncthreads();
    ss = (partial[0]+partial[1]) + (partial[2]+partial[3]);
    float inv = rsqrtf(ss / latent + 1.e-5f);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        int i = t + j*256;
        out[i] = v[j] * inv * norm[i];
    }
}

__global__ void add_route(const float* routed, float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    y[i] += routed[i];
}

// Structure of arrays: each field starts with n tightly packed token rows.
struct BatchScratch {
    float logits[batch_capacity * experts];
    int ids[batch_capacity * picks];
    float weights[batch_capacity * picks];
    float z[batch_capacity * latent];
    float h[batch_capacity * picks * hidden];
    float rows[batch_capacity * picks * latent];
#ifndef NEMO_MOE_FP32
    unsigned tiles[batch_capacity * picks];
    // Expert-major tiles for the weight-stationary up projection.
    unsigned group_tiles[batch_capacity * picks + experts];
    int group_counts[batch_capacity * picks + experts];
    int group_order[batch_capacity * picks];
    alignas(16) Packed packed[batch_capacity * picks * hidden / 32];
#endif
};
static_assert(sizeof(BatchScratch) <= scratch_words * sizeof(float));

#ifndef NEMO_MOE_FP32
#include "mx_batch.hpp"
#endif
} // namespace moe_detail

struct Dense {
    const void *up, *down;
    float *h, *batch_h;
    explicit Dense(Layer& l) : up(l.get("ffn_up.weight")), down(l.get("ffn_down.weight")),
                              h(l.alloc(moe_detail::dense)),
                              batch_h(l.workspace(tile_rows * moe_detail::dense)) {}

    void batch(const float* x, float* y, int n, hipStream_t s) {
        using namespace moe_detail;
        q8_batch(up, x, batch_h, embed, dense, n, s);
        activate_rows<<<n*dense/256, 256, 0, s>>>(batch_h);
        HIP_OK(hipGetLastError());
        q8_batch(down, batch_h, y, dense, embed, n, s);
    }

    void run(const float* normalized_ffn, float* y, hipStream_t s) {
        using namespace moe_detail;
        activated_up(up, normalized_ffn, h, embed, dense, s);
        q8(down, h, y, dense, embed, s);
    }
};

struct MoE {
    bool compact_gate = false;
    bool gate_bf16 = false;
    // Raw router rows as BF16 high halves when every low half is zero.
    static const float* load_gate(Layer& l, bool& bf16) {
        const auto key = l.prefix + "ffn_gate_inp.weight";
        constexpr size_t count = size_t(moe_detail::experts) * moe_detail::embed;
        if (l.model.bytes(key) != count*sizeof(float)) throw std::runtime_error("invalid gate size");
        const auto* src = static_cast<const unsigned*>(l.model.data(key));
        unsigned bits = 0;
        for (size_t i = 0; i < count; ++i) bits |= src[i];
        bf16 = !(bits & 0xffffu);
        if (!bf16) return l.f32("ffn_gate_inp.weight");
        std::vector<unsigned short> high(count);
        for (size_t i = 0; i < count; ++i) high[i] = (unsigned short)(src[i] >> 16);
        auto* out = static_cast<float*>(l.reserve(count*sizeof(unsigned short)));
        HIP_OK(hipMemcpy(out, high.data(), count*sizeof(unsigned short), hipMemcpyHostToDevice));
        return out;
    }
    const float *gate, *bias, *norm;
    const void *compress, *expand, *up, *down, *shared_up, *shared_down;
    float *logits, *weights, *z, *h, *rows, *routed, *shared_h;
    int* ids;
    unsigned* counter;
    moe_detail::Packed* packed = nullptr;
    moe_detail::BatchScratch* scratch;

    explicit MoE(Layer& l) {
        using namespace moe_detail;
        scratch = reinterpret_cast<BatchScratch*>(l.workspace(sizeof(BatchScratch)/sizeof(float)));
        gate = gate_detail::enabled ? gate_detail::load(l, compact_gate) : load_gate(l, gate_bf16);
        bias = static_cast<const float*>(l.get("ffn_exp_probs_b"));
        norm = static_cast<const float*>(l.get("moe_up_norm.weight"));
        compress = l.get("moe_down_proj.weight");
        expand = l.get("moe_up_proj.weight");
        up = load_bank(l, "ffn_up_exps.weight");
        down = load_bank(l, "ffn_down_exps.weight");
        shared_up = l.get("ffn_up_shexp.weight");
        shared_down = l.get("ffn_down_shexp.weight");
        logits = l.alloc(experts);
        ids = reinterpret_cast<int*>(l.alloc(picks));
        counter = reinterpret_cast<unsigned*>(l.alloc(1));
        weights = l.alloc(picks);
        z = l.alloc(latent);
        h = l.alloc(picks*hidden);
        rows = l.alloc(picks*latent);
        routed = l.alloc(embed);
        shared_h = l.alloc(hidden);
#ifndef NEMO_MOE_FP32
        packed = reinterpret_cast<Packed*>(l.alloc(picks*hidden/32 * sizeof(Packed)/sizeof(float)));
#endif
    }

    void batch(const float* normalized_shortcut, const float* normalized_ffn, float* y,
               int n, hipStream_t s) {
        using namespace moe_detail;
        auto& b = *scratch;
        if (gate_detail::enabled) {
            gate_detail::launch(gate, compact_gate, normalized_shortcut, b.logits, b.h, n, s);
        } else if (n >= gate_side) {
            int groups = (n+gate_side-1)/gate_side;
            if (gate_tile) { // Explicit request for the original unstriped tile.
                dim3 grid(experts/gate_side, groups);
                (gate_bf16 ? gate_logits_tile<false,true> : gate_logits_tile<false,false>)<<<grid, 256, 0, s>>>(gate, normalized_shortcut, b.logits, n);
            } else {
                dim3 grid(gate_stripe, groups, experts/(gate_stripe*gate_side));
                (gate_bf16 ? gate_logits_tile<true,true> : gate_logits_tile<true,false>)<<<grid, 256, 0, s>>>(gate, normalized_shortcut, b.logits, n);
            }
        } else {
            (gate_bf16 ? gate_logits<true> : gate_logits<false>)<<<dim3(experts, n), 64, 0, s>>>(gate, normalized_shortcut, b.logits);
        }
        HIP_OK(hipGetLastError());
        select_experts<<<n, 64, 0, s>>>(b.logits, bias, b.ids, b.weights);
        HIP_OK(hipGetLastError());
        q8_batch(compress, normalized_shortcut, b.z, embed, latent, n, s);
#ifdef NEMO_MOE_FP32
        Packed* p = nullptr;
#else
        Packed* p = b.packed;
        if (mx_batch && n >= 64) {
            auto pair = mx_plane ? mx_batch_pair<true> : mx_batch_pair<false>;
            pair(up, down, b, n, s);
        } else
#endif
        {
            auto pair = mx_plane ? project_pair<true> : project_pair<false>;
            pair(up, down, b.ids, b.z, p, b.h, b.rows, n, s);
        }
        mix_norm<<<n, 256, 0, s>>>(b.rows, b.weights, norm, b.z);
        HIP_OK(hipGetLastError());

        // The expert hidden rows are dead; publish the expanded route here.
        q8_batch(expand, b.z, b.h, latent, embed, n, s);
        // Keep the route in the first n*embed elements until the add.
        static_assert(embed + hidden <= picks * hidden);
        float* shared = b.h + n*embed;
        q8_batch(shared_up, normalized_ffn, shared, embed, hidden, n, s);
        activate_rows<<<n*hidden/256, 256, 0, s>>>(shared);
        HIP_OK(hipGetLastError());
        q8_batch(shared_down, shared, y, hidden, embed, n, s);
        add_route<<<n*embed/256, 256, 0, s>>>(b.h, y);
        HIP_OK(hipGetLastError());
    }

    void route(const float* normalized_shortcut, hipStream_t s) {
        using namespace moe_detail;
        // Router and expert selection in one launch.
        if (gate_detail::enabled) {
            constexpr int E = 4;
            auto kernel = compact_gate ? route_logits<true, E> : route_logits<false, E>;
            kernel<<<experts/E, 256, 0, s>>>(gate, normalized_shortcut, logits, bias, ids, weights, counter);
        } else (gate_bf16 ? route_raw<true> : route_raw<false>)<<<experts/4, 256, 0, s>>>(gate, normalized_shortcut, logits, bias, ids, weights, counter);
        HIP_OK(hipGetLastError());
        q8(compress, normalized_shortcut, z, embed, latent, s);
        auto pair = mx_plane ? project_pair<true> : project_pair<false>;
        pair(up, down, ids, z, packed, h, rows, 1, s);
        mix_norm<<<1, 256, 0, s>>>(rows, weights, norm, z);
        HIP_OK(hipGetLastError());
        q8(expand, z, routed, latent, embed, s);
    }

    // A concurrent route is consumed only by add_route.
    // add=false leaves y without the routed row; the caller folds it into the
    // residual update (same float add as add_route). The stream still joins.
    void finish(const float* normalized_ffn, float* y, hipStream_t s, hipEvent_t ready=nullptr, bool add=true) {
        using namespace moe_detail;
        activated_up(shared_up, normalized_ffn, shared_h, embed, hidden, s);
        q8(shared_down, shared_h, y, hidden, embed, s);
        if (ready) HIP_OK(hipStreamWaitEvent(s,ready,0));
        if (!add) return;
        add_route<<<embed/256, 256, 0, s>>>(routed, y);
        HIP_OK(hipGetLastError());
    }

    void run(const float* normalized_shortcut, const float* normalized_ffn, float* y, hipStream_t s) {
        route(normalized_shortcut, s);
        finish(normalized_ffn, y, s);
    }
};
