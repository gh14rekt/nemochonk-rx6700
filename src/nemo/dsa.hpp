#pragma once

// Included inside namespace nemo. Mistral 5 Nano: NoPE MQA and an independent
// four-head indexer. Cache rows are contiguous, two binary16s per float slot by default.
namespace dsa_detail {
constexpr int dim = 256, heads = 16, idim = 128, ih = 4, top = 2048;
constexpr int tile = 32, stride = dim + 2;
#ifdef NEMO_DSA_FP32
using Element = float;
#else
using Element = _Float16;
#endif
using H4 = Element __attribute__((ext_vector_type(4)));
constexpr int pair_slots = 2 * sizeof(Element) / sizeof(float);
constexpr int kv_stride = dim * pair_slots, index_stride = idim/2 * pair_slots;

__device__ __forceinline__ H4 load4(const float* p) {
    H4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ void pack(float* out, float a, float b) {
    const Element pair[2] = {Element(a), Element(b)};
    __builtin_memcpy(out, pair, sizeof(pair));
}

template<int width>
__device__ __forceinline__ float sum(float v) {
#pragma unroll
    for (int i = width / 2; i; i >>= 1) v += nemo_wave::exchange(v, i, 64);
    return v;
}

// K and V are raw projections. Only the index key gets affine LayerNorm.
__global__ void store(const float* k, const float* v, const float* raw, const float* w, const float* b,
                      float* cache, float* index) {
    const int lane = threadIdx.x;
    if (blockIdx.x < 4) {
        const int i = blockIdx.x * 64 + lane;
        const float* src = (i < dim/2 ? k : v) + blockIdx.y * dim + (2*i % dim);
        pack(cache + blockIdx.y * kv_stride + i * pair_slots, src[0], src[1]);
        return;
    }
    const int i = 2 * lane;
    raw += blockIdx.y * idim;
    float a = raw[i], c = raw[i+1];
    const float mean = sum<64>(a + c) / idim;
    a -= mean;
    c -= mean;
    const float inv = rsqrtf(sum<64>(a*a + c*c) / idim + 1e-6f);
    pack(index + blockIdx.y * index_stride + lane * pair_slots, a * inv * w[i] + b[i], c * inv * w[i+1] + b[i+1]);
}

__device__ __forceinline__ float sum256(float x, float* shared) {
    const int t = threadIdx.x;
    x = sum<64>(x);
    if (!(t & 63)) shared[t >> 6] = x;
    __syncthreads();
    x = sum<4>(shared[t & 3]);
    __syncthreads();
    return x;
}

__global__ void norm_query(const float* x, const float* w, const float* b, float* out) {
    __shared__ float part[4];
    const int t = threadIdx.x;
    x += blockIdx.x * 3072;
    out += blockIdx.x * 3072;
    float total = 0;
    for (int i = t; i < 3072; i += 256) total += x[i];
    const float mean = sum256(total, part) / 3072;
    float var = 0;
    for (int i = t; i < 3072; i += 256) {
        const float d = x[i] - mean;
        var += d*d;
    }
    const float inv = rsqrtf(sum256(var, part) / 3072 + 1e-6f);
    for (int i = t; i < 3072; i += 256) out[i] = (x[i] - mean) * inv * w[i] + b[i];
}

// Eight keys per wave. Keep the four dot products independent until ReLU;
// the index weights themselves are signed. Turn scores into monotone uints.
__global__ __launch_bounds__(256) void score(const float* index, const float* q, const float* weights,
                      unsigned* keys, int n) {
    // Adjacent CTAs share the same 32 index keys across queries.
    q += blockIdx.x * ih * idim;
    weights += blockIdx.x * ih;
    keys += blockIdx.x * gridDim.y * 32;
    n += blockIdx.x;
    const int t = blockIdx.y * 256 + threadIdx.x, row = t / 8, lane = t & 7;
    float dot[ih] = {};
#pragma unroll
    for (int i = lane * 4; i < idim; i += 32) {
        const H4 k = row < n ? load4(index + row * index_stride + i/2 * pair_slots) : H4{};
#pragma unroll
        for (int h = 0; h < ih; ++h) {
#pragma unroll
            for (int j = 0; j < 4; ++j) dot[h] += q[h*idim + i+j] * float(k[j]);
        }
    }
    float s = 0;
#pragma unroll
    for (int h = 0; h < ih; ++h)
        s += fmaxf(sum<8>(dot[h]), 0.f) * (weights[h] * 0.04419417382415922f);
    if (!lane && row < n) {
        unsigned u = __float_as_uint(s);
        if ((u << 1) == 0) u = 0; // tie both signed zeros
        keys[row] = u ^ ((u >> 31) ? ~0u : 0x80000000u);
    }
}

// gfx906: only the leader of each octet consumes the reduction. A row
// shift by four is XOR 4 for lanes 0..3 and 8..11 of each 16-lane row;
// the two quad permutations only mix those surviving lanes with each other.
__device__ __forceinline__ float sum_octet_leader(float v) {
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x104, 15, 15, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 15, 15, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 15, 15, false));
    return v;
}

// Four waves share a 4-query (8 KiB) panel. Each wave computes 4 x 16
// scores, with two keys per octet. Keep K, not all 32 dots, across heads.
__global__ __launch_bounds__(256) void score_tiled(const float* __restrict__ index,
        const float* __restrict__ q, const float* __restrict__ weights,
        unsigned* __restrict__ keys, int first, int rows, int pitch) {
    using Q4 = float __attribute__((ext_vector_type(4)));
    constexpr int vectors = idim/4, stripes = vectors/8;
    __shared__ Q4 panel[4][ih][vectors];
    const int t = threadIdx.x, lane = t & 7, query = 4*blockIdx.x;
    const int end = query+4 < rows ? query+4 : rows;
    const int last = first + end - 2; // inclusive; don't read invalid cache capacity
    const int base = 64*blockIdx.y + 16*(t >> 6) + ((t >> 3) & 7);

    // Issue contiguous Q reads first, then independent K reads before
    // publishing Q. Even a partial query group fills the whole panel.
    Q4 x[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int a = query + (t >> 7) + 2*i;
        const int src = a < end ? a : end-1;
        __builtin_memcpy(&x[i], q + src*ih*idim + (t & 127)*4, sizeof(Q4));
    }
    H4 packed[stripes][2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = base + 8*r;
        const float* k = index + (row < last ? row : last)*index_stride;
        // One aligned 64-byte segment per octet per FP16 load. Preserve
        // lane ownership (4*lane + 32*i) for the DPP reduction below.
#pragma unroll
        for (int i = 0; i < stripes; ++i)
            packed[i][r] = load4(k + (lane + 8*i)*2*pair_slots);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
        panel[(t >> 7) + 2*i][(t >> 5) & 3][t & 31] = x[i];
    __syncthreads();

    Q4 k[stripes][2];
#pragma unroll
    for (int i = 0; i < stripes; ++i)
#pragma unroll
        for (int r = 0; r < 2; ++r)
            k[i][r] = __builtin_convertvector(packed[i][r], Q4);

    float value[4][2] = {};
#pragma unroll 1
    for (int h = 0; h < ih; ++h) {
        float dot[4][2] = {};
#pragma unroll
        for (int i = 0; i < stripes; ++i) {
            // Eight octets broadcast the same eight float4s from LDS.
            Q4 v[4];
#pragma unroll
            for (int a = 0; a < 4; ++a) v[a] = panel[a][h][8*i+lane];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int a = 0; a < 4; ++a) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) dot[a][r] += v[a][j] * k[i][r][j];
                }
            }
        }
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            const int src = query+a < end ? query+a : end-1;
            const float scale = weights[src*ih+h] * 0.04419417382415922f;
#pragma unroll
            for (int r = 0; r < 2; ++r)
                value[a][r] += fmaxf(sum_octet_leader(dot[a][r]), 0.f) * scale;
        }
    }
#pragma unroll
    for (int a = 0; a < 4; ++a) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = base + 8*r;
            if (!lane && query+a < end && row < first + query + a) {
                unsigned u = __float_as_uint(value[a][r]);
                if ((u << 1) == 0) u = 0;
                keys[(query+a)*pitch + row] = u ^ ((u >> 31) ? ~0u : 0x80000000u);
            }
        }
    }
}

// Four most-significant-byte passes find the exact kth score. No inter-block
// ordering assumptions: each block owns a histogram, then one CTA selects.
// Stripe hot bytes over LDS banks, then reduce locally before choose.
template<int stripes>
__global__ void histogram(const unsigned* keys, int n, unsigned* hist,
                          const unsigned* state, int shift, int pitch) {
    keys += blockIdx.y * pitch;
    hist += blockIdx.y * gridDim.x * 256;
    state += blockIdx.y * 2;
    n += blockIdx.y;
    constexpr int step = stripes == 1 ? 256 : 257;
    __shared__ unsigned bins[step*stripes];
    const int t = threadIdx.x;
    const unsigned prefix = shift == 24 ? 0u : state[0];
    const unsigned mask = 0xffffff00u << shift;
#pragma unroll
    for (int j = 0; j < stripes; ++j) bins[j*step+t] = 0;
    __syncthreads();
    for (int i = blockIdx.x * 256 + t; i < n; i += gridDim.x * 256) {
        const unsigned k = keys[i];
        if ((k & mask) == prefix) atomicAdd(bins + (t % stripes)*step + ((k >> shift) & 255), 1u);
    }
    __syncthreads();
    unsigned total = 0;
#pragma unroll
    for (int j = 0; j < stripes; ++j) total += bins[j*step+t];
    hist[blockIdx.x * 256 + t] = total;
}

// Inclusive block scan. All 256 lanes participate, including empty chunks.
__device__ __forceinline__ unsigned scan(unsigned x, unsigned* tmp) {
    const int t = threadIdx.x, wave = t >> 6;
#pragma unroll
    for (int i = 1; i < 64; i *= 2) {
        const unsigned a = nemo_wave::up(x, i, 64);
        if ((t & 63) >= i) x += a;
    }
    if ((t & 63) == 63) tmp[wave] = x;
    __syncthreads();
    for (int i = 0; i < wave; ++i) x += tmp[i];
    __syncthreads();
    return x;
}

__global__ void choose(const unsigned* hist, int blocks, unsigned* state, int shift) {
    __shared__ unsigned tmp[4];
    hist += blockIdx.x * blocks * 256;
    state += blockIdx.x * 2;
    const int bin = 255 - threadIdx.x;
    unsigned count = 0;
    for (int b = 0; b < blocks; ++b) count += hist[256*b + bin];
    const unsigned rank = shift == 24 ? top : state[1];
    const unsigned end = scan(count, tmp);
    if (end - count < rank && rank <= end) {
        state[0] = (shift == 24 ? 0u : state[0]) | (unsigned(bin) << shift);
        state[1] = rank - (end - count);
    }
}

// Single nonresident query: split the histogram rows over 16 wave64s. A lane
// owns four adjacent bins; the final wave scans groups in descending order
// and resolves the winning group locally. No cross-CTA synchronization.
__global__ __launch_bounds__(1024) void choose_single(const unsigned* hist, int blocks,
                                                       unsigned* state, int shift) {
    using Four = unsigned __attribute__((ext_vector_type(4)));
    __shared__ Four partial[16][64];
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int group = 63 - lane;
    Four counts = {};
#pragma unroll 4
    for (int b = wave; b < blocks; b += 16) {
        Four v;
        __builtin_memcpy(&v, hist + b*256 + group*4, sizeof(v));
        counts += v;
    }
    const unsigned rank = shift == 24 ? top : state[1];
    partial[wave][lane] = counts;
    __syncthreads();
    if (wave) return;
#pragma unroll
    for (int w = 1; w < 16; ++w) counts += partial[w][lane];
    const unsigned total = counts[0] + counts[1] + counts[2] + counts[3];
    unsigned end = total;
#pragma unroll
    for (int i = 1; i < 64; i *= 2) {
        const unsigned a = nemo_wave::up(end, i, 64);
        if (lane >= i) end += a;
    }
    unsigned before = end - total;
    if (before < rank && rank <= end) {
#pragma unroll
        for (int j = 3; j >= 0; --j) {
            if (rank <= before + counts[j]) {
                const unsigned bin = group*4 + j;
                state[0] = (shift == 24 ? 0u : state[0]) | (bin << shift);
                state[1] = rank - before;
                break;
            }
            before += counts[j];
        }
    }
}

// Unlike the long-row path, keep each key live across every radix pass
// and the final two position-ordered scatters. Sixteen private wave spans;
// only their packed (greater, equal) counts cross wave boundaries.
template<int items>
__global__ __launch_bounds__(1024) void resident(const unsigned* keys, int n, int* selected) {
    static_assert(items*1024 < 65536 && top == 2048);
    constexpr int stripes = 32;
    __shared__ unsigned bins[257*stripes], tmp[16], cut, need;
    const int t = threadIdx.x, wave = t >> 6, lane = t & 63;
    const int base = wave * 64 * items + lane;
    unsigned key[items];
#pragma unroll
    for (int j=0; j<items; ++j) key[j] = base + j*64 < n ? keys[base+j*64] : 0;
    unsigned prefix = 0, rank = top;
#pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
        for (int i=t; i<257*stripes; i+=1024) bins[i] = 0;
        __syncthreads();
        const unsigned mask = 0xffffff00u << shift;
#pragma unroll
        for (int j=0; j<items; ++j) {
            const unsigned v = key[j];
            if (base+j*64 < n && (v & mask) == prefix)
                atomicAdd(bins + (lane%stripes)*257 + ((v >> shift) & 255), 1u);
        }
        __syncthreads();
        unsigned count = 0, end = 0;
        if (t < 256) {
            const int bin = 255-t;
#pragma unroll
            for (int i=0; i<stripes; ++i) count += bins[i*257+bin];
            end = count;
#pragma unroll
            for (int i=1; i<64; i*=2) {
                const unsigned a = nemo_wave::up(end,i,64);
                if (lane>=i) end += a;
            }
            if (lane==63) tmp[wave] = end;
        }
        __syncthreads();
        if (t < 256) {
            for (int w=0;w<wave;++w) end += tmp[w];
            if (end-count < rank && rank <= end) {
                cut = prefix | ((255u-t) << shift);
                need = rank-(end-count);
            }
        }
        __syncthreads();
        prefix = cut;
        rank = need;
        __syncthreads();
    }
    unsigned count = 0;
#pragma unroll
    for (int j=0; j<items; ++j) {
        count += __popcll(__ballot(key[j] > prefix));
        count += __popcll(__ballot(base+j*64 < n && key[j] == prefix)) << 16;
    }
    // The total equal count fits in 16 bits, and fewer than top keys
    // are strictly above the cut. The packed scan cannot carry.
    if (!lane) tmp[wave] = count;
    __syncthreads();
    if (!wave) {
        unsigned v = tmp[lane & 15], before = v;
#pragma unroll
        for (int i=1; i<16; i*=2) {
            const unsigned a = nemo_wave::up(before,i,64);
            if (lane>=i) before += a;
        }
        if (lane<16) tmp[lane] = before-v;
    }
    __syncthreads();
    unsigned a = tmp[wave] & 65535, e = top-rank + (tmp[wave]>>16);
    const auto lower = (1ull << lane)-1;
#pragma unroll
    for (int j=0; j<items; ++j) {
        const int i = base+j*64;
        const auto gt = __ballot(key[j] > prefix), eq = __ballot(i < n && key[j] == prefix);
        if (i<n && key[j]>=prefix) {
            const unsigned pos = key[j] > prefix ? a + __popcll(gt & lower) : e + __popcll(eq & lower);
            if (pos<top) selected[pos] = i;
        }
        a += __popcll(gt);
        e += __popcll(eq);
    }
}

// Compact the two sets separately, each in position order. state[1] is
// precisely the number of earliest threshold ties needed to complete top-k.
template<bool emit>
__global__ void compact(const unsigned* keys, int n, const unsigned* state,
                        unsigned* offsets, int* selected, int pitch) {
    keys += blockIdx.y * pitch;
    state += blockIdx.y * 2;
    offsets += blockIdx.y * 512;
    selected += blockIdx.y * top;
    n += blockIdx.y;
    const int lane = threadIdx.x, b = blockIdx.x;
    const int chunk = (n + 255) / 256;
    const unsigned cut = state[0];
    unsigned a = emit ? offsets[b] : 0, e = emit ? offsets[256+b] : 0;
    const unsigned long long lower = (1ull << lane) - 1;
    for (int base = b * chunk; base < (b+1) * chunk && base < n; base += 64) {
        const int i = base + lane;
        const bool valid = i < n && i < (b+1) * chunk;
        const unsigned k = valid ? keys[i] : 0;
        const auto gt = __ballot(valid && k > cut);
        const auto eq = __ballot(valid && k == cut);
        if (emit && valid && k >= cut) {
            const unsigned j = k > cut ? a + __popcll(gt & lower) : e + __popcll(eq & lower);
            if (j < top) selected[j] = i;
        }
        a += __popcll(gt);
        e += __popcll(eq);
    }
    if (!emit && !lane) {
        offsets[b] = a;
        offsets[256+b] = e;
    }
}

__global__ void prefix(unsigned* offsets, const unsigned* state) {
    __shared__ unsigned tmp[4];
    const int t = threadIdx.x;
    offsets += blockIdx.x * 512;
    state += blockIdx.x * 2;
    const unsigned a = offsets[t], e = offsets[256+t];
    offsets[t] = scan(a, tmp) - a;
    offsets[256+t] = top - state[1] + scan(e, tmp) - e;
}

// Split each head into 32-key tiles. A wave handles four keys at a time,
// with 16 lanes covering all 256 channels. Emit unnormalized partials and
// (maximum, mass) so the second pass can combine them without overflow.
template<bool batched>
__global__ __launch_bounds__(64) void attend(const float* q, const float* cache, const int* selected,
                       int n, float* partial, float* out) {
    // Schedule all MQA heads together, and dense queries together per KV tile.
    const int h = batched ? blockIdx.x : blockIdx.y;
    const int row = batched ? (selected ? blockIdx.z : blockIdx.y) : 0;
    const int part = batched ? (selected ? blockIdx.y : blockIdx.z) : blockIdx.x;
    if (selected) selected += row * top;
    else n += row;
    if (part * tile >= n) return;
    const int tiles = (n + tile-1)/tile;
    q += row * heads * dim;
    out += row * heads * dim;
    partial += row * heads * (selected ? gridDim.y : gridDim.z) * stride;
    const int lane = threadIdx.x, d = (lane & 15) * 4;
    const int start = part * tile + (lane >> 4);
    float logits[tile/4], mx = -3.402823466e38f;
    int rows[tile/4];
#pragma unroll
    for (int r = 0; r < tile/4; ++r) {
        const int i = start + 4*r;
        rows[r] = i < n ? (selected ? selected[i] : i) : 0;
        float dot = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = d + 64*j;
            const H4 k = load4(cache + rows[r]*kv_stride + c/2 * pair_slots);
#pragma unroll
            for (int z = 0; z < 4; ++z) dot += q[h*dim+c+z] * float(k[z]);
        }
        dot = sum<16>(dot);
        logits[r] = i < n ? dot * 0.0625f : -3.402823466e38f;
        mx = fmaxf(mx, logits[r]);
    }
    mx = fmaxf(mx, nemo_wave::exchange(mx, 16, 64));
    mx = fmaxf(mx, nemo_wave::exchange(mx, 32, 64));
    float acc[16] = {}, mass = 0;
#pragma unroll
    for (int r = 0; r < tile/4; ++r) {
        const float p = start + 4*r < n ? expf(logits[r] - mx) : 0.f;
        mass += p;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const H4 v = load4(cache + rows[r]*kv_stride + (dim/2 + d/2 + 32*j) * pair_slots);
#pragma unroll
            for (int z = 0; z < 4; ++z) acc[4*j+z] += p * float(v[z]);
        }
    }
    mass += nemo_wave::exchange(mass, 16, 64);
    mass += nemo_wave::exchange(mass, 32, 64);
    float* dst = partial + (h * tiles + part) * stride;
    if (!lane && tiles > 1) {
        dst[dim] = mx;
        dst[dim+1] = mass;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        float a = acc[i];
        a += nemo_wave::exchange(a, 16, 64);
        a += nemo_wave::exchange(a, 32, 64);
        if (lane < 16) {
            const int c = d + 64*(i/4) + (i & 3);
            if (tiles == 1) out[h*dim+c] = a / mass;
            else dst[c] = a;
        }
    }
}

__global__ void merge(const float* partial, int max_tiles, float* out, int count) {
    const int tiles = count == top ? top/tile : (count + blockIdx.y + tile-1)/tile;
    if (tiles <= 1) return; // attend wrote this row directly
    partial += blockIdx.y * heads * max_tiles * stride;
    out += blockIdx.y * heads * dim;
    __shared__ float scale[64], denom;
    const int t = threadIdx.x, h = blockIdx.x;
    partial += h * tiles * stride;
    if (t < 64) {
        float m = t < tiles ? partial[t*stride+dim] : -3.402823466e38f;
        float mx = m;
#pragma unroll
        for (int i = 32; i; i >>= 1) mx = fmaxf(mx, nemo_wave::exchange(mx, i, 64));
        const float p = expf(m - mx);
        scale[t] = p;
        const float mass = sum<64>(t < tiles ? p * partial[t*stride+dim+1] : 0.f);
        if (!t) denom = mass;
    }
    __syncthreads();
    float a = 0;
    for (int i = 0; i < tiles; ++i) a += scale[i] * partial[i*stride+t];
    out[h*dim+t] = a / denom;
}

#include "dsa_mqa.hpp"
#include "dsa_projection.hpp"

const bool tiled_score = std::getenv("NEMO_DSA_TILE") != nullptr;
const bool striped_radix = std::getenv("NEMO_DSA_RADIX") != nullptr;
} // namespace dsa_detail

// Unsloth keeps the four indexer projection rows in FP32.
__global__ void index_weights_f32(const float* w,const float* x,float* y) {
    const int row=blockIdx.x;
    const int token=blockIdx.y;
    float sum=0;
    for (int i=threadIdx.x;i<width;i+=64)
        sum=fmaf(w[row*width+i],x[token*width+i],sum);
    sum=dsa_detail::sum<64>(sum);
    if (!threadIdx.x) y[token*dsa_detail::ih+row]=sum;
}

struct DSA {
    bool fp32_index=false;
    void index_projection(const float* x,float* y,int n,hipStream_t s) {
        using namespace dsa_detail;
        if (fp32_index) {
            index_weights_f32<<<dim3(ih,n),64,0,s>>>(static_cast<const float*>(wiw),x,y);
            HIP_OK(hipGetLastError());
        } else if (n==1) q8(wiw,x,y,width,ih,s);
        else q8_batch(wiw,x,y,width,ih,n,s);
    }
    const void *wq, *wk, *wv, *wo, *wiq, *wik, *wiw;
    const float *qn, *qb, *kn, *kb;
    float *q, *kv, *o, *qin, *iq, *ik, *iw, *cache, *index, *partial;
    unsigned *keys, *hist, *state;
    int* selected;
    float* work;
    static constexpr int work_slots = 32000000;

    explicit DSA(Layer& l) {
        using namespace dsa_detail;
        wq = l.get("attn_q.weight");
        wk = l.get("attn_k.weight");
        wv = l.get("attn_v.weight");
        wo = l.get("attn_output.weight");
        wiq = l.get("idx_wq_b.weight");
        wik = l.get("idx_wk.weight");
        fp32_index=!l.model.is_q8(l.prefix+"idx_weights.weight");
        wiw = l.get("idx_weights.weight");
        qn = static_cast<const float*>(l.get("idx_q_norm.weight"));
        qb = static_cast<const float*>(l.get("idx_q_norm.bias"));
        kn = static_cast<const float*>(l.get("idx_k_norm.weight"));
        kb = static_cast<const float*>(l.get("idx_k_norm.bias"));
        q = l.alloc(heads*dim);
        kv = l.alloc(2*dim);
        o = l.alloc(heads*dim);
        qin = l.alloc(3072);
        iq = l.alloc(ih*idim);
        ik = l.alloc(idim);
        iw = l.alloc(ih);
        cache = l.cache(kv_stride);
        index = l.cache(index_stride);
        partial = l.alloc(heads * (top/tile) * stride);
        keys = reinterpret_cast<unsigned*>(l.alloc(l.ctx));
        hist = reinterpret_cast<unsigned*>(l.alloc(256*256));
        state = reinterpret_cast<unsigned*>(l.alloc(2));
        selected = reinterpret_cast<int*>(l.alloc(top));
        work = l.workspace(work_slots);
    }

    template<bool append_only>
    void project_cache(const float* x, int pos, hipStream_t s) {
        using namespace dsa_detail;
        const bool sparse = !append_only && pos >= top;
        if (fuse_projection) {
            if (sparse) norm_query<<<1,256,0,s>>>(x, qn, qb, qin);
            const int count = append_only ? cache_rows : dense_rows + (sparse ? ih*idim + (fp32_index?0:ih) : 0);
            if (q8i::enabled) {
                project<append_only, true><<<(count+15)/16,512,0,s>>>(
                    wk, wv, wik, wq, wiq, wiw, x, qin, kv, ik, q, iq, iw);
            } else project<append_only><<<(count+7)/8,256,0,s>>>(
                wk, wv, wik, wq, wiq, wiw, x, qin, kv, ik, q, iq, iw);
        } else {
            if (!append_only) q8(wq, x, q, width, heads*dim, s);
            q8(wk, x, kv, width, dim, s);
            q8(wv, x, kv+dim, width, dim, s);
            q8(wik, x, ik, width, idim, s);
        }
        store<<<5,64,0,s>>>(kv, kv+dim, ik, kn, kb, cache + pos*kv_stride, index + pos*index_stride);
        if (sparse && fuse_projection && fp32_index) index_projection(x,iw,1,s);
        if (sparse && !fuse_projection) {
            norm_query<<<1,256,0,s>>>(x, qn, qb, qin);
            q8(wiq, qin, iq, width, ih*idim, s);
            index_projection(x,iw,1,s);
        }
    }

    void append(const float* x, int pos, hipStream_t s) {
        project_cache<true>(x, pos, s);
    }

    void run(const float* x, float* y, int pos, hipStream_t s) {
        using namespace dsa_detail;
        project_cache<false>(x, pos, s);
        const int n = pos + 1;
        if (n > top) select_rows(index, iq, iw, keys, hist, state, selected, n, 1, s);
        const int count = n > top ? top : n;
        const int tiles = (count + tile-1)/tile;
        if (n > top) {
            // Single-query sparse tiles are full too. Reuse each K/V gather
            // across the same group of heads as batched prefill.
            attend_rows(q, cache, selected, o, n, 1, partial, heads*(top/tile)*stride, s);
        } else {
            attend<false><<<dim3(tiles,heads),64,0,s>>>(q, cache, nullptr, count, partial, o);
            if (tiles > 1) merge<<<heads,256,0,s>>>(partial, tiles, o, count);
        }
        q8(wo, o, y, heads*dim, 3072, s);
    }

    // One radix/compaction launch sequence for the entire sparse suffix.
    // Each row has its own causal length, threshold and position-stable ties.
    static void select_rows(const float* index, const float* iq, const float* iw,
                            unsigned* keys, unsigned* hist, unsigned* state, int* selected,
                            int first, int rows, hipStream_t s,
                            bool tiled = dsa_detail::tiled_score, bool striped = dsa_detail::striped_radix) {
        using namespace dsa_detail;
        const int last = first + rows - 1;
        const int pitch = (last+31)/32 * 32;
        if (tiled && rows > 1)
            score_tiled<<<dim3((rows+3)/4,(pitch+63)/64),256,0,s>>>(index, iq, iw, keys, first, rows, pitch);
        else
            score<<<dim3(rows,pitch/32),256,0,s>>>(index, iq, iw, keys, first);
        // The 16K resident specialization spills SGPRs on gfx1031. Keep the
        // normal multi-kernel path for this range on RDNA2. It also avoids
        // the suspect kernel in the failed 16K MTP/radix configuration.
        constexpr int resident_limit=std::string_view(NEMO_TARGET_ARCH)=="gfx1031"?8192:16384;
        if (rows == 1 && last <= resident_limit && striped) {
            if (last <= 4096) resident<4><<<1,1024,0,s>>>(keys, last, selected);
            else if (last <= 8192) resident<8><<<1,1024,0,s>>>(keys, last, selected);
            else resident<16><<<1,1024,0,s>>>(keys, last, selected);
            return;
        }
        // Batched rows supply parallelism; fewer blocks cut histogram traffic
        // and the serial sum in choose. Keep the existing scratch upper bound.
        const bool hot = striped && rows > 1 && last >= 65536;
        const int blocks = hot ? 64 : (last >= 65536 ? 256 : (last+255)/256);
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (hot) histogram<8><<<dim3(blocks,rows),256,0,s>>>(keys, first, hist, state, shift, pitch);
            else histogram<1><<<dim3(blocks,rows),256,0,s>>>(keys, first, hist, state, shift, pitch);
            if (rows == 1)
                choose_single<<<1,1024,0,s>>>(hist, blocks, state, shift);
            else
                choose<<<rows,256,0,s>>>(hist, blocks, state, shift);
        }
        // Histogram storage is dead and has >=512 words per sparse row.
        const dim3 grid(256,rows);
        compact<false><<<grid,64,0,s>>>(keys, first, state, hist, selected, pitch);
        prefix<<<rows,256,0,s>>>(hist, state);
        compact<true><<<grid,64,0,s>>>(keys, first, state, hist, selected, pitch);
    }

    // Split only partials when possible: at 8-16K all 128 rows can share
    // a selection pass even though their attention partials exceed 32M.
    static void attend_rows(const float* q, const float* cache, const int* ids, float* out,
                            int first, int rows, float* parts, int available, hipStream_t s,
                            int group = dsa_detail::mqa_heads) {
        using namespace dsa_detail;
        const int longest = ids ? top : first+rows-1;
        const int cap = available / (heads * ((longest+tile-1)/tile) * stride);
        if (cap<1) throw std::runtime_error("insufficient DSA workspace");
        for (int r = 0; r < rows; r += cap) {
            const int size = rows-r < cap ? rows-r : cap;
            const int count = ids ? top : first+r;
            const int tiles = ((ids ? top : count+size-1)+tile-1)/tile;
            const float* query = q + r*heads*dim;
            const int* selected = ids ? ids+r*top : nullptr;
            float* dst = out + r*heads*dim;
            if (selected && group == 2)
                attend_mqa<2><<<dim3(heads/2,tiles,size),64,0,s>>>(query, cache, selected, parts);
            else if (selected && group == 4)
                attend_mqa<4><<<dim3(heads/4,tiles,size),64,0,s>>>(query, cache, selected, parts);
            else {
                const dim3 grid = ids ? dim3(heads,tiles,size) : dim3(heads,size,tiles);
                attend<true><<<grid,64,0,s>>>(query, cache, selected, count, parts, dst);
            }
            if (tiles > 1) merge<<<dim3(heads,size),256,0,s>>>(parts, tiles, dst, count);
        }
    }

    void batch(const float* x, float* y, int pos, int n, hipStream_t s) {
        using namespace dsa_detail;
        if (!n) return;
        if (n == 1) return run(x, y, pos, s);
        float* bq = work;
        float* bo = bq + n*heads*dim;
        float* bk = bo + n*heads*dim;
        float* bv = bk + n*dim;
        float* bik = bv + n*dim;
        float* bin = bik + n*idim;
        float* biq = bin + n*3072;
        float* biw = biq + n*ih*idim;
        float* scratch = biw + n*ih;
        q8_batch(wq, x, bq, 3072, heads*dim, n, s);
        q8_batch(wk, x, bk, 3072, dim, n, s);
        q8_batch(wv, x, bv, 3072, dim, n, s);
        q8_batch(wik, x, bik, 3072, idim, n, s);
        store<<<dim3(5,n),64,0,s>>>(bk, bv, bik, kn, kb, cache + pos*kv_stride, index + pos*index_stride);

        const int dense = pos >= top ? 0 : (pos+n <= top ? n : top-pos);
        const int available = work_slots - int(scratch-work);
        if (dense) attend_rows(bq, cache, nullptr, bo, pos+1, dense, scratch, available, s);
        if (dense < n) {
            const float* suffix = x + dense*3072;
            norm_query<<<n-dense,256,0,s>>>(suffix, qn, qb, bin);
            q8_batch(wiq, bin, biq, 3072, ih*idim, n-dense, s);
            index_projection(suffix,biw,n-dense,s);

            // Only selected positions survive selection. Reuse scores, histograms
            // and threshold storage for attention partials on the same stream.
            const int last = pos+n;
            const int pitch = (last+31)/32 * 32;
            const int bins = last >= 65536 ? 65536 : (last+255)/256 * 256;
            const int cap = available / (top + pitch + bins + 2);
            if (cap<1) throw std::runtime_error("insufficient DSA workspace");
            for (int r = dense; r < n; r += cap) {
                const int rows = n-r < cap ? n-r : cap;
                int* ids = reinterpret_cast<int*>(scratch);
                float* parts = scratch + rows*top;
                auto* scores = reinterpret_cast<unsigned*>(parts);
                auto* bins_out = scores + rows*pitch;
                select_rows(index, biq + (r-dense)*ih*idim, biw + (r-dense)*ih,
                            scores, bins_out, bins_out + rows*bins, ids, pos+r+1, rows, s);
                attend_rows(bq + r*heads*dim, cache, ids, bo + r*heads*dim,
                            pos+r+1, rows, parts, available - rows*top, s);
            }
        }
        q8_batch(wo, bo, y, heads*dim, 3072, n, s);
    }
};
