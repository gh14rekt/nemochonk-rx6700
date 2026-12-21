// Qwen stand-alone DFlash2. The two-tap conv, split attention, two-stage top-k,
// and selector lattice are adapted from src/poly/inkling_dflash2.cu.
#include "dflash2_qwen.hpp"
#include "swift_head4.hpp"
#include "strata/artifact/gguf_reader.hpp"

#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <vector>

namespace strata::core::dflash2_qwen {
namespace {

constexpr int kLayers = 5, kFF = 3 * kWidth, kH = 128;
constexpr int kQHeads = kQ4Lite ? 16 : 32, kKVHeads = kQ4Lite ? 2 : 8;
// Four query heads per CTA preserve the existing 256-thread attention layout.
// Qwen4 has eight queries per KV head: adjacent CTAs read the same KV head.
constexpr int kQueryGroup = 4, kAttnGroups = kQHeads / kQueryGroup;
constexpr int kGroupsPerKV = kQHeads / kKVHeads / kQueryGroup;
static_assert(kQHeads % (kKVHeads * kQueryGroup) == 0);
constexpr int kQ = kH * kQHeads, kKV = kH * kKVHeads, kRank = 256;
constexpr int kGroup = 16, kDyn = 4 * (kWidth / kGroup), kSteps = kBlock - 1;
constexpr int kChunk = 32, kMaxParts = (kWindow + kBlock - 2) / kChunk + 1;
constexpr int kContextBatch = 128;
constexpr float kEps = 1e-6f;
constexpr float kTheta = kQ4Lite ? 10000000.f : 10000.f;
static_assert(kWindow % kChunk == 0 && (kWindow & (kWindow - 1)) == 0);

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void require_device(int device) {
    int current=-1;
    check(cudaGetDevice(&current),"DFlash2 device query");
    if (current!=device) throw std::runtime_error("DFlash2 device selection failed");
}
void blas_check(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + ": " + std::to_string(s));
}
int ceil_div(int a, int b) { return (a + b - 1) / b; }

struct OnDevice {
    int old;
    explicit OnDevice(int device) {
        check(cudaGetDevice(&old), "get current device");
        if (old != device) check(cudaSetDevice(device), "set drafter device");
    }
    ~OnDevice() { (void)cudaSetDevice(old); }
};

enum Type : uint32_t { F32 = 0, F16 = 1, Q4_0 = 2, Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14, BF16 = 30 };
struct Matrix {
    const uint8_t* data = nullptr;
    size_t stride = 0;  // bytes per row
    int in = 0, out = 0;
    uint32_t type = F32;
};

__device__ __forceinline__ float half_at(const uint8_t* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

template <uint32_t T>
__device__ __forceinline__ float value(const uint8_t* w, int c) {
    if constexpr (T == F32) return reinterpret_cast<const float*>(w)[c];
    if constexpr (T == F16) return half_at(w + 2 * c);
    if constexpr (T == BF16) return __uint_as_float(uint32_t(reinterpret_cast<const uint16_t*>(w)[c]) << 16);
    if constexpr (T == Q8_0) {
        const auto* b = w + c / 32 * 34;
        return half_at(b) * reinterpret_cast<const int8_t*>(b)[2 + c % 32];
    }
    if constexpr (T == Q4_0) {
        const auto* b = w + c / 32 * 18;
        const int j = c % 32;
        return half_at(b) * (((b[2 + j % 16] >> (4 * (j / 16))) & 15) - 8);
    }
    if constexpr (T == Q4_K || T == Q5_K) {
        const auto* b = w + c / 256 * (T == Q5_K ? 176 : 144);
        const int j = c % 256, g = j / 32;
        const auto* sc = b + 4;
        const int scale = g < 4 ? sc[g] & 63 : (sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4);
        const int minimum = g < 4 ? sc[g + 4] & 63 : (sc[g + 4] >> 4) | ((sc[g] >> 6) << 4);
        const auto* qs = b + (T == Q5_K ? 48 : 16);
        int q = (qs[32 * (j / 64) + j % 32] >> (4 * (g % 2))) & 15;
        if constexpr (T == Q5_K) q |= ((b[16 + j % 32] >> g) & 1) << 4;
        return (half_at(b) * scale) * q - half_at(b + 2) * minimum;
    }
    if constexpr (T == Q6_K) {
        const auto* b = w + c / 256 * 210;
        const int j = c % 256, ip = j / 128, q = j % 128 / 32, lane = j % 32;
        const int lo = (b[64 * ip + 32 * (q % 2) + lane] >> (4 * (q / 2))) & 15;
        const int hi = (b[128 + 32 * ip + lane] >> (2 * q)) & 3;
        return half_at(b + 208) * reinterpret_cast<const int8_t*>(b)[192 + j / 16] * ((lo | (hi << 4)) - 32);
    }
}

__device__ __forceinline__ float row_value(Matrix w, const uint8_t* row, int c) {
    switch (w.type) {
        case Q4_0: return value<Q4_0>(row, c);
        case Q8_0: return value<Q8_0>(row, c);
        case Q4_K: return value<Q4_K>(row, c);
        case Q5_K: return value<Q5_K>(row, c);
        case Q6_K: return value<Q6_K>(row, c);
        case F16: return value<F16>(row, c);
        case BF16: return value<BF16>(row, c);
        default: return value<F32>(row, c);
    }
}

// Stage FP32 inputs in LDS and reuse each decoded weight across the block's active rows.
// Subgroups of 16 (four per wave64) consume 16 contiguous values; no activation quantization.
template <uint32_t T, int Batch>
__global__ void __launch_bounds__(256) linear_kernel(Matrix w, const float* x, float* y, int rows) {
    constexpr int kTile = 512, kLanes = 16, kOutputs = 256 / kLanes;
    __shared__ float tile[Batch][kTile];
    const int tid = threadIdx.x, lane = tid % kLanes, o = blockIdx.x * kOutputs + tid / kLanes;
    const uint8_t* wr = w.data + o * w.stride;
    float sums[Batch] = {};
    for (int start = 0; start < w.in; start += kTile) {
        const int n = min(w.in - start, kTile);
        for (int j = tid; j < rows * n; j += 256) tile[j / n][j % n] = x[size_t(j / n) * w.in + start + j % n];
        __syncthreads();
        if (o < w.out) {
            for (int j = lane; j < n; j += kLanes) {
                const float d = value<T>(wr, start + j);
#pragma unroll
                for (int r = 0; r < Batch; ++r) if (r < rows) sums[r] = fmaf(d, tile[r][j], sums[r]);
            }
        }
        __syncthreads();
    }
    for (int r = 0; r < rows; ++r) {
        float s = sums[r];
        for (int d = 8; d; d >>= 1) s += __shfl_xor(s, d, kLanes);
        if (o < w.out && lane == 0) y[size_t(r) * w.out + o] = s;
    }
}

template <uint32_t T>
void small_product(Matrix w, const float* x, float* y, int n, cudaStream_t stream) {
    const int grid = ceil_div(w.out, 16);
    if (n == 1) linear_kernel<T, 1><<<grid, 256, 0, stream>>>(w, x, y, n);
    else if (n <= 4) linear_kernel<T, 4><<<grid, 256, 0, stream>>>(w, x, y, n);
    else linear_kernel<T, 8><<<grid, 256, 0, stream>>>(w, x, y, n);
}

template <uint32_t T>
__global__ void expand_kernel(Matrix w, float* out, size_t n) {
    const size_t j = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j < n) out[j] = value<T>(w.data + (j / w.in) * w.stride, j % w.in);
}

__global__ void embed_kernel(Matrix emb, int32_t anchor, int32_t mask, float* out) {
    const int c = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    if (c < kWidth) out[r * kWidth + c] = row_value(emb, emb.data + size_t(r ? mask : anchor) * emb.stride, c);
}

__device__ __forceinline__ float sum_wave(float x) {
    for (int d = 32; d; d >>= 1) x += __shfl_xor(x, d, 64);
    return x;
}

__global__ void rms_kernel(const float* x, const float* w, float* y) {
    __shared__ float ss[4];
    const int t = threadIdx.x, r = blockIdx.x;
    x += r * kWidth;
    y += r * kWidth;
    float sum = 0.f;
    for (int c = t; c < kWidth; c += 256) sum = fmaf(x[c], x[c], sum);
    sum = sum_wave(sum);
    if (t % 64 == 0) ss[t / 64] = sum;
    __syncthreads();
    const float scale = rsqrtf((ss[0] + ss[1] + ss[2] + ss[3]) / kWidth + kEps);
    for (int c = t; c < kWidth; c += 256) y[c] = (x[c] * scale) * w[c];
}

__global__ void norm_rope_kernel(const float* x, const float* w, const float* freq, float* y, int64_t first) {
    const int c = threadIdx.x, row = blockIdx.y;
    const size_t off = (size_t(row) * gridDim.x + blockIdx.x) * kH;
    const float u = x[off + c], v = x[off + c + 64];
    const float scale = rsqrtf(sum_wave(u * u + v * v) / kH + kEps);
    float s, cs;
    sincosf(float(first + row) * freq[c], &s, &cs);
    const float a = (u * scale) * w[c], b = (v * scale) * w[c + 64];
    y[off + c] = a * cs - b * s;
    y[off + c + 64] = b * cs + a * s;
}

__global__ void conv_kernel(const float* x, const float* dyn, const float* base, int stage, float* out) {
    const int r = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    if (c >= kWidth) return;
    const int g = c / kGroup, groups = kWidth / kGroup;
    const float* d = dyn + r * kDyn + stage * 2 * groups;
    base += stage * 2 * kWidth;
    float v = (base[c] + d[g]) * x[r * kWidth + c];
    if (r) v += (base[kWidth + c] + d[groups + g]) * x[(r - 1) * kWidth + c];
    if (stage == 0) out[r * kWidth + c] = v;
    else out[r * kWidth + c] += v;
}

__global__ void swiglu_kernel(const float* gate, const float* up, float* out, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) out[i] = (gate[i] / (1.f + expf(-gate[i]))) * up[i];
}

template <typename Ring>
__global__ void store_kernel(const float* k, const float* v, Ring* kc, Ring* vc, int64_t first) {
    const int r = blockIdx.x;
    const size_t slot = size_t((first + r) & (kWindow - 1));
    const float* src = (blockIdx.y ? v : k) + r * kKV;
    Ring* dst = (blockIdx.y ? vc : kc) + slot * kKV;
    for (int c = threadIdx.x; c < kKV; c += 256) {
        if constexpr (sizeof(Ring) == 2) dst[c] = __float2half(src[c]);
        else dst[c] = src[c];
    }
}

__device__ __forceinline__ float ring_read(__half v) { return __half2float(v); }
__device__ __forceinline__ float ring_read(float v) { return v; }

// A CTA covers four queries per block row, over 32 keys. Qwen4 uses the donor's
// per-query sliding cutoff; Qwen3.8 keeps its qualified common-block cutoff.
template <typename Ring>
__global__ void __launch_bounds__(256) attention_parts(const float* q, const float* k, const float* v,
                                                        const Ring* kc, const Ring* vc, int64_t first,
                                                        int prefix, int rows, float* partial, bool causal) {
    constexpr int kQueries = kBlock * 4;
    __shared__ float qs[kQueries][kH + 1], ks[kChunk][kH + 1], vs[kChunk][kH + 1];
    __shared__ float ps[kQueries][kChunk + 1];
    const int g = blockIdx.x, kvh = g / kGroupsPerKV, chunk = blockIdx.y, tid = threadIdx.x;
    const int nq = rows * 4, count = min(kChunk, prefix + rows - chunk * kChunk);
    for (int i = tid; i < nq * kH; i += 256) {
        const int j = i / kH, c = i % kH;
        qs[j][c] = q[(j / 4 * kQHeads + g * 4 + j % 4) * kH + c];
    }
    for (int i = tid; i < count * kH; i += 256) {
        const int j = i / kH, c = i % kH, key = chunk * kChunk + j;
        if (key < prefix) {
            const size_t off = size_t((first + key) & (kWindow - 1)) * kKV + kvh * kH + c;
            ks[j][c] = ring_read(kc[off]);
            vs[j][c] = ring_read(vc[off]);
        } else {
            const int off = (key - prefix) * kKV + kvh * kH + c;
            ks[j][c] = k[off];
            vs[j][c] = v[off];
        }
    }
    __syncthreads();
    const int qi = tid / 8, s = tid % 8;
    float m = -INFINITY, score[kChunk / 8];
    if (qi < nq) {
#pragma unroll
        for (int i = 0; i < kChunk / 8; ++i) {
            const int j = s + 8 * i;
            float dot = 0.f;
            if (j < count) {
#pragma unroll 8
                for (int d = 0; d < kH; ++d) dot = fmaf(qs[qi][d], ks[j][d], dot);
            }
            const int key = chunk * kChunk + j;
            const bool visible = !kQ4Lite || ((!causal || key <= prefix + qi / 4) && key > prefix + qi / 4 - kWindow);
            score[i] = j < count && visible ? dot * 0.08838834764831845f : -INFINITY;
            m = fmaxf(m, score[i]);
        }
        for (int off = 4; off; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 8));
    }
    float l = 0.f;
    if (qi < nq) {
#pragma unroll
        for (int i = 0; i < kChunk / 8; ++i) {
            const float e = score[i] == -INFINITY ? 0.f : expf(score[i] - m);
            ps[qi][s + i * 8] = e;
            l += e;
        }
        for (int off = 4; off; off >>= 1) l += __shfl_xor(l, off, 8);
    }
    __syncthreads();
    if (qi >= nq) return;
    float a[16] = {};
    for (int j = 0; j < count; ++j) {
        const float e = ps[qi][j];
#pragma unroll
        for (int d = 0; d < 16; ++d) a[d] = fmaf(e, vs[j][s * 16 + d], a[d]);
    }
    float* o = partial + ((g * gridDim.y + chunk) * nq + qi) * (kH + 2);
#pragma unroll
    for (int d = 0; d < 16; ++d) o[s * 16 + d] = a[d];
    if (s == 0) { o[kH] = m; o[kH + 1] = l; }
}

__global__ void attention_merge(const float* partial, int parts, int nq, float* out) {
    __shared__ float ws[kMaxParts], denom;
    const int g = blockIdx.x, qi = blockIdx.y, d = threadIdx.x;
    const int stride = nq * (kH + 2);
    const float* p = partial + (g * parts * nq + qi) * (kH + 2);
    if (d < 64) {
        const float m = d < parts ? p[d * stride + kH] : -INFINITY;
        const float m2 = d + 64 < parts ? p[(d + 64) * stride + kH] : -INFINITY;
        float big = fmaxf(m, m2);
        for (int off = 32; off; off >>= 1) big = fmaxf(big, __shfl_xor(big, off, 64));
        const float w = d < parts ? expf(m - big) : 0.f;
        ws[d] = w;
        float z = d < parts ? w * p[d * stride + kH + 1] : 0.f;
        if (d + 64 < parts) {
            const float w2 = expf(m2 - big);
            ws[d + 64] = w2;
            z += w2 * p[(d + 64) * stride + kH + 1];
        }
        z = sum_wave(z);
        if (d == 0) denom = z;
    }
    __syncthreads();
    float a = 0.f;
    for (int c = 0; c < parts; ++c) a = fmaf(ws[c], p[c * stride + d], a);
    out[(qi / 4 * kQHeads + g * 4 + qi % 4) * kH + d] = a / denom;
}

struct Candidate { float logit; int32_t id; };
constexpr int kTopParts = 512, kSpan = (kVocab + kTopParts - 1) / kTopParts;
constexpr Candidate kInvalid{-INFINITY, INT32_MAX};
__device__ __forceinline__ bool better(Candidate a, Candidate b) {
    return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
}
__device__ __forceinline__ Candidate wave_best(Candidate x) {
    for (int d = 32; d; d >>= 1) {
        const Candidate a{__shfl_xor(x.logit, d, 64), __shfl_xor(x.id, d, 64)};
        if (better(a, x)) x = a;
    }
    return x;
}

__global__ void top_parts(const float* logit, Candidate* out) {
    const int lane = threadIdx.x, first = blockIdx.x * kSpan;
    logit += size_t(blockIdx.y) * kVocab;
    out += (blockIdx.y * kTopParts + blockIdx.x) * kTop;
    constexpr int slots = (kSpan + 63) / 64;
    Candidate items[slots];
#pragma unroll
    for (int j = 0; j < slots; ++j) {
        const int i = lane + j * 64;
        const float v = i < kSpan && first + i < kVocab ? logit[first + i] : -INFINITY;
        items[j] = i < kSpan && first + i < kVocab ? Candidate{isnan(v) ? -INFINITY : v, first + i} : kInvalid;
    }
    for (int i = 0; i < kTop; ++i) {
        Candidate local = kInvalid;
        int at = 0;
#pragma unroll
        for (int j = 0; j < slots; ++j) if (better(items[j], local)) { local = items[j]; at = j; }
        const auto best = wave_best(local);
        if (local.id == best.id) items[at] = kInvalid;
        if (lane == 0) out[i] = best;
    }
}

struct DeviceResult {
    int32_t tokens[kSteps];
    float prob[kSteps];
    int32_t ids[kSteps * kTop];
    float unary[kSteps * kTop];
};

// Keep HEAD4 shard messages small. Only the merged result has a lattice,
// adjacent so opt-in host selection still uses one DMA and one fence.
struct AskBuffer {
    DeviceResult head;
    float lattice[kSteps * kTop * kTop];
};

__global__ void top_merge(const Candidate* part, DeviceResult* out) {
    __shared__ Candidate waves[4];
    const int t = threadIdx.x, row = blockIdx.x;
    const Candidate* l = part + (row * kTopParts + 2 * t) * kTop;
    int left = 0, right = 0;
    for (int i = 0; i < kTop; ++i) {
        const auto a = left < kTop ? l[left] : kInvalid;
        const auto b = right < kTop ? l[kTop + right] : kInvalid;
        const bool use_left = better(a, b);
        const auto mine = use_left ? a : b;
        auto best = wave_best(mine);
        if (t % 64 == 0) waves[t / 64] = best;
        __syncthreads();
        best = waves[0];
        for (int j = 1; j < 4; ++j) if (better(waves[j], best)) best = waves[j];
        __syncthreads();
        if (mine.id == best.id && best.id != INT32_MAX) (use_left ? left : right)++;
        if (t == 0) { out->ids[row * kTop + i] = best.id; out->unary[row * kTop + i] = best.logit; }
    }
}

__device__ __forceinline__ float code_at(Matrix w, int id, int c) {
    const auto* p = w.data + size_t(id) * w.stride;
    switch (w.type) {
        case Q8_0: return value<Q8_0>(p, c);
        case Q4_0: return value<Q4_0>(p, c);
        case BF16: return value<BF16>(p, c);
        case F16: return value<F16>(p, c);
        default: return value<F32>(p, c);
    }
}

__global__ void edges_kernel(const DeviceResult* raw, const float* projected, Matrix pred, Matrix succ,
                             int anchor, float* edges) {
    __shared__ float ps[kTop][kRank + 1], ss[kTop][kRank + 1];
    const int s = blockIdx.x, tid = threadIdx.x;
    const int pred_rows = s == 0 ? 1 : kTop;
    for (int i = tid; i < kTop * kRank; i += 256) {
        const int j = i / kRank, c = i % kRank;
        if (j < pred_rows) ps[j][c] = code_at(pred, s ? raw->ids[(s - 1) * kTop + j] : anchor, c)
                                     * projected[s * kRank + c];
        ss[j][c] = code_at(succ, raw->ids[s * kTop + j], c);
    }
    __syncthreads();
    const int a = tid / kTop, b = tid % kTop;
    if (a < pred_rows) {
        float dot = 0.f;
        for (int c = 0; c < kRank; ++c) dot = fmaf(ps[a][c], ss[b][c], dot);
        edges[s * kTop * kTop + tid] = raw->unary[s * kTop + b] + dot;
    }
}

__global__ void walk_kernel(DeviceResult* out, const float* edges, int steps) {
    int prev = 0;
    for (int s = 0; s < steps; ++s) {
        const float* e = edges + (s * kTop + prev) * kTop;
        int best = 0;
        for (int b = 1; b < kTop; ++b) if (e[b] > e[best]) best = b;
        out->tokens[s] = out->ids[s * kTop + best];
        out->prob[s] = 1.f;  // reference's T=0 is a one-hot proposal law
        prev = best;
    }
}

void validate_draft(const GgufFile& f, bool causal = false) {
    const auto& meta = f.metadata();
    const auto require = [&](bool ok, const std::string& name) {
        if (!ok) throw std::runtime_error(f.path() + ": unsupported " + name);
    };
    const auto* arch = f.get("general.architecture");
    require(arch && arch->s == "dflash", "general.architecture");
    const auto scalar = [&](const char* name, double v) {
        const auto* m = f.get(name);
        require(m && m->is_num() && m->num() == v, name);
    };
    const auto array = [&](const char* name, std::initializer_list<int> vals) {
        const auto* m = f.get(name);
        require(m && m->type == MetaType::ARRAY && m->items.size() == vals.size(), name);
        size_t j = 0;
        for (int i : vals) require(m->items[j++].num() == i, name);
    };
    scalar("dflash.block_count", kLayers);
    scalar("dflash.embedding_length", kWidth);
    scalar("dflash.feed_forward_length", kFF);
    scalar("dflash.attention.head_count", kQHeads);
    scalar("dflash.attention.head_count_kv", kKVHeads);
    scalar("dflash.attention.key_length", kH);
    scalar("dflash.attention.value_length", kH);
    scalar("dflash.attention.causal", causal);
    scalar("dflash.attention.layer_norm_rms_epsilon", kEps);
    scalar("dflash.rope.freq_base", kTheta);
    scalar("dflash.block_size", causal ? 16 : kBlock); // causal prefix, evaluate only B<=8
    scalar("dflash.attention.sliding_window", kWindow);
    scalar("dflash.conv_kernel_size", 2);
    scalar("dflash.conv_group_size", kGroup);
    scalar("dflash.selector_rank", kRank);
    scalar("dflash.selector_top_k", causal ? 32 : kTop); // explicit shortlist ablation
    scalar("tokenizer.ggml.mask_token_id", kMask);
    if constexpr (kQ4Lite) array("dflash.target_layers", {20, 24, 28, 32, 36});
    else array("dflash.target_layers", {6, 16, 26, 36, 46});
    if constexpr (kQ4Lite) {
        const auto* style = f.get("dflash.tap_style");
        if (causal) {
            // The donor omits tap_style. A renamed hc_mean file can have the
            // same geometry: bind the mapped bytes, not just the basename.
            // Non-cryptographic identity check; deployment also pins SHA256.
            require(!style, "unexpected causal tap style");
            uint64_t fingerprint = 1469598103934665603ull;
            for (uint64_t i = 0; i < f.file_size(); ++i)
                fingerprint = (fingerprint ^ f.file_data()[i]) * 1099511628211ull;
            require((f.file_size() == 431124064 && fingerprint == 0x98293dba5cd7ec97ull) ||
                    (f.file_size() == 334130784 && fingerprint == 0x11844913167597c7ull), "dymoo attn_mix");
            std::fprintf(stderr, "DYMOO causal=1 trained=16 prefix=%d shortlist=%d\n", kBlock, kTop);
        } else {
            require(style && style->type == MetaType::STRING && style->s == "block-input", "dflash.tap_style");
        }
    }
    array("dflash.attention.sliding_window_pattern", {1, 1, 1, 1, 1});
    array("dflash.rope.dimension_sections", {64, 0, 0, 0});
    for (const auto& [key, value] : meta)
        if (key.find("softcap") != std::string::npos) require(value.is_num() && value.num() == 0, key);
    require(f.tensors().size() == 6 + kLayers * 15, "draft tensor inventory");
}

#include "dflash2_qwen_fast.cuh"
#ifdef STRATA_GEOMETRY_Q4_LITE
#include "dflash2_qwen_split.cuh"
#endif
#ifdef STRATA_DFLASH2_INSPECT
#include "dflash2_qwen_inspect.cuh"
#endif

struct Layer {
    Matrix ap, fp, q, k, v, o, gate, up, down;
    Packed pap, pfp, qkv, po, gu, pdown;
    const float *an, *fn, *qn, *kn, *abase, *fbase;
    const float *bulk_k, *bulk_v;
    __half *kc, *vc;
    float *kc_reference = nullptr, *vc_reference = nullptr;
};

}  // namespace

struct Drafter::Impl {
    explicit Impl(int d) : device(d) {}
    ~Impl() {
        int old = device;
        (void)cudaGetDevice(&old);
        const bool selected = cudaSetDevice(device) == cudaSuccess;
        const bool drained = selected && (!st || cudaStreamSynchronize(st) == cudaSuccess);
#ifdef STRATA_GEOMETRY_Q4_LITE
        if (split) {
            // Lost GPU3: its DMA may still reference the mailbox and drafter
            // buffers. Drain the other owners but defer those frees to exit.
            if (!drained) split->mailbox = nullptr;
            split.reset();
            if (!drained || cudaSetDevice(device) != cudaSuccess) {
                (void)cudaSetDevice(old);
                return;
            }
        }
#else
        (void)drained;
#endif
        if (!drained) { (void)cudaSetDevice(old); return; }
        if (blas) (void)cublasDestroy(blas);
        for (auto e : events) if (e) (void)cudaEventDestroy(e);
        if (st) (void)cudaStreamDestroy(st);
        if (readback) (void)cudaFreeHost(readback);
        if (emb_pin) (void)cudaFreeHost(emb_pin);
        for (void* p : allocations) (void)cudaFree(p);
        (void)cudaSetDevice(old);
    }
    int device;
    int64_t lo = 0, hi = 0;
    bool empty = true, int8 = false, packed = false, causal = false;
    int head_mode = 0, layout = 0;
    bool small_tiles = false;
    size_t head_bytes = 0;
    Quant aq{}, aq2{};
    Packed pfc, phead, psel;
    float* rounded = nullptr;
    cudaStream_t st = nullptr;
    cublasHandle_t blas = nullptr;
    cudaEvent_t events[4]{};
    float* mirror_taps = nullptr;
    std::vector<void*> allocations;
    Matrix fc, embedding, head, selector, pred, succ;
    const float *cn, *fin, *freq, *bulk_fc;
    Layer layers[kLayers]{};
    float *x, *h, *prepared, *dyn, *q, *qr, *k, *kr, *v, *att, *projected;
    float *gate, *up, *gated, *hidden, *logits, *sel, *edges, *partial;
    Candidate* parts;
    DeviceResult* result;
    AskBuffer *packet, *readback = nullptr;
#ifdef STRATA_GEOMETRY_Q4_LITE
    std::unique_ptr<HeadSplit> split;
#endif
#ifdef STRATA_DFLASH2_INSPECT
    bool probing = false;
    size_t probe_index = 0;
    std::vector<std::vector<unsigned char>> original;
    template<class T> void probe(const char* name, const T* ptr, size_t count) {
        std::vector<unsigned char> bytes(count * sizeof(T));
        check(cudaMemcpyAsync(bytes.data(), ptr, bytes.size(), cudaMemcpyDeviceToHost, st), name);
        check(cudaStreamSynchronize(st), name);
        if (!small_tiles) original.push_back(std::move(bytes));
        else if (probe_index >= original.size() || bytes != original[probe_index])
            throw std::runtime_error(std::string("tile parity mismatch: ") + name + " snapshot=" + std::to_string(probe_index));
        ++probe_index;
    }
    int last_steps = 0, last_anchor = -1;
    FrozenPrefix refinement{};
    float* inspection_logits = nullptr;
    Candidate* inspection_parts = nullptr;
    DeviceInspection* inspection_result = nullptr;
#endif

    template <class T> T* alloc(size_t n) {
        void* ptr = nullptr;
        check(cudaMalloc(&ptr, n * sizeof(T)), "allocate drafter device storage");
        try { allocations.push_back(ptr); }
        catch (...) { (void)cudaFree(ptr); throw; }
        return static_cast<T*>(ptr);
    }
    Matrix map(const GgufFile& f, const std::string& name, std::initializer_list<uint64_t> shape,
                std::initializer_list<uint32_t> types) {
        const auto* t = f.find(name);
        if (!t || t->shape != std::vector<uint64_t>(shape) || std::find(types.begin(), types.end(), t->type) == types.end())
            throw std::runtime_error(f.path() + ": missing or incompatible tensor " + name);
        const int cols = int(*shape.begin()), rows = int(t->elements() / cols);
        int elems = 0, bytes = 0;
        if (!block_geometry(t->type, elems, bytes) || uint64_t(cols) % elems)
            throw std::runtime_error(name + ": unsupported quantization geometry");
        const size_t stride = cols / elems * bytes, len = stride * rows;
        const size_t avail = f.file_size() - f.data_start();
        if (t->offset > avail || len > avail - t->offset)
            throw std::runtime_error(f.path() + ": truncated tensor " + name);
        return {reinterpret_cast<const uint8_t*>(f.tensor_data(*t)), stride, cols, rows, t->type};
    }
    Matrix load(const GgufFile& f, const std::string& name, std::initializer_list<uint64_t> shape,
                std::initializer_list<uint32_t> types) {
        auto w = map(f, name, shape, types);
        auto* p = alloc<uint8_t>(w.stride * w.out);
        check(cudaMemcpy(p, w.data, w.stride * w.out, cudaMemcpyHostToDevice), name.c_str());
        w.data = p;
        return w;
    }
    Packed pack(std::initializer_list<Matrix> matrices, bool requant = false) {
        const Matrix first = *matrices.begin();
        const bool q4 = requant ? head_mode == 4 : first.type == Q4_0;
        int rows = 0;
        size_t max_bytes = 0;
        for (auto w : matrices) {
            if (w.in != first.in || w.type != first.type ||
                (requant ? w.type != Q6_K && w.type != Q8_0 && w.type != Q4_0 : w.type != Q4_0 && w.type != Q8_0))
                throw std::logic_error("incompatible DFlash2 packed tensors");
            rows += w.out;
            max_bytes = std::max(max_bytes, w.stride * w.out);
        }
        const size_t nb = size_t(first.in / 32) * rows;
        const int bytes = q4 ? 16 : 32;
        auto* codes = alloc<uint8_t>(nb * bytes);
        auto* scales = alloc<__half>(nb);
        if (requant) head_bytes = nb * (bytes + sizeof(__half));
        void* temporary = nullptr;
        check(cudaMalloc(&temporary, max_bytes), "allocate DFlash2 pack staging");
        try {
            size_t offset = 0;
            for (auto w : matrices) {
                check(cudaMemcpyAsync(temporary, w.data, w.stride * w.out, cudaMemcpyHostToDevice, st), "upload DFlash2 pack source");
                const size_t blocks = size_t(w.in / 32) * w.out;
                w.data = static_cast<const uint8_t*>(temporary);
                auto* q = codes + offset * bytes;
                auto* d = scales + offset;
                if (requant) {
                    if (q4) requant_head<true><<<ceil_div(blocks, 8), 256, 0, st>>>(w, q, d);
                    else requant_head<false><<<ceil_div(blocks, 8), 256, 0, st>>>(w, q, d);
                } else if (q4) pack4_kernel<<<ceil_div(blocks, 16), 256, 0, st>>>(w.data, q, d, blocks);
                else pack_kernel<<<ceil_div(blocks, 8), 256, 0, st>>>(w.data, q, d, blocks);
                check(cudaGetLastError(), "pack DFlash2 matrix");
                offset += blocks;
            }
            check(cudaStreamSynchronize(st), "complete DFlash2 pack");
        } catch (...) { (void)cudaFree(temporary); throw; }
        check(cudaFree(temporary), "free DFlash2 pack staging");
        return {reinterpret_cast<int4*>(codes), scales, first.in, rows, q4};
    }
    Matrix source(const GgufFile& f, const std::string& n, int in, int out) {
        return map(f, n, {uint64_t(in), uint64_t(out)}, {Q4_0, Q8_0});
    }
    Matrix mat(const GgufFile& f, const std::string& n, int in, int out) {
        return load(f, n, {uint64_t(in), uint64_t(out)}, {F32, F16, BF16, Q4_0, Q8_0});
    }
    const float* param(const GgufFile& f, const std::string& n, std::initializer_list<uint64_t> shape) {
        const auto w = load(f, n, shape, {F32, F16, BF16});
        return expand(w);
    }
    const float* expand(Matrix w) {
        if (w.type == F32) return reinterpret_cast<const float*>(w.data);
        const int n = w.in * w.out;
        float* p = alloc<float>(n);
        const int g = ceil_div(n, 256);
        switch (w.type) {
            case F16: expand_kernel<F16><<<g, 256, 0, st>>>(w, p, n); break;
            case BF16: expand_kernel<BF16><<<g, 256, 0, st>>>(w, p, n); break;
            case Q4_0: expand_kernel<Q4_0><<<g, 256, 0, st>>>(w, p, n); break;
            case Q8_0: expand_kernel<Q8_0><<<g, 256, 0, st>>>(w, p, n); break;
            default: throw std::logic_error("unsupported DFlash2 expansion type");
        }
        check(cudaGetLastError(), "expand drafter weights");
        return p;
    }
    Borrow borrow;
    std::unique_ptr<GgufFile> tfile;     // host_embed: the target shard stays mapped
    const uint8_t* emb_host = nullptr;   // its token_embd rows
    uint8_t* emb_pin = nullptr;          // pinned staging for the anchor's row
    void embed_rows(int32_t anchor, int n) {
#ifdef STRATA_DFLASH2_INSPECT
        if (refinement.count) {
            auto input = refinement;
            int input_anchor = anchor, input_mask = kMask;
            if (borrow.host_embed) {
                check(cudaStreamSynchronize(st), "DFlash2 refinement embedding staging reuse");
                std::memcpy(emb_pin, emb_host + size_t(anchor) * embedding.stride, embedding.stride);
                for (int i = 0; i < refinement.count; ++i) {
                    std::memcpy(emb_pin + size_t(i + 1) * embedding.stride,
                                emb_host + size_t(refinement.tokens[i]) * embedding.stride, embedding.stride);
                    input.tokens[i] = i + 2;
                }
                auto* rows = const_cast<uint8_t*>(embedding.data);
                check(cudaMemcpyAsync(rows, emb_pin, embedding.stride, cudaMemcpyHostToDevice, st),
                      "DFlash2 refinement anchor embedding");
                check(cudaMemcpyAsync(rows + 2 * embedding.stride, emb_pin + embedding.stride,
                                      size_t(refinement.count) * embedding.stride, cudaMemcpyHostToDevice, st),
                      "DFlash2 refinement own proposal embeddings");
                input_anchor = 0;
                input_mask = 1;
            }
            refinement_embed<<<dim3(kWidth / 256, n), 256, 0, st>>>(embedding, input_anchor, input_mask, input, x);
            return;
        }
#endif
        if (!borrow.host_embed) {
            embed_kernel<<<dim3(kWidth / 256, n), 256, 0, st>>>(embedding, anchor, kMask, x);
            return;
        }
        // device rows: 0 = the anchor's (copied now), 1 = the mask's (copied at init); the stream orders the reuse
        // A private verdict window is drained before the next anchor upload.
        if (!borrow.body_only) check(cudaStreamSynchronize(st), "DFlash2 embedding staging reuse");
        std::memcpy(emb_pin, emb_host + size_t(anchor) * embedding.stride, embedding.stride);
        check(cudaMemcpyAsync(const_cast<uint8_t*>(embedding.data), emb_pin, embedding.stride, cudaMemcpyHostToDevice, st),
              "DFlash2 anchor embedding");
        embed_kernel<<<dim3(kWidth / 256, n), 256, 0, st>>>(embedding, 0, 1, x);
    }
    void init(const std::string& draft, const std::string& target) {
        GgufFile f(draft), t(target);
        cudaDeviceProp props{};
        check(cudaGetDeviceProperties(&props, device), "DFlash2 device properties");
        if (props.warpSize != 64 || std::string(props.gcnArchName).rfind("gfx906", 0) != 0)
            throw std::runtime_error("DFlash2 Qwen requires gfx906 wave64");
        check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "create DFlash2 stream");
        const auto env = [](const char* key, const char* fallback) {
            const char* v = std::getenv(key);
            return std::string(v && *v ? v : fallback);
        };
        const auto speed = env("STRATA_DFLASH2_QWEN_FAST", "0");
        const auto profile = env("STRATA_DFLASH2_QWEN_PROFILE", "native");
        const auto donor = env("STRATA_DYMOO", "0");
        causal = donor == "1";
        if (donor != "0" && (!causal || !kQ4Lite || profile != "native"))
            throw std::invalid_argument("STRATA_DYMOO requires native Q4 Lite");
        validate_draft(f, causal);
        if (speed != "0" && speed != "1") throw std::invalid_argument("STRATA_DFLASH2_QWEN_FAST must be 0 or 1");
        if (profile != "native" && profile != "mixed") throw std::invalid_argument("unknown DFlash2 profile");
        int8 = speed == "1";
        const auto hmode = env("STRATA_DFLASH2_QWEN_HEAD", int8 ? (kQ4Lite ? "q8" : "q6") : "reference");
        if (hmode == "q4") head_mode = 4;
        else if (hmode == "q8") head_mode = 8;
        else if (hmode == "q6") head_mode = int8 ? 6 : 0;
        else if (hmode != "reference") throw std::invalid_argument("unknown DFlash2 head format");
        const auto ly = env("STRATA_DFLASH2_QWEN_LAYOUT", "default");
        if (ly == "wide") layout = 1;
        else if (ly == "narrow") layout = 2;
        else if (ly != "default") throw std::invalid_argument("unknown DFlash2 packed layout");
        const auto* ft = f.find("fc.weight");
        packed = int8 && ft && (ft->type == Q4_0 || ft->type == Q8_0);
        std::unique_ptr<GgufFile> q8_file, bf_file;
        if (profile == "mixed") {
            constexpr const char key[] = "Q4_0.gguf";
            if (!ft || ft->type != Q4_0 || draft.size() < sizeof(key) - 1 ||
                draft.compare(draft.size() - (sizeof(key) - 1), sizeof(key) - 1, key))
                throw std::invalid_argument("mixed DFlash2 profile expects a Q4_0.gguf path with Q8_0 and BF16 siblings");
            const auto stem = draft.substr(0, draft.size() - (sizeof(key) - 1));
            q8_file = std::make_unique<GgufFile>(stem + "Q8_0.gguf");
            bf_file = std::make_unique<GgufFile>(stem + "BF16.gguf");
            validate_draft(*q8_file);
            validate_draft(*bf_file);
        }
        const GgufFile& sensitive = q8_file ? *q8_file : f;
        const GgufFile& books = bf_file ? *bf_file : f;
        if (!packed) {
            blas_check(cublasCreate(&blas), "create DFlash2 BLAS handle");
            blas_check(cublasSetStream(blas, st), "assign DFlash2 BLAS stream");
        }
        for (auto& e : events) check(cudaEventCreate(&e), "create DFlash2 event");
        if (borrow.host_embed) {
            tfile = std::make_unique<GgufFile>(target);
            const auto em = map(*tfile, "token_embd.weight", {kWidth, kVocab}, {Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, F16, BF16});
            emb_host = em.data;
            const size_t stride = em.stride;
            constexpr int extra_rows =
#ifdef STRATA_DFLASH2_INSPECT
                2;
#else
                0;
#endif
            auto* rows = alloc<uint8_t>((2 + extra_rows) * stride);
            check(cudaMemcpy(rows + stride, emb_host + size_t(kMask) * stride, stride, cudaMemcpyHostToDevice), "DFlash2 mask embedding");
            check(cudaMallocHost(reinterpret_cast<void**>(&emb_pin), (1 + extra_rows) * stride), "DFlash2 embedding staging");
            embedding = {rows, stride, kWidth, 2 + extra_rows, em.type};
        } else embedding = load(t, "token_embd.weight", {kWidth, kVocab}, {Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, F16, BF16});
        if (borrow.body_only) {
            if (!kQ4Lite || !packed || !borrow.host_embed || borrow.head || device != 0)
                throw std::invalid_argument("expected dedicated packed PP0 body");
            mirror_taps = alloc<float>(2 * kTapWidth);
        } else {
            const Matrix source_head = map(t, "output.weight", {kWidth, kVocab}, {Q4_0, Q8_0, Q6_K});
            if (head_mode == 4 || head_mode == 8) {
                const bool same_format = (head_mode == 4 && source_head.type == Q4_0) || (head_mode == 8 && source_head.type == Q8_0);
                phead = pack({source_head}, !same_format);
                head_bytes = (size_t) phead.in / 32 * phead.out * (phead.q4 ? 18 : 34);
            }
            else if (borrow.head != nullptr) {
                if (borrow.head_stride != source_head.stride || borrow.head_type != (int)source_head.type)
                    throw std::invalid_argument("DFlash2: the borrowed head format does not match the target GGUF");
                head = {static_cast<const uint8_t*>(borrow.head), borrow.head_stride, kWidth, kVocab, source_head.type};
            } else head = load(t, "output.weight", {kWidth, kVocab}, {Q4_0, Q8_0, Q6_K});
            if (head_mode == 6 && head.type != Q6_K)
                throw std::invalid_argument("DFlash2: q6 head mode requires a native Q6_K head; use q8 or q4");
        }
        if (packed) {
            pfc = pack({source(sensitive, "fc.weight", kTapWidth, kWidth)});
            if (!borrow.body_only) psel = pack({source(sensitive, "selector_hidden.weight", kWidth, kRank)});
        } else {
            fc = mat(sensitive, "fc.weight", kTapWidth, kWidth);
            bulk_fc = expand(fc);
            selector = mat(sensitive, "selector_hidden.weight", kWidth, kRank);
        }
        const auto tile_mode = env("STRATA_SWIFT_DRAFT_TILES", "0");
        if (tile_mode != "0" && (tile_mode != "1" || !packed || !causal || !kQ4Lite || layout || kWidth != 2048))
            throw std::invalid_argument("Swift draft tiles require packed causal Q4 Lite and default layout");
        small_tiles = tile_mode == "1";
        cn = param(f, "enc.output_norm.weight", {kWidth});
        fin = param(f, "output_norm.weight", {kWidth});
        if (!borrow.body_only) pred = mat(books, "selector_predecessor.weight", kRank, kVocab);
        if (!borrow.body_only) succ = mat(books, "selector_successor.weight", kRank, kVocab);
        for (int i = 0; i < kLayers; ++i) {
            auto& l = layers[i];
            const auto name = [&](const char* suffix) { return "blk." + std::to_string(i) + '.' + suffix; };
            l.an = param(f, name("attn_norm.weight"), {kWidth});
            l.fn = param(f, name("ffn_norm.weight"), {kWidth});
            l.qn = param(f, name("attn_q_norm.weight"), {kH});
            l.kn = param(f, name("attn_k_norm.weight"), {kH});
            l.abase = param(f, name("attn_conv_base"), {kWidth, 2, 2});
            l.fbase = param(f, name("ffn_conv_base"), {kWidth, 2, 2});
            if (packed) {
                l.pap = pack({source(sensitive, name("attn_conv_proj.weight"), kWidth, kDyn)});
                l.pfp = pack({source(f, name("ffn_conv_proj.weight"), kWidth, kDyn)});
                l.qkv = pack({source(sensitive, name("attn_q.weight"), kWidth, kQ),
                              source(sensitive, name("attn_k.weight"), kWidth, kKV),
                              source(sensitive, name("attn_v.weight"), kWidth, kKV)});
                l.po = pack({source(sensitive, name("attn_output.weight"), kQ, kWidth)});
                l.gu = pack({source(f, name("ffn_gate.weight"), kWidth, kFF),
                             source(f, name("ffn_up.weight"), kWidth, kFF)});
                l.pdown = pack({source(f, name("ffn_down.weight"), kFF, kWidth)});
                if (small_tiles && (l.qkv.q4 || !l.gu.q4 || l.qkv.in != 2048 || l.qkv.out != 2560 ||
                                    l.gu.in != 2048 || l.gu.out != 12288))
                    throw std::invalid_argument("Swift draft tiles require Q8 QKV and Q4 Gate/Up");
            } else {
                l.ap = mat(sensitive, name("attn_conv_proj.weight"), kWidth, kDyn);
                l.fp = mat(f, name("ffn_conv_proj.weight"), kWidth, kDyn);
                l.q = mat(sensitive, name("attn_q.weight"), kWidth, kQ);
                l.k = mat(sensitive, name("attn_k.weight"), kWidth, kKV);
                l.v = mat(sensitive, name("attn_v.weight"), kWidth, kKV);
                l.o = mat(sensitive, name("attn_output.weight"), kQ, kWidth);
                l.gate = mat(f, name("ffn_gate.weight"), kWidth, kFF);
                l.up = mat(f, name("ffn_up.weight"), kWidth, kFF);
                l.down = mat(f, name("ffn_down.weight"), kFF, kWidth);
                l.bulk_k = expand(l.k);
                l.bulk_v = expand(l.v);
            }
            if (kQ4Lite && !int8) {
                l.kc_reference = alloc<float>(kWindow * kKV);
                l.vc_reference = alloc<float>(kWindow * kKV);
            } else {
                l.kc = alloc<__half>((kWindow + (borrow.body_only ? kBlock : 0)) * kKV);
                l.vc = alloc<__half>((kWindow + (borrow.body_only ? kBlock : 0)) * kKV);
            }
        }
        float f_cpu[64];
        for (int j = 0; j < 64; ++j) f_cpu[j] = 1.f / std::pow(kTheta, float(j) / 64.f);
        auto* f_gpu = alloc<float>(64);
        check(cudaMemcpy(f_gpu, f_cpu, sizeof(f_cpu), cudaMemcpyHostToDevice), "upload RoPE frequencies");
        freq = f_gpu;
        x = alloc<float>(kWidth * kContextBatch);
        h = alloc<float>(kWidth * kContextBatch);
        if (small_tiles) std::fprintf(stderr, "SWIFT_DRAFT_TILES gpu=%d B=8 layers=5 qkv=8 gu=4\n", device);
        prepared = alloc<float>(kWidth * kBlock);
        dyn = alloc<float>(kDyn * kBlock);
        q = alloc<float>(kQ * kBlock);
        qr = alloc<float>(kQ * kBlock);
        k = alloc<float>(kKV * kContextBatch);
        kr = alloc<float>(kKV * kContextBatch);
        v = alloc<float>(kKV * kContextBatch);
        att = alloc<float>(kQ * kBlock);
        projected = alloc<float>(kWidth * kBlock);
        gate = alloc<float>(kFF * kBlock);
        up = alloc<float>(kFF * kBlock);
        gated = alloc<float>(kFF * kBlock);
        hidden = alloc<float>(kWidth * kBlock);
        if (!borrow.body_only && !head_mode) logits = alloc<float>(kVocab * kSteps);
        if (int8) {
            const auto scratch = [&](size_t n) {
                return Quant{alloc<int8_t>(n), alloc<float>(n / 32), alloc<int32_t>(n / 32)};
            };
            aq = scratch(kContextBatch * kTapWidth);
            aq2 = scratch(kBlock * kFF);
            if (!packed) rounded = alloc<float>(kContextBatch * kTapWidth);
        }
        partial = alloc<float>(kAttnGroups * kMaxParts * (kBlock * 4) * (kH + 2));
        if (borrow.body_only) {
            check(cudaStreamSynchronize(st), "initialize private body");
            return;
        }
        sel = alloc<float>(kRank * kSteps);
        packet = alloc<AskBuffer>(1);
        edges = packet->lattice;
        // No inactive predecessor data in the optional full-packet readback.
        check(cudaMemsetAsync(edges, 0, sizeof(packet->lattice), st), "clear DFlash2 lattice");
        parts = alloc<Candidate>((head_mode ? kHeadLists : kTopParts) * kTop * kSteps);
        result = &packet->head;
        check(cudaMallocHost(reinterpret_cast<void**>(&readback), sizeof(AskBuffer)), "allocate DFlash2 readback");
        check(cudaStreamSynchronize(st), "initialize DFlash2 weights");
        if (int8 || head_mode || profile != "native")
            std::cout << "DRAFFAST int8=" << int8 << " planar=" << packed << " profile=" << profile
                      << " head=" << hmode << " private_head_bytes=" << head_bytes << " layout=" << ly << '\n';
    }

    void linear(Matrix w, const float* in, float* out, int rows) {
        switch (w.type) {
            case Q8_0: small_product<Q8_0>(w, in, out, rows, st); break;
            case Q4_0: small_product<Q4_0>(w, in, out, rows, st); break;
            case Q6_K: small_product<Q6_K>(w, in, out, rows, st); break;
            case F32: small_product<F32>(w, in, out, rows, st); break;
            case F16: small_product<F16>(w, in, out, rows, st); break;
            case BF16: small_product<BF16>(w, in, out, rows, st); break;
            default: throw std::logic_error("unsupported DFlash2 matrix type");
        }
    }
    void context_product(Matrix w, const float* dense, const float* in, float* out, int n) {
        if (n <= kBlock) { linear(w, in, out, n); return; }
        const float alpha = 1.f, beta = 0.f;
        blas_check(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, w.out, n, w.in, &alpha,
                               dense, w.in, in, w.in, &beta, out, w.out), "DFlash2 context GEMM");
    }
    void quantize(const float* in, int cols, int rows, Quant a) {
        quantize_kernel<true><<<dim3(ceil_div(cols, 256), rows), 256, 0, st>>>(in, cols, a.q, a.d, a.sum);
    }
#ifdef STRATA_DFLASH2_INSPECT
    void probe_norm(float* out, int n, Quant a) {
        if (probing && n == 8) {
            if (out) probe("rms", out, n * kWidth);
            probe("rms codes", a.q, n * kWidth);
            probe("rms scales", a.d, n * kWidth / 32);
            probe("rms sums", a.sum, n * kWidth / 32);
        }
    }
#endif
    void norm_quant(const float* in, const float* w, float* out, int n, Quant a) {
        if (small_tiles && n == 8) {
            rms2048_quantize_kernel<<<n, 256, 0, st>>>(in, w, out, a.q, a.d, a.sum, kEps);
#ifdef STRATA_DFLASH2_INSPECT
            probe_norm(out, n, a);
#endif
            return;
        }
        rms_norm_quantize_kernel<true><<<n, 256, 0, st>>>(in, w, out, a.q, a.d, a.sum, kWidth, kEps);
#ifdef STRATA_DFLASH2_INSPECT
        probe_norm(out, n, a);
#endif
    }
    const float* activation(const float* in, int cols, int rows) {
        if (!int8) return in;
        quantize(in, cols, rows, aq);
        const int count = cols * rows;
        roundtrip_kernel<<<ceil_div(count, 256), 256, 0, st>>>(aq, rounded, count);
        return rounded;
    }
    void dense(Packed w, Quant a, float* y, int n, int hint = 0) {
        packed_product(w, a, {{y, nullptr, nullptr}, {w.out, 0, 0}}, n, layout ? layout : hint, st);
    }
    void append(const float* taps, int64_t p, int n, bool spare = false) {
        if (packed) {
            quantize(taps, kTapWidth, n, aq);
            dense(pfc, aq, x, n, 2);
            norm_quant(x, cn, nullptr, n, aq);
        } else {
            context_product(fc, bulk_fc, activation(taps, kTapWidth, n), x, n);
            rms_kernel<<<n, 256, 0, st>>>(x, cn, h);
        }
        const float* inp = packed ? nullptr : activation(h, kWidth, n);
        for (auto& l : layers) {
            if (packed) {
                packed_product(l.qkv.slice(kQ, 2 * kKV), aq, {{k, v, nullptr}, {kKV, kKV, 0}}, n, 2, st);
            } else {
                context_product(l.k, l.bulk_k, inp, k, n);
                context_product(l.v, l.bulk_v, inp, v, n);
            }
            norm_rope_kernel<<<dim3(kKVHeads, n), 64, 0, st>>>(k, l.kn, freq, kr, p);
            if (l.kc_reference)
                store_kernel<<<dim3(n, 2), 256, 0, st>>>(kr, v, l.kc_reference, l.vc_reference, p);
            else if (spare) store_kernel<<<dim3(n, 2), 256, 0, st>>>(kr, v, l.kc + kWindow*kKV, l.vc + kWindow*kKV, 0);
            else store_kernel<<<dim3(n, 2), 256, 0, st>>>(kr, v, l.kc, l.vc, p);
        }
        check(cudaGetLastError(), "append DFlash2 context");
    }
    void block_packed(int32_t anchor, int64_t p, int n, int tail = 0) {
        embed_rows(anchor, n);
        const int64_t first = empty ? p : std::max(lo, p - (kWindow - (kQ4Lite ? 1 : n)));
        const int visible = int(p - first), np = ceil_div(visible + n, kChunk);
        const dim3 conv_grid(kWidth / 256, n);
        for (const auto& l : layers) {
            norm_quant(x, l.an, h, n, aq);
            dense(l.pap, aq, dyn, n, 2);
            conv_quantize_kernel<true><<<conv_grid, 256, 0, st>>>(h, dyn, l.abase, 0, aq.q, aq.d, aq.sum);
            if (small_tiles && n == 8)
                packed_b8_tile<false>(l.qkv, aq, {{q, k, v}, {kQ, kKV, kKV}}, st);
            else packed_product(l.qkv, aq, {{q, k, v}, {kQ, kKV, kKV}}, n, layout, st);
#ifdef STRATA_DFLASH2_INSPECT
            if (probing && n == 8) {
                probe("q", q, n * kQ);
                probe("k", k, n * kKV);
                probe("v", v, n * kKV);
            }
#endif
            norm_rope_kernel<<<dim3(kQHeads, n), 64, 0, st>>>(q, l.qn, freq, qr, p);
            norm_rope_kernel<<<dim3(kKVHeads, n), 64, 0, st>>>(k, l.kn, freq, kr, p);
            if (tail) attend3_part_kernel<true><<<dim3(kAttnGroups, np), 256, 0, st>>>(qr, kr, v, l.kc, l.vc, first, visible, n, partial, tail, causal);
            else attend3_part_kernel<false><<<dim3(kAttnGroups, np), 256, 0, st>>>(qr, kr, v, l.kc, l.vc, first, visible, n, partial, 0, causal);
            attention_merge<<<dim3(kAttnGroups, n * 4), kH, 0, st>>>(partial, np, n * 4, att);
            quantize(att, kQ, n, aq);
            dense(l.po, aq, projected, n, 2);
            conv_kernel<<<conv_grid, 256, 0, st>>>(projected, dyn, l.abase, 1, x);
            norm_quant(x, l.fn, h, n, aq);
            dense(l.pfp, aq, dyn, n, 2);
            conv_quantize_kernel<true><<<conv_grid, 256, 0, st>>>(h, dyn, l.fbase, 0, aq.q, aq.d, aq.sum);
            if (small_tiles && n == 8)
                packed_b8_tile<true>(l.gu, aq, {{gate, up, nullptr}, {kFF, kFF, 0}}, st);
            else packed_product(l.gu, aq, {{gate, up, nullptr}, {kFF, kFF, 0}}, n, layout ? layout : 1, st);
#ifdef STRATA_DFLASH2_INSPECT
            if (probing && n == 8) {
                probe("gate", gate, n * kFF);
                probe("up", up, n * kFF);
            }
#endif
            swiglu_quantize_kernel<true><<<dim3(kFF / 256, n), 256, 0, st>>>(gate, up, kFF, aq.q, aq.d, aq.sum);
            dense(l.pdown, aq, projected, n, 2);
            conv_kernel<<<conv_grid, 256, 0, st>>>(projected, dyn, l.fbase, 1, x);
        }
        if (!borrow.body_only) norm_quant(x, fin, hidden, n, aq2);
    }
    void block_layers(int32_t anchor, int64_t p, int n) {
        embed_rows(anchor, n);
        const int64_t first = empty ? p : std::max(lo, p - (kWindow - (kQ4Lite ? 1 : n)));
        const int visible = int(p - first), np = ceil_div(visible + n, kChunk);
        const dim3 conv_grid(kWidth / 256, n);
        for (const auto& l : layers) {
            rms_kernel<<<n, 256, 0, st>>>(x, l.an, h);
            linear(l.ap, activation(h, kWidth, n), dyn, n);
            conv_kernel<<<conv_grid, 256, 0, st>>>(h, dyn, l.abase, 0, prepared);
            const float* a = activation(prepared, kWidth, n);
            linear(l.q, a, q, n);
            linear(l.k, a, k, n);
            linear(l.v, a, v, n);
            norm_rope_kernel<<<dim3(kQHeads, n), 64, 0, st>>>(q, l.qn, freq, qr, p);
            norm_rope_kernel<<<dim3(kKVHeads, n), 64, 0, st>>>(k, l.kn, freq, kr, p);
            if (l.kc_reference)
                attention_parts<<<dim3(kAttnGroups, np), 256, 0, st>>>(qr, kr, v, l.kc_reference, l.vc_reference, first, visible, n, partial, causal);
            else attention_parts<<<dim3(kAttnGroups, np), 256, 0, st>>>(qr, kr, v, l.kc, l.vc, first, visible, n, partial, causal);
            attention_merge<<<dim3(kAttnGroups, n * 4), kH, 0, st>>>(partial, np, n * 4, att);
            linear(l.o, activation(att, kQ, n), projected, n);
            conv_kernel<<<conv_grid, 256, 0, st>>>(projected, dyn, l.abase, 1, x);
            rms_kernel<<<n, 256, 0, st>>>(x, l.fn, h);
            linear(l.fp, activation(h, kWidth, n), dyn, n);
            conv_kernel<<<conv_grid, 256, 0, st>>>(h, dyn, l.fbase, 0, prepared);
            const float* b = activation(prepared, kWidth, n);
            linear(l.gate, b, gate, n);
            linear(l.up, b, up, n);
            swiglu_kernel<<<ceil_div(n * kFF, 256), 256, 0, st>>>(gate, up, gated, n * kFF);
            linear(l.down, activation(gated, kFF, n), projected, n);
            conv_kernel<<<conv_grid, 256, 0, st>>>(projected, dyn, l.fbase, 1, x);
        }
        if (int8) norm_quant(x, fin, hidden, n, aq2);
        else rms_kernel<<<n, 256, 0, st>>>(x, fin, hidden);
    }
    template <int M> void run_fast_head() {
#ifdef STRATA_GEOMETRY_Q4_LITE
        if (split && split->active) return split->run<M>(phead, aq2.slice(kWidth, 1), parts, result, st);
#endif
        if (int8) packed_head<M>(phead, head, aq2.slice(kWidth, 1), parts, result, st);
        else packed_float_head<M>(phead, hidden + kWidth, parts, result, st);
    }
    void run_head(int steps) {
        if (!head_mode) {
            // Reference mode always uses the original float-activation head.
            linear(head, hidden + kWidth, logits, steps);
            top_parts<<<dim3(kTopParts, steps), 64, 0, st>>>(logits, parts);
            top_merge<<<steps, 256, 0, st>>>(parts, result);
            return;
        }
        switch (steps) {
#define STEPS(M) case M: run_fast_head<M>(); break
            STEPS(1); STEPS(2); STEPS(3); STEPS(4); STEPS(5); STEPS(6); STEPS(7);
#undef STEPS
            default: throw std::logic_error("invalid DFlash2 steps");
        }
    }
    void select(int steps, int anchor) {
        if (packed) dense(psel, aq2.slice(kWidth, 1), sel, steps, 2);
        else linear(selector, activation(hidden + kWidth, kWidth, steps), sel, steps);
#ifdef STRATA_DFLASH2_INSPECT
        if (refinement.count) {
            refinement_edges<<<steps - refinement.count, 256, 0, st>>>(result, sel, pred, succ, refinement, edges);
            refinement_walk<<<1, 1, 0, st>>>(result, edges, steps, refinement);
            return;
        }
#endif
        edges_kernel<<<steps, 256, 0, st>>>(result, sel, pred, succ, anchor, edges);
        walk_kernel<<<1, 1, 0, st>>>(result, edges, steps);
    }
#ifdef STRATA_DFLASH2_INSPECT
    template <int M> void inspection_fast_head() {
        // Same Q8 DP4A block arithmetic and L=8,R=2 reduction as packed_head.
        // Only the epilogue differs: materialize logits instead of local top16.
        packed_launch<M, 8, 2>(phead, aq2.slice(kWidth, 1), {{inspection_logits, nullptr, nullptr}, {kVocab, 0, 0}}, st);
    }
    const float* inspection_head(int steps) {
        if (!head_mode) return logits;  // Existing reference head already materialized these.
        if (head_mode != 8 || !int8 || !phead.codes || phead.q4)
            throw std::invalid_argument("DFlash2 inspection requires reference or FAST1 native Q8 head");
        if (!inspection_logits) inspection_logits = alloc<float>(size_t(kSteps) * kVocab);
        switch (steps) {
#define INSPECT_STEPS(M) case M: inspection_fast_head<M>(); break
            INSPECT_STEPS(1); INSPECT_STEPS(2); INSPECT_STEPS(3); INSPECT_STEPS(4);
            INSPECT_STEPS(5); INSPECT_STEPS(6); INSPECT_STEPS(7);
#undef INSPECT_STEPS
            default: throw std::logic_error("invalid DFlash2 inspection steps");
        }
        return inspection_logits;
    }
#endif
};

Drafter::Drafter(const std::string& draft, const std::string& target, int device, Borrow borrow)
    : impl_(std::make_unique<Impl>(device)) {
    const OnDevice on(device);
    require_device(device);
    impl_->borrow = borrow;
    impl_->init(draft, target);
}
Drafter::~Drafter() = default;
void Drafter::split_head(bool enabled, size_t primary_floor, size_t later_floor, const char* shortlist) {
#ifdef STRATA_GEOMETRY_Q4_LITE
    auto& d = *impl_;
    if (enabled && !d.split) {
        if (d.device != 3 || !kQ4Lite || !d.packed || d.head_mode != 8 || !d.phead.codes || d.phead.q4)
            throw std::invalid_argument("head4 requires q4_lite GPU3 FAST1 packed Q8 head");
        OnDevice on(d.device);
        if (shortlist && !d.causal) throw std::invalid_argument("HEAD4 shortlist requires causal draft");
        check(cudaStreamSynchronize(d.st), "finish HEAD4 packing");
        auto split = std::make_unique<HeadSplit>();
        split->init(d.phead, d.alloc<DeviceResult>(4), primary_floor, later_floor, shortlist);
        d.split = std::move(split);
    }
    if (d.split) d.split->active = enabled;
#else
    if (enabled) throw std::invalid_argument("head4 requires Qwen4");
#endif
}

cudaStream_t Drafter::stream() const { return impl_->st; }
void Drafter::report_head4() const {
#ifdef STRATA_GEOMETRY_Q4_LITE
    if (impl_->split && impl_->split->ids) {
        const auto& p = impl_->split->policy;
        std::fprintf(stderr, "DFlash2 HEAD4 compact=%llu backoff=%llu misses=%llu\n",
                     (unsigned long long)p.compact, (unsigned long long)p.full, (unsigned long long)p.misses);
    }
#endif
}
void Drafter::reset(bool new_request, bool eligible) {
#ifdef STRATA_GEOMETRY_Q4_LITE
    if (impl_->split) impl_->split->policy.reset(new_request, eligible);
#endif
    impl_->lo = impl_->hi = 0; impl_->empty = true;
#ifdef STRATA_DFLASH2_INSPECT
    impl_->last_steps = 0;
#endif
}

void Drafter::context(const float* taps, int64_t p, int rows) {
    auto& d = *impl_;
    if (!rows) return;
    if (!taps || rows < 0 || p < 0 || p > INT64_MAX - rows || (!d.empty && p != d.hi))
        throw std::invalid_argument("DFlash2 context: expected a contiguous committed append");
#ifdef STRATA_DFLASH2_INSPECT
    d.last_steps = 0;
#endif
    const OnDevice on(d.device);
    // Skip obsolete rows; each prefix row's context encoding is independent.
    if (rows > kWindow) {
        const int skip = rows - kWindow;
        taps += size_t(skip) * kTapWidth;
        p += skip;
        rows = kWindow;
    }
    for (int i = 0; i < rows; i += kContextBatch)
        d.append(taps + size_t(i) * kTapWidth, p + i, std::min(rows - i, kContextBatch));
    d.hi = p + rows;
    d.lo = std::max(d.empty ? p : d.lo, d.hi - kWindow);
    d.empty = false;
}

namespace {
// Single producer and reader, serialized by the normal context sync and the
// private body drain. Slots are addressed identically on all three rings.
struct VerdictRings { uint32_t* plane[2*kLayers]; };
static_assert(!kQ4Lite || Drafter::verdict_kv_bytes == kWindow*2*kLayers*kKV*sizeof(__half));

template<bool Export>
__global__ void verdict_kv(VerdictRings rings, volatile uint32_t* wire, int64_t first) {
    constexpr int words = kKV/2;
    const int plane = blockIdx.y;
    const size_t slot = (first+blockIdx.x) & (kWindow-1);
    for (int c=threadIdx.x; c<words; c+=blockDim.x) {
        const size_t index = slot*words+c;
        auto& remote = wire[plane*kWindow*words+index];
        if constexpr (Export) remote = rings.plane[plane][index];
        else rings.plane[plane][index] = remote;
    }
    if constexpr (Export) __threadfence_system();
}

__global__ void verdict_taps(const volatile uint32_t* src, uint32_t* dst) {
    const int row=blockIdx.y, tap=blockIdx.x;
    for (int c=threadIdx.x; c<kWidth; c+=blockDim.x)
        dst[(row*kTaps+tap)*kWidth+c] = src[(tap*2+row)*kWidth+c];
}

// Release only after every lane has fenced its mapped stores. The host reads
// two status words only; PP3 consumes the payload after the actual commit.
__global__ void verdict_publish(const float* x, float* payload, uint32_t* ready, uint32_t epoch) {
    int bad=0;
    for (int i=threadIdx.x; i<kBlock*kWidth; i+=blockDim.x) {
        const float v=x[i];
        bad |= (__float_as_uint(v)&0x7f800000u)==0x7f800000u;
        payload[i]=v;
    }
    __threadfence_system();
    bad=__syncthreads_or(bad);
    if (!threadIdx.x) {
        ready[1]=bad;
        __threadfence_system();
        __hip_atomic_store(ready,epoch,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
    }
}

VerdictRings verdict_rings(Layer* layers) {
    VerdictRings rings{};
    for (int i=0;i<kLayers;++i) {
        rings.plane[2*i]=reinterpret_cast<uint32_t*>(layers[i].kc);
        rings.plane[2*i+1]=reinterpret_cast<uint32_t*>(layers[i].vc);
    }
    return rings;
}
} // namespace

void Drafter::export_kv(void* mapped, int64_t p, int rows) {
    auto& d=*impl_;
    if (!mapped || d.device!=3 || d.borrow.body_only || !d.packed || !kQ4Lite || d.empty ||
        p<d.lo || rows<1 || rows>kContextBatch || p+rows!=d.hi)
        throw std::invalid_argument("Swift early canonical KV range");
    const OnDevice on(3);
    require_device(3);
    verdict_kv<true><<<dim3(rows,2*kLayers),128,0,d.st>>>(verdict_rings(d.layers),static_cast<uint32_t*>(mapped),p);
    check(cudaGetLastError(),"Swift early export KV");
}

void Drafter::provisional(const float* taps, const void* kv, int64_t lo, int64_t p, int rows,
                          int anchor, float* mapped, uint32_t* ready, uint32_t epoch) {
    auto& d=*impl_;
    if (!d.borrow.body_only || d.device!=0 || !taps || !kv || !mapped || !ready || !epoch ||
        lo<0 || lo>=p || p-lo>kWindow || (!d.empty && p<d.hi) || rows<1 || rows>2 ||
        anchor<0 || anchor>=kVocab) throw std::invalid_argument("Swift early provisional arguments");
    const OnDevice on(0);
    require_device(0);
    // Import once per actual disagreement, not once per ask. A reset or gap
    // invalidates d.hi. No duplicate context encoding or DMA from sink slots.
    const int64_t start=d.empty ? lo : std::max(lo,d.hi);
    if (start<p) verdict_kv<false><<<dim3(unsigned(p-start),2*kLayers),128,0,d.st>>>(
        verdict_rings(d.layers),static_cast<uint32_t*>(const_cast<void*>(kv)),start);
    d.empty=false; d.lo=lo; d.hi=p;
    verdict_taps<<<dim3(kTaps,rows),256,0,d.st>>>(reinterpret_cast<const uint32_t*>(taps),
                                                 reinterpret_cast<uint32_t*>(d.mirror_taps));
    d.append(d.mirror_taps,p,rows,true);
    d.block_packed(anchor,p+rows,kBlock,rows);
    verdict_publish<<<1,256,0,d.st>>>(d.x,mapped,ready,epoch);
    check(cudaGetLastError(),"Swift early provisional publication");
}

Result Drafter::ask(int32_t anchor, int64_t p, int n, Timing* timing, float* host_hidden,
                    const float* verdict_residual, const float** conditional) {
    auto& d = *impl_;
    if (d.borrow.body_only) throw std::logic_error("private body cannot ask");
    if (anchor < 0 || anchor >= kVocab || n < 2 || n > kBlock || p < 0 || p > INT64_MAX - n || (!d.empty && p != d.hi))
        throw std::invalid_argument("DFlash2 ask: invalid anchor, width or position");
    const OnDevice on(d.device);
    if (verdict_residual) require_device(3);
#ifdef STRATA_GEOMETRY_Q4_LITE
    // All four streams are private and nonblocking. Never introduce a host
    // rendezvous into a capture or let a partial submission reuse the mailbox.
    struct Pending {
        HeadSplit* split;
        cudaStream_t st;
        ~Pending() { if (split) split->abort_ask(st); }
    } pending{nullptr, d.st};
    if (d.split && d.split->active) {
        if (d.split->failed) throw std::runtime_error("previous split ask failed");
        hipStreamCaptureStatus status{};
        check(hipStreamIsCapturing(d.st, &status), "check DFlash2 stream capture");
        if (status != hipStreamCaptureStatusNone) throw std::runtime_error("head4 ask cannot be captured");
        pending.split = d.split.get();
        if (d.split->ids) d.split->policy.choose(d.split->member.at(anchor), p);
    }
#endif
    const auto mark = [&](int i) { if (timing) check(cudaEventRecord(d.events[i], d.st), "record ask timing"); };
    const int steps = n - 1;
#ifdef STRATA_DFLASH2_INSPECT
    d.last_steps = 0;
#endif
    mark(0);
    if (verdict_residual) {
#ifdef STRATA_GEOMETRY_Q4_LITE
        if (!d.packed || d.device!=3 || !d.split || !d.split->active || d.empty || n!=kBlock || p!=d.hi)
            throw std::logic_error("Swift early requires committed B8 TP4");
        // Exactly the fresh final normalization and Q8 quantization. Keep all
        // eight columns: TP4 and the selector independently slice off column 0.
        d.norm_quant(verdict_residual,d.fin,d.hidden,n,d.aq2);
#else
        throw std::logic_error("Swift early requires Qwen4");
#endif
    } else if (d.packed) d.block_packed(anchor, p, n);
    else d.block_layers(anchor, p, n);
    mark(1);
    d.run_head(steps);
    mark(2);
    d.select(steps, anchor);
    mark(3);
    check(cudaGetLastError(), "launch DFlash2 ask");
    const size_t bytes = conditional ? sizeof(AskBuffer) : sizeof(DeviceResult);
    check(cudaMemcpyAsync(d.readback, d.packet, bytes, cudaMemcpyDeviceToHost, d.st), "read DFlash2 candidates");
    if (host_hidden)
        check(cudaMemcpyAsync(host_hidden, d.hidden, n * kWidth * sizeof(float), cudaMemcpyDeviceToHost, d.st), "read DFlash2 hidden");
    check(cudaStreamSynchronize(d.st), "complete DFlash2 ask");
#ifdef STRATA_GEOMETRY_Q4_LITE
    pending.split = nullptr;
    if (d.split && d.split->active && d.split->ids)
        swift::check_head4<kTop>(d.readback->head, steps, d.split->member, d.split->policy.sparse, verdict_residual != nullptr);
#endif
    if (timing) {
        check(cudaEventElapsedTime(&timing->layers_ms, d.events[0], d.events[1]), "time ask layers");
        check(cudaEventElapsedTime(&timing->head_ms, d.events[1], d.events[2]), "time ask head");
        check(cudaEventElapsedTime(&timing->selector_ms, d.events[2], d.events[3]), "time ask selector");
        check(cudaEventElapsedTime(&timing->total_ms, d.events[0], d.events[3]), "time ask total");
    }
    Result r;
    r.steps = steps;
    if (conditional) *conditional = d.readback->lattice;
    std::copy_n(d.readback->head.tokens, steps, r.tokens.begin());
    std::copy_n(d.readback->head.prob, steps, r.prob.begin());
    std::copy_n(d.readback->head.ids, steps * kTop, r.top_ids.begin());
    std::copy_n(d.readback->head.unary, steps * kTop, r.unary.begin());
#ifdef STRATA_DFLASH2_INSPECT
    d.last_steps = steps;
    d.last_anchor = anchor;
#endif
    return r;
}

#ifdef STRATA_DFLASH2_INSPECT
void Drafter::begin_tile_probe(bool tiled) {
    auto& d = *impl_;
    if (d.probing || d.head_mode != 8 || (!tiled && !d.small_tiles) || (tiled && d.original.empty()))
        throw std::logic_error("tile parity requires validated STRATA_SWIFT_DRAFT_TILES=1, Q8 head and original first");
    reset();
    if (!tiled) d.original.clear();
    d.probe_index = 0;
    d.small_tiles = tiled;
    d.probing = true;
}

void Drafter::end_tile_probe() {
    auto& d = *impl_;
    // Context RMS (no float output), two RMS + Q/K/V + gate/up per layer, final RMS.
    if (!d.probing || d.probe_index != 3 + kLayers * (2 * 4 + 5) + 4)
        throw std::logic_error("incomplete B8 tile coverage");
    d.probing = false;
}

Result Drafter::ask_refined(int32_t anchor, int64_t p, int n, int frozen,
                            Result* first, Timing* timing, float* host_hidden) {
    if (!kQ4Lite || n != kBlock || frozen < 1 || frozen > 2)
        throw std::invalid_argument("DFlash2 refinement requires Qwen4 B8 and 1/2 own frozen proposals");
    auto& d = *impl_;
    if (d.refinement.count) throw std::logic_error("nested DFlash2 refinement");
    Timing before{}, after{};
    const auto base = ask(anchor, p, n, timing ? &before : nullptr);
    if (first) *first = base;
    d.refinement.count = frozen;
    std::copy_n(base.tokens.begin(), frozen, d.refinement.tokens);
    struct ClearPrefix { FrozenPrefix& value; ~ClearPrefix() { value.count = 0; } } clear{d.refinement};
    const auto result = ask(anchor, p, n, timing ? &after : nullptr, host_hidden);
    if (timing) {
        timing->layers_ms = before.layers_ms + after.layers_ms;
        timing->head_ms = before.head_ms + after.head_ms;
        timing->selector_ms = before.selector_ms + after.selector_ms;
        timing->total_ms = before.total_ms + after.total_ms;
    }
    return result;
}

Inspection Drafter::inspect_last(const std::array<int32_t, kBlock>& trajectory, int n) {
    auto& d = *impl_;
    if (n < 2 || n > kBlock || d.last_steps != n - 1 || d.last_anchor != trajectory[0] ||
        std::any_of(trajectory.begin(), trajectory.begin() + n, [](int32_t id) { return id < 0 || id >= kVocab; }))
        throw std::invalid_argument("DFlash2 inspect_last: no matching immediately preceding ask");
    const OnDevice on(d.device);
    if (!d.inspection_parts) d.inspection_parts = d.alloc<Candidate>(size_t(kSteps) * kTopParts * kInspectTop);
    if (!d.inspection_result) d.inspection_result = d.alloc<DeviceInspection>(1);
    DeviceInspection raw{};
    std::copy_n(trajectory.begin(), n, raw.truth);
    check(cudaMemcpyAsync(d.inspection_result, &raw, sizeof(raw), cudaMemcpyHostToDevice, d.st), "upload inspection truth");
    const float* logit = d.inspection_head(n - 1);
    inspection_top_parts<<<dim3(kTopParts, n - 1), 64, 0, d.st>>>(logit, d.inspection_parts);
    inspection_top_merge<<<n - 1, 256, 0, d.st>>>(d.inspection_parts, d.inspection_result);
    inspection_gold_rank<<<n - 1, 256, 0, d.st>>>(logit, d.inspection_result);
    Inspection result;
    result.steps = n - 1;
    check(cudaGetLastError(), "launch DFlash2 inspection");
    check(cudaMemcpyAsync(&raw, d.inspection_result, sizeof(raw), cudaMemcpyDeviceToHost, d.st), "read inspection head");
    check(cudaMemcpyAsync(result.projected.data(), d.sel, size_t(n - 1) * kRank * sizeof(float), cudaMemcpyDeviceToHost, d.st), "read selector projection");
    check(cudaStreamSynchronize(d.st), "complete DFlash2 inspection");
    for (int s = 0; s < n - 1; ++s) {
        if (raw.nonfinite[s] || raw.gold_rank[s] < 1 || raw.gold_rank[s] > kVocab)
            throw std::runtime_error("DFlash2 inspection found invalid full-head logits");
        for (int i = 0; i < kTop; ++i) {
            const int at = s * kInspectTop + i, old = s * kTop + i;
            if (raw.ids[at] != d.readback->head.ids[old] || std::abs(raw.unary[at] - d.readback->head.unary[old]) > 1e-4f)
                throw std::runtime_error("DFlash2 diagnostic head differs from ordinary top16");
        }
    }
    std::copy_n(raw.gold_rank, n - 1, result.gold_rank.begin());
    std::copy_n(raw.ids, (n - 1) * kInspectTop, result.top_ids.begin());
    std::copy_n(raw.unary, (n - 1) * kInspectTop, result.unary.begin());
    return result;
}
#endif

}  // namespace strata::core::dflash2_qwen
