#pragma once

// Included inside namespace nemo. NemoChonk Nano: equal QK and V head counts,
// three ordered delta updates per token, no lower bound on log decay.
namespace gdp_detail {
constexpr int heads = 24, steps = 3, dk = 128, dv = 64;
constexpr int nq = heads * dk, nk = steps * nq, nv = heads * dv;
constexpr int channels = nq + nk + steps * nv;
constexpr int qk_waves = (nq + nk) / dk;
constexpr int conv_waves = qk_waves + steps * heads;

__device__ __forceinline__ float sum64(float x) {
#pragma unroll
    for (int mask = 32; mask; mask >>= 1)
        x += nemo_wave::exchange(x, mask, 64);
    return x;
}

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float filter4(float a, float b, float c, float x, const float* w) {
    const float z = fmaf(w[3], x, fmaf(w[2], c, fmaf(w[1], b, w[0] * a)));
    return z * sigmoid(z);
}

// History is [time, Q | K | V], oldest first, and always stores raw projections.
__device__ __forceinline__ float convolve(const float* history, float* dst, float x, const float* w) {
    const float a = history[0], b = history[channels], c = history[2 * channels];
    dst[0] = b;
    dst[channels] = c;
    dst[2 * channels] = x;
    return filter4(a, b, c, x, w);
}

// Packed projections are three separate row-major planes. Negative frame
// indices refer to the unchanged canonical history until prepare completes.
struct Frames {
    const float* raw;
    const float* history;
    int n;

    __device__ __forceinline__ float at(int i, int t) const {
        if (t < 0) return history[(3 + t) * channels + i];
        if (i < nq) return raw[t * nq + i];
        if (i < nq + nk) return raw[n * nq + t * nk + (i - nq)];
        return raw[n * (nq + nk) + t * (steps * nv) + (i - nq - nk)];
    }

    __device__ __forceinline__ float conv(int i, int t, const float* w) const {
        return filter4(at(i, t - 3), at(i, t - 2), at(i, t - 1), at(i, t), w);
    }
};

__global__ void finish_history(float* history, const float* raw, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= channels) return;
    const Frames frames{raw, history, n};
    // One writer per channel, oldest first (also safe for n = 1 or 2).
#pragma unroll
    for (int j = 0; j < 3; ++j)
        history[j * channels + i] = frames.at(i, n - 3 + j);
}

// One wave per Q/K vector or V vector. Two more waves prepare all scalar gates.
template<bool batch, bool branch = false>
__global__ void prepare(float* qkv, float* history, const float* qw, const float* kw,
                        const float* vw, float* decay, float* beta,
                        const float* a_log, const float* dt_bias, const float* raw,
                        float* alternate) {
    float* dst = branch ? alternate : history;
    const int t = blockIdx.y;
    const Frames frames{raw, history, int(gridDim.y)};
    qkv += t * channels;
    decay += t * heads;
    beta += t * steps * heads;
    const int wave = blockIdx.x, lane = threadIdx.x;
    if (wave < qk_waves) {
        const int i = wave * dk + lane;
        const float* w = wave < heads ? qw + 4 * i : kw + 4 * (i - nq);
        const float a = batch ? frames.conv(i, t, w) : convolve(history + i, dst + i, qkv[i], w);
        const float b = batch ? frames.conv(i + 64, t, w + 4 * 64)
                              : convolve(history + i + 64, dst + i + 64, qkv[i + 64], w + 4 * 64);
        float inv = rsqrtf(sum64(a * a + b * b) + 1e-6f);
        if (wave < heads) inv *= 0.08838834764831844f; // 1/sqrt(128)
        qkv[i] = a * inv;
        qkv[i + 64] = b * inv;
    } else if (wave < conv_waves) {
        const int j = (wave - qk_waves) * dv + lane;
        const int i = nq + nk + j;
        qkv[i] = batch ? frames.conv(i, t, vw + 4 * j) : convolve(history + i, dst + i, qkv[i], vw + 4 * j);
    } else {
        const int i = (wave - conv_waves) * 64 + lane;
        if (i < steps * heads) beta[i] = sigmoid(beta[i]);
        if (i < heads) {
            const float z = decay[i] + dt_bias[i];
            const float dt = z > 20.0f ? z : log1pf(expf(z));
            decay[i] = expf(-expf(a_log[i]) * dt);
        }
    }
}

const int fast_decode = [] {
    const char* mode = std::getenv("NEMO_GDP_FAST");
    if (!mode) return 0;
    return std::string(mode) == "2" ? 2 : std::string(mode) == "1" ? 1 : 0;
}();
const bool batch_dpp = std::getenv("NEMO_GDP_BATCH_DPP") != nullptr;

// Change ownership within each 16-lane row, not the FP32 reduction tree.
// This linear permutation maps physical XORs 15 and 7 (DPP row mirror
// and half mirror) to logical XORs 8 and 4. All other basis bits stay
// fixed. State, Q and K use the same mapping; lane zero stays zero.
__device__ __forceinline__ int dpp_column(int lane) {
    return lane ^ ((lane & 8) >> 1) ^ ((lane & 4) ? 3 : 0);
}

template<bool dpp, bool folded = false>
__device__ __forceinline__ float row_sum(float x) {
#if defined(__gfx906__)
    if constexpr (dpp) {
        if constexpr (!folded) x += nemo_wave::exchange(x, 32, 64);
        x += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), (16 << 10) | 31));
        x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x140, 15, 15, false));
        x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x141, 15, 15, false));
        x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x4e, 15, 15, false));
        x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0xb1, 15, 15, false));
        return x;
    }
#endif
    if constexpr (folded) {
#pragma unroll
        for (int mask = 16; mask; mask >>= 1)
            x += nemo_wave::exchange(x, mask, 64);
        return x;
    }
    return sum64(x);
}

// S is transposed relative to a [key,value] matrix. A wave owns a whole
// value row; each lane keeps two elements live from decay through readout.
// This costs one coalesced read and write of S regardless of update count.
template<bool batch, bool dpp = false, bool branch = false>
__global__ void recur(float* __restrict__ state, const float* __restrict__ qkv,
                      const float* decay, const float* beta, float* output, int n,
                      float* __restrict__ alternate) {
    const int row = blockIdx.x;
    int lane = threadIdx.x;
#if defined(__gfx906__)
    if constexpr (dpp) lane = dpp_column(lane);
#endif
    const int h = row / dv, j = row % dv;
    float* s = state + row * dk + lane;
    float a = s[0], b = s[64];
    // Keep the row in registers across the entire ordered frame sequence.
    for (int f = 0; f < (batch ? n : 1); ++f) {
        const float* q = qkv + h * dk + lane;
        const float* k = qkv + nq + lane;
        const float* v = qkv + nq + nk + j;
        a *= decay[h];
        b *= decay[h];
#pragma unroll
        for (int u = 0; u < steps; ++u) {
            const int t = h * steps + u;
            const float ka = k[t * dk], kb = k[t * dk + 64];
            const float prediction = row_sum<dpp>(a * ka + b * kb);
            const float delta = beta[t] * (v[t * dv] - prediction);
            a = fmaf(ka, delta, a);
            b = fmaf(kb, delta, b);
        }
        const float result = row_sum<dpp>(a * q[0] + b * q[64]);
        if (!lane) output[row] = result;
        qkv += channels;
        beta += steps * heads;
        decay += heads;
        output += nv;
    }
    if constexpr (branch) s = alternate + row * dk + lane;
    s[0] = a;
    s[64] = b;
}

// Two independent value rows per wave. Keep logical lanes l and l+32
// together so the first butterfly is a local add, not a ds_bpermute.
// Each leaf still pairs columns 64 apart, with the original contraction.
__global__ void recur_pair(const float* state, const float* __restrict__ qkv,
                           const float* decay, const float* beta, float* output, float* dst) {
    const int row = 2 * blockIdx.x + threadIdx.x / 32;
    const int h = blockIdx.x / (dv / 2), j = row % dv;
    int lane = threadIdx.x % 32;
#if defined(__gfx906__)
    lane = dpp_column(lane);
#endif
    const int i = row * dk + lane;
    const float* q = qkv + h * dk + lane;
    const float* k = qkv + nq + lane;
    const float* v = qkv + nq + nk + j;
    const float d = decay[h];
    float a = state[i] * d, b = state[i + 64] * d;
    float c = state[i + 32] * d, e = state[i + 96] * d;
#pragma unroll
    for (int u = 0; u < steps; ++u) {
        const int t = h * steps + u;
        const float* key = k + t * dk;
        const float ka = key[0], kb = key[64], kc = key[32], ke = key[96];
        const float lo = a * ka + b * kb, hi = c * kc + e * ke;
        const float prediction = row_sum<true, true>(lo + hi);
        const float delta = beta[t] * (v[t * dv] - prediction);
        a = fmaf(ka, delta, a);
        b = fmaf(kb, delta, b);
        c = fmaf(kc, delta, c);
        e = fmaf(ke, delta, e);
    }
    dst[i] = a;
    dst[i + 64] = b;
    dst[i + 32] = c;
    dst[i + 96] = e;
    const float lo = a * q[0] + b * q[64], hi = c * q[32] + e * q[96];
    const float result = row_sum<true, true>(lo + hi);
    if (!lane) output[row] = result;
}

#if defined(NEMO_RX_FDOT2)
// Batch counterpart to recur_pair on gfx1031. Each half-wave owns one
// 128-element state row across the entire microbatch. The first butterfly
// (distance 32) is a local add and the remaining five stay in that half.
const bool batch_pair = [] {
    const char* mode = std::getenv("NEMO_GDP_BATCH_PAIR");
    return mode && mode[0] == '1' && !mode[1];
}();

__global__ void recur_pair_batch(float* __restrict__ state, const float* __restrict__ qkv,
                                 const float* decay, const float* beta, float* output, int n) {
    static_assert(dk == 128 && dv % 2 == 0 && steps == 3);
    const int row = blockIdx.x * 2 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32, h = row / dv, j = row % dv;
    float* s = state + row * dk + lane;
    float a = s[0], b = s[64], c = s[32], e = s[96];
    for (int f = 0; f < n; ++f) {
        const float* q = qkv + h * dk + lane;
        const float* k = qkv + nq + lane;
        const float* v = qkv + nq + nk + j;
        const float d = decay[h];
        a *= d;
        b *= d;
        c *= d;
        e *= d;
#pragma unroll
        for (int u = 0; u < steps; ++u) {
            const int t = h * steps + u;
            const float* key = k + t * dk;
            const float ka = key[0], kb = key[64], kc = key[32], ke = key[96];
            const float lo = a * ka + b * kb, hi = c * kc + e * ke;
            const float prediction = row_sum<true, true>(lo + hi);
            const float delta = beta[t] * (v[t * dv] - prediction);
            a = fmaf(ka, delta, a);
            b = fmaf(kb, delta, b);
            c = fmaf(kc, delta, c);
            e = fmaf(ke, delta, e);
        }
        const float lo = a * q[0] + b * q[64], hi = c * q[32] + e * q[96];
        const float result = row_sum<true, true>(lo + hi);
        if (!lane) output[row] = result;
        qkv += channels;
        beta += steps * heads;
        decay += heads;
        output += nv;
    }
    s[0] = a;
    s[64] = b;
    s[32] = c;
    s[96] = e;
}
#endif

template<bool branch>
inline void decode(float* matrix, const float* qkv, const float* decay, const float* beta,
                   float* output, float* alternate, hipStream_t s) {
    if (fast_decode == 2)
        recur_pair<<<nv / 2, 64, 0, s>>>(matrix, qkv, decay, beta, output, branch ? alternate : matrix);
    else if (fast_decode == 1)
        recur<false, true, branch><<<nv, 64, 0, s>>>(matrix, qkv, decay, beta, output, 1, alternate);
    else
        recur<false, false, branch><<<nv, 64, 0, s>>>(matrix, qkv, decay, beta, output, 1, alternate);
}

__global__ void gate_norm(float* output, const float* gate, const float* weight) {
    const int i = blockIdx.x * dv + threadIdx.x;
    const float z = output[i] * (gate[i] * sigmoid(gate[i]));
    const float inv = rsqrtf(sum64(z * z) / dv + 1e-5f);
    output[i] = z * inv * weight[i % nv];
}

#include "gdp_step.hpp"
#include "gdp_projection.hpp"
} // namespace gdp_detail

struct GDP {
    const void *wq, *wk, *wv, *wd, *wb, *wg, *wo;
    const float *cq, *ck, *cv, *a_log, *dt_bias, *norm;
    float *qkv, *decay, *beta, *gate, *output, *history, *matrix;

    // Only speculative single-row launches write the inactive bank.
    bool speculative = false;
    float *next_history = nullptr, *next_matrix = nullptr;
    // Pipelined speculation: a ring of banks; bank c is committed (history,
    // matrix), spec lists the banks written by in-flight unverified tokens in
    // position order. A speculative token reads the newest bank and writes a
    // free one; commit promotes the oldest; flush drops them all.
    bool ring = false;
    float *bank_history[3] = {}, *bank_matrix[3] = {};
    int committed = 0;
    std::deque<int> spec;
    float *read_history = nullptr, *read_matrix = nullptr;
    void ring_speculate() {
        const int r = spec.empty() ? committed : spec.back();
        int w = 0;
        while (w == committed || std::find(spec.begin(), spec.end(), w) != spec.end()) ++w;
        if (w >= 3 || !bank_history[w]) throw std::runtime_error("GDP bank ring exhausted");
        read_history = bank_history[r]; read_matrix = bank_matrix[r];
        next_history = bank_history[w]; next_matrix = bank_matrix[w];
        spec.push_back(w);
        speculative = true;
    }
    void ring_commit() {
        if (spec.empty()) throw std::runtime_error("no speculative GDP bank to commit");
        committed = spec.front(); spec.pop_front();
        history = bank_history[committed]; matrix = bank_matrix[committed];
    }
    void ring_flush() { spec.clear(); speculative = false; }
    float* scratch;

    explicit GDP(Layer& l) {
        using namespace gdp_detail;
        wq = l.get("gdp_q.weight");
        wk = l.get("gdp_k.weight");
        wv = l.get("gdp_v.weight");
        wd = l.get("gdp_decay.weight");
        wb = l.get("gdp_beta.weight");
        wg = l.get("gdp_gate.weight");
        wo = l.get("gdp_out.weight");
        cq = static_cast<const float*>(l.get("gdp_q_conv.weight"));
        ck = static_cast<const float*>(l.get("gdp_k_conv.weight"));
        cv = static_cast<const float*>(l.get("gdp_v_conv.weight"));
        a_log = static_cast<const float*>(l.get("gdp_a_log.weight"));
        dt_bias = static_cast<const float*>(l.get("gdp_dt_bias.weight"));
        norm = static_cast<const float*>(l.get("gdp_o_norm.weight"));
        qkv = l.alloc(channels);
        decay = l.alloc(heads);
        beta = l.alloc(steps * heads);
        gate = l.alloc(nv);
        output = l.alloc(nv);
        history = l.state(3 * channels);
        matrix = l.state(nv * dk);
        scratch = l.workspace(tile_rows * (2 * channels + heads + steps * heads + nv));
    }

    template<int Rows>
    void project_input(const float* x, hipStream_t s) {
        using namespace gdp_detail;
        project<Rows><<<projection_rows / 8, 64 * (8 / Rows), 0, s>>>(
            wq, wk, wv, wd, wb, wg, reinterpret_cast<const plane_detail::Inputs*>(x),
            qkv, decay, beta, gate);
    }

    void run(const float* x, float* y, int /*pos*/, hipStream_t s) {
        using namespace gdp_detail;
        if (fuse_projection) {
            if (q8i::enabled) {
                project<4, true><<<integer_rows / q8i::fused_rows, 512, 0, s>>>(
                    wq, wk, wv, wd, wb, wg, reinterpret_cast<const plane_detail::Inputs*>(x),
                    qkv, decay, beta, gate);
            } else if (plane_detail::fast_mode == 2) project_input<4>(x, s);
            else project_input<2>(x, s);
        } else {
            q8(wq, x, qkv, 3072, nq, s);
            q8(wk, x, qkv + nq, 3072, nk, s);
            q8(wv, x, qkv + nq + nk, 3072, steps * nv, s);
            q8(wd, x, decay, 3072, heads, s);
            q8(wb, x, beta, 3072, steps * heads, s);
            q8(wg, x, gate, 3072, nv, s);
        }
        const float* h = speculative && ring ? read_history : history;
        float* m = speculative && ring ? read_matrix : matrix;
        if (speculative) {
            prepare<false, true><<<conv_waves + 2, 64, 0, s>>>(
                qkv, const_cast<float*>(h), cq, ck, cv, decay, beta, a_log, dt_bias, nullptr, next_history);
        } else {
            prepare<false><<<conv_waves + 2, 64, 0, s>>>(
                qkv, history, cq, ck, cv, decay, beta, a_log, dt_bias, nullptr, nullptr);
        }
        if (!fast_decode) {
            // Four rows per wave and the head's gate_norm in the same kernel
            // (bitwise equal to recur<false> + gate_norm; agent K).
            quad_step<16,true><<<heads,1024,0,s>>>(m, qkv, decay, beta, output,
                                                   speculative ? next_matrix : matrix, gate, norm);
        } else {
            if (speculative) decode<true>(m, qkv, decay, beta, output, next_matrix, s);
            else decode<false>(matrix, qkv, decay, beta, output, nullptr, s);
            gate_norm<<<heads, 64, 0, s>>>(output, gate, norm);
        }
        q8(wo, output, y, nv, 3072, s);
    }

    void batch(const float* x, float* y, int /*pos*/, int n, hipStream_t s) {
        using namespace gdp_detail;
        if (!n) return;
        float* raw = scratch;
        float* prepared = raw + n * channels;
        float* d = prepared + n * channels;
        float* b = d + n * heads;
        float* g = b + n * steps * heads;
        q8_batch(wq, x, raw, 3072, nq, n, s);
        q8_batch(wk, x, raw + n * nq, 3072, nk, n, s);
        q8_batch(wv, x, raw + n * (nq + nk), 3072, steps * nv, n, s);
        q8_batch(wd, x, d, 3072, heads, n, s);
        q8_batch(wb, x, b, 3072, steps * heads, n, s);
        q8_batch(wg, x, g, 3072, nv, n, s);
        prepare<true><<<dim3(conv_waves + 2, n), 64, 0, s>>>(
            prepared, history, cq, ck, cv, d, b, a_log, dt_bias, raw, nullptr);
        finish_history<<<(channels + 255) / 256, 256, 0, s>>>(history, raw, n);
        float* out = raw; // Raw projections are dead after the history commit.
#if defined(NEMO_RX_FDOT2)
        if (batch_pair)
            recur_pair_batch<<<nv / 2, 64, 0, s>>>(matrix, prepared, d, b, out, n);
        else
#endif
        if (batch_dpp)
            recur<true, true><<<nv, 64, 0, s>>>(matrix, prepared, d, b, out, n, nullptr);
        else
            recur<true><<<nv, 64, 0, s>>>(matrix, prepared, d, b, out, n, nullptr);
        gate_norm<<<n * heads, 64, 0, s>>>(out, g, norm);
        q8_batch(wo, out, y, nv, 3072, n, s);
    }
};
