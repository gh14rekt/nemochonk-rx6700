#pragma once

// Included in nemo::moe_detail. Keep both the original FMA chains and
// their exact reduction tree. The default decode path reads raw FP32 rows.
namespace gate_detail {
const bool enabled = [] {
    const char* p = std::getenv("NEMO_GATE");
    return p && p[0] == '1' && !p[1];
}();

using Quad = float __attribute__((ext_vector_type(4)));
using Pair = unsigned __attribute__((ext_vector_type(2)));
static_assert(embed == 3*4*256 && experts % 4 == 0);

// GGUF is F32. Only elide zero low halves after checking the entire tensor
// (including the MTP gate independently). Pack [row][3][256][4], making
// a lane's two successive (a,b) pairs a single 8- or 16-byte VMEM read.
const float* load(Layer& l, bool& compact) {
    const auto key = l.prefix + "ffn_gate_inp.weight";
    constexpr int count = experts * embed;
    if (l.model.bytes(key) != count*sizeof(float)) throw std::runtime_error("invalid gate size");
    const auto* src = static_cast<const unsigned char*>(l.model.data(key));
    std::vector<unsigned> words(count);
    unsigned bits = 0;
    for (int base = 0; base < count; base += 1024) {
        for (int t = 0; t < 256; ++t) {
            for (int j = 0; j < 4; ++j) {
                unsigned v;
                __builtin_memcpy(&v, src + (base+j*256+t)*4, 4);
                bits |= v;
                words[base+4*t+j] = v;
            }
        }
    }
    compact = !(bits & 0xffffu);
    if (compact) {
        for (int i = 0; i < count/2; ++i)
            words[i] = (words[2*i] >> 16) | words[2*i+1];
    }
    size_t bytes = count * (compact ? 2 : 4);
    auto* out = static_cast<float*>(l.reserve(bytes));
    HIP_OK(hipMemcpy(out, words.data(), bytes, hipMemcpyHostToDevice));
    return out;
}

template<bool Compact>
__device__ __forceinline__ Quad read_gate(const float* w, int i) {
    if constexpr (Compact) {
        Pair p = reinterpret_cast<const Pair*>(w)[i];
        return Quad{__uint_as_float(p[0] << 16), __uint_as_float(p[0] & 0xffff0000u),
                    __uint_as_float(p[1] << 16), __uint_as_float(p[1] & 0xffff0000u)};
    } else {
        return reinterpret_cast<const Quad*>(w)[i];
    }
}

__device__ __forceinline__ Quad gather(const float* x, int i) {
    return Quad{x[i], x[i+256], x[i+512], x[i+768]};
}

// Amortize the input transpose across 512 experts for prefill only.
__global__ void pack_input(const float* x, Quad* packed) {
    int t = threadIdx.x;
    packed[blockIdx.x*256+t] = gather(x, blockIdx.x*1024+t);
}

// Only lane zero is consumed. After XOR32/16, row rotate 8 and row
// shift left 4 supply exactly XOR8/4 to the live low lanes of each row.
__device__ __forceinline__ float reduce(float v) {
    v += nemo_wave::exchange(v, 32, 64);
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (16 << 10) | 31));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 15, 15, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x104, 15, 15, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 15, 15, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 15, 15, false));
    return v;
}

// Four consecutive original threads live in a single lane. Each 16-lane
// row is one original wave. Only its low lane needs the complete sum.
template<int Op>
__device__ __forceinline__ float row_move(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), Op, 15, 15, false));
}

__device__ __forceinline__ float reduce_quads(Quad v) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        // Original XOR32,16,8,4. Shift 4 equals XOR4 on live lanes 0..3.
        v[i] += row_move<0x128>(v[i]);
        v[i] += row_move<0x104>(v[i]);
        v[i] += row_move<0x4e>(v[i]);
        v[i] += row_move<0xb1>(v[i]);
    }
    // Original XOR2,1 within a quad, then (wave0+wave1)+(wave2+wave3).
    float r = (v[0]+v[2]) + (v[1]+v[3]);
    r += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(r), (16 << 10) | 31));
    return r + nemo_wave::exchange(r, 32, 64);
}

// Broadcast the maximum to every lane. The mirrors exchange whole groups
// of four and eight after the quad butterflies (no inactive edge lanes).
__device__ __forceinline__ float wave_max(float v) {
    v = fmaxf(v, row_move<0xb1>(v));
    v = fmaxf(v, row_move<0x4e>(v));
    v = fmaxf(v, row_move<0x141>(v));
    v = fmaxf(v, row_move<0x140>(v));
    int r = __float_as_int(v);
    return fmaxf(fmaxf(__int_as_float(__builtin_amdgcn_readlane(r, 0)),
                       __int_as_float(__builtin_amdgcn_readlane(r, 16))),
                 fmaxf(__int_as_float(__builtin_amdgcn_readlane(r, 32)),
                       __int_as_float(__builtin_amdgcn_readlane(r, 48))));
}

template<bool Compact, int Side>
__global__ void logits(const float* __restrict__ gate, const float* __restrict__ x,
                       float* __restrict__ out, int n) {
    constexpr int S = Side;
    __shared__ float partial[S*S][4];
    int t = threadIdx.x, first = blockIdx.y*S, base = blockIdx.x*S;
    float a[S][S] = {}, b[S][S] = {};
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        Quad w[S], v[S];
#pragma unroll
        for (int r = 0; r < S; ++r) {
            w[r] = read_gate<Compact>(gate, ((base+r)*3+j)*256+t);
            if constexpr (S == 1) v[r] = gather(x, first*embed+j*1024+t);
            else {
                int row = first+r < n ? first+r : first;
                v[r] = reinterpret_cast<const Quad*>(x)[(row*3+j)*256+t];
            }
        }
#pragma unroll
        for (int r = 0; r < S; ++r) {
#pragma unroll
            for (int c = 0; c < S; ++c) {
                a[r][c] = fmaf(w[c][0], v[r][0], a[r][c]);
                b[r][c] = fmaf(w[c][1], v[r][1], b[r][c]);
                a[r][c] = fmaf(w[c][2], v[r][2], a[r][c]);
                b[r][c] = fmaf(w[c][3], v[r][3], b[r][c]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < S; ++r) {
#pragma unroll
        for (int c = 0; c < S; ++c) {
            float v = reduce(a[r][c] + b[r][c]);
            if (!(t & 63)) partial[r*S+c][t >> 6] = v;
        }
    }
    __syncthreads();
    if (t < S*S && first+t/S < n) {
        const float* p = partial[t];
        out[(first+t/S)*experts+base+t%S] = (p[0]+p[1]) + (p[2]+p[3]);
    }
}

void launch(const float* gate, bool compact, const float* x, float* out,
            float* tmp, int n, hipStream_t s) {
    if (n < 4) {
        dim3 grid(experts, n);
        if (compact) logits<true,1><<<grid,256,0,s>>>(gate,x,out,n);
        else logits<false,1><<<grid,256,0,s>>>(gate,x,out,n);
    } else {
        // Borrow batch expert hidden storage until the projection begins.
        static_assert(picks*hidden >= embed);
        pack_input<<<3*n,256,0,s>>>(x,reinterpret_cast<Quad*>(tmp));
        dim3 grid(experts/4, (n+3)/4);
        if (compact) logits<true,4><<<grid,256,0,s>>>(gate,tmp,out,n);
        else logits<false,4><<<grid,256,0,s>>>(gate,tmp,out,n);
    }
}
} // namespace gate_detail
