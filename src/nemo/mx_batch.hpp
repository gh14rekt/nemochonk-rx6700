#pragma once

// Included inside nemo::moe_detail after BatchScratch, packed path only.
const bool mx_batch = [] {
    const char* mode = std::getenv("NEMO_MX_BATCH");
    return mode && std::string(mode) == "1";
}();

// Two independent 12-bit slots plus a 9-bit expert would need 33 bits.
// A radix-2560 pair fits in 23 bits, leaving all ones unused even for
// expert 511. Use unsigned shifts: the high bit belongs to the expert.
constexpr unsigned pair_radix = batch_capacity*picks, pair_bits = 23;
static_assert(pair_radix*pair_radix < (1u << pair_bits));
static_assert(experts <= (1u << (32-pair_bits)));
constexpr int mx_tile_bound(int count) {
    // sum ceil(hits/2) = (count + number of odd experts)/2.
    return count < experts ? count : (count + experts)/2;
}

__global__ void mx_make_tiles(const int* ids, unsigned* tiles, int count, int limit) {
    __shared__ int cursor[experts], slots[batch_capacity*picks + experts], used;
    int t = threadIdx.x;
    cursor[t] = 0;
    if (!t) used = 0;
    __syncthreads();
    for (int k = t; k < count; k += experts) atomicAdd(cursor + ids[k], 1);
    __syncthreads();
    int size = cursor[t];
    // Reserve adjacent pairs per expert, padding odd ranges by one slot.
    int base = size ? atomicAdd(&used, (size+1)/2) : 0;
    cursor[t] = 2*base;
    __syncthreads();
    for (int k = t; k < count; k += experts)
        slots[atomicAdd(cursor + ids[k], 1)] = k;
    __syncthreads();
    for (int j = 0; j < size; j += 2) {
        int a = slots[2*base+j];
        int b = j+1 < size ? slots[2*base+j+1] : a;
        tiles[base+j/2] = (unsigned(t) << pair_bits) | (b*pair_radix + a);
    }
    for (int j = used+t; j < limit; j += experts) tiles[j] = ~0u;
}

// A lane contracts a 2-row x 2-pick microtile at ONE K block at a time.
// Don't unroll K: the previous paired projection exposed 2*3 full sets
// of activation digits on up, and down fetched 68 B per 17 B of weights
// per pick. Here two rows share each 68 B load and two picks share each
// decode. Keep the two integer chains independent until the block ends.
template<int Blocks, int Tokens, bool Plane>
__device__ __forceinline__ void mx_step(const void* weights, int wi,
        const ActivationRow<Blocks>* x, const int (&input)[2], int b, float (&v)[2][2]) {
    Words digit[Tokens][4];
    float factor[Tokens];
#pragma unroll
    for (int i = 0; i < Tokens; ++i) {
        const auto& a = x[input[i]];
#pragma unroll
        for (int j = 0; j < 4; ++j) digit[i][j] = a.digit[j][b];
        factor[i] = a.scale[b];
    }
    auto* raw = static_cast<const unsigned char*>(weights);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        int index = wi + r*Blocks;
        Words payload;
        unsigned e;
        if constexpr (Plane) {
            payload = static_cast<const Words*>(weights)[index];
            e = raw[16*bank_blocks + index];
        } else {
            __builtin_memcpy(&payload, raw + 17*index + 1, 16);
            e = raw[17*index];
        }
        float scale = __uint_as_float(e ? e << 23 : 0x00400000u);
        int hi[Tokens] = {}, lo[Tokens] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned q = decode4(payload[j&3] >> (j >= 4 ? 4 : 0));
#pragma unroll
            for (int i = 0; i < Tokens; ++i) {
                hi[i] = __builtin_amdgcn_sdot4(q, digit[i][j/4][j&3], hi[i], false);
                lo[i] = __builtin_amdgcn_sdot4(q, digit[i][2+j/4][j&3], lo[i], false);
            }
        }
#pragma unroll
        for (int i = 0; i < Tokens; ++i) {
            float dot = float(hi[i]*254 + lo[i]) * factor[i];
            float contribution = scale * (0.5f * dot);
            v[i][r] += contribution;
        }
    }
}

constexpr int mx_down_threads = 4*(hidden/32);
constexpr int mx_down_rows = 2*(mx_down_threads/64);

template<bool Up, bool Plane>
__global__ void __attribute__((amdgpu_flat_work_group_size(1,512)))
mx_project_batch(const void* __restrict__ weights, const unsigned* __restrict__ tiles,
                 const Packed* __restrict__ packed, float* __restrict__ y) {
    constexpr int rows = Up ? hidden : latent, lanes = Up ? 8 : 64;
    constexpr int blocks = (Up ? latent : hidden)/32;
    constexpr int tile_rows = Up ? 32 : mx_down_rows;
    static_assert(blocks % lanes == 0 && rows % tile_rows == 0);
    unsigned tile = tiles[blockIdx.y];
    if (tile == ~0u) return; // Uniform across the workgroup, before the LDS barrier.
    unsigned pair = tile & ((1u << pair_bits)-1);
    int slot[2] = {int(pair % pair_radix), int(pair / pair_radix)};
    bool two = slot[0] != slot[1];
    using Panel = ActivationRow<blocks>;
    auto* x = reinterpret_cast<const Panel*>(packed);
    int input[2];
    if constexpr (Up) {
        input[0] = slot[0]/picks;
        input[1] = slot[1]/picks;
    } else {
        // Eight waves reuse the same 17 KiB down panel. Each pair of waves
        // copies one digit plane; the first pair per live pick also copies scales.
        static_assert(mx_down_threads == 512 && mx_down_threads == 4*blocks);
        __shared__ Panel panel[2];
        int p = threadIdx.x/blocks, k = threadIdx.x%blocks;
        panel[0].digit[p][k] = x[slot[0]].digit[p][k];
        if (two) panel[1].digit[p][k] = x[slot[1]].digit[p][k];
        if (p == 0 || (two && p == 1))
            panel[p].scale[k] = x[p ? slot[1] : slot[0]].scale[k];
        __syncthreads();
        x = panel;
        input[0] = 0;
        input[1] = 1;
    }
    int expert = tile >> pair_bits;
    int lane = threadIdx.x % lanes;
    int row = blockIdx.x*tile_rows + 2*(threadIdx.x/lanes);
    int base = (expert*rows + row)*blocks;
    float v[2][2] = {};
#pragma unroll 1
    for (int j = 0; j < blocks/lanes; ++j) {
        int b = lane + j*lanes;
        if (!two) mx_step<blocks, 1, Plane>(weights, base+b, x, input, b, v);
        else mx_step<blocks, 2, Plane>(weights, base+b, x, input, b, v);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (i && !two) continue;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float sum = v[i][r];
#pragma unroll
            for (int d = lanes/2; d; d >>= 1) sum += nemo_wave::exchange(sum, d, 64);
            if (!lane) y[slot[i]*rows + row+r] = Up ? activate(sum) : sum;
        }
    }
}

// Expert-major tiles of up to group_tokens picks. Slot order inside an expert
// is arbitrary: each pick's outputs are computed independently.
constexpr int group_tokens = 64;
constexpr int group_bound(int count) { return (count + group_tokens - 1) / group_tokens + experts; }

__global__ void mx_group_tiles(const int* ids, int* order, unsigned* tiles, int* counts, int count, int limit) {
    __shared__ int cursor[experts], used, slots;
    int t = threadIdx.x;
    cursor[t] = 0;
    if (!t) used = slots = 0;
    __syncthreads();
    for (int k = t; k < count; k += experts) atomicAdd(cursor + ids[k], 1);
    __syncthreads();
    int size = cursor[t], ntiles = (size + group_tokens - 1) / group_tokens;
    int base = ntiles ? atomicAdd(&used, ntiles) : 0;
    int offset = size ? atomicAdd(&slots, size) : 0;
    __syncthreads();
    cursor[t] = offset;
    for (int j = 0; j < ntiles; ++j) {
        tiles[base+j] = (unsigned(t) << pair_bits) | unsigned(offset + j*group_tokens);
        counts[base+j] = min(group_tokens, size - j*group_tokens);
    }
    for (int j = used + t; j < limit; j += experts) tiles[j] = ~0u;
    __syncthreads();
    for (int k = t; k < count; k += experts) order[atomicAdd(cursor + ids[k], 1)] = k;
}

// Up projection, weight-stationary: a lane decodes its 2 rows x 3 blocks once
// per tile, then streams the tile's picks one at a time. Per pick the int32
// sdot4 chains, float conversion, block order per lane and 8-lane xor tree
// equal mx_step / mx_project_batch, so outputs are bitwise identical.
template<bool Single>
__global__ void __launch_bounds__(128)
mx_ws_up(const void* __restrict__ weights, const unsigned* __restrict__ tiles, const int* __restrict__ counts,
         const int* __restrict__ order, const Packed* __restrict__ packed, float* __restrict__ y) {
    constexpr int rows = hidden, lanes = 8, blocks = latent/32, J = blocks/lanes, tile_rows = 32;
    unsigned tile = tiles[blockIdx.y];
    if (tile == ~0u) return;
    const int live = counts[blockIdx.y];
    const int first = tile & ((1u << pair_bits)-1);
    const int expert = tile >> pair_bits;
    const int lane = threadIdx.x % lanes;
    const int row = blockIdx.x*tile_rows + 2*(threadIdx.x/lanes);
    const int base = (expert*rows + row)*blocks;
    using Panel = ActivationRow<blocks>;
    auto* raw = static_cast<const unsigned char*>(weights);
    unsigned q[J][2][8];
    float scale[J][2];
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int index = base + lane + j*lanes + r*blocks;
            Words payload = static_cast<const Words*>(weights)[index];
            unsigned e = raw[16*bank_blocks + index];
            scale[j][r] = __uint_as_float(e ? e << 23 : 0x00400000u);
#pragma unroll
            for (int k = 0; k < 8; ++k) q[j][r][k] = mx_single::unpack(payload[k&3] >> (k >= 4 ? 4 : 0));
        }
    const Panel* x = reinterpret_cast<const Panel*>(packed);
#pragma unroll 1
    for (int p = 0; p < live; ++p) {
        const int slot = order[first+p];
        const Panel& a = x[slot/picks];
        float v[2] = {};
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const int b = lane + j*lanes;
            Words digit[4];
#pragma unroll
            for (int d = 0; d < (Single ? 2 : 4); ++d) digit[d] = a.digit[d][b];
            const float factor = a.scale[b];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int hi = 0, lo = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    hi = __builtin_amdgcn_sdot4(q[j][r][k], digit[k/4][k&3], hi, false);
                    if constexpr (!Single) lo = __builtin_amdgcn_sdot4(q[j][r][k], digit[2+k/4][k&3], lo, false);
                }
                float dot = float(hi*254 + lo) * factor;
                v[r] += scale[j][r] * (0.5f * dot);
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float sum = mx_single::reduce<lanes>(v[r]);
            if (!lane) y[slot*rows + row+r] = activate(sum);
        }
    }
}

// Down projection, weight-stationary: each lane decodes its 2 rows x 2 blocks
// once per tile; picks stream from the packed hidden rows (8 waves share them
// through L1). Per pick the arithmetic and 64-lane xor tree equal
// mx_project_batch<false>, so outputs are bitwise identical.
template<bool Single>
__global__ void __launch_bounds__(mx_down_threads)
mx_ws_down(const void* __restrict__ weights, const unsigned* __restrict__ tiles, const int* __restrict__ counts,
           const int* __restrict__ order, const Packed* __restrict__ packed, float* __restrict__ y) {
    constexpr int rows = latent, lanes = 64, blocks = hidden/32, J = blocks/lanes, tile_rows = mx_down_rows;
    unsigned tile = tiles[blockIdx.y];
    if (tile == ~0u) return;
    const int live = counts[blockIdx.y];
    const int first = tile & ((1u << pair_bits)-1);
    const int expert = tile >> pair_bits;
    const int lane = threadIdx.x % lanes;
    const int row = blockIdx.x*tile_rows + 2*(threadIdx.x/lanes);
    const int base = (expert*rows + row)*blocks;
    using Panel = ActivationRow<blocks>;
    auto* raw = static_cast<const unsigned char*>(weights);
    unsigned q[J][2][8];
    float scale[J][2];
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int index = base + lane + j*lanes + r*blocks;
            Words payload = static_cast<const Words*>(weights)[index];
            unsigned e = raw[16*bank_blocks + index];
            scale[j][r] = __uint_as_float(e ? e << 23 : 0x00400000u);
#pragma unroll
            for (int k = 0; k < 8; ++k) q[j][r][k] = mx_single::unpack(payload[k&3] >> (k >= 4 ? 4 : 0));
        }
    const Panel* x = reinterpret_cast<const Panel*>(packed);
#pragma unroll 1
    for (int p = 0; p < live; ++p) {
        const int slot = order[first+p];
        const Panel& a = x[slot];
        float v[2] = {};
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const int b = lane + j*lanes;
            Words digit[4];
#pragma unroll
            for (int d = 0; d < (Single ? 2 : 4); ++d) digit[d] = a.digit[d][b];
            const float factor = a.scale[b];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int hi = 0, lo = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    hi = __builtin_amdgcn_sdot4(q[j][r][k], digit[k/4][k&3], hi, false);
                    if constexpr (!Single) lo = __builtin_amdgcn_sdot4(q[j][r][k], digit[2+k/4][k&3], lo, false);
                }
                float dot = float(hi*254 + lo) * factor;
                v[r] += scale[j][r] * (0.5f * dot);
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float sum = mx_single::reduce<lanes>(v[r]);
            if (!lane) y[slot*rows + row+r] = sum;
        }
    }
}

template<bool Plane>
void mx_batch_pair(const void* up, const void* down, BatchScratch& b, int n, hipStream_t s) {
    int count = n*picks, limit = mx_tile_bound(count);
    if constexpr (!Plane) {
        mx_make_tiles<<<1, experts, 0, s>>>(b.ids, b.tiles, count, limit);
        HIP_OK(hipGetLastError());
    }
    // Always pack scratch in planes; Plane selects only the resident bank format.
    dim3 ug(hidden/32, limit), dg(latent/mx_down_rows, limit);
    pack<latent/32, true><<<n*latent/64, 64, 0, s>>>(b.z, b.packed, mx_a8);
    HIP_OK(hipGetLastError());
    if constexpr (Plane) {
        const int glimit = group_bound(count);
        mx_group_tiles<<<1, experts, 0, s>>>(b.ids, b.group_order, b.group_tiles, b.group_counts, count, glimit);
        HIP_OK(hipGetLastError());
        (mx_a8 ? mx_ws_up<true> : mx_ws_up<false>)<<<dim3(hidden/32, glimit), 128, 0, s>>>(up, b.group_tiles, b.group_counts, b.group_order, b.packed, b.h);
    } else
        mx_project_batch<true, Plane><<<ug, 128, 0, s>>>(up, b.tiles, b.packed, b.h);
    HIP_OK(hipGetLastError());
    pack<hidden/32, true><<<count*hidden/64, 64, 0, s>>>(b.h, b.packed, mx_a8);
    HIP_OK(hipGetLastError());
#ifdef NEMO_RX_FDOT2
    static const bool wave32=[] { auto p=std::getenv("NEMO_MX_DOWN32");return p && p[0]=='1' && !p[1]; }();
    if(Plane && !mx_a8 && wave32)
        rx_down32(down,b.group_tiles,b.group_counts,b.group_order,b.packed,b.rows,group_bound(count),s);
    else
#endif
    if constexpr (Plane)
        (mx_a8 ? mx_ws_down<true> : mx_ws_down<false>)<<<dim3(latent/mx_down_rows, group_bound(count)), mx_down_threads, 0, s>>>(
            down, b.group_tiles, b.group_counts, b.group_order, b.packed, b.rows);
    else
        mx_project_batch<false, Plane><<<dg, mx_down_threads, 0, s>>>(down, b.tiles, b.packed, b.rows);
    HIP_OK(hipGetLastError());
}
