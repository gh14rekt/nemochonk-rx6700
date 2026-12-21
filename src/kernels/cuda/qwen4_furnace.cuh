// Local Q4_K T2, K=2048. Inspired by sixvolts/llamacpp-gfx906-furnace
// fed6ffa25fbf (moe_dedup_route), but consume the native GGUF and Q8_1
// layout and keep each logical 32-lane R16 reduction and slot destination.
namespace {
// A wave sees the same complete routing as every other wave of its CTA.
// Pair only unambiguous cross-token matches; invalid IDs and unexpected
// within-token duplicates follow the independent guarded path.
__device__ __forceinline__ int furnace_peer(const int32_t* ids, int entry, int& id) {
    const int value = ids[threadIdx.x % 16];
    id = __builtin_amdgcn_readlane(value, entry);
    const unsigned mask = unsigned(__ballot(value == id)) & 0xffffu;
    const unsigned a = mask & 255, b = mask >> 8;
    if (unsigned(id) >= 256 || !a || !b || (a & (a - 1)) || (b & (b - 1))) return -1;
    return 8 + __builtin_ctz(b);
}

// Four gate/up pairs per half-wave for singles. For a match, two passes
// of two pairs keep eight independent accumulators per lane in either case.
template<bool Dual>
__device__ __forceinline__ void furnace_tile(const block_q4_K* weights, const block_q8_1* x,
        int entry, int peer, int first, GuSlice* staged, float* gate, float* up, block_q8_1* hq) {
    constexpr int tokens = Dual ? 2 : 1;
    constexpr int Pairs = 4 / tokens;
    const int tid = threadIdx.x, lane = tid % 32, base = tid / 32;
#pragma unroll
    for (int t = 0; t < tokens; ++t)
        staged[t * 256 + tid] = gu_activation(x + (entry / 8 + t) * 64, tid % 128, tid / 128);
    __syncthreads();
#pragma unroll 1
    for (int pass = 0; pass < 4 / Pairs; ++pass) {
        const int offset = base + pass * Pairs * 8;
        const auto* row = weights + 8 * (first + offset) + lane / 16;
        float acc[tokens][2 * Pairs] = {};
#pragma unroll 1
        for (int k = 0; k < 4; ++k) {
            // One set of raw loads per row, regardless of the token count.
            GuRaw raw[2 * Pairs];
#pragma unroll
            for (int i = 0; i < 2 * Pairs; ++i)
                gu_load(raw[i], row[8 * (8 * (i / 2) + 512 * (i % 2)) + 2 * k], lane);
            GuSlice slices[tokens][2];
#pragma unroll
            for (int t = 0; t < tokens; ++t) {
                const int p = 256 * t + 32 * k + lane;
                slices[t][0] = staged[p];
                slices[t][1] = staged[p + 128];
            }
#pragma unroll
            for (int i = 0; i < 2 * Pairs; ++i) {
#pragma unroll
                for (int t = 0; t < tokens; ++t) acc[t][i] += gu_dot(raw[i], lane, slices[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < tokens; ++t) {
#pragma unroll
            for (int r = 0; r < Pairs; ++r) {
                const float g = expert_writer_sum<true,32>(acc[t][2 * r]);
                const float u = expert_writer_sum<true,32>(acc[t][2 * r + 1]);
                if (!lane) {
                    gate[t * 32 + offset + 8 * r] = g;
                    up[t * 32 + offset + 8 * r] = u;
                }
            }
        }
    }
    __syncthreads();
    if (tid < tokens * 32) {
#pragma clang fp contract(off)
        const float g = gate[tid];
        const int dst = tid < 32 ? entry : peer;
        q8_1_store((g / (1.0f + __expf(-g))) * up[tid], hq, dst * 512 + first + lane);
    }
}

__global__ void __launch_bounds__(256) furnace_gu(const int32_t* ids, const int32_t* resident,
        const uint8_t* cache, const unsigned long long* offsets, const uint8_t* const* sources,
        const block_q8_1* x, const uint8_t** resolved, block_q8_1* hq, volatile uint32_t* error) {
    __shared__ float gate[64], up[64];
    __shared__ GuSlice staged[512];
    const int entry = blockIdx.y, first = blockIdx.x * 32;
    int id;
    const int peer = furnace_peer(ids, entry, id);
    if (peer == entry) return; // the first token owns both destinations
    const int slot = unsigned(id) < 256 ? resident[id] : -1;
    const auto* blob = unsigned(slot) < 2560 ? cache + offsets[slot] : nullptr;
    if (blob && blob != sources[id]) blob = nullptr;
    if (!first && !threadIdx.x) {
        resolved[entry] = blob;
        if (peer >= 0) resolved[peer] = blob;
        if (!blob) { *error = 1; __threadfence_system(); }
    }
    if (!blob) return;
    const auto* w = reinterpret_cast<const block_q4_K*>(blob);
    if (peer >= 0) furnace_tile<true>(w, x, entry, peer, first, staged, gate, up, hq);
    else furnace_tile<false>(w, x, entry, peer, first, staged, gate, up, hq);
}
} // namespace
