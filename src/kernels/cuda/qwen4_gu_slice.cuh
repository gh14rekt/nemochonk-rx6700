// Original Q4_K 2048 -> 512, DIRECT512 geometry. Each 32-lane group
// accumulates four gate/up pairs, sharing the same two activation slices.
namespace {
static_assert(Fmt<12>::ipb == 16 && Fmt<12>::step == 2);

bool gu_slice_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_Q4_GU_SLICE");
        if (!v) return false;
        if ((*v != '0' && *v != '1') || v[1]) {
            std::fprintf(stderr, "STRATA_Q4_GU_SLICE: expected 0 or 1\n");
            std::exit(1);
        }
        return *v == '1';
    }();
    return enabled;
}

struct GuSlice {
    int a, b, sum;
    float d;
};

__device__ __forceinline__ GuSlice gu_activation(const block_q8_1* x, int i, int j) {
    const auto& t = x[2 * (i / 4) + j];
    const int* q = reinterpret_cast<const int*>(t.qs) + i % 4;
    const int a = q[0], b = q[4];
    // ds.y is a whole-block sum, not this lane's eight signed bytes.
    return {a, b, __dp4a(0x01010101, a, __dp4a(0x01010101, b, 0)), __low2float(t.ds)};
}

struct GuRaw {
    uint4 h;
    unsigned a, b;
};

__device__ __forceinline__ void gu_load(GuRaw& f, const block_q4_K& w, int lane) {
    __builtin_memcpy(&f.h, &w, sizeof(f.h));
    const unsigned* q = reinterpret_cast<const unsigned*>(w.qs) + 8 * ((lane / 4) % 4) + lane % 4;
    f.a = q[0];
    f.b = q[4];
}

__device__ __forceinline__ float gu_dot(const GuRaw& f, int lane, const GuSlice (&x)[2]) {
    const uint4 h = f.h;
    const unsigned a = f.a, b = f.b;
    // Gather two scales and two minima from the packed 6-bit fields.
    const unsigned sel = 0x05040100u + ((lane & 4) ? 0x02020202u : 0u);
    const unsigned top = __builtin_amdgcn_perm(h.z, h.y, sel);
    const unsigned low = __builtin_amdgcn_perm(h.w >> 4, h.w, sel);
    const unsigned sm = (lane & 8) ? ((low & 0x0f0f0f0fu) | ((top >> 2) & 0x30303030u))
                                   : (top & 0x3f3f3f3fu);
    float sd = 0, mn = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int u = (a >> (4 * j)) & 0x0f0f0f0f;
        const int v = (b >> (4 * j)) & 0x0f0f0f0f;
        const int dot = __dp4a(v, x[j].b, __dp4a(u, x[j].a, 0));
        sd += x[j].d * (dot * int((sm >> (8 * j)) & 255));
        mn += x[j].d * (x[j].sum * int((sm >> (16 + 8 * j)) & 255));
    }
    const float d = __builtin_bit_cast(_Float16, uint16_t(h.x));
    const float m = __builtin_bit_cast(_Float16, uint16_t(h.x >> 16));
    return d * sd - m * mn;
}

// Keep the load group together ahead of the dots. Inlining the body by
// hand changes gfx906 address scheduling and register allocation.
__device__ __forceinline__ void gu_step(float (&acc)[8], const block_q4_K* weights,
        const GuSlice* staged, int k, int lane) {
    GuRaw current[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        gu_load(current[i], weights[8 * (8 * (i / 2) + 512 * (i % 2)) + 2 * k], lane);
    const GuSlice slices[2] = {staged[32 * k + lane], staged[128 + 32 * k + lane]};
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] += gu_dot(current[i], lane, slices);
}

__global__ void __launch_bounds__(256) gu_slice(const int32_t* ids, const int32_t* resident,
        const uint8_t* cache, const unsigned long long* offsets, const uint8_t* const* sources,
        const block_q8_1* x, const uint8_t** resolved, block_q8_1* hq, volatile uint32_t* slot_error) {
    __shared__ float gate[32], up[32];
    __shared__ GuSlice staged[256];
    const int tid = threadIdx.x, lane = tid % 32, entry = blockIdx.y, first = 32 * blockIdx.x;
    const auto* token = x + (entry / 8) * 64;
    const int id = ids[entry], slot = unsigned(id) < 256 ? resident[id] : -1;
    const auto* blob = unsigned(slot) < 2560 ? cache + offsets[slot] : nullptr;
    staged[tid] = gu_activation(token, tid % 128, tid / 128);
    // Reject even an in-range permutation before reading any weight.
    if (blob && blob != sources[id]) blob = nullptr;
    if (!first && !tid) {
        resolved[entry] = blob;
        if (!blob) {
            *slot_error = 1;
            __threadfence_system();
        }
    }
    if (!blob) return;
    __syncthreads();

    const auto* weights = reinterpret_cast<const block_q4_K*>(blob);
    const int base = tid / 32;
    float acc[8] = {};
    const auto* row = weights + 8 * (first + base) + lane / 16;
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
        gu_step(acc, row, staged, k, lane);
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float g = acc[2 * r], u = acc[2 * r + 1];
#pragma unroll
        for (int d = 16; d; d >>= 1) {
            g += __shfl_xor_sync(0xffffffff, g, d, 32);
            u += __shfl_xor_sync(0xffffffff, u, d, 32);
        }
        if (!lane) {
            gate[base + 8 * r] = g;
            up[base + 8 * r] = u;
        }
    }
    __syncthreads();
    if (tid < 32) {
#pragma clang fp contract(off)
        const float g = gate[tid];
        q8_1_store((g / (1.0f + __expf(-g))) * up[tid], hq, entry * 512 + first + tid);
    }
}
} // namespace
