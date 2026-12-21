// Included in qsa_select.cu's anonymous namespace. The two preprocessing
// launches and the final CTA all use the same per-row device predicate, so
// a captured verify graph can straddle 64K or restore a shorter checkpoint.
namespace long_topk {
constexpr int Tiles = 24, Tile = 4096, Bins = 256, Limit = 2048;
struct Workspace {
    int hist[Tiles][Bins];
    uint32_t bits[Tiles * Tile / 32];
};
static_assert(sizeof(Workspace) == kQsaLongTopkWords * sizeof(float));
static_assert(Tiles * Tile == TK_T * 3 * 32);

__device__ __forceinline__ bool eligible(const int32_t* st) {
    const int n = st[kStepNKv];
    return n > 65536 && n <= Tiles * Tile * R && st[kStepNBid] == n / R &&
           st[kStepWidth] > 0 && st[kStepWidth] < n;
}

// Monotone coarse digit: four mantissa bits plus the exponent in the
// typical positive score band. Saturation (including negatives and NaNs)
// only increases candidate count; the full order_key decides every tie.
__device__ __forceinline__ int bin(float x) {
    return min(255, max(0, int(order_key(x) >> 19) - ((256 + 123) << 4)));
}

__global__ void __launch_bounds__(256) histogram(const float* scores, const int32_t* steps,
                                                 int stride, Workspace* work) {
    const int q = blockIdx.y, tile = blockIdx.x, t = threadIdx.x;
    const auto* st = steps + q * kStepCount;
    if (!eligible(st)) return;
    const int n = st[kStepNKv];
    __shared__ int hist[4][Bins];
#pragma unroll
    for (int i = 0; i < 4; ++i) hist[i][t] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Tile / 256; ++j) {
        const int b = tile * Tile + j * 256 + t;
        if (R * b < n) atomicAdd(&hist[t / 64][bin(scores[q * stride + b])], min(R, n - R * b));
    }
    __syncthreads();
    work[q].hist[tile][t] = hist[0][t] + hist[1][t] + hist[2][t] + hist[3][t];
}

// Replicate a small reduction per tile to avoid an extra launch. Keep the
// WHOLE crossing bin. A bit per block preserves physical order without a
// global append counter, including when every score is identical.
__global__ void __launch_bounds__(TK_T) screen(const float* scores, const int32_t* steps,
                                              int stride, Workspace* work) {
    const int q = blockIdx.y, tile = blockIdx.x, t = threadIdx.x;
    const auto* st = steps + q * kStepCount;
    if (!eligible(st)) return;
    const int n = st[kStepNKv], width = st[kStepWidth];
    const int lane = t & 31, warp = t / 32, d = 255 - t % Bins;
    __shared__ int parts[4][Bins], sums[8], cut;
    int sum = 0;
#pragma unroll
    for (int j = 0; j < Tiles; j += 4) sum += work[q].hist[j + t / Bins][d];
    parts[t / Bins][d] = sum;
    __syncthreads();
    int count = 0, inc = 0;
    if (t < Bins) {
        count = parts[0][d] + parts[1][d] + parts[2][d] + parts[3][d];
        inc = topk_scan32(count, lane);
        if (lane == 31) sums[warp] = inc;
    }
    __syncthreads();
    if (t < Bins) {
#pragma unroll
        for (int j = 0; j < 7; ++j) if (j < warp) inc += sums[j];
        if (inc - count < width && inc >= width) cut = d;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Tile / TK_T; ++j) {
        const int b = tile * Tile + j * TK_T + t;
        const bool keep = R * b < n && bin(scores[q * stride + b]) >= cut;
        const uint32_t mask = __ballot_sync(0xffffffffu, keep);
        if (!lane) work[q].bits[b / 32] = mask;
    }
}

// Reuse wide radix scan storage. Overflow returns uniformly before any map write;
// the caller then runs its existing dense weighted selector on original data.
__device__ __forceinline__ int compact(const Workspace& row, int* map, int* sums) {
    const int t = threadIdx.x, warp = t / 32, lane = t & 31;
    uint32_t bits[3];
    int count = 0;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        bits[i] = row.bits[3 * t + i];
        count += __popc(bits[i]);
    }
    const int inc = topk_scan32(count, lane);
    if (lane == 31) sums[warp] = inc;
    __syncthreads();
    if (!warp) sums[lane] = topk_scan32(sums[lane], lane);
    __syncthreads();
    const int total = sums[31];
    int pos = (warp ? sums[warp - 1] : 0) + inc - count;
    __syncthreads();
    if (total > Limit) return total;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        for (uint32_t m = bits[i]; m; m &= m - 1)
            map[pos++] = (3 * t + i) * 32 + __ffs(m) - 1;
    }
    __syncthreads();
    return total;
}
} // namespace long_topk
