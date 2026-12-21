// Included in the benchmark build only. Ordinary head/selector kernels are unchanged.
static_assert(kInspectRank == kRank && kInspectTop == 64);

struct FrozenPrefix {
    int count = 0;
    int32_t tokens[2]{};
};

__global__ void refinement_embed(Matrix emb, int anchor, int mask, FrozenPrefix prefix, float* out) {
    const int c = blockIdx.x * 256 + threadIdx.x, row = blockIdx.y;
    const int token = row == 0 ? anchor : row <= prefix.count ? prefix.tokens[row - 1] : mask;
    if (c < kWidth) out[row * kWidth + c] = row_value(emb, emb.data + size_t(token) * emb.stride, c);
}

__global__ void refinement_edges(const DeviceResult* raw, const float* projected, Matrix pred, Matrix succ,
                                 FrozenPrefix prefix, float* edges) {
    __shared__ float ps[kTop][kRank + 1], ss[kTop][kRank + 1];
    const int s = blockIdx.x + prefix.count, tid = threadIdx.x;
    const bool first = s == prefix.count;
    const int pred_rows = first ? 1 : kTop;
    for (int i = tid; i < kTop * kRank; i += 256) {
        const int j = i / kRank, c = i % kRank;
        if (j < pred_rows) {
            const int previous = first ? prefix.tokens[prefix.count - 1] : raw->ids[(s - 1) * kTop + j];
            ps[j][c] = code_at(pred, previous, c) * projected[s * kRank + c];
        }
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

__global__ void refinement_walk(DeviceResult* out, const float* edges, int steps, FrozenPrefix prefix) {
    for (int s = 0; s < prefix.count; ++s) {
        out->tokens[s] = prefix.tokens[s];
        out->prob[s] = 1.f;
    }
    int previous = 0;
    for (int s = prefix.count; s < steps; ++s) {
        const float* row = edges + (s * kTop + previous) * kTop;
        int best = 0;
        for (int b = 1; b < kTop; ++b) if (row[b] > row[best]) best = b;
        out->tokens[s] = out->ids[s * kTop + best];
        out->prob[s] = 1.f;
        previous = best;
    }
}

struct DeviceInspection {
    int32_t truth[kBlock];
    int32_t gold_rank[kSteps], nonfinite[kSteps];
    int32_t ids[kSteps * kInspectTop];
    float unary[kSteps * kInspectTop];
};

__global__ void inspection_top_parts(const float* logits, Candidate* out) {
    const int lane = threadIdx.x, first = blockIdx.x * kSpan;
    logits += size_t(blockIdx.y) * kVocab;
    out += (blockIdx.y * kTopParts + blockIdx.x) * kInspectTop;
    constexpr int slots = (kSpan + 63) / 64;
    Candidate items[slots];
#pragma unroll
    for (int j = 0; j < slots; ++j) {
        const int i = lane + j * 64;
        const float v = i < kSpan && first + i < kVocab ? logits[first + i] : -INFINITY;
        items[j] = i < kSpan && first + i < kVocab ? Candidate{isnan(v) ? -INFINITY : v, first + i} : kInvalid;
    }
    for (int rank = 0; rank < kInspectTop; ++rank) {
        Candidate local = kInvalid;
        int at = 0;
#pragma unroll
        for (int j = 0; j < slots; ++j) if (better(items[j], local)) { local = items[j]; at = j; }
        const auto best = wave_best(local);
        if (local.id == best.id) items[at] = kInvalid;
        if (lane == 0) out[rank] = best;
    }
}

__global__ void inspection_top_merge(const Candidate* part, DeviceInspection* out) {
    __shared__ Candidate waves[4];
    const int t = threadIdx.x, row = blockIdx.x;
    const Candidate* l = part + (row * kTopParts + 2 * t) * kInspectTop;
    int left = 0, right = 0;
    for (int rank = 0; rank < kInspectTop; ++rank) {
        const auto a = left < kInspectTop ? l[left] : kInvalid;
        const auto b = right < kInspectTop ? l[kInspectTop + right] : kInvalid;
        const bool use_left = better(a, b);
        const auto mine = use_left ? a : b;
        auto best = wave_best(mine);
        if (t % 64 == 0) waves[t / 64] = best;
        __syncthreads();
        best = waves[0];
        for (int j = 1; j < 4; ++j) if (better(waves[j], best)) best = waves[j];
        __syncthreads();
        if (mine.id == best.id && best.id != INT32_MAX) (use_left ? left : right)++;
        if (t == 0) { out->ids[row * kInspectTop + rank] = best.id; out->unary[row * kInspectTop + rank] = best.logit; }
    }
}

__global__ void inspection_gold_rank(const float* logits, DeviceInspection* out) {
    __shared__ int counts[256], invalid[256];
    const int t = threadIdx.x, row = blockIdx.x;
    const int gold = out->truth[row + 1];
    logits += size_t(row) * kVocab;
    const Candidate target{logits[gold], gold};
    int count = 0, bad = 0;
    for (int id = t; id < kVocab; id += 256) {
        const float score = logits[id];
        count += better({score, id}, target);
        bad += !isfinite(score);
    }
    counts[t] = count;
    invalid[t] = bad;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (t < stride) { counts[t] += counts[t + stride]; invalid[t] += invalid[t + stride]; }
        __syncthreads();
    }
    if (t == 0) { out->gold_rank[row] = 1 + counts[0]; out->nonfinite[row] = invalid[0]; }
}
