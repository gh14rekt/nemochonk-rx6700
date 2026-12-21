#pragma once

// Included inside nemo::gdp_detail. Only input projections share x; the
// output projection must wait for recurrence and gate normalization.
const bool fuse_projection = planes && std::getenv("NEMO_GDP_FUSE");
constexpr int projection_rows = channels + heads + steps * heads + nv;

// Eight rows per block for both paths, including decay (24) and beta (72).
// Four waves of two rows normally, two waves of four rows in fast mode 2.
static_assert(nq % 8 == 0 && nk % 8 == 0 && (steps * nv) % 8 == 0 &&
              heads % 8 == 0 && (steps * heads) % 8 == 0 && nv % 8 == 0);

// Pad the two short matrices so a 16-row CTA never straddles matrices.
constexpr int decay_span = ((heads + 15) / 16) * 16;
constexpr int beta_span = ((steps * heads + 15) / 16) * 16;
constexpr int integer_rows = channels + decay_span + beta_span + nv;
static_assert(nq % 32 == 0 && nk % 32 == 0 && (steps * nv) % 32 == 0 && nv % 32 == 0);

template<int Rows, bool Integer = false>
__global__ void project(const void* wq, const void* wk, const void* wv,
                        const void* wd, const void* wb, const void* wg,
                        const plane_detail::Inputs* __restrict__ x,
                        float* qkv, float* decay, float* beta, float* gate) {
    using namespace plane_detail;
    static_assert(Rows == 2 || Rows == 4);
    constexpr int decay_rows = Integer ? decay_span : heads;
    constexpr int beta_rows = Integer ? beta_span : steps * heads;
    int base = blockIdx.x * (Integer ? q8i::fused_rows : 8);
    const void* w;
    float* y;
    int count;
    if (base < nq) {
        w = wq; y = qkv; count = nq;
    } else if (base < nq + nk) {
        w = wk; y = qkv + nq; count = nk; base -= nq;
    } else if (base < channels) {
        w = wv; y = qkv + nq + nk; count = steps * nv; base -= nq + nk;
    } else if (base < channels + decay_rows) {
        w = wd; y = decay; count = heads; base -= channels;
    } else if (base < channels + decay_rows + beta_rows) {
        w = wb; y = beta; count = steps * heads; base -= channels + decay_rows;
    } else {
        w = wg; y = gate; count = nv; base -= channels + decay_rows + beta_rows;
    }

    if constexpr (Integer) {
        q8i::fused(w, x, y, count, base);
        return;
    }
    // Each matrix has its own scale tail; base is now matrix-relative.
    constexpr int n = width / 8;
    const auto* q = static_cast<const Pair*>(w);
    const auto* d = scale_tail(q, count, n);
    if constexpr (Rows == 4) {
        stream_four_rows<n>(q, d, x, y, base);
    } else {
        const int row = base + (threadIdx.x / 64) * Rows;
        project_rows(q, d, x, y, n, row);
    }
}
