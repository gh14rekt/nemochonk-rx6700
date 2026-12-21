// CPU-only admission/addressing and launch plan; shared by runtime and host tests.
#pragma once
#include "strata/prefill/moe_mmq_bucket.hpp"
#include <algorithm>
#include <limits>

namespace strata::prefill::mmq::detail {
constexpr int qwen4_bucket_widths[kQwen4BucketWidths] = {8,16,24,32,40,48,64,80,96,112,128};

inline size_t qwen4_bucket_matrix(int type, int rows, int cols) {
    if (type == 8) return size_t(rows) * size_t(cols / 32) * 34;
    const size_t block = type == 12 ? 144 : type == 13 ? 176 : type == 14 ? 210 : type == 23 ? 136 : 0;
    return size_t(rows) * size_t(cols / 256) * block;
}
inline size_t qwen4_bucket_q8(int64_t rows, int cols) {
    // The existing Q8_1 MMQ allocation includes its 128-block read guard.
    return (size_t(rows) * size_t(cols / 128) + 128) * 144;
}
inline bool qwen4_bucket_range(const void* p, size_t bytes, const void* base, size_t room, size_t align) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p), b = reinterpret_cast<uintptr_t>(base);
    return a && b && !(a % align) && room <= std::numeric_limits<uintptr_t>::max() - b &&
           a >= b && a - b <= room && bytes <= room - (a - b);
}

inline bool qwen4_bucket_admit(const Qwen4BucketRequest& r) {
    if (!r.native || !r.local_map_verified || r.exclusions || r.tokens < 32 || r.tokens > 4096 ||
        r.capacity_tokens < r.tokens || r.capacity_tokens > 4096 ||
        r.n_embd != 2048 || r.n_ff != 512 || r.n_expert != 256 || r.n_used != 8 || r.n_layers != 40 ||
        !((r.gu_type == 8 && r.down_type == 8) || (r.gu_type == 12 && r.down_type == 13) || (r.gu_type == 23 && r.down_type == 13) ||
          (r.gu_type == 13 && r.down_type == 14)) || r.tail_off) return false;
    const size_t gu_bytes = qwen4_bucket_matrix(r.gu_type, 1024, 2048);
    const size_t down_bytes = qwen4_bucket_matrix(r.down_type, 2048, 512);
    if (r.up_off != gu_bytes/2 || r.down_off != gu_bytes || r.blob_bytes != gu_bytes + down_bytes) return false;
    const int64_t rows = r.tokens * 8;
    if (!r.counts || !r.order || !r.offsets || !r.host_bounds || r.counts_count != 256 ||
        r.order_count == 0 || r.order_count > 256 || r.offsets_count < 257 ||
        r.bounds_count < r.order_count + 1 || r.host_bounds[0] != 0 ||
        r.host_bounds[r.order_count] != rows || r.offsets[256] != rows ||
        !r.bounds || !r.ids || (reinterpret_cast<uintptr_t>(r.bounds) & 3) ||
        (reinterpret_cast<uintptr_t>(r.ids) & 3) || r.ids_rows < rows) return false;
    bool seen[256] = {};
    int64_t total = 0;
    size_t active = 0;
    for (int e = 0; e < 256; ++e) {
        if (r.counts[e] < 0 || r.counts[e] > r.tokens || r.room[e] < r.blob_bytes ||
            !qwen4_bucket_range(r.weights[e], r.room[e], r.cache_begin, r.cache_bytes, 16)) return false;
        total += r.counts[e];
        active += r.counts[e] > 0;
    }
    if (total != rows || active != r.order_count) return false;
    for (size_t z = 0; z < r.order_count; ++z) {
        const int e = r.order[z];
        if (e < 0 || e >= 256 || seen[e] || r.counts[e] <= 0 ||
            r.host_bounds[z] != r.offsets[e] || r.host_bounds[z] < 0 ||
            r.host_bounds[z+1] > rows ||
            int64_t(r.host_bounds[z+1]) - r.host_bounds[z] != r.counts[e]) return false;
        seen[e] = true;
    }
    const void* ptr[5] = {r.xq, r.gu, r.h, r.hq, r.down};
    const size_t bytes[5] = {qwen4_bucket_q8(rows, 2048), size_t(rows)*1024*4,
        size_t(rows)*512*4, qwen4_bucket_q8(rows, 512), size_t(rows)*2048*4};
    for (int i = 0; i < 5; ++i) {
        if (!qwen4_bucket_range(ptr[i], bytes[i], r.region_begin, r.region_bytes, 16)) return false;
        const uintptr_t a = reinterpret_cast<uintptr_t>(ptr[i]);
        for (int j = 0; j < i; ++j) {
            const uintptr_t b = reinterpret_cast<uintptr_t>(ptr[j]);
            if (a < b + bytes[j] && b < a + bytes[i]) return false;
        }
    }
    return true;
}

inline Product qwen4_bucket_product(const Qwen4BucketRequest& r, bool down) {
    Product p;
    p.type = down ? r.down_type : r.gu_type;
    p.w_rows = down ? 2048 : 1024; p.w_cols = down ? 512 : 2048;
    p.n = (int)r.order_count; p.xq = down ? r.hq : r.xq;
    p.bounds = r.bounds; p.host_bounds = r.host_bounds; p.ids = r.ids;
    p.total_rows = r.tokens*8; p.dst = down ? r.down : r.gu; p.ld_dst = p.w_rows;
    p.qwen4_resident = true;
    return p;
}

// Exactly the measured kernel's compact column mapping. It is passed by value
// in kernarg; it neither persists on the device nor owns any of these pointers.
struct Qwen4BucketPlan {
    const void* weights[kQwen4BucketExperts] = {};
    int prefix[kQwen4BucketExperts + 1] = {};
    uint8_t expert[kQwen4BucketExperts] = {};
    int n = 0;
};
static_assert(sizeof(Qwen4BucketPlan) <= 3584, "leave room for all kernel arguments below 4 KiB");
struct Qwen4BucketSet {
    Qwen4BucketPlan plans[kQwen4BucketWidths];
    Qwen4BucketLaunch launch[kQwen4BucketWidths];
};

// select(type, requested_rows) returns the first-minimum J,
// I/threads/LDS, or j=0. Device-specific selection stays in the GPU translation
// unit. The admitted request and a zero-initialized set are prerequisites.
template<class Select>
bool qwen4_bucket_plan(const Qwen4BucketRequest& r, bool down, Select select, Qwen4BucketSet& set) {
    const int type = down ? r.down_type : r.gu_type;
    const int w_rows = down ? 2048 : 1024, w_cols = down ? 512 : 2048;
    for (size_t first = 0; first < r.order_count; first += kGatherGroupMax) {
        const size_t end = std::min(r.order_count, first + kGatherGroupMax);
        int max_rows = 0;
        for (size_t z = first; z < end; ++z) max_rows = std::max(max_rows, r.counts[r.order[z]]);
        // On gfx906 the Q8 J16 tile has half as many waves as J24 and
        // takes twice as long for the same group. Pad only the tile choice;
        // absolute bounds, CTA prefixes and K reductions use the true extents.
        const bool pad = type == 8 && max_rows > 8 && max_rows <= 16;
        const LaunchReceipt tile = select(type, pad ? 24 : max_rows);
        int wi = 0;
        while (wi < kQwen4BucketWidths && qwen4_bucket_widths[wi] != tile.j) ++wi;
        if ((type != 8 && tile.j > 64) || (type == 8 && (tile.i != 128 || tile.threads != (tile.j == 16 ? 256 : 512)))) return false;
        if (wi == kQwen4BucketWidths || (tile.i != 64 && tile.i != 128) ||
            (tile.threads != 256 && tile.threads != 512) || !tile.shared_bytes || w_rows % tile.i) return false;
        auto& p = set.plans[wi];
        auto& launch = set.launch[wi];
        if (p.n && (launch.tile.i != tile.i || launch.tile.threads != tile.threads ||
                    launch.tile.shared_bytes != tile.shared_bytes)) return false;
        launch.type = type; launch.w_rows = w_rows; launch.w_cols = w_cols;
        launch.tile.i = tile.i; launch.tile.j = tile.j; launch.tile.threads = tile.threads;
        launch.tile.shared_bytes = tile.shared_bytes; launch.tile.compact = true;
        launch.full_groups += end - first == kGatherGroupMax;
        launch.tail_groups += end - first < kGatherGroupMax;
        launch.experts += end - first;
        launch.tile.rectangular_ctas += uint64_t(w_rows / tile.i) * (end-first) * ((max_rows+tile.j-1)/tile.j);
        for (size_t z = first; z < end; ++z) {
            if (p.n >= kQwen4BucketExperts) return false;
            const int e = r.order[z], at = p.n++;
            p.expert[at] = static_cast<uint8_t>(z); // index into absolute active-order bounds
            p.weights[at] = reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(r.weights[e]) + (down ? r.down_off : 0));
            p.prefix[at+1] = p.prefix[at] + (r.counts[e] + tile.j-1)/tile.j;
        }
        launch.tile.ctas = uint64_t(w_rows/tile.i) * p.prefix[p.n];
        launch.tile.useful_ctas = launch.tile.ctas;
    }
    return true;
}
} // namespace strata::prefill::mmq::detail
