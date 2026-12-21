// Host-only admission for the measured counted-prefill cooperative radix arm.
#pragma once

#include <cstdint>
#include <cstring>

namespace strata::kernels::qsa_topk_prefill {

struct Config {
    bool requested = false;
    const char* error = nullptr;
};

inline Config parse(const char* value) {
    if (!value || std::strcmp(value, "0") == 0) return {};
    if (std::strcmp(value, "1") == 0) return {true, nullptr};
    return {false, "STRATA_QSA_TOPK_PREFILL_COOP expects 0 or 1"};
}

// Do not override an explicitly selected legacy/reference top-k policy.
inline bool compatible_controls(const char* old, const char* reg_min) {
    return old == nullptr && (reg_min == nullptr || std::strcmp(reg_min, "7168") == 0);
}

struct Request {
    bool requested = false, ordinary_prefill = false;
    int64_t queries = 0, active_blocks = 0, max_blocks = 0, capacity = 0;
    int64_t idx_heads = 0, idx_dim = 0, idx_block = 0, idx_top_k = 0;
};

// All of these checks precede device discovery. Active blocks is the caller's
// counted upper bound on every device step's n_bid+1, never a graph capacity.
inline bool host_admitted(const Request& r) {
    return r.requested && r.ordinary_prefill && r.queries >= 1 && r.queries <= 256 &&
        r.active_blocks >= 7168 && r.active_blocks <= 16385 &&
        r.max_blocks == 87502 && r.capacity == 2051 &&
        r.idx_heads == 4 && r.idx_dim == 128 && r.idx_block == 4 && r.idx_top_k == 2048;
}

struct Enqueues {
    int64_t batches = 0, queries = 0, cooperative_batches = 0, cooperative_queries = 0;
    int64_t active_min = 0, active_max = 0;
    void add(int64_t n, int64_t active, bool cooperative) {
        if (!batches || active < active_min) active_min = active;
        if (active > active_max) active_max = active;
        ++batches; queries += n;
        if (cooperative) { ++cooperative_batches; cooperative_queries += n; }
    }
};

} // namespace strata::kernels::qsa_topk_prefill
