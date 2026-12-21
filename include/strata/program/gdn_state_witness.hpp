// Diagnostic-only canonical GDN state identities for the retained Qwen4 PP4 trunk.
// No CUDA dependency: the actual reader is also exercised with injected CPU copy failures.
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/core/swift_cycle.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

namespace strata::program::gdn_state_witness {

inline constexpr size_t kOwners = 4, kRows = 30, kWorkspaceBytes = 65536;
inline constexpr size_t kRecurrentBytes = 128 * 32 * 128 * sizeof(float);
inline constexpr size_t kConvBytes = 8192 * (4 - 1) * sizeof(float);
inline constexpr size_t kRowBytes = kRecurrentBytes + kConvBytes;
// Keep the legacy STATE_HASH seed, including its historical decimal spelling.
inline constexpr uint64_t kSeed = 1469598103934665603ull;

inline int policy(const char* value) {
    if (!value || std::strcmp(value, "0") == 0) return 0;
    return std::strcmp(value, "1") == 0 ? 1 : -1;
}

inline bool request_scope(bool serve, int64_t prompt_cache, const char* state,
                          const char* all_owners, bool loop, int64_t batch) {
    return serve && prompt_cache > 0 && policy(state) == 1 && policy(all_owners) == 1 && !loop && batch == 0;
}

inline bool geometry(const core::ModelGeometry& g) {
    return g.family == ModelFamily::Qwen4Exp && g.n_layers == 40 && g.n_mtp_layers == 0 &&
        g.n_embd == 2048 && g.qsa_interval == 4 && g.hc == 4 && g.hc_lr == 256 &&
        g.ssm_state_size == 128 && g.ssm_k_heads == 16 && g.ssm_v_heads == 32 &&
        g.ssm_d_conv == 4 && g.ssm_conv_channels == 8192 && g.ssm_value_dim == 4096 &&
        g.n_head == 16 && g.n_head_kv == 2 && g.head_dim == 256 && g.n_rot == 64 &&
        g.idx_q_heads == 4 && g.idx_key_dim == 128 && g.idx_block == 4 && g.idx_top_k == 2048 &&
        g.n_expert == 256 && g.n_expert_used == 8 && g.n_ff == 512 && g.n_ff_shexp == 512;
}

struct Owner {
    int device = -1;
    int64_t lo = 0, hi = 0, gdn_ord0 = 0, gdn_alloc = 0, qsa_ord0 = 0, qsa_alloc = 0;
    int64_t extra_gdn = 0, extra_qsa = 0, max_cells = 0;
    const void* base = nullptr;
    size_t bytes = 0;
};

inline bool same_owner(const Owner& a, const Owner& b) {
    return a.device == b.device && a.lo == b.lo && a.hi == b.hi &&
        a.gdn_ord0 == b.gdn_ord0 && a.gdn_alloc == b.gdn_alloc &&
        a.qsa_ord0 == b.qsa_ord0 && a.qsa_alloc == b.qsa_alloc &&
        a.extra_gdn == b.extra_gdn && a.extra_qsa == b.extra_qsa &&
        a.max_cells == b.max_cells && a.base == b.base && a.bytes == b.bytes;
}

struct Row {
    int64_t layer = -1, ordinal = -1;
    size_t offset = 0;
};

struct OwnerPlan {
    Owner view;
    bool cyclic = false;
    size_t count = 0;
    std::array<Row, kRows> rows{};
};

struct Plan {
    std::array<OwnerPlan, kOwners> owners{};
};

inline bool fail(std::string& error, const char* reason) {
    error = std::string("canonical GDN state: ") + reason;
    return false;
}

// Price/index exactly the committed session carve. No physical address is logged.
// Output is committed only when every owner covers one disjoint part of the trunk.
inline bool make_plan(const core::ModelGeometry& g, const std::array<Owner, kOwners>& owners,
                      Plan& out, std::string& error, bool cyclic = false) {
    if (!geometry(g)) return fail(error, "unsupported geometry");
    Plan candidate;
    int64_t next_layer = 0, next_gdn = 0, next_qsa = 0;
    for (size_t i = 0; i < kOwners; ++i) {
        const auto& owner = owners[i];
        if (owner.device != static_cast<int>(i) || owner.lo != next_layer ||
            owner.lo < 0 || owner.hi <= owner.lo || owner.hi > g.n_layers ||
            owner.extra_gdn || owner.extra_qsa || owner.max_cells <= 0 ||
            owner.max_cells != owners[0].max_cells)
            return fail(error, "invalid physical-owner partition");
        auto& target = candidate.owners[i];
        target.view = owner;
        target.cyclic = cyclic;
        if (cyclic && owner.hi - owner.lo != 10) return fail(error, "invalid cyclic stage extent");
        const int64_t first_gdn = next_gdn, first_qsa = next_qsa;
        for (int64_t pos = owner.lo; pos < owner.hi; ++pos) {
            // File/log identity is canonical even when the arena ordinal is not.
            const int64_t layer = cyclic ? core::cycle::layer(owner.device, int(pos - owner.lo)) : pos;
            if (core::is_qsa_layer(g, layer)) {
                ++next_qsa;
            } else {
                if (next_gdn >= static_cast<int64_t>(kRows) || target.count >= kRows)
                    return fail(error, "GDN ordinal overflow");
                target.rows[target.count] = {layer, layer - layer / 4, target.count * kRowBytes};
                ++target.count;
                ++next_gdn;
            }
        }
        if (owner.gdn_ord0 != first_gdn || owner.gdn_alloc != next_gdn - first_gdn ||
            owner.qsa_ord0 != first_qsa || owner.qsa_alloc != std::max<int64_t>(1, next_qsa - first_qsa) ||
            owner.bytes != target.count * kRowBytes)
            return fail(error, "session carve or committed byte count differs");
        const uintptr_t address = reinterpret_cast<uintptr_t>(owner.base);
        if (owner.bytes && (!owner.base || address % alignof(float) != 0 ||
            owner.bytes > std::numeric_limits<uintptr_t>::max() - address))
            return fail(error, "invalid GDN source span");
        next_layer = owner.hi;
    }
    if (next_layer != g.n_layers || next_gdn != static_cast<int64_t>(kRows) || next_qsa != 10)
        return fail(error, "incomplete trunk coverage");
    out = candidate;
    error.clear();
    return true;
}

struct Hashes {
    size_t count = 0;
    std::array<uint64_t, kRows> rows{};
};

// The caller has synchronized this physical owner's device. The bounded copy
// callback is synchronous; a failed copy never publishes partial row hashes.
// Recurrence and convolution history are one contiguous payload, in native byte order.
template<class Copy>
bool read_owner(const OwnerPlan& plan, uint8_t* workspace, size_t workspace_bytes,
                Copy&& copy, Hashes& out, std::string& error) {
    if (!workspace || !workspace_bytes || workspace_bytes > kWorkspaceBytes || plan.count > kRows ||
        plan.view.gdn_alloc != static_cast<int64_t>(plan.count) || plan.view.gdn_ord0 < 0 ||
        plan.view.gdn_ord0 > static_cast<int64_t>(kRows - plan.count) ||
        plan.view.lo < 0 || plan.view.hi > 40 || plan.view.lo >= plan.view.hi ||
        plan.view.bytes != plan.count * kRowBytes)
        return fail(error, "invalid bounded read workspace or row count");
    const uintptr_t address = reinterpret_cast<uintptr_t>(plan.view.base);
    if (plan.view.bytes && (!plan.view.base || address % alignof(float) != 0 ||
        plan.view.bytes > std::numeric_limits<uintptr_t>::max() - address))
        return fail(error, "invalid GDN read span");
    Hashes candidate;
    for (size_t i = 0; i < plan.count; ++i) {
        const int64_t layer = plan.rows[i].layer;
        if (layer < 0 || layer >= 40) return fail(error, "invalid GDN layer");
        const bool owned = plan.cyclic ? core::cycle::owner(int(layer)) == plan.view.device
                                       : layer >= plan.view.lo && layer < plan.view.hi;
        const int64_t storage = plan.cyclic ? core::cycle::gidx(int(layer)) : plan.rows[i].ordinal;
        if (!owned || plan.rows[i].offset != i * kRowBytes || storage != plan.view.gdn_ord0 + static_cast<int64_t>(i) ||
            plan.rows[i].layer % 4 == 3 ||
            plan.rows[i].ordinal != plan.rows[i].layer - plan.rows[i].layer / 4)
            return fail(error, "invalid canonical row mapping");
        uint64_t hash = kSeed;
        for (size_t offset = 0; offset < kRowBytes;) {
            const size_t n = std::min(workspace_bytes, kRowBytes - offset);
            const auto* src = static_cast<const uint8_t*>(plan.view.base) + plan.rows[i].offset + offset;
            if (!copy(workspace, src, n)) return fail(error, "device read failed");
            for (size_t j = 0; j < n; ++j) { hash ^= workspace[j]; hash *= 1099511628211ull; }
            offset += n;
        }
        candidate.rows[i] = hash;
    }
    candidate.count = plan.count;
    out = candidate;
    error.clear();
    return true;
}

}  // namespace strata::program::gdn_state_witness
