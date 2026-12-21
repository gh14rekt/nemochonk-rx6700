#pragma once
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace strata::core::swift {
constexpr int shortlist_size = 98304;

// Headerless little-endian i32 on the supported x86_64 host. Strict order
// preserves the global ID tie break through both levels of top-k.
inline std::vector<int> read_shortlist(const char* path, int vocab) {
    static_assert(sizeof(int) == 4);
    std::vector<int> ids(shortlist_size);
    std::ifstream in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(ids.data()), ids.size() * sizeof(int)) ||
        in.peek() != std::char_traits<char>::eof() || in.bad())
        throw std::runtime_error("invalid HEAD4 shortlist length");
    int prev = -1;
    for (int id : ids) {
        if (id <= prev || id >= vocab) throw std::runtime_error("invalid HEAD4 shortlist ID/order");
        prev = id;
    }
    return ids;
}

// Secondary runtime identity check over the exact bytes installed on GPU3.
// The benchmark/deployment preflight separately pins SHA-256.
inline std::vector<int> load_shortlist(const char* path, int vocab) {
    auto ids = read_shortlist(path, vocab);
    uint64_t hash = 14695981039346656037ULL;
    const auto* raw = reinterpret_cast<const unsigned char*>(ids.data());
    for (size_t i = 0; i < ids.size() * sizeof(int); ++i)
        hash = (hash ^ raw[i]) * 1099511628211ULL;
    if (hash != 0x624cff47095dc118ULL) throw std::runtime_error("unexpected HEAD4 shortlist fingerprint");
    return ids;
}

// A drained early result still goes through SwiftEarly::valid_proposal for
// numerical rejection/retry. Structural errors are fatal on either path.
template<int Top, class Result>
void check_head4(const Result& r, int steps, const std::vector<uint8_t>& member, bool sparse, bool early) {
    for (int row = 0; row < steps; ++row) {
        bool found = false;
        for (int i = row * Top; i < (row + 1) * Top; ++i) {
            const int id = r.ids[i];
            if (unsigned(id) >= member.size() || (sparse && !member[id]))
                throw std::runtime_error("invalid HEAD4 proposal slot");
            if (!early && !std::isfinite(r.unary[i])) throw std::runtime_error("nonfinite HEAD4 score");
            found |= id == r.tokens[row];
        }
        if (!found) throw std::runtime_error("HEAD4 token outside selector row");
        if (!early && r.prob[row] != 1.f) throw std::runtime_error("invalid HEAD4 probability");
    }
}

struct HeadPolicy {
    int64_t miss = -1, last = -1;
    uint64_t compact = 0, full = 0, misses = 0;
    bool eligible = false, sparse = false;

    void reset(bool new_request, bool enable) {
        if (!new_request) return;  // tap gap: retain request eligibility and miss distance
        *this = {};
        eligible = enable;
    }

    // Only the pending anchor is observed. A drained early retry at the
    // same position is one logical ask. Distance counts committed rows.
    void choose(bool member, int64_t pos) {
        if (!eligible || pos == last) return;
        last = pos;
        if (!member) { miss = pos; ++misses; }
        sparse = miss < 0 || pos - miss >= 32;
        if (sparse) ++compact;
        else ++full;
    }
};
}  // namespace strata::core::swift
