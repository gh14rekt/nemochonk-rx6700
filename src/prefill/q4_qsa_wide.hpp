// Narrow owned Qwen4 phase-arena suffix admission. No allocation or device API.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace strata::prefill::q4_qsa_wide {
constexpr uint64_t kStockFloats = 4361216, kPerQueryFloats = 43296;
constexpr uint64_t kRegionBytes = 623830016, kScratchOffset = 452461056;
constexpr size_t kPrefixCount = 10, kOutsideCount = 20;

struct Config { bool requested = false; const char* error = nullptr; };
inline Config parse_config(const char* value, const char* capture) {
    if (!value || std::strcmp(value,"0") == 0) return {};
    if (std::strcmp(value,"1") != 0) return {false,"STRATA_Q4_QSA_WIDE4 expects 0 or 1"};
    if (capture && *capture && std::strcmp(capture,"0") != 0)
        return {false,"STRATA_Q4_QSA_WIDE4=1 cannot be combined with STRATA_Q4_QSA_CAPTURE_DIR (stock-only fixture v1)"};
    return {true,nullptr};
}
inline const Config& config() {
    static const Config c = parse_config(std::getenv("STRATA_Q4_QSA_WIDE4"),std::getenv("STRATA_Q4_QSA_CAPTURE_DIR"));
    return c;
}
struct Span { const void* data = nullptr; uint64_t bytes = 0; };
struct Request {
    int64_t tokens = 0, allocation_tokens = 0;
    bool ordinary_scope = false, region_owned = false;
    const void* region = nullptr;
    uint64_t region_bytes = 0;
    const float* scratch = nullptr;
    uint64_t stock_floats = 0;
    // In exact Prefill::carve order. These remain live through output projection.
    std::array<const void*,kPrefixCount> prefix{};
    // Steps, residual/output, persistent pools/indexer and HC live elsewhere.
    std::array<Span,kOutsideCount> outside{};
};
struct Decision {
    bool admitted = false;
    const char* reason = "disabled";
    uint64_t scratch_floats = 0, scratch_offset = 0, available_bytes = 0;
    int64_t target_queries = 0;
};
inline bool extent(const void* p, uint64_t bytes, uintptr_t& begin, uintptr_t& end) {
    begin = reinterpret_cast<uintptr_t>(p);
    if (!p || !bytes || bytes > std::numeric_limits<uintptr_t>::max()-begin) return false;
    end = begin+uintptr_t(bytes);
    return true;
}
inline Decision decide(const Request& r) {
    Decision d; d.scratch_floats = r.stock_floats;
    const auto reject = [&](const char* why) { d.reason = why; return d; };
    if (!r.ordinary_scope) return reject("scope");
    if (!r.region_owned) return reject("ownership");
    if (r.tokens != 2560 && r.tokens != 4096) return reject("tokens");
    if (r.allocation_tokens != 4096) return reject("allocation");
    if (r.stock_floats != kStockFloats) return reject("stock_budget");
    uintptr_t base = 0, end = 0;
    if (r.region_bytes != kRegionBytes || !extent(r.region,r.region_bytes,base,end) || (base&255))
        return reject("region");
    const uintptr_t scratch = reinterpret_cast<uintptr_t>(r.scratch);
    if (!r.scratch || (scratch&255) || scratch < base || scratch >= end || scratch-base != kScratchOffset)
        return reject("scratch");
    // Payload sizes use the actual carve capacity, never logical chunk T.
    constexpr uint64_t bytes[kPrefixCount] = {
        4096ull*512*4, 4096ull*512*4, 4096ull*8192*4, 4096ull*4096*4,
        4096ull*128*4, 4096ull*512*4, 4096ull*4096*4, 4096ull*4096*2,
        4096ull*2051*4, 256ull*87502*4
    };
    uint64_t offset = 0;
    for (size_t i = 0; i < kPrefixCount; ++i) {
        const uintptr_t p = reinterpret_cast<uintptr_t>(r.prefix[i]);
        if (p != base+offset || p > scratch || bytes[i]+256 > scratch-p) return reject("live_prefix");
        offset += (bytes[i]+256+255)&~uint64_t(255);
    }
    if (offset != kScratchOffset) return reject("layout");
    for (const Span& live : r.outside) {
        uintptr_t lo = 0, hi = 0;
        if (!extent(live.data,live.bytes,lo,hi) || (lo < end && base < hi)) return reject("outside_alias");
    }
    d.scratch_offset = scratch-base;
    // Keep the final 256 bytes guarded; expose only the measured budget.
    d.available_bytes = r.region_bytes-d.scratch_offset-256;
    d.target_queries = r.tokens == 4096 ? 400 : 396;
    const uint64_t wide = uint64_t(d.target_queries)*kPerQueryFloats;
    if (wide*4 > d.available_bytes) return reject("tail");
    d.scratch_floats = wide; d.admitted = true; d.reason = "wide4";
    return d;
}
} // namespace strata::prefill::q4_qsa_wide
