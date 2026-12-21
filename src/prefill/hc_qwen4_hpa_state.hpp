#pragma once
// Host-only, owner-local metadata. Original BF16 tensors retain their ownership.
// prepare() reads every weight word once; run-time calls never read back or allocate.
#include "hc_qwen4_hpa_meta.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace strata::prefill::qwen4_hpa {
constexpr size_t kMatrixWords = 256u * 8192u;
constexpr size_t kMatrixBytes = kMatrixWords * sizeof(uint16_t);
constexpr size_t kSlabWords = 64u * 8192u;
constexpr unsigned kMaxMatrices = 80;
struct Config { bool requested = false; const char* error = nullptr; };
inline Config parse(const char* value) {
    if (!value || !std::strcmp(value, "0")) return {};
    if (!std::strcmp(value, "1")) return {true, nullptr};
    return {false, "STRATA_Q4_HC_HPA_WEIGHTS expects exactly 0 or 1"};
}
inline const Config& config() {
    static const Config value = parse(std::getenv("STRATA_Q4_HC_HPA_WEIGHTS"));
    return value;
}
struct Binding {
    const uint16_t* data = nullptr;
    uint64_t bytes = 0;
    int64_t n = 0, k = 0;
    int layer = -1, half = -1;
    bool bf16 = false, resident = false, alternate = false;
};
inline bool eligible(const Binding& b) {
    const uintptr_t p = reinterpret_cast<uintptr_t>(b.data);
    return p && !(p & 3) && b.bytes >= kMatrixBytes && kMatrixBytes <= UINTPTR_MAX - p &&
           b.n == 256 && b.k == 8192 && b.layer >= 0 && b.layer < 40 &&
           b.half >= 0 && b.half < 2 && b.bf16 && b.resident && !b.alternate;
}
inline bool identical(const Binding& a, const Binding& b) {
    return a.data == b.data && a.bytes == b.bytes && a.n == b.n && a.k == b.k &&
           a.layer == b.layer && a.half == b.half && a.bf16 == b.bf16 &&
           a.resident == b.resident && a.alternate == b.alternate;
}
inline Metadata scan(const uint16_t* words) {
    Metadata result{};
    for (unsigned slab = 0; slab < 4; ++slab) {
        result.slabs[slab] = empty_slab();
        for (size_t i = 0; i < kSlabWords; ++i) observe(result.slabs[slab], words[slab * kSlabWords + i]);
    }
    return result;
}
inline unsigned admitted_slabs(const Metadata& m) {
    unsigned n = 0;
    for (const auto& slab : m.slabs) n += admitted(slab);
    return n;
}
struct Entry { Binding binding; Metadata metadata{}; };
struct State {
    // Fixed host capacity prevents allocation after the first transfer is enqueued.
    std::array<Entry, kMaxMatrices> entries{};
    bool prepared = false, active = false;
    int owner = -1, begin = 0, end = 0;
    void* stream = nullptr;
    unsigned count = 0, accepted_slabs = 0;
    uint64_t readback_bytes = 0;
    const char* reason = "unprepared";

    // Reader must complete each D2H copy before returning, including failure.
    // false is a hard preparation error, never an optional resource refusal.
    // Allocator is injectable only to exercise failure-before-enqueue on CPU.
    template<class Reader, class Allocate>
    bool prepare(Config cfg, bool compatible, int device, void* compute, int lb, int le,
                 const Binding* weights, unsigned n, Reader&& read, Allocate&& allocate, std::string& err) {
        if (prepared) { err = "Qwen4 HPA metadata cannot be prepared twice"; return false; }
        prepared = true;
        if (cfg.error) { err = cfg.error; reason = "invalid-config"; return false; }
        if (!cfg.requested) { reason = "disabled"; return true; }
        if (!compatible) { reason = "incompatible"; return true; }
        if (device < 0 || device >= 64 || !compute || lb < 0 || le <= lb || le > 40 ||
            !weights || n != unsigned(le - lb) * 2 || n > kMaxMatrices) {
            reason = "owner-layout"; return true;
        }
        for (unsigned i = 0; i < n; ++i) {
            if (!eligible(weights[i]) || weights[i].layer != lb + int(i / 2) || weights[i].half != int(i % 2)) {
                reason = "weight-layout"; return true;
            }
        }
        std::vector<uint16_t> buffer;
        try { allocate(buffer, kMatrixWords); }
        catch (const std::bad_alloc&) { reason = "host-allocation"; return true; }
        if (buffer.size() != kMatrixWords) { err = "Qwen4 HPA invalid readback allocation"; reason = "allocator-error"; return false; }
        owner = device; stream = compute; begin = lb; end = le;
        for (unsigned i = 0; i < n; ++i) {
            if (!read(weights[i].data, buffer.data(), kMatrixBytes, err)) {
                if (err.empty()) err = "Qwen4 HPA weight readback failed";
                reason = "device-error";
                return false;
            }
            readback_bytes += kMatrixBytes;
            entries[i] = {weights[i], scan(buffer.data())};
            accepted_slabs += admitted_slabs(entries[i].metadata);
        }
        count = n;
        active = accepted_slabs != 0;
        reason = active ? "active" : "weight-range";
        return true;
    }
    template<class Reader>
    bool prepare(Config cfg, bool compatible, int device, void* compute, int lb, int le,
                 const Binding* weights, unsigned n, Reader&& read, std::string& err) {
        return prepare(cfg, compatible, device, compute, lb, le, weights, n,
                       std::forward<Reader>(read), [](auto& b, size_t size) { b.resize(size); }, err);
    }
    const Metadata* lookup(const Binding& b, int64_t t, int device, void* compute) const {
        if (!active || (t != 2560 && t != 4096) || device != owner || compute != stream ||
            b.layer < begin || b.layer >= end || b.half < 0 || b.half >= 2 || !eligible(b)) return nullptr;
        const unsigned index = unsigned(b.layer - begin) * 2 + unsigned(b.half);
        if (index >= count || !identical(b, entries[index].binding) || !admitted_slabs(entries[index].metadata)) return nullptr;
        return &entries[index].metadata;
    }
};
} // namespace strata::prefill::qwen4_hpa
