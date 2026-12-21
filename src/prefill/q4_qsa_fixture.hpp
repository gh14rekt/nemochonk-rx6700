// Bounded, private Qwen4 INT8 PATTN replay format. Host-only; no device API.
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace strata::prefill::q4_qsa_diag {
constexpr uint64_t kMagic = 0x314e545441503451ull; // Q4PATTN1, little endian
constexpr uint64_t kPerQuery = 2*33*(8*64+2*64+2*8);
constexpr uint64_t kDefaultScratch = 32*(33*16*(256+2)+64);
struct Header {
    uint64_t magic = kMagic, version = 1, header_bytes = 216;
    uint64_t layer = 0, device = 0, source_tokens = 0, queries = 0, position = 0, capacity = 0;
    uint64_t logical_pages = 0, physical_pages = 0, max_blocks = 0, pooled_rows = 0;
    uint64_t source_scratch_floats = 0, available_scratch_floats = 0, region_bytes = 0, scratch_offset = 0, source_batch = 0;
    uint64_t payload_bytes = 0, payload_fnv64 = 0;
    uint64_t n_head = 16, n_kv_head = 2, head_dim = 256, page_size = 4, cap = 2051, step_count = 4;
    uint64_t allocation_tokens = 0; // current carve capacity, not the logical chunk's T
};
static_assert(sizeof(Header) == 216);
enum Section { Steps, PageTable, Query, Ids, KCodes, VCodes, KScales, VScales,
               IndexQuery, IndexPooled, IndexDead, Attention, Sections };
struct Layout {
    std::array<uint64_t,Sections> bytes{}, offset{};
    uint64_t total = 0;
};
inline uint64_t source_batch(uint64_t tokens, uint64_t scratch) {
    const uint64_t max_batch = scratch/kPerQuery;
    if (!tokens || !max_batch) return 0;
    const uint64_t nb = (tokens+max_batch-1)/max_batch;
    return (tokens+nb-1)/nb;
}
inline bool layout(const Header& h, Layout& l) {
    const uint16_t one = 1;
    if (*reinterpret_cast<const uint8_t*>(&one) != 1 || h.magic != kMagic || h.version != 1 ||
        h.header_bytes != sizeof(Header) || h.n_head != 16 || h.n_kv_head != 2 || h.head_dim != 256 ||
        h.page_size != 4 || h.cap != 2051 || h.step_count != 4 || h.layer >= 40 || h.layer%4 != 3 ||
        h.device >= 4 || h.source_tokens < 512 || h.source_tokens > 4096 ||
        h.allocation_tokens < h.source_tokens || h.allocation_tokens > 4096 || h.queries == 0 || h.queries > 400 ||
        h.queries > h.source_tokens || h.position > 65536 || h.queries > 65536-h.position ||
        h.capacity != 350000 || h.max_blocks != h.capacity/4+2 ||
        h.logical_pages != (h.position+h.queries+3)/4 || h.physical_pages == 0 ||
        h.physical_pages > (h.capacity+3)/4 || h.pooled_rows != (h.position+h.queries)/4+1 ||
        h.source_scratch_floats != kDefaultScratch || h.available_scratch_floats < h.source_scratch_floats ||
        h.available_scratch_floats > (1ull<<27) ||
        h.region_bytes > (2ull<<30) || (h.region_bytes & 255) || (h.scratch_offset & 255) ||
        h.scratch_offset > h.region_bytes || h.region_bytes-h.scratch_offset < 256 ||
        h.available_scratch_floats != (h.region_bytes-h.scratch_offset-256)/4 ||
        h.source_batch != source_batch(h.source_tokens,h.source_scratch_floats) ||
        h.queries != std::min(h.source_tokens,4*h.source_batch)) return false;
    const uint64_t rows = h.physical_pages*2*4;
    l.bytes = {h.queries*4*4, h.logical_pages*4, h.queries*16*256*4, h.queries*2051*4,
               rows*256, rows*256, rows*4*2, rows*4*2,
               h.queries*512*4, h.pooled_rows*128*4, 128*4, h.queries*16*256*4};
    l.total = 0;
    for (int i = 0; i < Sections; ++i) {l.offset[i] = l.total; l.total += l.bytes[i];}
    return l.total <= (512ull<<20) && (!h.payload_bytes || h.payload_bytes == l.total);
}
inline uint64_t hash(const void* data, size_t n) {
    uint64_t h = 14695981039346656037ull;
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {h ^= p[i]; h *= 1099511628211ull;}
    return h;
}
inline bool finite_words(const void* p, size_t bytes) {
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < bytes; i += 4) {
        uint32_t bits; std::memcpy(&bits,b+i,4);
        if ((bits & 0x7f800000u) == 0x7f800000u) return false;
    }
    return true;
}
inline bool content(const Header& h, const Layout& l, const uint8_t* p, size_t n) {
    if (!p || n != l.total || h.payload_bytes != n || hash(p,n) != h.payload_fnv64) return false;
    auto word = [&](Section s, uint64_t i) {
        int32_t v; std::memcpy(&v,p+l.offset[s]+i*4,4); return v;
    };
    for (uint64_t q = 0; q < h.queries; ++q) {
        const int64_t pos = int64_t(h.position+q), nkv = pos+1, width = std::min<int64_t>(nkv,2051);
        if (word(Steps,q*4) != pos || word(Steps,q*4+1) != nkv ||
            word(Steps,q*4+2) != nkv/4 || word(Steps,q*4+3) != width) return false;
        int32_t previous = -1;
        for (int64_t j = 0; j < width; ++j) {
            const int32_t cell = word(Ids,q*2051+j);
            if (cell <= previous || cell < 0 || cell >= nkv) return false;
            previous = cell;
        }
    }
    for (uint64_t page = 0; page < h.logical_pages; ++page) {
        const int32_t physical = word(PageTable,page);
        if (physical < 0 || uint64_t(physical) >= h.physical_pages) return false;
    }
    for (Section s : {Query,IndexQuery,IndexPooled,IndexDead,Attention})
        if (!finite_words(p+l.offset[s],size_t(l.bytes[s]))) return false;
    for (Section s : {KScales,VScales}) for (uint64_t i = 0; i < l.bytes[s]; i += 2) {
        uint16_t v; std::memcpy(&v,p+l.offset[s]+i,2);
        if ((v & 0x7c00u) == 0x7c00u) return false;
    }
    return true;
}
// A numerical span check only. The caller separately proves ownership and
// liveness before interpreting the returned tail as reusable scratch.
inline uint64_t tail_floats(const void* arena, uint64_t bytes, const void* scratch) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(arena), p = reinterpret_cast<uintptr_t>(scratch);
    if (!a || !p || (a & 255) || (p & 255) || bytes > std::numeric_limits<uintptr_t>::max()-a || p < a || p-a > bytes ||
        bytes-(p-a) < 256) return 0;
    return (bytes-(p-a)-256)/4; // retain the allocation's 256-byte guard
}
} // namespace strata::prefill::q4_qsa_diag
