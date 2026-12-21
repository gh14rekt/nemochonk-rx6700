#pragma once
// The weights-only subset of the independently checked BF16/HPA contract.
// No dynamic X scaling, partial rescaling, or floating-point conversion here.
#include <cstdint>
#include <type_traits>
#if defined(__HIPCC__)
#define STRATA_Q4_HPA_HD __host__ __device__
#else
#define STRATA_Q4_HPA_HD
#endif
namespace strata::prefill::qwen4_hpa {
struct Slab { int minimum, maximum; uint32_t flags; };
struct Metadata { Slab slabs[4]; };
static_assert(sizeof(Slab) == 12 && sizeof(Metadata) == 48);
static_assert(std::is_trivially_copyable<Metadata>::value && std::is_standard_layout<Metadata>::value);
STRATA_Q4_HPA_HD constexpr Slab empty_slab() { return {128, -127, 0}; }
STRATA_Q4_HPA_HD inline void observe(Slab& s, uint16_t word) {
    const unsigned e = (word >> 7) & 255;
    if (e == 0) { if (word & 127) s.flags |= 2; }
    else if (e == 255) s.flags |= 4;
    else {
        const int value = int(e) - 127;
        s.minimum = value < s.minimum ? value : s.minimum;
        s.maximum = value > s.maximum ? value : s.maximum;
        s.flags |= 1;
    }
}
STRATA_Q4_HPA_HD constexpr bool admitted(Slab s) {
    // Empty/all-zero slabs conservatively keep the original BF16 fold.
    return s.flags == 1 && s.minimum >= -14 && s.maximum <= 15 && s.minimum <= s.maximum;
}
STRATA_Q4_HPA_HD constexpr uint16_t exact_half(uint16_t word) {
    // Only called after full-slab admission. Signed zero is preserved.
    if ((word & 0x7fff) == 0) return word;
    return uint16_t((word & 0x8000) | ((((word >> 7) & 255) - 112) << 10) | ((word & 127) << 3));
}
STRATA_Q4_HPA_HD constexpr bool mode_admitted(uint32_t mode) { return (mode & 3u) == 0; }
STRATA_Q4_HPA_HD constexpr unsigned local_m(unsigned tid, unsigned i) {
    return 2 * (tid % 16) + i % 2 + 32 * (i / 2);
}
STRATA_Q4_HPA_HD constexpr unsigned local_n(unsigned tid, unsigned j) { return 2 * (tid / 16) + j; }
STRATA_Q4_HPA_HD constexpr bool x_first(unsigned i, unsigned j) { return j == 1 && i != 3; }
} // namespace strata::prefill::qwen4_hpa
#undef STRATA_Q4_HPA_HD
