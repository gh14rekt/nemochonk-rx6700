#pragma once
// CPU/source feasibility helper, deliberately not included by the runtime.
// See BF16_HPA_EXACT.md for the sufficient conditions and their proof.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace q4_bf16_hpa_exact {
inline uint32_t word(float x) {
    uint32_t v;
    std::memcpy(&v, &x, sizeof v);
    return v;
}
inline float value(uint32_t x) {
    float v;
    std::memcpy(&v, &x, sizeof v);
    return v;
}
inline float bf16_value(uint16_t x) { return value(uint32_t(x) << 16); }

struct Range {
    int minimum = 128, maximum = -127;
    uint64_t normals = 0, zeros = 0, subnormals = 0, nonfinite = 0;
    void observe(uint16_t x) {
        const int exponent = (x >> 7) & 255;
        if (exponent == 0) {
            if (x & 127) ++subnormals;
            else ++zeros;
        } else if (exponent == 255) {
            ++nonfinite;
        } else {
            minimum = std::min(minimum, exponent - 127);
            maximum = std::max(maximum, exponent - 127);
            ++normals;
        }
    }
};
inline unsigned ceil_log2(unsigned x) {
    unsigned result = 0;
    for (unsigned y = x - 1; y; y >>= 1) ++result;
    return result;
}
struct Admission {
    bool accepted = false;
    const char* reason = "uninitialized";
    int weight_shift = 0, input_shift = 0;
    int quantum_exponent = 0, magnitude_bound_exponent = 0;
};
inline int shift_near_zero(int lo, int hi) {
    return std::max(lo, std::min(0, hi));
}
inline Admission admit(const Range& w, const Range& x, unsigned k) {
    Admission a;
    if (k == 0 || k > 8192) { a.reason = "K outside proof"; return a; }
    if (w.nonfinite || x.nonfinite) { a.reason = "nonfinite input"; return a; }
    if (w.subnormals || x.subnormals) { a.reason = "BF16 subnormal input"; return a; }
    // Empty/all-zero slabs conservatively retain the existing kernel.
    if (!w.normals || !x.normals) { a.reason = "no nonzero normal values"; return a; }
    const int wlo = -14 - w.minimum, whi = 15 - w.maximum;
    const int xlo = -14 - x.minimum, xhi = 15 - x.maximum;
    if (wlo > whi || xlo > xhi) { a.reason = "FP16 normal interval empty"; return a; }
    a.weight_shift = shift_near_zero(wlo, whi);
    a.input_shift = shift_near_zero(xlo, xhi);
    a.quantum_exponent = w.minimum + x.minimum - 14;
    a.magnitude_bound_exponent = w.maximum + x.maximum + int(ceil_log2(k)) + 3;
    if (a.quantum_exponent < -126) { a.reason = "original partial underflow unproved"; return a; }
    if (a.magnitude_bound_exponent > 127) { a.reason = "original partial overflow unproved"; return a; }
    const int s = a.weight_shift + a.input_shift;
    if (a.quantum_exponent + s < -126 || a.magnitude_bound_exponent + s > 127)
        throw std::logic_error("normal FP16 scaled-fold bound");
    a.accepted = true;
    a.reason = "normal-only exact scaling admitted";
    return a;
}

// Exact bit construction; never performs FP16 rounding, clipping, or FTZ.
inline uint16_t scaled_half(uint16_t b, int shift) {
    if ((b & 0x7fff) == 0) return b; // Preserve either zero sign.
    const int be = (b >> 7) & 255;
    const int he = be + shift - 112;
    if (be == 0 || be == 255 || he < 1 || he > 30)
        throw std::domain_error("scaled_half requires admitted normal BF16");
    return uint16_t((b & 0x8000) | (he << 10) | ((b & 127) << 3));
}
inline float normal_half_value(uint16_t h) {
    if ((h & 0x7fff) == 0) return value(uint32_t(h & 0x8000) << 16);
    const int e = (h >> 10) & 31;
    if (e == 0 || e == 31) throw std::domain_error("half must be normal or zero");
    return value((uint32_t(h & 0x8000) << 16) | (uint32_t(e + 112) << 23) |
                 (uint32_t(h & 1023) << 13));
}

// Exact inverse scale on a proved-normal FP32 accumulator. Avoids an FP32
// multiplier that might itself underflow/overflow for an extreme shift.
inline float restore(float scaled_accumulator, int product_shift) {
    uint32_t b = word(scaled_accumulator);
    if ((b & 0x7fffffff) == 0) return scaled_accumulator;
    const int be = (b >> 23) & 255;
    const int e = be - product_shift;
    if (be == 0 || be == 255 || e < 1 || e > 254)
        throw std::domain_error("restore requires proved-normal partials");
    return value((b & 0x807fffff) | (uint32_t(e) << 23));
}
} // namespace q4_bf16_hpa_exact
