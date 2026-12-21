#pragma once

#include "strata/kernels/qwen4_w4a4_expert.hpp"
#include <bit>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::kernels::coeff16 {

// Explicit default-off Phase target: identical code planes, then one little-endian uint32
// per group32 (binary16 a in bits 0..15, binary16 b in bits 16..31).
inline constexpr char kMath[] = "qwen4-expert-affine-w4a4-phase-coeff16-rne-v1";
inline constexpr size_t kGuBytes = kQwen4W4A4GuCodeBytes + 1024 * 64 * 4;
inline constexpr size_t kDownBytes = kQwen4W4A4DownCodeBytes + 2048 * 16 * 4;
inline constexpr size_t kExpertBytes = kGuBytes + kDownBytes;
static_assert(kExpertBytes == 1966080 && kQwen4W4A4ExpertBytes - kExpertBytes == 393216);
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4 &&
              std::numeric_limits<float>::is_iec559);

constexpr uint32_t shift_rne(uint32_t x, unsigned shift) noexcept {
    const uint32_t ties = 1u << (shift - 1);
    const uint32_t q = x >> shift;
    const uint32_t rem = x & ((ties << 1) - 1);
    return q + (rem > ties || (rem == ties && (q & 1u)));
}

// Reject nonfinite input and overflow after rounding; never clamp or emit Inf.
// Works independently of the host rounding mode and preserves signed zero.
constexpr bool finite_half(float x, uint16_t& dst) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    const uint16_t sign = uint16_t((bits >> 16) & 0x8000u);
    const int exponent = int((bits >> 23) & 255u) - 127;
    const uint32_t frac = bits & 0x7fffffu;
    if (exponent > 15) return false;
    uint32_t magnitude = 0;
    if (exponent >= -14) {
        magnitude = uint32_t(exponent + 15) * 1024u + shift_rne(frac, 13);
        if (magnitude >= 0x7c00u) return false;
    } else if (exponent >= -25) {
        magnitude = shift_rne(0x800000u | frac, unsigned(-exponent - 1));
    }
    dst = sign | uint16_t(magnitude);
    return true;
}

constexpr bool pair(float a, float b, uint32_t& dst) noexcept {
    uint16_t low = 0, high = 0;
    if (!finite_half(a, low) || !finite_half(b, high)) return false;
    dst = uint32_t(low) | (uint32_t(high) << 16);
    return true;
}

// Transcode only the already derived Phase a/b planes. On error there is no
// candidate expert to publish: dst is untouched, even for the last group.
inline bool pack(const void* phase, size_t bytes, std::vector<uint8_t>& dst) {
    if (!phase || bytes != kQwen4W4A4ExpertBytes) return false;
    const auto* src = static_cast<const uint8_t*>(phase);
    std::vector<uint8_t> next(kExpertBytes);
    const auto matrix = [](const uint8_t* src, uint8_t* out, size_t code, size_t groups) {
        std::memcpy(out, src, code);
        for (size_t g = 0; g < groups; ++g) {
            float a,b;
            std::memcpy(&a, src + code + 4*g, 4);
            std::memcpy(&b, src + code + 4*(groups + g), 4);
            uint32_t p;
            if (!pair(a,b,p)) return false;
            std::memcpy(out + code + 4*g, &p, 4);
        }
        return true;
    };
    if (!matrix(src, next.data(), kQwen4W4A4GuCodeBytes, 1024*64) ||
        !matrix(src+kQwen4W4A4GuBytes, next.data()+kGuBytes, kQwen4W4A4DownCodeBytes, 2048*16)) return false;
    dst.swap(next);
    return true;
}

// Both activation groupings and both width dataflows consume the same packed
// bank. Phase runtime selects G16 for decode and G32 for every prefill slice,
// including narrow tails. A4 preparation/SwiGLU remain the matching old entry.
bool gu_g16(const unsigned long long*,const int32_t*,const int32_t*,const int32_t*,
            int,int,const void*,int,Qwen4AffineGuOutput,void*);
bool down_g16(const unsigned long long*,const int32_t*,const int32_t*,const int32_t*,
              int,int,const void*,float*,int64_t,void*);
bool gu_g16_bulk4(const unsigned long long*,const int32_t*,const int32_t*,const int32_t*,
                  int,int,const void*,int,Qwen4AffineGuOutput,void*);
bool down_g16_bulk4(const unsigned long long*,const int32_t*,const int32_t*,const int32_t*,
                    int,int,const void*,float*,int64_t,void*);
bool gu_g32(const unsigned long long*,const int32_t*,const int32_t*,const int32_t*,
            int,int,const void*,int,Qwen4AffineGuOutput,void*);
bool down_g32(const unsigned long long*,const int32_t*,const int32_t*,const int32_t*,
              int,int,const void*,float*,int64_t,void*);
bool gu_g32_bulk4(const unsigned long long*,const int32_t*,const int32_t*,const int32_t*,
                  int,int,const void*,int,Qwen4AffineGuOutput,void*);
bool down_g32_bulk4(const unsigned long long*,const int32_t*,const int32_t*,const int32_t*,
                    int,int,const void*,float*,int64_t,void*);

} // namespace strata::kernels::coeff16
