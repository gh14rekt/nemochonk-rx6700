// CPU numerical discriminator only. No GPU or engine dependencies.
// g++ -std=c++17 -O2 -fno-fast-math -ffp-contract=off bf16_hpa_exact_cpu.cpp -o /tmp/bf16_hpa_exact_cpu
#include "bf16_hpa_exact.hpp"
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>
#if defined(__SSE__)
#include <xmmintrin.h>
#endif
namespace h = q4_bf16_hpa_exact;
static uint64_t half_checks = 0, restore_checks = 0, partial_checks = 0;
static unsigned accepted_vectors = 0, refused_vectors = 0, counterexamples = 0;
[[noreturn]] void fail(const char* why) { std::fprintf(stderr, "%s\n", why); std::exit(1); }
void require(bool x, const char* why) { if (!x) fail(why); }
uint16_t bf(int exponent, unsigned mantissa = 0, bool negative = false) {
    require(exponent >= -126 && exponent <= 127 && mantissa < 128, "BF16 constructor");
    return uint16_t((negative ? 0x8000 : 0) | ((exponent + 127) << 7) | mantissa);
}
h::Range range(const std::vector<uint16_t>& v) {
    h::Range r;
    for (auto b : v) r.observe(b);
    return r;
}
void conversions() {
    for (unsigned b = 0; b < 65536; ++b) {
        const int e = (b >> 7) & 255;
        if (e == 0 || e == 255) continue;
        for (int target = -14; target <= 15; ++target) {
            const int shift = target - (e - 127);
            const uint16_t packed = h::scaled_half(uint16_t(b), shift);
            const float original = h::bf16_value(uint16_t(b));
            const float scaled = h::normal_half_value(packed);
            require(h::word(scaled) == h::word(std::scalbn(original, shift)), "scaled BF16/FP16 bits");
            require(h::word(original) == h::word(std::scalbn(scaled, -shift)), "conversion round trip");
#if defined(__FLT16_MANT_DIG__)
            const _Float16 compiler_half = static_cast<_Float16>(std::scalbn(original, shift));
            uint16_t compiler_word;
            std::memcpy(&compiler_word, &compiler_half, sizeof compiler_word);
            require(packed == compiler_word, "integer/host FP16 conversion differ");
#endif
            ++half_checks;
        }
    }
    for (uint16_t z : {uint16_t(0), uint16_t(0x8000)}) {
        for (int shift = -141; shift <= 141; ++shift) {
            require(h::scaled_half(z, shift) == z, "conversion zero sign");
            require(h::word(h::restore(h::bf16_value(z), shift)) == (uint32_t(z) << 16), "restore zero sign");
            ++half_checks;
        }
    }
    for (unsigned e = 1; e < 255; ++e) {
        for (uint32_t frac : {0u, 1u, 0x123456u, 0x7fffffu}) {
            for (uint32_t sign : {0u, 0x80000000u}) {
                const float v = h::value(sign | (e << 23) | frac);
                for (int target = 1; target <= 254; ++target) {
                    const int s = int(e) - target;
                    require(h::word(h::restore(v, s)) == h::word(std::scalbn(v, -s)), "integer FP32 inverse scale");
                    ++restore_checks;
                }
            }
        }
    }
}
void fold(const std::vector<uint16_t>& w, const std::vector<uint16_t>& x, bool expected = true) {
    require(w.size() == x.size(), "shape mismatch");
    const unsigned k = unsigned(w.size());
    const auto admission = h::admit(range(w), range(x), k);
    require(admission.accepted == expected, "unexpected range admission");
    if (!admission.accepted) { ++refused_vectors; return; }
    ++accepted_vectors;
    const int sw = admission.weight_shift, sx = admission.input_shift, s = sw + sx;
    for (unsigned mt = 0; mt < 4; ++mt) {
        const unsigned start = (mt * 128) % k; // Actual HC down origins for K8192.
        for (bool reverse : {false, true}) {
            float reference = 0.0f, scaled = 0.0f;
            for (unsigned step = 0; step < k; ++step) {
                const unsigned i = (start + step) % k;
                const float a = h::bf16_value(w[i]), b = h::bf16_value(x[i]);
                const float ah = h::normal_half_value(h::scaled_half(w[i], sw));
                const float bh = h::normal_half_value(h::scaled_half(x[i], sx));
                reference = reverse ? std::fma(b, a, reference) : std::fma(a, b, reference);
                scaled = reverse ? std::fma(bh, ah, scaled) : std::fma(ah, bh, scaled);
                require(std::isfinite(reference) && std::isfinite(scaled), "admitted nonfinite partial");
                const uint32_t re = (h::word(reference) >> 23) & 255;
                const uint32_t se = (h::word(scaled) >> 23) & 255;
                require(reference == 0 || re != 0, "admitted original denormal partial");
                require(scaled == 0 || se != 0, "admitted scaled denormal partial");
                require(h::word(reference) == h::word(h::restore(scaled, s)), "ordered FMA full-word mismatch");
                ++partial_checks;
            }
            volatile float one = 1.0f;
            require(h::word(reference * one) == h::word(h::restore(scaled, s) * one), "alpha=1 final mismatch");
        }
    }
}
void adversarial_folds() {
    constexpr unsigned k = 8192;
    std::mt19937 rng(0x906bf16u);
    // Boundary lattice q=-126, boundary magnitude B=127, and exponent-span29.
    const std::array<std::array<int, 4>, 8> cases = {{{-56,-56,-56,-56}, {55,55,56,56},
        {-40,-11,-25,4}, {-14,15,-14,15}, {-10,0,-10,0}, {60,65,10,20},
        {-80,-60,0,20}, {-25,-5,-14,5}}};
    for (const auto& c : cases) for (unsigned run = 0; run < 8; ++run) {
        std::vector<uint16_t> w(k), x(k);
        for (unsigned i = 0; i < k; ++i) {
            const auto make = [&](int lo, int hi) {
                return bf(lo + int(rng() % unsigned(hi-lo+1)), rng() & 127, rng() & 1);
            };
            w[i] = make(c[0],c[1]); x[i] = make(c[2],c[3]);
            if ((i & 31) == 0) w[i] = (i & 32) ? 0x8000 : 0;
            if ((i & 47) == 0) x[i] = (i & 64) ? 0x8000 : 0;
        }
        // Keep the declared endpoints in every generated vector.
        w[1]=bf(c[0]);w[2]=bf(c[1],127);x[1]=bf(c[2]);x[2]=bf(c[3],127);
        fold(w,x);
    }
    // Exact pairwise cancellations and the smallest lattice unit at q=-126:
    // 129*129 - 128*130 == 1, so no accidental subnormal may be hidden.
    for (int e : {-56, -14, 0, 55}) {
        std::vector<uint16_t> w(k), x(k);
        for (unsigned i=0;i<k;i+=4) {
            w[i]=bf(e,1); x[i]=bf(e,1);
            w[i+1]=bf(e,0,true); x[i+1]=bf(e,2);
            w[i+2]=bf(e,1,true); x[i+2]=bf(e,1);
            w[i+3]=bf(e,0); x[i+3]=bf(e,2);
        }
        fold(w,x);
    }
    // Half-way FP32 ties, positive and negative zero inputs and both signs.
    std::vector<uint16_t> w(k,bf(0)),x(k,0);
    for (unsigned i=0;i<k;i+=8) {
        x[i]=bf(0); x[i+1]=bf(-24); x[i+2]=bf(-24);
        x[i+3]=bf(0,0,true); x[i+4]=0x8000; x[i+5]=0;
        x[i+6]=bf(-24,0,true); x[i+7]=bf(-24);
    }
    fold(w,x);
    // All same sign reaches the maximum magnitude range bound.
    fold(std::vector<uint16_t>(k,bf(55,127)),std::vector<uint16_t>(k,bf(56,127)));
    // Refusals include special values, 30-binade span, insufficient lattice,
    // original overflow bound, and empty nonzero ranges.
    for (uint16_t b : {uint16_t(0x7f80),uint16_t(0x7fc1),uint16_t(1),uint16_t(0x8001)})
        fold({b,bf(0)},{bf(0),bf(0)},false);
    fold({bf(-15),bf(15)},{bf(0),bf(0)},false);
    fold({bf(-57),bf(-57)},{bf(-56),bf(-56)},false);
    fold(std::vector<uint16_t>(k,bf(56)),std::vector<uint16_t>(k,bf(56)),false);
    fold({0,0x8000},{bf(0),bf(0)},false);
    fold({}, {}, false);
    fold(std::vector<uint16_t>(8193,bf(0)),std::vector<uint16_t>(8193,bf(0)),false);
    for (uint16_t za : {uint16_t(0),uint16_t(0x8000)})
        for (uint16_t zb : {uint16_t(0),uint16_t(0x8000)})
            for (uint16_t zc : {uint16_t(0),uint16_t(0x8000)}) {
                const float a=h::bf16_value(za),b=h::bf16_value(zb),c=h::bf16_value(zc);
                const float scaled=std::fma(h::normal_half_value(h::scaled_half(za,20)),
                                           h::normal_half_value(h::scaled_half(zb,-9)),c);
                require(h::word(std::fma(a,b,c))==h::word(h::restore(scaled,11)),"signed-zero FMA");
                ++partial_checks;
            }
}
void counterexample(const char* name, float reference, float candidate) {
    require(h::word(reference)!=h::word(candidate),"counterexample did not discriminate");
    std::printf("{\"kind\":\"counterexample\",\"name\":\"%s\",\"reference_u32\":%u,\"candidate_u32\":%u}\n",
                name,h::word(reference),h::word(candidate));
    ++counterexamples;
}
void negative_controls() {
    // BF16 inputs 2^-75, 2^-75. Each product 2^-150 is a float midpoint.
    // Original rounds each to zero; exact scaled fold restores 2^-149.
    float a=0,b=0;
    for(unsigned i=0;i<2;++i) {a=std::fma(0x1p-75f,0x1p-75f,a);b=std::fma(0x1p-14f,0x1p-14f,b);}
    counterexample("original_FP32_underflow_breaks_commutation",a,std::scalbn(b,-122));
    // Same constant operand shifts (61 each), but now the final result is
    // normal in both folds. A final-only exponent check would miss the defect.
    a=std::fma(0x1p-63f,0x1p-63f,a);b=std::fma(0x1p-2f,0x1p-2f,b);
    require(h::word(a)==0x00800000u && h::word(std::scalbn(b,-122))==0x00800001u,
            "normal-final underflow discriminator words");
    counterexample("partial_underflow_with_normal_final_output",a,std::scalbn(b,-122));
    // All operands losslessly fit after scaling, but the original fold overflows
    // before cancellation; scaling round-trip alone does not protect its order.
    a=0;b=0;
    for(float sign:{1.0f,1.0f,-1.0f,-1.0f}) {
        a=std::fma(sign*0x1p64f,0x1p63f,a);
        b=std::fma(sign*0x1p14f,0x1p14f,b);
    }
    counterexample("original_partial_overflow_then_cancellation",a,std::scalbn(b,99));
    // Arbitrary scaling, without the normal-half admission, can overflow a
    // scaled FP32 partial even when the reference has a finite cancellation.
    a=std::fma(0x1p60f,0x1p60f,0.0f);a=std::fma(-0x1p60f,0x1p60f,a);
    b=std::fma(0x1p70f,0x1p70f,0.0f);b=std::fma(-0x1p70f,0x1p70f,b);
    counterexample("arbitrary_scaled_FP32_overflow",a,std::scalbn(b,-20));
    // Exact input representation and safe ranges still do not permit reordering.
    const float t=0x1p24f;
    a=std::fma(1.0f,t,0.0f);a=std::fma(1.0f,1.0f,a);a=std::fma(1.0f,-t,a);
    b=std::fma(1.0f,t,0.0f);b=std::fma(1.0f,-t,b);b=std::fma(1.0f,1.0f,b);
    counterexample("changed_K_fold_order",a,b);
    // Even *exactly representable* FP16 subnormal bits are not safe under FTZ.
    counterexample("half_subnormal_FTZ",std::fma(0x1p-24f,1.0f,0.0f),std::fma(0.0f,1.0f,0.0f));
    // A BF16 normal can underflow if naively converted to FP16 without scaling.
    counterexample("naive_unscaled_half_rounding",std::fma(0x1p-25f,1.0f,0.0f),0.0f);
}
int main() {
    static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
    require(std::fesetround(FE_TONEAREST)==0,"cannot set FE_TONEAREST");
#if defined(__SSE__)
    // CPU model uses IEEE gradual underflow so negative controls discriminate.
    _mm_setcsr(_mm_getcsr() & ~(uint32_t(1)<<15) & ~(uint32_t(1)<<6));
#endif
    conversions();adversarial_folds();negative_controls();
    std::printf("{\"kind\":\"summary\",\"status\":\"pass\",\"cpu_only\":true,\"half_checks\":%llu,\"restore_checks\":%llu,\"ordered_partial_word_checks\":%llu,\"accepted_vectors\":%u,\"refused_vectors\":%u,\"counterexamples\":%u}\n",
        (unsigned long long)half_checks,(unsigned long long)restore_checks,(unsigned long long)partial_checks,
        accepted_vectors,refused_vectors,counterexamples);
}
