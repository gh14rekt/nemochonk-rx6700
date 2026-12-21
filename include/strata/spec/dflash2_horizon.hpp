#pragma once

#include "strata/kernels/sampler.hpp"
#include "strata/spec/dflash2_policy.hpp"

#include <bit>
#include <fstream>
#include <stdexcept>

namespace strata::spec {

// Host mirror of sampler.cu's Philox draw. Counter = position of the row
// doing the verification, NOT that of the proposed token (one later).
inline float horizon_uniform(uint64_t seed, uint64_t counter) {
    uint32_t x = uint32_t(counter), y = uint32_t(counter >> 32);
    uint32_t z = uint32_t(seed), w = uint32_t(seed >> 32);
    for (uint32_t j = 0; j < 10; ++j) {
        const uint64_t a = 0x9E3779B9ull * x, b = 0xBB67AE85ull * z;
        x = uint32_t(b >> 32) ^ y ^ j;
        y = uint32_t(b);
        z = uint32_t(a >> 32) ^ w;
        w = uint32_t(a);
    }
    return float(x >> 8) * (1.f / 16777216.f);
}

// The predictor prices a prefix; it never chooses a token or changes the
// verifier. Training, feature order and calibration: docs/goals/2026-12-16-flow61.md.
class Dflash2Horizon {
    static constexpr int F = 19, H = 16;
    double mean[F], sd[F], weights[F][H], bias[H], output[H];

    double probability(const double* x) const {
        double h[H];
        std::copy_n(bias, H, h);
        for (int j = 0; j < F; ++j) {
            const double value = (x[j] - mean[j]) / sd[j];
            for (int k = 0; k < H; ++k) h[k] += value * weights[j][k];
        }
        double logit = 0.;
        for (int k = 0; k < H; ++k) logit += std::tanh(h[k]) * output[k];
        return 1. / (1. + std::exp(-logit));
    }

public:
    static constexpr int steps = 7, top = 16;

    explicit Dflash2Horizon(const char* path) {
        // Fixed little-endian v1 format. Detect incompatible calibration at
        // startup; the external release manifest separately pins SHA-256.
        std::ifstream in(path, std::ios::binary);
        uint64_t hash = 1469598103934665603ull;
        auto read = [&](auto& a) {
            auto* p = reinterpret_cast<char*>(&a);
            if (!in.read(p, sizeof(a))) throw std::runtime_error("cannot read DFlash2 horizon v1");
            for (size_t i = 0; i < sizeof(a); ++i) hash = (hash ^ uint8_t(p[i])) * 1099511628211ull;
        };
        read(mean); read(sd); read(weights); read(bias); read(output);
        if (std::endian::native != std::endian::little || sizeof(double) != 8 ||
            in.peek() != std::char_traits<char>::eof() || in.bad() || hash != 0xdbefc35f24924fc5ull)
            throw std::runtime_error("unexpected DFlash2 horizon v1 calibration");
    }

    static bool supports(const kernels::SamplerParams& p) {
        return !p.greedy && !p.gumbel && !p.logit_bias && p.top_k == 20 && p.temperature == 1.f &&
               p.top_p == .95f && p.min_p == 0.f && p.min_keep == 1 && p.penalty_repeat == 1.f &&
               p.penalty_freq == 0.f && p.penalty_present == 0.f;
    }

    // Full conditional lattice [step][predecessor][candidate]. Return zero
    // for the original policy if any visited row is unusable.
    int choose(const float* lattice, uint64_t seed, uint64_t pos, const Dflash2Policy& prices, double rate) const {
        double x[steps][F]{};
        double sum_gap = 0., sum_rank = 0., sum_odds = 0., sum_risk = 0.;
        double min_odds = 10., min_draw = 10., min_risk = 10.;
        int pred = 0;
        for (int i = 0; i < steps; ++i) {
            const float* e = lattice + top * (top * i + pred);
            // Same first-maximum tie break as the unmodified greedy walk.
            if (!std::all_of(e, e + top, [](float v) { return std::isfinite(v); })) return 0;
            pred = int(std::max_element(e, e + top) - e);
            double sum = 0., second = -INFINITY, third = -INFINITY;
            for (int j = 0; j < top; ++j) if (j != pred) {
                sum += std::exp(double(e[j]) - e[pred]);
                third = std::max(third, std::min(second, double(e[j])));
                second = std::max(second, double(e[j]));
            }
            const double u = horizon_uniform(seed, pos + i), draw = std::log((1.01-u) / (.01+u));
            const double gap = std::min(8., e[pred]-second);
            const double odds = sum > 0. ? std::clamp(-std::log(sum), -8., 8.) : 8.;
            const double risk = -std::log1p(std::exp(-.55*odds - .4*draw)), rank = std::log1p(double(pred));
            sum_gap += gap; sum_rank += rank; sum_odds += odds; sum_risk += risk;
            min_odds = std::min(min_odds, odds); min_draw = std::min(min_draw, draw); min_risk = std::min(min_risk, risk);
            const double row[] = {gap, odds, std::min(3., second-third), rank, draw, draw*odds/4, risk,
                                  std::max(0., odds-3), std::min(0., odds), double(i), std::sqrt(double(i)),
                                  sum_risk, sum_rank, min_odds, min_draw, min_risk};
            std::copy_n(row, F-3, x[i]);
        }
        // The labels already describe the whole prefix, not independent
        // events. Clip to a nonincreasing survival curve, then price pairs at
        // the stream's opportunity cost. The next ask is common to all widths.
        double survival = 1., expected = 1., best = -INFINITY;
        int proposals = 0;
        for (int i = 0; i < steps; ++i) {
            x[i][16] = sum_gap / steps; x[i][17] = sum_rank / steps; x[i][18] = sum_odds / steps;
            survival = std::min(survival, probability(x[i]));
            expected += survival;
            if (i % 2) continue;
            const int t = i+2;
            constexpr double prior[] = {13.5, 14.4, 15.6, 17.4}; // gfx906 PP4 MICRO, ms
            const double price = prices.measured_width(t) ? prices.cost(t) : prior[i/2];
            const double reward = expected - rate * price;
            if (reward > best) { best = reward; proposals = t-1; }
        }
        return proposals;
    }
};

} // namespace strata::spec
