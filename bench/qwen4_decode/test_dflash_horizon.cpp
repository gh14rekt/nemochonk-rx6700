// CPU only. Optional argument: the v1 calibration (never checked into Git).
#include <strata/spec/dflash2_horizon.hpp>
#include <array>
#include <cassert>
#include <iostream>
#include <limits>

#ifdef NDEBUG
#error This test requires assertions
#endif

using H = strata::spec::Dflash2Horizon;

int main(int argc, char** argv) {
    strata::kernels::SamplerParams p;
    assert(H::supports(p));
    p.greedy = true; assert(!H::supports(p));
    p = {}; p.penalty_repeat = 1.1f; assert(!H::supports(p));
    p = {}; p.penalty_freq = .5f; assert(!H::supports(p));
    p = {}; p.gumbel = true; assert(!H::supports(p));
    p = {}; p.min_p = .1f; assert(!H::supports(p));
    p = {}; p.top_p = 1.f; assert(!H::supports(p));
    p = {}; p.temperature = .8f; assert(!H::supports(p));
    p = {}; p.top_k = 1; assert(!H::supports(p));
    p = {}; p.logit_bias = &p.top_p; assert(!H::supports(p));
    // High seed/counter bits as well as the low bits affect the draw.
    assert(strata::spec::horizon_uniform(0, 0) * (1<<24) == 16079353);
    assert(strata::spec::horizon_uniform(0x1020304050607080ull, 0xabcdef0123456789ull) * (1<<24) == 13404792);
    try { H invalid(argv[0]); assert(false); } catch (const std::runtime_error&) {}
    if (argc == 2) {
        H model(argv[1]);
        strata::spec::Dflash2Policy price(true, true);
        std::array<float, H::steps * H::top * H::top> lattice;
        lattice.fill(std::numeric_limits<float>::quiet_NaN());
        assert(model.choose(lattice.data(), 91, 128, price, .17) == 0);
        // Only one predecessor row is legal at each depth. Exercise nonzero
        // predecessor slots and make a tied maximum pick the first index.
        int pred = 0;
        for (int i = 0; i < H::steps; ++i) {
            float* row = lattice.data() + (i*H::top + pred) * H::top;
            std::fill_n(row, H::top, -4.f);
            pred = i + 1;
            row[pred] = 4.f;
            if (i == 1) row[pred + 1] = 4.f;
        }
        assert(model.choose(lattice.data(), 91, 128, price, 0.) == 7);
        for (int t = 2; t <= 8; t += 2)
            for (int i = 0; i < 6; ++i) price.observe_cost(t, t == 4 ? 12. : 100.);
        assert(model.choose(lattice.data(), 91, 128, price, .17) == 3);
    }
    std::cout << "Horizon host checks passed, calibrated=" << (argc == 2) << '\n';
}
