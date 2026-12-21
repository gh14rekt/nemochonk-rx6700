// Host-only policy checks. --signature is also compiled against the unmodified
// parent header to prove default affine arithmetic/choices did not change.
#include <strata/spec/dflash2_policy.hpp>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>

using strata::spec::Dflash2Policy;

[[maybe_unused]] static void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

static uint64_t signature() {
    Dflash2Policy p;
    uint64_t hash = 1469598103934665603ULL, rng = 123456789;
    auto mix = [&](uint64_t value) { hash ^= value; hash *= 1099511628211ULL; };
    auto random = [&] { rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; return rng; };
    for (int i = 0; i < 50000; ++i) {
        float margins[7];
        for (float& margin : margins) margin = float(int(random() >> 56) - 32) / 16.f;
        const int n = int(random() % 8), a = int(random() % (n + 1));
        mix(p.choose(margins, n, 2.5 + double(random() % 100) * 0.01));
        p.observe_accept(margins, n, a);
        const int T = 1 + int(random() % 8);
        p.observe_cost(T, 10.0 + double(random() % 20000) * 0.01);
        for (int t = 1; t <= 8; ++t) mix(std::bit_cast<uint64_t>(p.cost(t)));
        for (int d = 0; d < 7; ++d) mix(std::bit_cast<uint64_t>(p.p(d, margins[d])));
    }
    return hash;
}

#ifndef STRATA_TEST_LEGACY_AFFINE
static void tests() {
    Dflash2Policy p(true);
    const double before = p.cost(8);
    p.observe_cost(8, 2000.0);  // unknown-width graph construction
    require(p.cost(8) == before && p.cost_samples(8) == 0, "first width visit polluted cost");
    for (double v : {29.0, 30.0, 31.0}) p.observe_cost(8, v);
    require(p.measured_width(8) && p.cost(8) == 30.0, "recent width price was not learned");
    p.observe_cost(8, 4000.0);
    require(p.cost(8) <= 31.0, "one stall took over the price");
    const auto observed = p.cost_observations(8);
    for (double v : {0.0, -1.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        p.observe_cost(8, v);
    p.observe_cost(0, 10.0); p.observe_cost(9, 10.0);
    require(p.cost_observations(8) == observed, "invalid observation entered the model");
    for (int i = 0; i < 9; ++i) p.observe_cost(8, 70.0);
    require(p.cost(8) == 70.0, "persistent cost rise was mistaken for a permanent outlier");
    for (int i = 0; i < 9; ++i) p.observe_cost(8, 19.0);
    require(p.cost(8) == 19.0, "persistent speedup did not replace old observations");

    Dflash2Policy nonlinear(true);
    const double costs[8] = {15, 18, 20, 22, 60, 60, 60, 60};
    for (int t = 1; t <= 8; ++t)
        for (int i = 0; i < 10; ++i) nonlinear.observe_cost(t, costs[t - 1]);
    const float confident[7] = {8, 8, 8, 8, 8, 8, 8};
    require(nonlinear.choose(confident, 7, 3.0) == 3, "T5 dispatch cliff was not represented");
    for (int i = 0; i < 9; ++i) nonlinear.observe_cost(8, 23.0);
    require(nonlinear.choose(confident, 7, 3.0) == 7, "cheap wide window did not change the choice");
    require(nonlinear.choose(confident, 0, 3.0) == 0, "empty available prefix was extended");
    require(nonlinear.choose(confident, 2, 3.0) <= 2, "choice escaped available prefix");

    Dflash2Policy micro(true, true);
    for (int i = 0; i < 100; ++i) micro.observe_cost(3, i ? 19.04 : 700.0);
    require(micro.cost(8) < micro.cost(7) && micro.choose(confident, 7, 2.6) == 7,
            "narrow samples locked out the cheaper T8 schedule");
    for (int i = 0; i < 5; ++i) micro.observe_cost(8, 92.0);
    require(micro.cost(8) == 92.0 && micro.choose(confident, 7, 2.6) < 7,
            "measured price did not supersede the startup prior");

    for (bool width_mode : {false, true}) {
        Dflash2Policy conditional(width_mode);
        const float margins[7] = {3, 3, 3, 3, 3, 3, 3};
        const double p0 = conditional.p(0, 3), p1 = conditional.p(1, 3), p2 = conditional.p(2, 3);
        conditional.observe_accept(margins, 7, 1);
        require(conditional.p(0, 3) > p0 && conditional.p(1, 3) < p1, "observed prefix labels wrong");
        require(conditional.p(2, 3) == p2 && conditional.p(6, 3) == p2, "rejected suffix was treated as observed");
        const double unoffered = conditional.p(1, 8);
        conditional.observe_accept(confident, 1, 1);
        require(conditional.p(1, 8) == unoffered, "unoffered suffix was treated as observed");
    }
}
#endif

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::strcmp(argv[1], "--signature") == 0) {
            std::printf("%016llx\n", (unsigned long long)signature());
            return 0;
        }
#ifndef STRATA_TEST_LEGACY_AFFINE
        tests();
        std::printf("DFLASH_COST_HOST_PASS default_signature=%016llx\n", (unsigned long long)signature());
        return 0;
#else
        return 2;
#endif
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
