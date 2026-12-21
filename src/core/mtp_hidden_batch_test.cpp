#include "strata/kernels/qwen4_mtp_hidden.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace strata::kernels;
namespace {
std::size_t checks = 0;
void require(bool pass, const char* why) {
    ++checks;
    if (!pass) { std::fprintf(stderr, "MTP hidden batch host gate: %s\n", why); std::exit(1); }
}
}

int main() {
    static_assert(kQwen4MtpHiddenValues == 65536);
    static_assert(kQwen4MtpHiddenFloatBytes == 262144);
    static_assert(kQwen4MtpHiddenQuantBytes == 73728);
    static_assert(kQwen4MtpHiddenWeightBytes == 4456448);
    // Evaluate the actual runtime scope gate over prompt/decode, tails, row
    // offsets, format and width perturbations. Only one Cartesian cell admits.
    std::size_t admitted = 0;
    for (bool enabled : {false, true}) for (bool prompt : {false, true})
    for (int max_t : {1, 4, 8}) for (int group : {4, 8})
    for (int rows = 0; rows <= 9; ++rows) for (int row0 : {-1, 0, 1, 7})
    for (int n : {0, 2048, 2560}) for (int hc : {1, 4, 5}) for (int type : {2, 8, 12}) {
        const bool yes = qwen4_mtp_hidden_batch_scope(enabled, prompt, max_t, group, rows, row0, n, hc, type);
        if (yes) {
            ++admitted;
            require(enabled && prompt && max_t == 4 && group == 8 && rows == 8 && row0 == 0 &&
                    n == 2048 && hc == 4 && type == 8, "unexpected admitted scope");
        } else ++checks;
    }
    require(admitted == 1, "exactly one prompt-only scope must admit");
    for (int t = 1; t <= 8; ++t)
        require(!qwen4_mtp_hidden_batch_scope(true, false, 4, 8, t, 0, 2048, 4, 8),
                "decode must reject even at future T8");

    // Stand-in addresses are never dereferenced. Verify range arithmetic at
    // both edges and every alias orientation against the actual host preflight.
    const std::array<std::size_t, 4> extent = {kQwen4MtpHiddenWeightBytes, kQwen4MtpHiddenFloatBytes,
                                             kQwen4MtpHiddenQuantBytes, kQwen4MtpHiddenFloatBytes};
    const std::array<std::uintptr_t, 4> base = {0x1000000, 0x2000000, 0x3000000, 0x4000000};
    auto valid = [](const auto& p, std::size_t qbytes = kQwen4MtpHiddenQuantBytes) {
        return qwen4_mtp_hidden_batch_spans(p[0], p[1], p[2], qbytes, p[3]);
    };
    require(valid(base), "disjoint ranges");
    require(!valid(base, kQwen4MtpHiddenQuantBytes - 1), "short scratch");
    require(valid(base, kQwen4MtpHiddenQuantBytes + 256), "larger owned scratch");
    for (int i = 0; i < 4; ++i) {
        auto p = base; p[i] = 0; require(!valid(p), "null span");
        for (int low = 1; low <= 3; ++low) {
            p = base; p[i] += low; require(!valid(p), "unaligned span");
        }
        p = base; p[i] = std::numeric_limits<std::uintptr_t>::max() - 3;
        require(!valid(p), "wrapped span");
        for (int j = 0; j < 4; ++j) if (i != j) {
            p = base; p[i] = p[j]; require(!valid(p), "equal span bases");
            p = base; p[i] = p[j] + extent[j] - 4; require(!valid(p), "four-byte end overlap");
            p = base; p[i] = p[j] - extent[i] + 4; require(!valid(p), "four-byte start overlap");
            p = base; p[i] = p[j] + extent[j]; require(valid(p), "exactly adjacent spans");
        }
    }
    std::printf("{\"status\":\"HOST_PASS\",\"checks\":%zu,\"admitted_scopes\":%zu,"
                "\"gpu_claim\":false}\n", checks, admitted);
}
