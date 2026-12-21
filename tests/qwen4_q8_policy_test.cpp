#include "strata/kernels/qwen4_q8_policy.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>

int main() {
    using strata::kernels::qwen4_q8_policy;
    const std::array<int, 9> ks{0, 256, 511, 512, 513, 2048, 4096, 6144, 8192};
    const std::array<int, 16> ms{0, 128, 511, 512, 513, 1024, 2047, 2048,
                               2049, 4096, 8192, 62080, 248319, 248320, 248321, 262144};
    int admitted = 0;
    for (int k : ks) for (int m : ms) for (int t = -1; t <= 17; ++t) {
        const auto p = qwen4_q8_policy(k, m, t);
        if (!p.rows_per_wave) continue;
        ++admitted;
        const bool full_shape = (k == 4096 && m == 2048) || (k == 512 && m == 2048) ||
            (k == 2048 && (m == 512 || m == 4096 || m == 8192 || m == 248320));
        if (!full_shape || t < 1 || t > 8 ||
            (p.rows_per_wave != 1 && p.rows_per_wave != 2) ||
            (p.activation_lds && (t * (k / 32) * 36 > 48 * 1024))) std::abort();
    }
    if (admitted != 44) std::abort();
    // Separate the critical measured register/occupancy cliffs: K512/T8 must
    // not inherit R2 from T4; K4096/T8 must not inherit LDS from T2.
    const auto down4 = qwen4_q8_policy(512, 2048, 4), down8 = qwen4_q8_policy(512, 2048, 8);
    const auto out2 = qwen4_q8_policy(4096, 2048, 2), out8 = qwen4_q8_policy(4096, 2048, 8);
    if (down4.rows_per_wave != 2 || down4.activation_lds || down8.rows_per_wave != 1 || !down8.activation_lds ||
        out2.rows_per_wave != 2 || !out2.activation_lds || out8.rows_per_wave != 2 || out8.activation_lds) std::abort();
    const auto down5 = qwen4_q8_policy(512, 2048, 5), down6 = qwen4_q8_policy(512, 2048, 6);
    const auto qsa3 = qwen4_q8_policy(2048, 4096, 3), gdn3 = qwen4_q8_policy(2048, 8192, 3);
    if (down5.rows_per_wave != 2 || down5.activation_lds || down6.rows_per_wave != 1 || !down6.activation_lds ||
        qsa3.rows_per_wave != 2 || qsa3.activation_lds || gdn3.rows_per_wave != 2 || !gdn3.activation_lds) std::abort();
    std::printf("PASS: 2736 shape/depth admissions; 44 measured selections; LDS capacity and T-dependent cliffs\n");
}
