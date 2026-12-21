#include "strata/kernels/qwen4_kquant_policy.hpp"
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

int main() {
    using strata::kernels::qwen4_kquant_policy;
    int admitted = 0;
    for (int gu = 0; gu <= 42; ++gu) for (int down = 0; down <= 42; ++down)
    for (int t = -1; t <= 10; ++t) {
        const auto p = qwen4_kquant_policy(gu, down, 2048, 512, t, 8*t, 8*t);
        if (!p.rows) continue;
        ++admitted;
        if (!((gu == 12 && down == 13) || (gu == 13 && down == 14)) ||
            (t != 2 && t != 4 && t != 8) ||
            (t == 2 ? p.rows != 1 || p.activation_lds : p.rows != 2 || !p.activation_lds)) std::abort();
    }
    if (admitted != 6) std::abort();
    for (int64_t n : {0, 512, 2560}) if (qwen4_kquant_policy(12,13,n,512,4,32,32).rows) std::abort();
    for (int64_t ff : {0, 256, 640}) if (qwen4_kquant_policy(12,13,2048,ff,4,32,32).rows) std::abort();
    // EP compact capacity and padding must not be interpreted as window width.
    for (int cap : {0, 16, 24, 31, 33, 64})
        if (qwen4_kquant_policy(12,13,2048,512,4,cap,cap).rows) std::abort();
    if (qwen4_kquant_policy(12,13,2048,512,4,16,32).rows) std::abort();
    std::puts("PASS: 22188 type/depth admissions; 6 measured local selections; explicit tokens and full top-k capacity");
}
