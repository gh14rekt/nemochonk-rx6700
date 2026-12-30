// Compares try_dense_int8 with its definition on the CPU, bit for bit, on one card.
// clang++ -x hip --offload-arch=gfx1031 -mno-wavefrontsize64 -O3 -std=c++17 tools/nemo_oracle/int8.hip src/nemo/rdna_int8.hip -o int8-test
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
bool dense_int8_reserve(hipStream_t);
bool try_dense_int8(const void*,const float*,float*,int,int,int,unsigned,unsigned,hipStream_t);
static void ok(hipError_t e, const char* what) { if (e != hipSuccess) { printf("FAIL %s: %s\n", what, hipGetErrorString(e)); exit(2); } }
#define OK(c) ok((c), #c)
static float widen(unsigned short h) {
    const int e = h >> 10 & 31, m = h & 1023;
    const float v = e ? std::ldexp(1024.f + m, e - 25) : std::ldexp(float(m), -24);
    return h >> 15 ? -v : v;
}
int main() {
    hipStream_t s;
    OK(hipStreamCreate(&s));
    if (!dense_int8_reserve(s)) return 2;
    std::mt19937 g(7);
    std::normal_distribution<float> normal(0, 1);
    int bad = 0;
    for (auto [in, out] : {std::pair{3072, 768}, {768, 3072}, {1536, 3072}, {4096, 3072}, {12288, 3072}}) for (int n : {16, 48, 128}) for (int top : {127, 32639}) {
        const int K = in / 32;
        const size_t S = size_t(out) * K;
        std::vector<unsigned char> code(32 * S), plane(34 * S);
        std::vector<unsigned short> scale(S);
        std::vector<float> x(size_t(n) * in), y(size_t(n) * out), want(y.size());
        for (auto& c : code) c = (unsigned char)(int(g() % 256) - 128);
        for (auto& v : scale) v = 0x1000 + g() % 0x800;
        for (auto& v : x) v = normal(g);
        std::fill_n(x.begin(), 32, 0.f); // an empty block, a wide range and tiny values
        x[40] = 1e20f;
        for (int i = 64; i < 96; ++i) x[i] *= 1e-30f;
        // Row pairs: 16 bytes hold two words of the even row, then two of the odd one. One scale pair per block.
        for (int r = 0; r < out; ++r) for (int k = 0; k < K; ++k) {
            const size_t from = size_t(r) * K + k, to = size_t(r / 2) * K + k;
            for (int c = 0; c < 8; ++c) memcpy(&plane[4 * (to * 16 + c / 2 * 4 + (c & 1) + 2 * (r & 1))], &code[32 * from + 4 * c], 4);
            memcpy(&plane[32 * S + 4 * to + 2 * (r & 1)], &scale[from], 2);
        }
        std::vector<int> q(in);
        std::vector<float> z(K);
        for (int t = 0; t < n; ++t) {
            const float* v = &x[size_t(t) * in];
            for (int k = 0; k < K; ++k) {
                float m = 0;
                for (int i = 0; i < 32; ++i) m = std::fmax(m, std::fabs(v[32 * k + i]));
                const float inv = m > 0 ? float(top) / m : 0;
                z[k] = m / float(top);
                for (int i = 0; i < 32; ++i) q[32 * k + i] = int(std::nearbyint(v[32 * k + i] * inv));
            }
            for (int r = 0; r < out; ++r) {
                float lane[32] = {};
                for (int k = 0; k < K; ++k) {
                    const size_t b = size_t(r) * K + k;
                    int dot = 0;
                    for (int i = 0; i < 32; ++i) dot += int((signed char)code[32 * b + i]) * q[32 * k + i];
                    lane[k % 32] = std::fma(float(dot), widen(scale[b]) * z[k], lane[k % 32]);
                }
                for (int w = 16; w; w /= 2) for (int i = 0; i < w; ++i) lane[i] += lane[i + w];
                want[size_t(t) * out + r] = lane[0];
            }
        }
        void *w, *a, *o;
        OK(hipMalloc(&w, plane.size())); OK(hipMalloc(&a, x.size() * 4)); OK(hipMalloc(&o, y.size() * 4));
        OK(hipMemcpy(w, plane.data(), plane.size(), hipMemcpyHostToDevice));
        OK(hipMemcpy(a, x.data(), x.size() * 4, hipMemcpyHostToDevice));
        const bool ran = try_dense_int8(w, (float*)a, (float*)o, in, out, n, top == 127 ? ~0u : 0u, top == 127 ? 0u : ~0u, s);
        OK(hipGetLastError()); OK(hipStreamSynchronize(s));
        OK(hipMemcpy(y.data(), o, y.size() * 4, hipMemcpyDeviceToHost));
        size_t diff = 0;
        for (size_t i = 0; i < y.size(); ++i) diff += memcmp(&y[i], &want[i], 4) != 0;
        printf("%s %5d x %5d n=%3d bits=%2d different=%zu of %zu\n", ran && !diff ? "ok  " : "FAIL", in, out, n, top == 127 ? 8 : 16, diff, y.size());
        bad += !ran || diff;
        (void)hipFree(w); (void)hipFree(a); (void)hipFree(o);
    }
    return bad ? 1 : 0;
}
