// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -pthread tools/nemo_oracle/plane.hip -o nemo-plane
// Run separately with NEMO_Q8_DPP=0/1 and NEMO_Q8_FAST=0/1/2 (read at startup).
#define main nemo_main
#include "../../src/nemo/main.hip"
#undef main
#include <cstring>

namespace {
using nemo::check;
using nemo::QBlock;

template<class T> auto device(size_t count) {
    void* p;
    HIP_OK(hipMalloc(&p, count*sizeof(T)));
    return std::unique_ptr<T, decltype(&hipFree)>(static_cast<T*>(p), &hipFree);
}

void probe(int in, int out, int limit = 256) {
    std::mt19937 rng(906);
    std::vector<QBlock> weights(size_t(out)*(in/32));
    for (auto& b : weights) {
        b.d = __float2half((int(rng()%2049)-1024)/31001.f);
        for (auto& q : b.q) q = int(rng() >> 24)-128;
    }
    std::vector<float> input(limit*in), expected(limit*out);
    for (auto& x : input) x = (int(rng() >> 8)-8388608)/3700001.f;
    auto w = device<QBlock>(weights.size());
    auto x = device<float>(input.size());
    auto y = device<float>((limit+8)*out);
    const size_t bytes = weights.size()*sizeof(QBlock);
    HIP_OK(hipMemcpy(w.get(), weights.data(), bytes, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(x.get(), input.data(), input.size()*sizeof(float), hipMemcpyHostToDevice));

    // Compute all reference prefixes before repacking the same allocation in place.
    for (int t = 0; t < limit; ++t)
        nemo::q8_rows<<<(out+3)/4,256>>>(w.get(), x.get()+t*in, y.get()+t*out, in/32, out);
    HIP_OK(hipGetLastError());
    HIP_OK(hipMemcpy(expected.data(), y.get(), expected.size()*sizeof(float), hipMemcpyDeviceToHost));
    nemo::repack_plane(w.get(), bytes, in, out);

    for (int n : {1,2,7,8,9,127,128,129,256}) {
        if (n > limit) break;
        // Poison live output and a spare token tile to catch missed and excess stores.
        std::vector<float> got((n+8)*out);
        const size_t size = got.size()*sizeof(float);
        HIP_OK(hipMemset(y.get(), 0xff, size));
        nemo::q8_batch(w.get(), x.get(), y.get(), in, out, n, nullptr);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(got.data(), y.get(), size, hipMemcpyDeviceToHost));
        for (int i = 0; i < n*out; ++i) {
            if (!std::isfinite(expected[i]) || std::memcmp(&got[i], &expected[i], sizeof(float))) {
                std::fprintf(stderr, "%d->%d n=%d token=%d row=%d raw=%a paired=%a\n",
                             in, out, n, i/out, i%out, expected[i], got[i]);
                throw std::runtime_error("Q8 mismatch");
            }
        }
        const auto* tail = reinterpret_cast<const unsigned char*>(got.data()+n*out);
        if (!std::all_of(tail, tail+8*out*sizeof(float), [](unsigned char b) { return b == 0xff; }))
            throw std::runtime_error("Q8 store past batch n=" + std::to_string(n) + " out=" + std::to_string(out));
    }
}
} // namespace

int main() try {
    std::printf("Q8 DPP=%d FAST=%d\n", int(nemo::batch_detail::use_dpp), nemo::plane_detail::fast_mode);
    for (int out : {4,24,72,768,3072,4096}) probe(3072, out);
    probe(768, 3072);
    probe(4096, 3072);
    probe(3072, 12288, 9);
    probe(12288, 3072, 9);
    probe(3072, 65536, 9); // one independently packed vocabulary shard
    std::puts("paired Q8 matches raw Q8 bitwise");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
