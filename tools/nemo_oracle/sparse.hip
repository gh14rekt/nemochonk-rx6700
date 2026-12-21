// From repo root: hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -pthread tools/nemo_oracle/sparse.hip -o nemo-sparse
// ./nemo-sparse --bench also compares selection paths at 350K (synthetic, not model fill).
#define main nemo_main
#include "../../src/nemo/main.hip"
#undef main
#include <cstring>

namespace {
using nemo::check;
using namespace nemo::dsa_detail;

struct Device {
    std::vector<void*> allocations;
    ~Device() { for (auto p : allocations) (void)hipFree(p); }
    template<class T> T* alloc(size_t n) {
        void* p;
        HIP_OK(hipMalloc(&p, n*sizeof(T)));
        allocations.push_back(p);
        return static_cast<T*>(p);
    }
    template<class T> T* upload(const std::vector<T>& v) {
        T* p = alloc<T>(v.size());
        HIP_OK(hipMemcpy(p, v.data(), v.size()*sizeof(T), hipMemcpyHostToDevice));
        return p;
    }
};

std::vector<int> reference_ids(int n, const Element* index, const float* iq, const float* iw) {
    std::vector<double> score(n);
    std::vector<int> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    for (int i = 0; i < n; ++i) {
        for (int h = 0; h < ih; ++h) {
            double dot = 0;
            for (int j = 0; j < idim; ++j) dot += double(index[i*idim+j])*iq[h*idim+j];
            score[i] += std::max(0., dot)*iw[h]; // omit common positive scale
        }
    }
    std::partial_sort(ids.begin(), ids.begin()+top, ids.end(), [&](int a, int b) {
        return score[a] == score[b] ? a < b : score[a] > score[b];
    });
    ids.resize(top);
    // The device emits winners in position order, then earliest cutoff ties.
    const double cut = score[ids.back()];
    auto ties = std::find_if(ids.begin(), ids.end(), [&](int i) { return score[i] == cut; });
    std::sort(ids.begin(), ties);
    return ids;
}

void probe(int first, int dense) {
    constexpr int sparse = 3, width = heads*dim;
    const int rows = dense+sparse, last = first+rows-1;
    std::mt19937 rng(906);
    auto sample = [&] { return int(rng() >> 28)-8; };
    std::vector<Element> cache(last*2*dim), index(last*idim);
    std::vector<float> q(rows*width), iq(sparse*ih*idim);
    for (auto& x : cache) x = sample()/4.f;
    for (auto& x : q) x = sample()/4.f;
    for (auto& x : index) x = sample();
    for (auto& x : iq) x = sample();
    // Multiplied by the kernel's FP32 scale, this rounds to exactly one.
    // Integer dots and signed power-of-two coefficients keep all ties exact.
    const float unit = 22.62741851806640625f;
    const std::vector<float> iw = {unit, -unit, 2*unit, -4*unit, -unit, 2*unit, -unit, unit, 0, 0, 0, 0};
    // Current and future keys outrank ordinary keys in both non-tied queries.
    for (int i = last-sparse; i < last; ++i) {
        std::fill_n(index.data()+i*idim, idim, Element(0));
        index[i*idim] = 1024*(i-last+sparse+1);
    }
    for (int h = 0; h < 2*ih; ++h) iq[h*idim] = iw[h] > 0 ? 8 : -8;

    Device dev;
    auto* kv = reinterpret_cast<float*>(dev.upload(cache));
    auto* idx = reinterpret_cast<float*>(dev.upload(index));
    auto* query = dev.upload(q);
    auto* out = dev.alloc<float>(q.size());
    auto* ids = dev.alloc<int>(sparse*top);
    HIP_OK(hipMemset(ids, 0xff, sparse*top*sizeof(int)));
    HIP_OK(hipMemset(out, 0xff, q.size()*sizeof(float)));
    // Force attention to split the three sparse rows into 2 + 1.
    constexpr int available = 2*heads*(top/tile)*stride;
    auto* parts = dev.alloc<float>(available);
    if (dense) nemo::DSA::attend_rows(query, kv, nullptr, out, first, dense, parts, available, nullptr);
    nemo::DSA::select_rows(idx, dev.upload(iq), dev.upload(iw),
        dev.alloc<unsigned>(sparse*((last+31)/32*32)), dev.alloc<unsigned>(sparse*65536),
        dev.alloc<unsigned>(2*sparse), ids, first+dense, sparse, nullptr);
    HIP_OK(hipGetLastError());
    std::vector<int> got(sparse*top);
    HIP_OK(hipMemcpy(got.data(), ids, got.size()*sizeof(int), hipMemcpyDeviceToHost));
    std::vector<std::vector<int>> expected(rows);
    for (int r = 0; r < rows; ++r) {
        const int n = first+r, s = r-dense;
        if (s < 0) {
            expected[r].resize(n);
            std::iota(expected[r].begin(), expected[r].end(), 0);
            continue;
        }
        expected[r] = reference_ids(n, index.data(), iq.data()+s*ih*idim, iw.data()+s*ih);
        for (int i = 0; i < top; ++i) if (got[s*top+i] != expected[r][i]) {
            std::fprintf(stderr, "n=%d slot=%d got=%d expected=%d\n", n, i, got[s*top+i], expected[r][i]);
            throw std::runtime_error("selection mismatch");
        }
    }
    nemo::DSA::attend_rows(query+dense*width, kv, ids, out+dense*width, first+dense, sparse,
                           parts, available, nullptr);
    HIP_OK(hipGetLastError());
    std::vector<float> result(q.size());
    HIP_OK(hipMemcpy(result.data(), out, result.size()*sizeof(float), hipMemcpyDeviceToHost));
    for (int r = 0; r < rows; ++r) {
        double worst = 0;
        for (int h = 0; h < heads; ++h) {
            const int offset = r*width+h*dim;
            double mass = 0, acc[dim] = {};
            for (int id : expected[r]) {
                const auto* k = cache.data()+id*2*dim;
                double dot = 0;
                for (int j = 0; j < dim; ++j) dot += double(k[j])*q[offset+j];
                const double p = std::exp(dot/std::sqrt(double(dim))); // bounded by exp(64)
                mass += p;
                for (int j = 0; j < dim; ++j) acc[j] += p*double(k[dim+j]);
            }
            for (int j = 0; j < dim; ++j) {
                const double ref = acc[j]/mass, actual = result[offset+j];
                const double err = std::abs(actual-ref);
                if (!(err <= 2e-5)) {
                    std::fprintf(stderr, "n=%d head=%d d=%d got=%.9g expected=%.9g\n", first+r,h,j,actual,ref);
                    throw std::runtime_error("attention mismatch");
                }
                worst = std::max(worst, err);
            }
        }
        std::printf("n=%d %s max_abs=%.3g\n", first+r, r < dense ? "dense" : "ids=exact", worst);
    }
}

template<int rows, int last> void benchmark() {
    // Odd row count exercises the query tail; causal lengths cross tile boundaries.
    constexpr int first = last-rows+1, pitch = (last+31)/32*32;
    constexpr int reps = rows == 1 ? 128 : 10;
    std::mt19937 rng(906);
    auto sample = [&] { return float(int(rng() >> 8)-8388608) / 8388608.f; };
    std::vector<Element> index(last*idim);
    std::vector<float> q(rows*ih*idim), weights(rows*ih);
    for (auto& x : index) x = sample();
    for (auto& x : q) x = sample();
    for (auto& x : weights) x = sample();
    // Mix signed scores with all-equal rows (maximal histogram collisions).
    for (int r = rows == 1 ? last%2 : 0; r < rows; r += 8) std::fill_n(weights.data()+r*ih, ih, 0.f);
    // Inject a register-tile case with interleaved high scores, many
    // cutoff ties and losers. The winning positions span all waves.
    if constexpr (rows == 1 && last == 16383) {
        std::fill(q.begin(), q.end(), 0.f);
        std::fill(weights.begin(), weights.end(), 0.f);
        q[0] = weights[0] = 1.f;
        for (int i = 0; i < last; ++i) index[i*idim] = i%13 == 0 ? 2 : i%2;
    }
    Device dev;
    auto* idx = reinterpret_cast<float*>(dev.upload(index));
    auto* iq = dev.upload(q);
    auto* iw = dev.upload(weights);
    auto* keys = dev.alloc<unsigned>(rows*pitch);
    auto* hist = dev.alloc<unsigned>(rows*65536);
    auto* state = dev.alloc<unsigned>(rows*2);
    auto* ids = dev.alloc<int>(rows*top);
    std::vector<unsigned> ref(rows*pitch), got(ref.size());
    std::vector<int> expected(rows*top), actual(expected.size());
    hipEvent_t start, stop;
    HIP_OK(hipEventCreate(&start));
    HIP_OK(hipEventCreate(&stop));
    for (int mode = 0; mode < 4; ++mode) {
        const bool tiled = mode & 1, striped = mode & 2;
        auto run = [&] {
            nemo::DSA::select_rows(idx, iq, iw, keys, hist, state, ids, first, rows, nullptr, tiled, striped);
        };
        // Distinct sentinels prevent missing stores from inheriting baseline data.
        HIP_OK(hipMemset(keys, mode, got.size()*sizeof(unsigned)));
        HIP_OK(hipMemset(ids, 0xff, actual.size()*sizeof(int)));
        run();
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(got.data(), keys, got.size()*sizeof(unsigned), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(actual.data(), ids, actual.size()*sizeof(int), hipMemcpyDeviceToHost));
        const unsigned sentinel = mode * 0x01010101u;
        for (int r = 0; r < rows; ++r) {
            if (!std::all_of(got.begin()+r*pitch+first+r, got.begin()+(r+1)*pitch,
                             [=](unsigned u) { return u == sentinel; }))
                throw std::runtime_error("masked score written");
        }
        if (!mode) {
            ref.swap(got);
            expected.swap(actual);
            if constexpr (rows == 1) {
                // Independent ranking on the actual device keys: avoid
                // conflating dot-product rounding with selection errors.
                std::vector<int> order(last);
                std::iota(order.begin(), order.end(), 0);
                std::partial_sort(order.begin(), order.begin()+top, order.end(), [&](int a, int b) {
                    return ref[a] == ref[b] ? a < b : ref[a] > ref[b];
                });
                order.resize(top);
                const unsigned cutoff = ref[order.back()];
                std::sort(order.begin(), std::find_if(order.begin(), order.end(),
                          [&](int i) { return ref[i] == cutoff; }));
                if (order != expected) throw std::runtime_error("single-query rank mismatch");
            }
        } else {
            for (int r = 0; r < rows; ++r) {
                const int offset = r*pitch;
                if (!std::equal(ref.begin()+offset, ref.begin()+offset+first+r, got.begin()+offset))
                    throw std::runtime_error("score mismatch mode="+std::to_string(mode)+" row="+std::to_string(r));
            }
            if (actual != expected) throw std::runtime_error("ID mismatch mode="+std::to_string(mode));
        }
        run();
        HIP_OK(hipEventRecord(start, nullptr));
        for (int i = 0; i < reps; ++i) run();
        HIP_OK(hipEventRecord(stop, nullptr));
        HIP_OK(hipGetLastError());
        HIP_OK(hipEventSynchronize(stop));
        float ms;
        HIP_OK(hipEventElapsedTime(&ms, start, stop));
        std::printf("select last=%d rows=%d tile=%d radix=%d %s ms=%.4f\n",
                    last, rows, tiled, striped, mode ? "scores+ids=exact" : "baseline", ms/reps);
    }
    // Reuse the verified selected IDs, including cutoff ties. Time only
    // attention + merge, not retrieval, initialization or host transfers.
    std::vector<Element> cache(last*2*dim);
    std::vector<float> query(rows*heads*dim);
    for (auto& x : cache) x = sample();
    for (auto& x : query) x = sample();
    auto* kv = reinterpret_cast<float*>(dev.upload(cache));
    auto* dq = dev.upload(query);
    auto* out = dev.alloc<float>(query.size());
    constexpr int available = rows*heads*(top/tile)*stride;
    auto* parts = dev.alloc<float>(available);
    std::vector<float> baseline(available+query.size()), result(baseline.size());
    for (int group : {0, 1, 2, 4}) {
        if (!group && rows != 1) continue;
        auto run = [&] {
            if (group == 0) {
                attend<false><<<dim3(top/tile,heads),64>>>(dq, kv, ids, top, parts, out);
                merge<<<heads,256>>>(parts, top/tile, out, top);
            } else {
                nemo::DSA::attend_rows(dq, kv, ids, out, first, rows, parts, available, nullptr, group);
            }
        };
        HIP_OK(hipMemset(parts, group, available*sizeof(float)));
        HIP_OK(hipMemset(out, group, query.size()*sizeof(float)));
        run();
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(result.data(), parts, available*sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(result.data()+available, out, query.size()*sizeof(float), hipMemcpyDeviceToHost));
        const bool control = group == (rows == 1 ? 0 : 1);
        if (control) baseline.swap(result);
        else if (std::memcmp(result.data(), baseline.data(), result.size()*sizeof(float)))
            throw std::runtime_error("attention bits mismatch group="+std::to_string(group));
        run();
        HIP_OK(hipEventRecord(start, nullptr));
        for (int i = 0; i < reps; ++i) run();
        HIP_OK(hipEventRecord(stop, nullptr));
        HIP_OK(hipGetLastError());
        HIP_OK(hipEventSynchronize(stop));
        float ms;
        HIP_OK(hipEventElapsedTime(&ms, start, stop));
        std::printf("attention last=%d rows=%d group=%d %s ms=%.4f\n", last, rows, group,
                    control ? "baseline" : "partials+output=exact", ms/reps);
    }
    HIP_OK(hipEventDestroy(start));
    HIP_OK(hipEventDestroy(stop));
}
} // namespace

int main(int argc, char** argv) try {
    probe(2047, 2);
    probe(65535, 0);
    probe(349998, 0);
    if (argc == 2 && std::string(argv[1]) == "--bench") {
        // Both sides of the register-tile boundaries. Even single-row
        // lengths force an all-tied threshold; odd lengths include mixed ties.
        benchmark<1,2049>();
        benchmark<1,4096>();
        benchmark<1,4097>();
        benchmark<1,8192>();
        benchmark<1,8193>();
        benchmark<1,16383>();
        benchmark<1,16384>();
        benchmark<1,16385>();
        benchmark<1,350000>();
        benchmark<63,350000>();
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
