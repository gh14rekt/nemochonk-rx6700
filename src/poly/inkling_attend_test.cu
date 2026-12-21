// src/poly/inkling_attend_test.cu - attend_flash() and attend_decode() against attend_plain() for Inkling-2-Mini's
// attention: a window
// layer's ring before and after it wraps, a full layer, a batch's last partial block of tokens and FP16 caches,
// with the plain path's scratch as the engine sizes it at 200,000 tokens of context. The two read the same
// dequantized values and differ only in the order of their FP32 sums. Also times them on a 512-token batch and one
// token's decode.
//
// usage: poly_inkling_attend_test   (exit 0: every case within 1e-4 of the plain path's largest output, no NaN;
//                                    77: no card)
// With STRATA_INKLING_FLASH_H2=1 (and LANE_PROB=1) the flash cases on a Q8_0 cache take the half-product kernel:
// its operands are rounded to 11 bits, so those cases are held to 1e-3 instead.
// On gfx906, --factored compares the partials, FP32 output and Q8_1 bytes against stock decode.
// Run once with STRATA_INKLING_DECODE_DPP=1 (split, fallback and both KV helper half-head layouts on one GPU),
// once with it unset (fallback only).
#include "inkling_attend.hpp"
#include "inkling_kv_helpers.hpp"
#include "strata/kernels/gfx_arch.hpp"

#include <cuda_fp16.h>
#include <cstdlib>

#include <string>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using namespace strata::poly::inkling;

constexpr int kHeads = 24, kHead = 128, kKv = 8, kRelative = 16, kWindow = 1024, kContext = 200000;

template <typename T> T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    cudaMalloc(&d, v.size() * sizeof(T));
    cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

std::vector<float> normal(size_t n, float sd, std::mt19937& rng) {
    std::normal_distribution<float> d(0.f, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

struct Case {
    const char* name;
    int64_t pos;
    int n;
    bool swa, q8;
    float sink_add = 0.f;   // a sink far above the scores: each key's share is below the rounding of 1
    bool spike = false;     // key 0 about 20 above every other key: the others' shares are below its rounding
    bool dec = false;       // attend_decode() in place of attend_flash()
};

// rows of cache the case reads: a window layer's ring is the engine's (window + batch - 1), a full layer's
// every position up to the batch's end
int64_t cache_rows(const Case& c) { return c.swa ? kWindow + 512 - 1 : c.pos + c.n; }

float* chunks = nullptr;   // attend_decode()'s scratch

struct FactoredCheck {
    enum class Capacity { Real, Exact, Short, LessThanRow };
    int kv = 4;
    bool dpp = false;
    Capacity limit = Capacity::Real;
    bool halves = false;
};

bool half_matches(const Attend& a, float* scores, void* q8, const std::vector<uint8_t>& ref_out,
                  const std::vector<uint8_t>& ref_q8) {
    using namespace kv_helpers;
    const auto check = [](cudaError_t err) {
        if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    };
    std::vector<void*> compact;
    const auto pack_upper = [&](const void* src, size_t half_row, int64_t rows) {
        uint8_t* dst = nullptr;
        check(cudaMalloc(&dst, half_row * rows));
        compact.push_back(dst);
        check(cudaMemcpy2D(dst, half_row, static_cast<const uint8_t*>(src) + half_row, 2 * half_row,
                           half_row, rows, cudaMemcpyDeviceToDevice));
        return dst;
    };
    const auto matches = [&](const std::vector<uint8_t>& ref, const void* actual, bool upper) {
        const size_t half_row = ref.size() / (2 * a.n);
        const size_t pitch = half_row * (upper ? 1 : 2);
        std::vector<uint8_t> half(half_row * a.n);
        check(cudaMemcpy2D(half.data(), half_row, actual, pitch, half_row, a.n, cudaMemcpyDeviceToHost));
        for (int row = 0; row < a.n; ++row)
            if (std::memcmp(ref.data() + (2 * row + upper) * half_row, half.data() + row * half_row, half_row))
                return false;
        return true;
    };

    const auto poison = [&] {
        check(cudaMemset(a.out, 0xff, ref_out.size()));
        check(cudaMemset(q8, 0xff, ref_q8.size()));
        check(cudaMemset(chunks, 0xff, decode_floats() * sizeof(float)));
    };
    poison();
    attend_decode_half(a, chunks, scores, q8, nullptr);
    const bool owner = matches(ref_out, a.out, false) && matches(ref_q8, q8, false);

    constexpr int heads = kHalfKvHeads * kQueriesPerKv;
    constexpr size_t code_row = kHalfKvHeads * kHeadWidth, scale_row = code_row / kQ8BlockValues * sizeof(uint16_t);
    const int64_t span = a.pos + a.n;
    Attend b = a;
    b.q = reinterpret_cast<float*>(pack_upper(a.q, heads * kHeadWidth * sizeof(float), a.n));
    b.gate = reinterpret_cast<float*>(pack_upper(a.gate, heads * kHeadWidth * sizeof(float), a.n));
    b.rel = reinterpret_cast<float*>(pack_upper(a.rel, heads * kRelativeWidth * sizeof(float), a.n));
    b.sink = reinterpret_cast<float*>(pack_upper(a.sink, heads * sizeof(float), a.n));
    b.k = {pack_upper(a.k.data, code_row, span), reinterpret_cast<uint16_t*>(pack_upper(a.k.scales, scale_row, span))};
    b.v = {pack_upper(a.v.data, code_row, span), reinterpret_cast<uint16_t*>(pack_upper(a.v.scales, scale_row, span))};
    b.kv_heads = kHalfKvHeads;
    poison();
    attend_decode_half(b, chunks, scores, q8, nullptr);
    const bool helper = matches(ref_out, b.out, true) && matches(ref_q8, q8, true);
    for (void* p : compact) check(cudaFree(p));
    std::printf("  half heads FP32 + Q8_1: owner stride 4 %d, helper stride 2 %d\n", owner, helper);
    return owner && helper;
}

bool factored_matches(const char* name, const Attend& a, float* scores, size_t capacity, const FactoredCheck& test) {
    const size_t heads = a.kv_heads * (kHeads / kKv);
    const size_t out_n = a.n * heads * kHead, q8_bytes = out_n / 32 * 36;
    const size_t chunk_bytes = decode_floats() * sizeof(float);
    const int64_t span = a.window ? std::min<int64_t>(a.window, a.pos + a.n) : a.pos + a.n;
    const size_t required = a.n * heads * span;
    const size_t offered = test.limit == FactoredCheck::Capacity::Real ? capacity :
                           test.limit == FactoredCheck::Capacity::Exact ? required :
                           test.limit == FactoredCheck::Capacity::LessThanRow ? required / a.n - 1 : required - 1;
    if (offered > capacity) throw std::runtime_error("factored test offers more scratch than allocated");
    const char* batch = std::getenv("STRATA_INKLING_DECODE_SCORE_BATCH");
    const bool wide = batch && !std::strcmp(batch, "1");
    const bool expect_split = test.dpp && a.k.scales && test.kv == 4 && a.n <= (wide ? 8 : 4) &&
                              offered >= (wide ? required / a.n : required);
    const auto check = [](cudaError_t err) {
        if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    };
    const auto download = [&](const void* src, size_t bytes) {
        std::vector<uint8_t> host(bytes);
        check(cudaMemcpy(host.data(), src, bytes, cudaMemcpyDeviceToHost));
        return host;
    };
    void* q8 = nullptr;
    check(cudaMalloc(&q8, q8_bytes));
    const auto prepare = [&] {
        check(cudaMemset(chunks, 0xff, chunk_bytes));
        check(cudaMemset(a.out, 0xff, out_n * sizeof(float)));
        check(cudaMemset(q8, 0xff, q8_bytes));
    };
    prepare();
    attend_decode(a, chunks, nullptr, q8);
    const auto ref_chunks = download(chunks, chunk_bytes), ref_out = download(a.out, out_n * sizeof(float)),
               ref_q8 = download(q8, q8_bytes);
    prepare();
    check(cudaMemset(scores, 0xff, capacity * sizeof(float)));
    attend_decode(a, chunks, nullptr, q8, scores, offered);
    const bool partials_ok = ref_chunks == download(chunks, chunk_bytes);
    const bool out_ok = ref_out == download(a.out, out_n * sizeof(float));
    const bool q8_ok = ref_q8 == download(q8, q8_bytes);
    const std::vector<uint8_t> untouched(sizeof(float), 0xff);
    const bool split = download(scores, sizeof(float)) != untouched;
    const bool guard_ok = offered == capacity || download(scores + offered, sizeof(float)) == untouched;
    bool halves_ok = true;
    if (test.halves && test.dpp) halves_ok = half_matches(a, scores, q8, ref_out, ref_q8);
    check(cudaFree(q8));
    const bool ok = partials_ok && out_ok && q8_ok && split == expect_split && guard_ok && halves_ok;
    std::printf("%-31s expected %-8s partials %d FP32 %d Q8_1 %d dispatch %d guard %d%s\n", name,
                expect_split ? "split" : "stock", partials_ok, out_ok, q8_ok, split == expect_split, guard_ok,
                ok ? "" : " FAIL");
    return ok;
}

bool run(const Case& c, float* scores, float* partial, int tiles, bool timed, const FactoredCheck* factored = nullptr) {
    std::mt19937 rng(1234 + (unsigned) c.pos + 7u * (unsigned) c.n);
    const int64_t rows = cache_rows(c);
    const int kv = factored ? factored->kv : kKv, heads = kv * (kHeads / kKv);
    const size_t width = (size_t) kv * kHead;
    std::vector<uint8_t> kd, vd;
    std::vector<uint16_t> ksc, vsc;
    auto fill = [&](std::vector<uint8_t>& data, std::vector<uint16_t>& scales) {
        if (c.q8) {
            std::uniform_int_distribution<int> code(-127, 127);
            std::uniform_real_distribution<float> sc(0.002f, 0.03f);
            data.resize(rows * width);
            for (auto& x : data) x = (uint8_t) (int8_t) code(rng);
            scales.resize(rows * width / 32);
            for (auto& s : scales) {
                const __half h = __float2half(sc(rng));
                s = *reinterpret_cast<const uint16_t*>(&h);
            }
        } else {
            const auto f = normal(rows * width, 0.6f, rng);
            data.resize(rows * width * 2);
            for (size_t i = 0; i < f.size(); ++i) {
                const __half h = __float2half(f[i]);
                std::memcpy(data.data() + 2 * i, &h, 2);
            }
        }
    };
    fill(kd, ksc);
    fill(vd, vsc);
    if (c.spike) {   // positive queries and key 0 at the largest code with a large scale, in every K/V head
        for (size_t i = 0; i < width; ++i) kd[i] = 127;
        for (size_t i = 0; i < width / 32; ++i) {
            const __half h = __float2half(0.05f);
            ksc[i] = *reinterpret_cast<const uint16_t*>(&h);
        }
    }
    // queries a little larger than a clipped head; relative terms and the table in the range the model's are
    auto q = normal((size_t) c.n * heads * kHead, 0.35f, rng);
    if (c.spike)
        for (auto& x : q) x = std::fabs(x);
    const auto rel = normal((size_t) c.n * heads * kRelative, 0.5f, rng);
    const auto table = normal((size_t) kWindow * kRelative, 0.5f, rng);
    auto sink = normal((size_t) c.n * heads, 1.5f, rng);
    for (auto& x : sink) x += c.sink_add;
    const auto gate = normal((size_t) c.n * heads * kHead, 1.f, rng);

    Attend a;
    a.q = upload(q);
    a.rel = upload(rel);
    a.table = upload(table);
    a.sink = upload(sink);
    a.gate = upload(gate);
    a.k = {upload(kd), c.q8 ? upload(ksc) : nullptr};
    a.v = {upload(vd), c.q8 ? upload(vsc) : nullptr};
    a.pos = c.pos;
    a.n = c.n;
    a.window = c.swa ? kWindow : 0;
    a.ring = c.swa ? (int) rows : 0;
    a.kv_heads = kv;
    const size_t out_n = (size_t) c.n * heads * kHead;
    float *plain = nullptr, *flash = nullptr;
    cudaMalloc(&plain, out_n * sizeof(float));
    const auto free_case = [&] {
        for (const void* p : {(const void*) a.q, (const void*) a.rel, (const void*) a.table, (const void*) a.sink,
                              (const void*) a.gate, (const void*) a.k.data, (const void*) a.k.scales,
                              (const void*) a.v.data, (const void*) a.v.scales, (const void*) plain, (const void*) flash})
            if (p) cudaFree(const_cast<void*>(p));
    };
    a.out = plain;
    if (factored) {
        const bool ok = factored_matches(c.name, a, scores, plain_score_floats(tiles), *factored);
        free_case();
        return ok;
    }
    cudaMalloc(&flash, out_n * sizeof(float));
    cudaMemset(flash, 0xff, out_n * sizeof(float));   // NaN wherever a row is left unwritten

    attend_plain(a, scores, partial, tiles, nullptr);
    a.out = flash;
    const auto other = [&] {
        if (c.dec) attend_decode(a, chunks, nullptr);
        else attend_flash(a, nullptr);
    };
    other();
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::printf("%s: %s\n", c.name, cudaGetErrorString(e));
        return false;
    }
    std::vector<float> hp(out_n), hf(out_n);
    cudaMemcpy(hp.data(), plain, out_n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hf.data(), flash, out_n * sizeof(float), cudaMemcpyDeviceToHost);
    double top = 0, diff = 0;
    bool finite = true;
    for (size_t i = 0; i < out_n; ++i) {
        finite = finite && std::isfinite(hp[i]) && std::isfinite(hf[i]);
        top = std::max(top, (double) std::fabs(hp[i]));
        diff = std::max(diff, (double) std::fabs(hp[i] - hf[i]));
    }
    const double relative = diff / std::max(top, 1e-30);
    static const bool half = [] {   // as attend_flash() decides it: both switches, on gfx1031
        const char* v = std::getenv("STRATA_INKLING_FLASH_H2");
        const char* l = std::getenv("STRATA_INKLING_LANE_PROB");
        cudaDeviceProp prop{};
        int device = 0;
        const bool ok_arch = cudaGetDevice(&device) == cudaSuccess && cudaGetDeviceProperties(&prop, device) == cudaSuccess &&
                             (std::string(prop.gcnArchName).rfind("gfx1031", 0) == 0 ||
                              std::string(prop.gcnArchName).rfind("gfx906", 0) == 0);
        return v && std::string(v) == "1" && l && std::string(l) == "1" && ok_arch;
    }();
    const double limit = half && !c.dec && a.k.scales ? 1e-3 : 1e-4;
    const bool ok = finite && relative <= limit;
    std::printf("%-26s pos %6lld n %4d: largest %.4g, difference %.3g (%.2e of largest)%s\n", c.name,
                (long long) c.pos, c.n, top, diff, relative, ok ? "" : finite ? "  FAIL" : "  NaN FAIL");

    if (timed) {
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);
        cudaEventCreate(&t1);
        constexpr int kRuns = 10;
        float ms_plain = 0, ms_flash = 0;
        a.out = plain;
        cudaEventRecord(t0);
        for (int i = 0; i < kRuns; ++i) attend_plain(a, scores, partial, tiles, nullptr);
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        cudaEventElapsedTime(&ms_plain, t0, t1);
        a.out = flash;
        cudaEventRecord(t0);
        for (int i = 0; i < kRuns; ++i) other();
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        cudaEventElapsedTime(&ms_flash, t0, t1);
        std::printf("%-26s plain %.3f ms, %s %.3f ms a call\n", "", ms_plain / kRuns, c.dec ? "decode" : "flash",
                    ms_flash / kRuns);
        if (c.dec) {   // with the K/V out of the caches first, as a decode visit meets them (the card's 96 MB L3)
            void* flush = nullptr;
            constexpr size_t kFlush = size_t(256) << 20;
            cudaMalloc(&flush, kFlush);
            float cold = 0;
            for (int i = 0; i < kRuns; ++i) {
                cudaMemsetAsync(flush, i, kFlush);
                cudaEventRecord(t0);
                other();
                cudaEventRecord(t1);
                cudaEventSynchronize(t1);
                float ms = 0;
                cudaEventElapsedTime(&ms, t0, t1);
                cold += ms;
            }
            std::printf("%-26s decode, cold caches %.3f ms a call\n", "", cold / kRuns);
            cudaFree(flush);
        }
        cudaEventDestroy(t0);
        cudaEventDestroy(t1);
    }
    free_case();
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    const bool factored = argc == 2 && std::strcmp(argv[1], "--factored") == 0;
    if (argc != 1 && !factored) {
        std::fprintf(stderr, "usage: %s [--factored]\n", argv[0]);
        return 2;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::puts("no card");
        return 77;
    }
    constexpr int kFactoredContext = 262144;
    // The engine's scratch at the chosen context limit and batches of 512 (Inkling2::assign_scratch).
    const int context = factored ? kFactoredContext : kContext;
    const int value_tiles = (context + 127) / 128, target = (1 << 20) / (kHeads * 128);
    const int tiles = std::max(value_tiles, std::min(target, 512 * value_tiles));
    float *scores = nullptr, *partial = nullptr;
    cudaMalloc(&scores, plain_score_floats(tiles) * sizeof(float));
    cudaMalloc(&chunks, decode_floats() * sizeof(float));
    if (factored) {
        cudaDeviceProp props{};
        if (cudaGetDeviceProperties(&props, 0) != cudaSuccess || !strata::kernels::gfx_arch_is(props.gcnArchName, "gfx906")) {
            std::puts("--factored needs gfx906");
            return 77;
        }
        const char* dpp_env = std::getenv("STRATA_INKLING_DECODE_DPP");
        const bool dpp = dpp_env && std::strcmp(dpp_env, "1") == 0;
        bool ok = true;
        using Capacity = FactoredCheck::Capacity;
        const auto check = [&](const Case& c, int kv = 4, Capacity limit = Capacity::Real) {
            const FactoredCheck test{kv, dpp, limit};
            ok = run(c, scores, nullptr, tiles, false, &test) && ok;
        };
        check({"full T1 first", 0, 1, false, true});
        check({"full T2 bias boundary", 1023, 2, false, true});
        // With STRATA_INKLING_SWA_VALUE_HEADS=1 these hit the per-head numerator, not the grouped fallback.
        check({"window T1 value contraction", 65560, 1, true, true});
        check({"window T2 value contraction", 65560, 2, true, true});
        check({"window T3 ring wrap", kWindow + 509, 3, true, true});
        check({"full T4 exact capacity", 19127, 4, false, true}, 4, Capacity::Exact);
        check({"full T4 one float short", 19127, 4, false, true}, 4, Capacity::Short);
        check({"full T4 256K capacity", kFactoredContext - 4, 4, false, true});
        check({"window T4 at 256K, no sink", kFactoredContext - 4, 4, true, true, -INFINITY});
        if (dpp) {
            const FactoredCheck halves{4, true, Capacity::Exact, true};
            for (int n = 1; n <= 4; ++n)
                ok = run({"full half-heads after 64K", 65536, n, false, true}, scores, nullptr, tiles, false, &halves)
                     && ok;
        }
        check({"window T5", 2048, 5, true, true});
        check({"full T8 after 64K", 65536, 8, false, true});
        check({"full T7 at 256K", kFactoredContext - 7, 7, false, true});
        check({"full T6 cannot fit one row", 5003, 6, false, true}, 4, Capacity::LessThanRow);
        check({"window T9 fallback", 4095, 9, true, true});
        check({"FP16 fallback", 2048, 4, true, false});
        check({"TP1 fallback", 2048, 4, true, true}, 8);
        cudaFree(chunks);
        cudaFree(scores);
        std::puts(ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    cudaMalloc(&partial, plain_partial_floats(tiles) * sizeof(float));
    const Case cases[] = {
        {"window, first batch", 0, 512, true, true},
        {"window, inside the ring", 512, 512, true, true},
        {"window, ring wrapped", 3001, 512, true, true},
        {"window, partial block", 1500, 77, true, true},
        {"window, 16 tokens", 4090, 16, true, true},
        {"full, first batch", 0, 512, false, true},
        {"full, past the bias", 2000, 512, false, true},
        {"full, partial block", 5003, 45, false, true},
        {"window, fp16", 3001, 512, true, false},
        {"full, fp16", 1200, 300, false, false},
        {"full, sink above 60K keys", 60000, 64, false, true, 16.f},
        {"window, sink above", 3001, 64, true, true, 16.f},
        {"window, no sink, masked block", 1023, 32, true, true, -INFINITY},
        {"full, one key above 190K", 190000, 32, false, true, 0.f, true},
        {"decode: window, first", 0, 1, true, true, 0.f, false, true},
        {"decode: window, 150", 150, 1, true, true, 0.f, false, true},
        {"decode: window, wrapped", 3001, 1, true, true, 0.f, false, true},
        {"decode: window, 7 rows", 4090, 7, true, true, 0.f, false, true},
        {"decode: window, 31 rows", 1000, 31, true, true, 0.f, false, true},
        {"decode: full, first", 0, 1, false, true, 0.f, false, true},
        {"decode: full, 777", 777, 1, false, true, 0.f, false, true},
        {"decode: full, 16K", 16384, 1, false, true, 0.f, false, true},
        {"decode: full, 31 rows", 5003, 31, false, true, 0.f, false, true},
        {"decode: window, fp16", 3001, 3, true, false, 0.f, false, true},
        {"decode: full, fp16", 1200, 1, false, false, 0.f, false, true},
        {"decode: full, sink above", 60000, 1, false, true, 16.f, false, true},
        {"decode: window, no sink", 1023, 2, true, true, -INFINITY, false, true},
        {"decode: one key above 190K", 190000, 1, false, true, 0.f, true, true},
        {"decode: full, 31 rows 190K", 190000, 31, false, true, 0.f, false, true},
        {"decode: 31 rows, spike 190K", 190000, 31, false, true, 0.f, true, true},
    };
    bool ok = true;
    for (const Case& c : cases) ok = run(c, scores, partial, tiles, false) && ok;
    ok = run({"timed: window", 8192, 512, true, true}, scores, partial, tiles, true) && ok;
    ok = run({"timed: full at 4K", 4096, 512, false, true}, scores, partial, tiles, true) && ok;
    ok = run({"timed: full at 32K", 32768, 512, false, true}, scores, partial, tiles, true) && ok;
    ok = run({"timed: decode at 200", 200, 1, true, true, 0.f, false, true}, scores, partial, tiles, true) && ok;
    ok = run({"timed: decode window", 8192, 1, true, true, 0.f, false, true}, scores, partial, tiles, true) && ok;
    ok = run({"timed: decode full at 16K", 16384, 1, false, true, 0.f, false, true}, scores, partial, tiles, true) && ok;
    ok = run({"timed: decode full at 190K", 190000, 1, false, true, 0.f, false, true}, scores, partial, tiles, true) &&
         ok;
    std::puts(ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
