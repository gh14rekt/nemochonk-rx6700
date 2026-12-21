// Qwen4-35B host-side IQ4_NL table gather, with the old 160-wide API
// unchanged by default. Synthetic bytes, no GPU or model download.
#include "gguf_fixture.hpp"
#include "strata/core/qwen4_a3b_layout.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <vector>

using namespace strata::kernels;

namespace {
int fails = 0;
void check(bool ok, const char* message) {
    std::printf("%s: %s\n", message, ok ? "ok" : "FAIL");
    if (!ok) ++fails;
}
struct Temp {
    std::filesystem::path dir = std::filesystem::temp_directory_path() /
        ("qwen4-ple-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Temp() { std::filesystem::create_directories(dir); }
    ~Temp() { std::error_code ec; std::filesystem::remove_all(dir, ec); }
};

void test_width(const std::filesystem::path& dir, uint32_t width) {
    const auto path = dir / ("ple-" + std::to_string(width) + ".gguf");
    constexpr uint32_t rows = 32;
    const auto w = fixture::write(path, {}, {{"per_layer_token_embd.weight", {width, rows}, 20}});
    const size_t rb = width / 32 * 18;
    std::vector<uint8_t> bytes(rows * rb);
    const int cb[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    std::vector<float> oracle(rows * width);
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t b = 0; b < width / 32; ++b) {
            uint8_t* block = bytes.data() + r * rb + b * 18;
            block[0] = 0; block[1] = 0x3c; // fp16 1.0, exact
            for (int j = 0; j < 16; ++j) {
                const int lo = (r + 3*b + j) & 15, hi = (r + b + 15-j) & 15;
                block[2+j] = (uint8_t)(lo | (hi << 4));
                oracle[r*width+b*32+j] = (float) cb[lo];
                oracle[r*width+b*32+j+16] = (float) cb[hi];
            }
        }
    {
        std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
        f.seekp((std::streamoff)(w.data_start + w.offsets[0]));
        f.write((const char*) bytes.data(), bytes.size());
        check((bool)f, "write IQ4_NL fixture payload");
    }
    PleTable t;
    std::string err;
    PleIoOptions opts;
    opts.mode = PleIo::Mmap;
    if (width == 128) check(!t.open(path.string(), err, opts), "legacy default refuses 128-wide table");
    opts.head_dim = width;
    if (!t.open(path.string(), err, opts)) {
        std::fprintf(stderr, "%s\n", err.c_str()); ++fails; return;
    }
    check(t.head_dim() == width && t.rows() == rows, "table geometry");
    std::array<uint32_t, 32> ids{};
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (uint32_t)((7*i + 3) % rows);
    std::vector<float> got(ids.size()*width + 2, 12345.f);
    auto matches = [&](size_t n) {
        if (got.front() != 12345.f || got[1+n*width] != 12345.f) return false;
        for (size_t i = 0; i < n; ++i)
            if (!std::equal(oracle.data()+ids[i]*width, oracle.data()+(ids[i]+1)*width,
                            got.data()+1+i*width)) return false;
        return true;
    };
    t.gather(ids.data(), got.data()+1);
    check(matches(16), "single gather values and bounds");
    std::fill(got.begin(), got.end(), 12345.f);
    check(t.issue(ids.data()) && t.collect(got.data()+1, err) && matches(16), "issue/collect values and bounds");
    std::fill(got.begin(), got.end(), 12345.f);
    check(t.gather_batch(ids.data(), 2, got.data()+1, err) && matches(32), "batch gather values and bounds");
    t.close();
    check(t.head_dim() == PLE_HEAD_DIM, "close resets to legacy width");
}
// Real artifact witness: metadata-driven hash, row offsets and 128-float
// output. The independently calculated oracle reads raw GGUF bytes.
int real(const std::string& path) {
    const auto m = strata::GgufModel::open(path);
    strata::core::Qwen4A3BLayout q;
    std::string err;
    if (!strata::core::qwen4_a3b_preflight(m, q, err)) {
        std::fprintf(stderr, "%s\n", err.c_str()); return 1;
    }
    const auto c = strata::core::qwen4_a3b_ple_consts(q);
    constexpr int n = 4;
    const int32_t tokens[n] = {23, 248044, 55, 74};
    const int32_t prev[2*n] = {-1,-1, 0,23, 23,248044, 248044,55};
    std::array<uint32_t, n*PLE_N_HEADS> ids{};
    ngram_rows(tokens, prev, n, c, ids.data());
    size_t shard = 0;
    const auto* table = m.find("per_layer_token_embd.weight", &shard);
    const auto* bytes = m.shard(shard).tensor_data(*table);
    constexpr int width = 128, rb = 72;
    const int cb[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    std::vector<float> oracle(ids.size()*width);
    for (int i = 0; i < n; ++i) {
        const uint64_t recent = prev[2*i+1] < 0 || prev[2*i+1] == 248044 ? 248044 : prev[2*i+1];
        const uint64_t older = recent == 248044 || prev[2*i] < 0 || prev[2*i] == 248044 ? 248044 : prev[2*i];
        const uint64_t mixed2 = (uint64_t)tokens[i]*q.ple_multipliers[0] ^ recent*q.ple_multipliers[1];
        const uint64_t mixed3 = mixed2 ^ older*q.ple_multipliers[2];
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            const size_t j = i*PLE_N_HEADS+h;
            const uint64_t id = q.ple_offsets[h] + (h < 8 ? mixed2 : mixed3) % q.ple_vocab[h];
            if (id != ids[j]) { std::fprintf(stderr, "hash mismatch at %zu\n", j); return 1; }
            const uint8_t* src = bytes + id*rb;
            for (int b = 0; b < 4; ++b) {
                const auto* block = src + b*18;
                const uint16_t bits = (uint16_t)block[0] | ((uint16_t)block[1] << 8);
                const unsigned exp = (bits >> 10) & 31, mant = bits & 1023;
                if (exp == 31) { std::fprintf(stderr, "nonfinite IQ4_NL scale\n"); return 1; }
                float scale = exp ? std::ldexp((float)(1024+mant), (int)exp-25)
                                  : std::ldexp((float)mant, -24);
                if (bits & 0x8000) scale = -scale;
                for (int k = 0; k < 16; ++k) {
                    oracle[j*width+b*32+k] = scale*cb[block[2+k]&15];
                    oracle[j*width+b*32+k+16] = scale*cb[block[2+k]>>4];
                }
            }
        }
    }
    PleTable t;
    PleIoOptions opts;
    opts.head_dim = width;
    opts.mode = PleIo::Mmap;
    if (!t.open(m.shard(shard).path(), err, opts)) {
        std::fprintf(stderr, "%s\n", err.c_str()); return 1;
    }
    std::vector<float> got(oracle.size()+2, 12345.f);
    check(t.gather_batch(ids.data(), n, got.data()+1, err) &&
          got.front() == 12345.f && got.back() == 12345.f &&
          std::equal(oracle.begin(), oracle.end(), got.begin()+1),
          "real Qwen4: 64 hash rows / 8192 values / bounds");
    return fails ? 1 : 0;
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--real") {
        try { return real(argv[2]); }
        catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
    }
    Temp t;
    test_width(t.dir, 160);
    test_width(t.dir, 128);
    return fails ? 1 : 0;
}
