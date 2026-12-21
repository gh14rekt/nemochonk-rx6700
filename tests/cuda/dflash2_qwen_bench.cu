// Stand-alone gfx906 correctness + latency runner. The NumPy export format and
// invocation are in the lab's dflash2-native/make_oracle.py and report.
#include "dflash2_qwen.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace df = strata::core::dflash2_qwen;
namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
struct Buffer {
    float *device = nullptr, *host = nullptr;
    explicit Buffer(size_t n) {
        check(cudaMalloc(reinterpret_cast<void**>(&device), n * sizeof(float)), "allocate tap staging device buffer");
        try { check(cudaMallocHost(reinterpret_cast<void**>(&host), n * sizeof(float)), "allocate tap staging host buffer"); }
        catch (...) { (void)cudaFree(device); throw; }
    }
    ~Buffer() { (void)cudaFreeHost(host); (void)cudaFree(device); }
    Buffer(const Buffer&) = delete;
};
struct Events {
    cudaEvent_t start = nullptr, stop = nullptr;
    Events() {
        check(cudaEventCreate(&start), "create start event");
        try { check(cudaEventCreate(&stop), "create stop event"); }
        catch (...) { (void)cudaEventDestroy(start); throw; }
    }
    ~Events() { (void)cudaEventDestroy(start); (void)cudaEventDestroy(stop); }
};

std::ifstream open(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    return f;
}
template <class T> void read(std::istream& f, T* p, size_t n) {
    if (!f.read(reinterpret_cast<char*>(p), n * sizeof(T))) throw std::runtime_error("short benchmark input read");
}
template <class T> T read(std::istream& f) { T x; read(f, &x, 1); return x; }
std::streamoff length(std::ifstream& f) { f.seekg(0, std::ios::end); return f.tellg(); }
constexpr size_t tap_bytes = df::kTapWidth * sizeof(float);
constexpr int batch = 128;

void append_from_file(df::Drafter& d, std::ifstream& taps, int64_t first, int64_t end, Buffer& buf) {
    taps.seekg(first * tap_bytes);
    for (int64_t p = first; p < end; p += batch) {
        const int b = int(std::min<int64_t>(batch, end - p));
        read(taps, buf.host, size_t(b) * df::kTapWidth);
        check(cudaMemcpyAsync(buf.device, buf.host, b * tap_bytes, cudaMemcpyHostToDevice, d.stream()), "upload fixture taps");
        d.context(buf.device, p, b);
        check(cudaStreamSynchronize(d.stream()), "complete fixture append");
    }
}

struct Metrics {
    int blocks = 0, exact = 0, steps = 0, correct = 0, same_sets = 0, overlap = 0;
    double hidden_rel = 0, worst_rel = 0, max_logit = 0;
    void add(const df::Result& r, const int32_t* tokens, const int32_t* ids, const float* logits,
             const float* hidden, const float* reference) {
        ++blocks;
        exact += std::equal(tokens, tokens + r.steps, r.tokens.begin());
        steps += r.steps;
        for (int t = 0; t < r.steps; ++t) {
            if (r.prob[t] != 1.f) throw std::runtime_error("wrong greedy proposal probability");
            correct += r.tokens[t] == tokens[t];
            const int base = t * df::kTop;
            const auto* row = r.top_ids.data() + base;
            if (std::find(row, row + df::kTop, r.tokens[t]) == row + df::kTop)
                throw std::runtime_error("proposal absent from top-16");
            int common = 0;
            for (int i = 0; i < df::kTop; ++i) {
                const float u = r.unary[base + i];
                if (row[i] < 0 || row[i] >= df::kVocab || !std::isfinite(u) ||
                    std::find(row, row + i, row[i]) != row + i ||
                    (i && (u > r.unary[base + i - 1] || (u == r.unary[base + i - 1] && row[i] < row[i - 1]))))
                    throw std::runtime_error("invalid candidate row");
                const auto* found = std::find(ids + base, ids + base + df::kTop, row[i]);
                if (found != ids + base + df::kTop) {
                    ++common;
                    max_logit = std::max(max_logit, std::abs(double(u) - logits[found - ids]));
                }
            }
            same_sets += common == df::kTop;
            overlap += common;
        }
        double norm = 0, err = 0;
        for (int j = 0; j < (r.steps + 1) * df::kWidth; ++j) {
            if (!std::isfinite(hidden[j]) || !std::isfinite(reference[j])) throw std::runtime_error("nonfinite hidden value");
            const double v = reference[j], diff = hidden[j] - v;
            norm += v * v;
            err += diff * diff;
        }
        const double rel = std::sqrt(err / std::max(norm, 1e-30));
        hidden_rel += rel;
        worst_rel = std::max(worst_rel, rel);
    }
    void print(const std::string& key, int b) const {
        std::cout << "PARITY " << key << " B=" << b << " exact_blocks=" << exact << '/' << blocks
                  << " exact_ids=" << correct << '/' << steps << " exact_sets=" << same_sets << '/' << steps
                  << " top16_overlap=" << overlap << '/' << steps * df::kTop
                  << " hidden_rel_mean=" << hidden_rel / blocks << " hidden_rel_max=" << worst_rel
                  << " logit_abs_max=" << max_logit << '\n';
    }
};

void validate(df::Drafter& d, const std::string& stem, const std::string& path,
              std::array<Metrics, df::kBlock + 1>& all) {
    auto f = open(path);
    auto taps = open(stem + ".taps.f32");
    auto ids = open(stem + ".ids.bin");
    const auto n = length(ids) / sizeof(int32_t);
    if (n == 0 || length(ids) != n * sizeof(int32_t) || length(taps) != n * tap_bytes)
        throw std::runtime_error("mismatched fixture lengths");
    char magic[8];
    read(f, magic, sizeof(magic));
    if (std::memcmp(magic, "Q38DF2\0\0", 8)) throw std::runtime_error("bad oracle magic");
    const unsigned count = read<uint32_t>(f);
    int64_t next = read<uint32_t>(f);
    if (!count) throw std::runtime_error("empty oracle");
    std::array<Metrics, df::kBlock + 1> metrics{};
    Buffer staged(batch * df::kTapWidth);
    d.reset();
    for (unsigned i = 0; i < count; ++i) {
        const int64_t pos = read<uint32_t>(f);
        const int b = read<uint32_t>(f), token = read<uint32_t>(f);
        if (pos < next || b < 2 || b > df::kBlock || pos + b > int64_t(n))
            throw std::runtime_error("invalid oracle position or block width");
        ids.seekg(pos * sizeof(int32_t));
        if (token != read<int32_t>(ids)) throw std::runtime_error("oracle and fixture anchors differ");
        int32_t proposals[df::kBlock - 1], top[(df::kBlock - 1) * df::kTop];
        float logit[(df::kBlock - 1) * df::kTop], expected[df::kWidth * df::kBlock], actual[df::kWidth * df::kBlock];
        read(f, proposals, b - 1);
        read(f, top, (b - 1) * df::kTop);
        read(f, logit, (b - 1) * df::kTop);
        read(f, expected, b * df::kWidth);
        if (pos > next) append_from_file(d, taps, next, pos, staged);
        next = pos;
        const auto r = d.ask(token, pos, b, nullptr, actual);
        metrics[b].add(r, proposals, top, logit, actual, expected);
        all[b].add(r, proposals, top, logit, actual, expected);
    }
    if (f.peek() != EOF) throw std::runtime_error("extra oracle data");
    const auto name = stem.substr(stem.find_last_of('/') + 1);
    for (int b = 2; b <= df::kBlock; ++b) if (metrics[b].blocks) metrics[b].print(name, b);
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const auto n = values.size();
    return (values[n / 2] + values[(n - 1) / 2]) / 2;
}

#ifdef STRATA_DFLASH2_INSPECT
void tile_parity(df::Drafter& d, const std::string& stem, int reps) {
    auto ids = open(stem + ".ids.bin"), start = open(stem + ".start"), taps = open(stem + ".taps.f32");
    const auto n = length(ids) / sizeof(int32_t);
    int64_t anchor;
    constexpr int w = df::kWindow, b = df::kBlock;
    if (reps < 3 || !(start >> anchor) || anchor < w || std::max<int64_t>(anchor, 2*w+1) + 1 >= int64_t(n) ||
        length(taps) != n * tap_bytes) throw std::invalid_argument("tile parity needs two rings, anchor and >=3 asks per arm");
    Buffer buf(batch * df::kTapWidth);
    std::vector<float> hidden(b * df::kWidth), reference(hidden.size());
    // Cross a 32-key attention partition and both physical ring seams.
    const int64_t positions[] = {8, 23, 24, 25, w-1, w, w+1, 2*w-1, 2*w, 2*w+1, anchor};
    for (auto p : positions) {
        ids.seekg(p * sizeof(int32_t));
        const auto token = read<int32_t>(ids);
        df::Result ref{};
        for (bool tiled : {false, true}) {
            d.begin_tile_probe(tiled);
            // Exactly one B8 context append, even when the prefix ends on a batch boundary.
            const auto first = std::max<int64_t>(0, p - w);
            append_from_file(d, taps, first, p - b, buf);
            append_from_file(d, taps, p - b, p, buf);
            for (int i = 0; i < reps; ++i) {
                const auto got = d.ask(token, p, b, nullptr, hidden.data());
                if (!i) d.end_tile_probe();
                const auto fail = [&](const char* field) {
                    throw std::runtime_error(std::string("tile parity ") + field + " pos=" + std::to_string(p) +
                        " tiled=" + std::to_string(tiled) + " ask=" + std::to_string(i));
                };
                if (!tiled && !i) {
                    ref = got;
                    reference = hidden;
                    for (float x : hidden) if (!std::isfinite(x)) fail("nonfinite hidden");
                    for (float x : ref.unary) if (!std::isfinite(x)) fail("nonfinite unary");
                    for (float x : ref.prob) if (!std::isfinite(x)) fail("nonfinite prob");
                }
                if (got.steps != b - 1 || got.tokens != ref.tokens || got.top_ids != ref.top_ids) fail("IDs");
                if (std::memcmp(hidden.data(), reference.data(), hidden.size() * sizeof(float))) fail("hidden");
                if (std::memcmp(got.unary.data(), ref.unary.data(), got.unary.size() * sizeof(float))) fail("unary");
                if (std::memcmp(got.prob.data(), ref.prob.data(), got.prob.size() * sizeof(float))) fail("prob");
            }
        }
        std::cout << "TILE_EXACT pos=" << p << " B=8 asks_per_arm=" << reps
                  << " snapshots=72 rms=12 qkv=5 gu=5 hidden tokens top_ids unary prob" << std::endl;
    }
    std::cout << "TILE_PARITY_PASS positions=" << sizeof(positions)/sizeof(*positions) << std::endl;
}
#endif

void latency(df::Drafter& d, const std::string& stem, int reps, bool head4) {
    constexpr int warmups = 5;
    auto ids = open(stem + ".ids.bin"), start = open(stem + ".start"), taps = open(stem + ".taps.f32");
    int64_t p = 0;
    const auto n = length(ids) / sizeof(int32_t);
    if (!(start >> p) || p < df::kWindow || p + 1 >= int64_t(n) || length(taps) != n * tap_bytes)
        throw std::runtime_error("latency fixture must have a full 2048-row prefix and a non-padding anchor tap");
    ids.seekg(p * sizeof(int32_t));
    const auto token = read<int32_t>(ids);
    Buffer buf(batch * df::kTapWidth);
    d.reset();
    append_from_file(d, taps, p - df::kWindow, p, buf);
    std::cout << "LATENCY fixture=" << stem << " pos=" << p << " ring=" << df::kWindow
              << " window=trtllm reps=" << reps << " warmups=" << warmups << '\n';
    if (head4) {
        d.split_head(true); // allocate before either timing bracket
        for (int b = 2; b <= df::kBlock; ++b) {
            d.split_head(false);
            const auto ref = d.ask(token, p, b);
            for (int pass = 0; pass < 3; ++pass) {
                d.split_head(pass == 1);
                std::vector<double> head, wall, total;
                for (int i = -warmups; i < reps; ++i) {
                    df::Timing t;
                    const auto begin = std::chrono::steady_clock::now();
                    const auto r = d.ask(token, p, b, &t);
                    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
                    if (r.tokens != ref.tokens || r.top_ids != ref.top_ids ||
                        std::memcmp(r.unary.data(), ref.unary.data(), (b - 1) * df::kTop * sizeof(float)) ||
                        std::memcmp(r.prob.data(), ref.prob.data(), (b - 1) * sizeof(float)))
                        throw std::runtime_error("head4 bit mismatch B=" + std::to_string(b) + " pass=" +
                                                 std::to_string(pass) + " sample=" + std::to_string(i));
                    if (i < 0) continue;
                    head.push_back(t.head_ms); total.push_back(t.total_ms); wall.push_back(ms);
                }
                std::cout << "HEAD4 B=" << b << " pass=" << pass << " owners=" << (pass == 1 ? 4 : 1)
                          << " head_ms=" << median(head) << " gpu_ms=" << median(total)
                          << " wall_ms=" << median(wall) << " bitwise=PASS\n";
            }
        }
        return;
    }
    for (int b : {2, 4, 6, 8}) {
        for (int i = 0; i < warmups; ++i) (void)d.ask(token, p, b);
        std::vector<double> layers, head, selector, total, wall;
        for (int i = 0; i < reps; ++i) {
            df::Timing t;
            const auto begin = std::chrono::steady_clock::now();
            (void)d.ask(token, p, b, &t);
            wall.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
            layers.push_back(t.layers_ms); head.push_back(t.head_ms);
            selector.push_back(t.selector_ms); total.push_back(t.total_ms);
        }
        std::cout << "ASK B=" << b << " gpu_ms=" << median(total) << " layers_ms=" << median(layers)
                  << " head_ms=" << median(head) << " selector_ms=" << median(selector)
                  << " wall_ms=" << median(wall) << '\n';
    }
    // Keep input GPU-resident and use the same 128 real tap rows for every variant.
    const int64_t src = std::min<int64_t>(p, n - batch);
    taps.seekg(src * tap_bytes);
    read(taps, buf.host, batch * df::kTapWidth);
    check(cudaMemcpyAsync(buf.device, buf.host, batch * tap_bytes, cudaMemcpyHostToDevice, d.stream()), "stage context timing rows");
    Events e;
    for (int rows : {1, 8, batch}) {
        for (int i = 0; i < warmups; ++i) { d.context(buf.device, p, rows); p += rows; }
        std::vector<double> times;
        for (int i = 0; i < reps; ++i) {
            check(cudaEventRecord(e.start, d.stream()), "record context start");
            d.context(buf.device, p, rows); p += rows;
            check(cudaEventRecord(e.stop, d.stream()), "record context stop");
            check(cudaEventSynchronize(e.stop), "complete timed context append");
            float ms = 0;
            check(cudaEventElapsedTime(&ms, e.start, e.stop), "time context append");
            times.push_back(ms);
        }
        std::cout << "CONTEXT rows_per_call=" << rows << " gpu_ms=" << median(times)
                  << " gpu_ms_per_row=" << median(times) / rows << '\n';
    }
}

using Histogram = std::array<std::array<int, df::kBlock>, df::kBlock + 1>;
#ifdef STRATA_DFLASH2_INSPECT
template <class T> void write(std::ostream& f, const T* values, size_t n) {
    if (!f.write(reinterpret_cast<const char*>(values), n * sizeof(T))) throw std::runtime_error("short study output write");
}
template <class T> void write(std::ostream& f, T value) { write(f, &value, 1); }

void inspect(df::Drafter& d, const std::string& stem, const std::string& path, int anchors, int reps, int frozen = -1) {
    if (df::kWidth != 2048) throw std::invalid_argument("study requires Qwen4 width2048");
    if (anchors < 1 || anchors > 120 || reps < 1 || reps > 20 || frozen < -1 || frozen > 2)
        throw std::invalid_argument("study requires 1..120 anchors and 1..20 repeats");
    constexpr int width = 8, steps = width - 1, warmups = 2;
    auto ids_file = open(stem + ".ids.bin"), start = open(stem + ".start"), taps = open(stem + ".taps.f32");
    const auto bytes = length(ids_file);
    const int64_t rows = bytes / sizeof(int32_t);
    int64_t first = 0;
    if (bytes % sizeof(int32_t) || rows > 1000000 || !(start >> first) || first < 0 ||
        first + width > rows || length(taps) != rows * tap_bytes)
        throw std::invalid_argument("invalid study fixture");
    ids_file.seekg(0);
    std::vector<int32_t> ids(rows);
    read(ids_file, ids.data(), rows);
    if (std::any_of(ids.begin(), ids.end(), [](int id) { return id < 0 || id >= df::kVocab; }))
        throw std::invalid_argument("invalid study token ID");
    const int64_t last = std::min<int64_t>(rows - width, first + 119);
    anchors = int(std::min<int64_t>(anchors, last - first + 1));
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot create study output");
    write(out, frozen >= 0 ? "DF2RFIN1" : "DF2STDY1", 8);
    for (uint32_t v : {1u, uint32_t(anchors), uint32_t(width), uint32_t(df::kWidth), uint32_t(df::kInspectRank),
                       uint32_t(df::kInspectTop), uint32_t(reps), uint32_t(warmups), uint32_t(df::kVocab)}) write(out, v);
    write(out, uint64_t(first)); write(out, uint64_t(rows));
    if (frozen >= 0) write(out, uint32_t(frozen));
    Buffer staged(batch * df::kTapWidth);
    d.reset();
    append_from_file(d, taps, std::max<int64_t>(0, first - df::kWindow + 1), first, staged);
    int64_t next = first;
    std::vector<double> all_wall, all_gpu;
    std::array<int, width> histogram{};
    for (int index = 0; index < anchors; ++index) {
        const int64_t pos = anchors == 1 ? first : first + index * (last - first) / (anchors - 1);
        if (pos > next) append_from_file(d, taps, next, pos, staged);
        next = pos;
        std::array<int32_t, width> truth{};
        std::copy_n(ids.data() + pos, width, truth.begin());
        const auto run = [&](df::Timing* timing, float* hidden, df::Result* first_result) {
            if (frozen > 0) return d.ask_refined(truth[0], pos, width, frozen, first_result, timing, hidden);
            const auto result = d.ask(truth[0], pos, width, timing, hidden);
            if (first_result) *first_result = result;
            return result;
        };
        const auto same = [](const df::Result& a, const df::Result& b) {
            return a.tokens == b.tokens && a.top_ids == b.top_ids && a.unary == b.unary && a.prob == b.prob;
        };
        for (int i = 0; i < warmups; ++i) (void)run(nullptr, nullptr, nullptr);
        std::vector<double> timing(size_t(reps) * 5);
        df::Result ordinary, first_pass;
        for (int i = 0; i < reps; ++i) {
            df::Timing t;
            const auto begin = std::chrono::steady_clock::now();
            df::Result first_result;
            const auto r = run(&t, nullptr, &first_result);
            const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
            if (i && (!same(r, ordinary) || !same(first_result, first_pass)))
                throw std::runtime_error("repeated ordinary ask is not deterministic");
            ordinary = r;
            first_pass = first_result;
            const std::array<double, 5> sample{wall, t.total_ms, t.layers_ms, t.head_ms, t.selector_ms};
            std::copy(sample.begin(), sample.end(), timing.begin() + size_t(i) * 5);
            all_wall.push_back(wall); all_gpu.push_back(t.total_ms);
        }
        // The extra ask and all diagnostic passes are outside every timing sample.
        std::array<float, width * df::kWidth> hidden{};
        df::Result first_exported;
        const auto exported = run(nullptr, hidden.data(), &first_exported);
        if (!same(exported, ordinary) || !same(first_exported, first_pass))
            throw std::runtime_error("export ask differs from timed ordinary ask");
        const auto detail = d.inspect_last(truth, width);
        if (frozen >= 0) {
            if (!std::equal(first_pass.tokens.begin(), first_pass.tokens.begin() + frozen, ordinary.tokens.begin()))
                throw std::runtime_error("refinement changed its own frozen proposals");
            // Untimed recurrence check: refinement never appends guessed taps or mutates the committed cache.
            if (!same(d.ask(truth[0], pos, width), first_pass))
                throw std::runtime_error("ordinary ask changed after refinement");
        }
        if (std::any_of(hidden.begin(), hidden.end(), [](float x) { return !std::isfinite(x); }) ||
            std::any_of(detail.projected.begin(), detail.projected.end(), [](float x) { return !std::isfinite(x); }))
            throw std::runtime_error("nonfinite study activation");
        for (int s = 0; s < steps; ++s) {
            const auto* row = detail.top_ids.data() + s * df::kInspectTop;
            const auto* logits = detail.unary.data() + s * df::kInspectTop;
            for (int j = 0; j < df::kInspectTop; ++j)
                if (row[j] < 0 || row[j] >= df::kVocab || !std::isfinite(logits[j]) ||
                    std::find(row, row + j, row[j]) != row + j ||
                    (j && (logits[j] > logits[j - 1] || (logits[j] == logits[j - 1] && row[j] < row[j - 1]))))
                    throw std::runtime_error("invalid diagnostic top64");
            const auto gold = std::find(row, row + df::kInspectTop, truth[s + 1]);
            if ((gold != row + df::kInspectTop) != (detail.gold_rank[s] <= df::kInspectTop) ||
                (gold != row + df::kInspectTop && int(gold - row) + 1 != detail.gold_rank[s]))
                throw std::runtime_error("full-vocabulary gold rank differs from top64");
        }
        int accepted = 0;
        while (accepted < steps && ordinary.tokens[accepted] == truth[accepted + 1]) ++accepted;
        ++histogram[accepted];
        write(out, uint64_t(pos)); write(out, truth.data(), truth.size());
        write(out, ordinary.tokens.data(), steps);
        if (frozen >= 0) write(out, first_pass.tokens.data(), steps);
        write(out, ordinary.top_ids.data(), steps * df::kTop);
        write(out, ordinary.unary.data(), steps * df::kTop); write(out, detail.gold_rank.data(), steps);
        write(out, detail.top_ids.data(), steps * df::kInspectTop); write(out, detail.unary.data(), steps * df::kInspectTop);
        write(out, hidden.data(), hidden.size()); write(out, detail.projected.data(), steps * df::kInspectRank);
        write(out, timing.data(), timing.size());
        std::cout << "INSPECT index=" << index << " pos=" << pos << " prefix=" << accepted << '\n';
    }
    out.close();
    if (!out) throw std::runtime_error("study output close failed");
    std::cout << "PASS STUDY anchors=" << anchors << " B=" << width << " frozen=" << frozen
              << " reps=" << reps << " warmups=" << warmups
              << " wall_ms=" << median(all_wall) << " gpu_ms=" << median(all_gpu) << " histogram=";
    for (int i = 0; i < width; ++i) std::cout << (i ? "," : "") << histogram[i];
    std::cout << '\n';
}
#endif

void acceptance(df::Drafter& d, const std::string& stem, Histogram& all) {
    auto ids_file = open(stem + ".ids.bin"), start = open(stem + ".start"), taps = open(stem + ".taps.f32");
    const auto bytes = length(ids_file);
    const int64_t n = bytes / sizeof(int32_t);
    int64_t p = 0;
    if (bytes % sizeof(int32_t) || n < 2 || !(start >> p) || p < 0 || p >= n - 1 || length(taps) != n * tap_bytes)
        throw std::runtime_error("invalid acceptance trajectory");
    ids_file.seekg(0);
    std::vector<int32_t> ids(n);
    read(ids_file, ids.data(), n);
    if (std::any_of(ids.begin(), ids.end(), [](int id) { return id < 0 || id >= df::kVocab; }))
        throw std::runtime_error("invalid trajectory token ID");
    Buffer staged(batch * df::kTapWidth);
    d.reset();
    append_from_file(d, taps, std::max<int64_t>(0, p - df::kWindow + 1), p, staged);
    Histogram hist{};
    const int64_t stop = std::min<int64_t>(p + 160, n - 1);
    for (; p < stop; ++p) {
        for (int b : {2, 4, 8}) {
            if (p + b > n) continue;  // Same width-specific stops as accept_study.py.
            const auto res = d.ask(ids[p], p, b);
            int accepted = 0;
            while (accepted < b - 1 && res.tokens[accepted] == ids[p + accepted + 1]) ++accepted;
            ++hist[b][accepted];
            ++all[b][accepted];
        }
        if (p + 1 < stop) append_from_file(d, taps, p, p + 1, staged);
    }
    const auto name = stem.substr(stem.find_last_of('/') + 1);
    for (int b : {2, 4, 8}) {
        int count = 0, sum = 0;
        for (int i = 0; i < b; ++i) { count += hist[b][i]; sum += i * hist[b][i]; }
        std::cout << "ACCEPT " << name << " B=" << b << " N=" << count << " sum=" << sum
                  << " mean=" << (count ? double(sum) / count : 0) << " hist=";
        for (int i = 0; i < b; ++i) std::cout << (i ? "," : "") << hist[b][i];
        std::cout << std::endl;
    }
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc==4 && std::string(argv[3])=="causal") {
        check(cudaSetDevice(0),"device");
        df::Borrow borrow; borrow.host_embed=true;
        df::Drafter d(argv[1],argv[2],0,borrow);
        Buffer taps(128*df::kTapWidth),full(8*df::kWidth),sub(8*df::kWidth);
        int pos=0;
        for (int p : {0, 1, 25, 31, 32, 33, 2041, 2047, 2048, 2049, 2079, 4097}) {
            while (pos<p) {
                int n=std::min(p-pos,128);
                for(int i=0;i<n*df::kTapWidth;++i) taps.host[i]=std::sin((i+pos*df::kTapWidth)*0.043);
                check(cudaMemcpy(taps.device,taps.host,n*tap_bytes,cudaMemcpyHostToDevice),"tap copy");
                d.context(taps.device,pos,n);
                check(cudaDeviceSynchronize(),"complete");pos+=n;
            }
            auto a=d.ask(311+p,p,8,nullptr,full.host);
            for (int b = 2; b <= 8; ++b) {
                auto z=d.ask(311+p,p,b,nullptr,sub.host);
                for (int i=0;i<b*df::kWidth;++i)
                    if (!std::isfinite(sub.host[i]) || full.host[i]!=sub.host[i])
                        throw std::runtime_error("hidden causal prefix at "+std::to_string(p)+"/"+std::to_string(b));
                for (int j=0;j<b-1;++j) if (a.tokens[j]!=z.tokens[j]) throw std::runtime_error("proposal");
                for (int j=0;j<(b-1)*df::kTop;++j)
                    if (a.top_ids[j]!=z.top_ids[j] || a.unary[j]!=z.unary[j] || !std::isfinite(z.unary[j]))
                        throw std::runtime_error("top/logit");
            }
            std::cout << "PREFIX_OK p=" << p << " top=" << df::kTop << std::endl;
        }
        return 0;
    }
    const bool val = argc >= 4 && std::string(argv[3]) == "validate";
    const bool head4 = argc == 6 && std::string(argv[3]) == "head4";
    const bool bench = head4 || (argc == 6 && std::string(argv[3]) == "latency");
#ifdef STRATA_DFLASH2_INSPECT
    const bool parity = argc == 6 && std::string(argv[3]) == "parity";
#else
    constexpr bool parity = false;
#endif
    const bool study = argc >= 5 && std::string(argv[3]) == "accept";
    const bool inspection = argc == 8 && std::string(argv[3]) == "inspect";
    const bool refinement = argc == 9 && std::string(argv[3]) == "refine";
    if ((!val || argc < 6 || argc % 2) && !bench && !parity && !study && !inspection && !refinement) {
        std::cerr << "usage: " << argv[0] << " DRAFT_GGUF TARGET_SHARD validate TAP_STEM ORACLE [TAP_STEM ORACLE ...]\n"
                  << "       " << argv[0] << " DRAFT_GGUF TARGET_SHARD latency|head4|parity TAP_STEM REPS\n"
                  << "       " << argv[0] << " DRAFT_GGUF TARGET_SHARD accept TAP_STEM [TAP_STEM ...]\n"
                  << "       " << argv[0] << " DRAFT_GGUF TARGET_SHARD inspect TAP_STEM OUTPUT ANCHORS REPS\n"
                  << "       " << argv[0] << " DRAFT_GGUF TARGET_SHARD refine TAP_STEM OUTPUT ANCHORS REPS FROZEN\n";
        return 2;
    }
    const int device = head4 ? 3 : 0;
    check(cudaSetDevice(device), "set benchmark device");
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, device), "read GPU properties");
    std::cout << "DEVICE " << props.name << " arch=" << props.gcnArchName << " wave=" << props.warpSize
              << " draft=" << argv[1] << '\n' << std::setprecision(8);
    size_t free_before = 0, free_after = 0, mem_total = 0;
    check(cudaMemGetInfo(&free_before, &mem_total), "read free VRAM");
    df::Borrow borrow;
    borrow.host_embed = head4 || inspection || refinement;
    df::Drafter model(argv[1], argv[2], device, borrow);
    check(cudaMemGetInfo(&free_after, &mem_total), "read initialized free VRAM");
    std::cout << "VRAM init_delta_bytes=" << (int64_t(free_before) - int64_t(free_after)) << '\n';
#ifdef STRATA_DFLASH2_INSPECT
    if (inspection || refinement) {
        const auto parse = [](const char* x) {
            size_t n = 0;
            int v = std::stoi(x, &n);
            if (n != std::strlen(x)) throw std::invalid_argument("invalid study integer");
            return v;
        };
        inspect(model, argv[4], argv[5], parse(argv[6]), parse(argv[7]), refinement ? parse(argv[8]) : -1);
        return 0;
    }
#endif
    if (study) {
        Histogram all{};
        for (int i = 4; i < argc; ++i) acceptance(model, argv[i], all);
        for (int b : {2, 4, 8}) {
            int count = 0, sum = 0;
            for (int i = 0; i < b; ++i) { count += all[b][i]; sum += i * all[b][i]; }
            std::cout << "ACCEPT ALL B=" << b << " N=" << count << " sum=" << sum
                      << " mean=" << (count ? double(sum) / count : 0) << " hist=";
            for (int i = 0; i < b; ++i) std::cout << (i ? "," : "") << all[b][i];
            std::cout << '\n';
        }
        return 0;
    }
    if (val) {
        std::array<Metrics, df::kBlock + 1> all{};
        for (int i = 4; i < argc; i += 2) validate(model, argv[i], argv[i + 1], all);
        bool pass = true;
        for (int b = 2; b <= df::kBlock; ++b) {
            const auto& m = all[b];
            if (!m.blocks) continue;
            m.print("ALL", b);
            pass &= m.exact >= 0.9 * m.blocks && m.overlap >= 0.98 * m.steps * df::kTop && m.worst_rel <= 0.01;
        }
        std::cout << (pass ? "PASS" : "FAIL") << " (>=90% exact blocks, >=98% top-16 overlap, <=1% max hidden relative L2)\n";
        return pass ? 0 : 1;
    }
    size_t parsed = 0;
    const int reps = std::stoi(argv[5], &parsed);
    if (parsed != std::strlen(argv[5]) || reps < 1 || reps > 10000) throw std::invalid_argument("REPS must be in 1..10000");
#ifdef STRATA_DFLASH2_INSPECT
    if (parity) { tile_parity(model, argv[4], reps); return 0; }
#endif
    latency(model, argv[4], reps, head4);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "dflash2_qwen_bench: " << e.what() << '\n';
    return 1;
}
