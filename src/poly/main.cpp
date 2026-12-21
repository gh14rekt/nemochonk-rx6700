// src/poly/main.cpp - strata-poly: Inkling-2-Mini from its GGUF.
//
//   strata-poly --model M.gguf --tokens 1,2,3 [--max-new N]   one prompt; prints the generated ids
//   strata-poly --model M.gguf --serve                        the line protocol serve/server.py speaks
//
// The protocol is the one `strata --serve` speaks (src/program/generate.cpp): GEN, GENI for a prompt with pictures,
// STOP and QUIT in, and RESUME, PP, T, DONE and ERR out.
#include "strata/core/runtime_config.hpp"
#include "conversations.hpp"
#include "engine.hpp"
#include "guesses.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// The scalar reference must also use separately rounded operations.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__FAST_MATH__) && \
    (!defined(__FINITE_MATH_ONLY__) || !__FINITE_MATH_ONLY__) && !defined(__FMA__) && !defined(__FMA4__)
#define STRATA_POLY_HAVE_AVX2_SAMPLE 1
#include <immintrin.h>
#endif


#ifndef STRATA_VERSION
#define STRATA_VERSION "dev"
#endif

namespace {

using strata::poly::CacheOptions;
using strata::poly::Conversations;
using strata::poly::Engine;
using strata::poly::Guesses;
using strata::poly::KvFmt;
using strata::poly::LogitShards;
using strata::poly::Options;
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// serve() saves the experts' use after its first answer and then after an answer when the last save is this long
// ago, and not only when it is told to quit: a server that is ended on Windows takes its engine with it at once.
// A save is a file of some 40 KB and a rename.
constexpr double kProfileSaveMs = 10000.0;

// The most tokens of a window whose guesses are the block's: the token the model has and three guesses, each
// from the one before.  A repeat of the conversation may fill a longer window (Options::window), and so may a
// model whose guesses come together (Engine::guesses_at_once()).
constexpr int kBlockWindow = 4;

// A window longer than that is for a copy: a repeat of the conversation whose match is this many tokens or more.
// A repeat of a few tokens is in any text, and what followed it there is seldom what follows here for long.
constexpr int kCopyMatch = 8;

struct Sampling {
    float temperature = 0.f;   // 0: the most likely token
    float top_p = 1.f, min_p = 0.f;
    int top_k = 20;            // 0: no limit
    int penalty_last_n = 0;
    float penalty_repeat = 1.f, penalty_freq = 0.f, penalty_present = 0.f;
    unsigned long long seed = 0;
};

// llama.cpp's sampler chain in its default order: penalties, top-k, top-p, min-p, temperature, then the draw.
class Sampler {
public:
    int pick(const float* logits, int n_vocab, const Sampling& s, const std::vector<int32_t>& history,
             std::mt19937_64& rng) {
        return pick(LogitShards(logits, n_vocab), n_vocab, s, history, rng);
    }
    int pick(LogitShards logits, int n_vocab, const Sampling& s, const std::vector<int32_t>& history,
             std::mt19937_64& rng) {
        if (penalizes(s)) {
            pen_.resize((size_t) n_vocab);
            logits.copy(0, n_vocab, pen_.data());
            penalize(s, history);
            logits = {pen_.data(), n_vocab};
        }
        if (s.temperature <= 0.f) return greedy(logits, n_vocab);
        const size_t k = s.top_k > 0 ? std::min((size_t) s.top_k, (size_t) n_vocab) : (size_t) n_vocab;
        // Nothing cut (top_k 0 or the whole vocabulary, top_p 1, min_p 0): the draw is over every token, so it needs
        // no order.  A heap of the whole vocabulary took 19.5 ms a token on a Ryzen 7 5700X, this one pass 0.3 ms.
        if (k == (size_t) n_vocab && s.top_p >= 1.f && s.min_p <= 0.f) {
#if defined(STRATA_POLY_HAVE_AVX2_SAMPLE)
            static const bool avx2 = [] {
                const char* value = std::getenv("STRATA_POLY_AVX2_SAMPLE");
                return ((value && std::strcmp(value, "1") == 0) || mt_sample_threads() > 0) &&
                       __builtin_cpu_supports("avx2");
            }();
            if (avx2) return draw_all<true>(logits, n_vocab, s, rng, sample_pool(n_runs(n_vocab)));
#endif
            return draw_all(logits, n_vocab, s, rng);
        }

#if defined(STRATA_POLY_HAVE_AVX2_SAMPLE)
        if (s.temperature > 0.f && n_vocab > 0 && filtered_sample_enabled() &&
            fast_candidates(logits, n_vocab, k, s)) return draw_filtered(s, rng);
#endif
        stock_candidates(logits, n_vocab, k);
        return draw_filtered(s, rng);
    }

private:
    struct Cand {
        float logit;
        int id;
    };

    static constexpr auto by_logit = [](const Cand& a, const Cand& b) {
        return a.logit != b.logit ? a.logit > b.logit : a.id < b.id;
    };

    void stock_candidates(LogitShards logits, int n_vocab, size_t k) {
        // The k best, the best first and of equals the lower id.  A token is a candidate only when it beats the
        // worst of the k so far, which is the heap's first; most of a vocabulary never does.
        cand_.clear();
        int off = 0;
        logits.spans(0, n_vocab, [&](const float* p, int n) {
            for (int j = 0; j < n; ++j) {
                const int i = off + j;
                if (cand_.size() == k) {
                    if (!(p[j] > cand_.front().logit)) continue;   // an equal with a higher id is no better
                    std::pop_heap(cand_.begin(), cand_.end(), by_logit);
                    cand_.back() = {p[j], i};
                } else {
                    cand_.push_back({p[j], i});
                }
                std::push_heap(cand_.begin(), cand_.end(), by_logit);
            }
            off += n;
        });
        std::sort_heap(cand_.begin(), cand_.end(), by_logit);
    }

    int draw_filtered(const Sampling& s, std::mt19937_64& rng) {
        if (s.top_p < 1.f) {
            softmax();
            double cum = 0.0;
            size_t keep = cand_.size();
            for (size_t i = 0; i < cand_.size(); ++i) {
                cum += p_[i];
                if (cum >= s.top_p) {
                    keep = i + 1;
                    break;
                }
            }
            cand_.resize(keep);
        }
        if (s.min_p > 0.f) {
            const float floor = cand_[0].logit + std::log(s.min_p);
            size_t keep = 1;
            while (keep < cand_.size() && cand_[keep].logit >= floor) ++keep;
            cand_.resize(keep);
        }
        for (Cand& c : cand_) c.logit /= s.temperature;
        softmax();
        return cand_[std::discrete_distribution<size_t>(p_.begin(), p_.end())(rng)].id;
    }

    static constexpr int kSumRun = 4096;

    static int greedy(const LogitShards& logits, int n) {
        if (!logits.split()) return strata::poly::most_likely(logits.ptr[0], n);
        float best = -INFINITY;
        int id = -1, off = 0;
        logits.spans(0, n, [&](const float* p, int m) {
            for (int i = 0; i < m; ++i)
                if (p[i] > best || (id < 0 && p[i] == best)) best = p[i], id = off + i;
            off += m;
        });
        return std::max(id, 0);
    }

    // e^x for x <= 0 to float precision (relative error ~1e-7): 2^n 2^f, |f| <= 1/2, f's series to the 7th term.  A
    // loop of it vectorizes where std::exp's calls do not.
    static float exp_below_0(float x) {
        if (!(x >= -87.f)) return 0.f;   // below float's range, and -inf (a token logit_bias took out)
        const float t = x * 1.44269504089f;
        const float n = (t + 12582912.f) - 12582912.f;   // t rounded to the nearest integer
        const float f = (t - n) * 0.69314718056f;
        float p = 1.f / 5040.f;
        p = p * f + 1.f / 720.f;
        p = p * f + 1.f / 120.f;
        p = p * f + 1.f / 24.f;
        p = p * f + 1.f / 6.f;
        p = p * f + 0.5f;
        p = p * f + 1.f;
        p = p * f + 1.f;
        const int32_t bits = ((int32_t) n + 127) << 23;
        float scale;
        std::memcpy(&scale, &bits, sizeof(scale));
        return p * scale;
    }

    static double finish_run(const float* q, int i, int end, const double (&lane)[4]) {
        double run = 0.0;
        for (; i < end; ++i) run += q[i];
        for (double v : lane) run += v;
        return run;
    }

#if defined(STRATA_POLY_HAVE_AVX2_SAMPLE)
    friend struct SamplerHostTest;

    static int n_runs(int n) { return n / kSumRun + (n % kSumRun != 0); }

    static int mt_sample_threads() {
        static const int threads = [] {
            const char* e = std::getenv("STRATA_POLY_MT_SAMPLE");
            if (!e || !*e || e[1] != '\0') return 0;
            if (*e == '1') return 4;
            return *e >= '2' && *e <= '8' ? *e - '0' : 0;
        }();
        return threads;
    }

    static bool filtered_sample_enabled() {
        static const bool enabled = [] {
            const char* e = std::getenv("STRATA_POLY_MT_FILTER_SAMPLE");
            if (!e || std::strcmp(e, "1") != 0 || !__builtin_cpu_supports("avx2")) return false;
            std::fprintf(stderr, "strata-poly: STRATA_POLY_MT_FILTER_SAMPLE=1 (exact filtered sampling)\n");
            return true;
        }();
        return enabled;
    }

    static void replace_worst(std::vector<Cand>& heap, float v, int id) {
        std::pop_heap(heap.begin(), heap.end(), by_logit);
        heap.back() = {v, id};
        std::push_heap(heap.begin(), heap.end(), by_logit);
    }

    __attribute__((target("avx2,no-fma")))
    static bool top_k_span(const float* p, int n, int at, std::vector<Cand>& heap) {
        auto worst = _mm256_set1_ps(heap.front().logit);
        int j = 0;
        for (; j <= n - 8; j += 8) {
            const auto v = _mm256_loadu_ps(p + j);
            if (_mm256_movemask_ps(_mm256_cmp_ps(v, v, _CMP_UNORD_Q))) return false;
            unsigned mask = _mm256_movemask_ps(_mm256_cmp_ps(v, worst, _CMP_GT_OQ));
            if (!mask) continue;
            do {
                const int i = j + std::countr_zero(mask);
                // Earlier lanes may have raised the threshold. It never decreases.
                if (p[i] > heap.front().logit) replace_worst(heap, p[i], at + i);
                mask &= mask - 1;
            } while (mask);
            worst = _mm256_set1_ps(heap.front().logit);
        }
        for (; j < n; ++j) {
            if (std::isnan(p[j])) return false;
            if (p[j] > heap.front().logit) replace_worst(heap, p[j], at + j);
        }
        return true;
    }

    template <bool Inclusive>
    __attribute__((target("avx2,no-fma")))
    static bool collect_span(const float* p, int n, int at, float threshold, std::vector<Cand>& out) {
        const auto limit = _mm256_set1_ps(threshold);
        int j = 0;
        for (; j <= n - 8; j += 8) {
            const auto v = _mm256_loadu_ps(p + j);
            // The min-p path has already checked the entire row for NaNs in its max pass.
            if constexpr (!Inclusive)
                if (_mm256_movemask_ps(_mm256_cmp_ps(v, v, _CMP_UNORD_Q))) return false;
            unsigned mask = _mm256_movemask_ps(_mm256_cmp_ps(v, limit, Inclusive ? _CMP_GE_OQ : _CMP_GT_OQ));
            for (; mask; mask &= mask - 1) {
                if constexpr (!Inclusive) if (out.size() == out.capacity()) return false;
                const int i = j + std::countr_zero(mask);
                out.push_back({p[i], at + i});
            }
        }
        for (; j < n; ++j) {
            if constexpr (!Inclusive) if (std::isnan(p[j])) return false;
            if (!(Inclusive ? p[j] >= threshold : p[j] > threshold)) continue;
            if constexpr (!Inclusive) if (out.size() == out.capacity()) return false;
            out.push_back({p[j], at + j});
        }
        return true;
    }

    __attribute__((target("avx2,no-fma")))
    static bool checked_max_span(const float* p, int n, float& best) {
        auto mx = _mm256_set1_ps(best);
        int j = 0;
        for (; j <= n - 8; j += 8) {
            const auto v = _mm256_loadu_ps(p + j);
            if (_mm256_movemask_ps(_mm256_cmp_ps(v, v, _CMP_UNORD_Q))) return false;
            mx = _mm256_max_ps(v, mx);
        }
        float lane[8];
        _mm256_storeu_ps(lane, mx);
        for (float v : lane) best = std::max(best, v);
        for (; j < n; ++j) {
            if (std::isnan(p[j])) return false;
            best = std::max(best, p[j]);
        }
        return true;
    }

    __attribute__((target("avx2,no-fma")))
    static int first_equal_span(const float* p, int n, float best) {
        const auto target = _mm256_set1_ps(best);
        int j = 0;
        for (; j <= n - 8; j += 8) {
            const auto v = _mm256_loadu_ps(p + j);
            const unsigned mask = _mm256_movemask_ps(_mm256_cmp_ps(v, target, _CMP_EQ_OQ));
            if (mask) return j + std::countr_zero(mask);
        }
        for (; j < n; ++j) if (p[j] == best) return j;
        return n;
    }

    bool min_p_candidates(LogitShards logits, int n, float min_p) {
        Cand best{-INFINITY, -1};
        bool ordered = true;
        logits.spans(0, n, [&](const float* p, int m) {
            if (ordered) ordered = checked_max_span(p, m, best.logit);
        });
        if (!ordered) return false;
        int at = 0;
        logits.spans(0, n, [&](const float* p, int m) {
            if (best.id < 0) {
                const int i = first_equal_span(p, m, best.logit);
                if (i < m) best = {p[i], at + i};  // preserve the first equal value's bits
            }
            at += m;
        });
        const float floor = best.logit + std::log(min_p);
        cand_.clear();
        if (!(best.logit >= floor)) {
            // Stock min-p always keeps its first candidate, even for unordered or above-max floors.
            cand_.push_back(best);
        } else {
            at = 0;
            logits.spans(0, n, [&](const float* p, int m) {
                collect_span<true>(p, m, at, floor, cand_);
                at += m;
            });
            std::sort(cand_.begin(), cand_.end(), by_logit);
        }
        return true;
    }

    __attribute__((target("avx2,no-fma")))
    static bool has_nan_span(const float* p, int n) {
        int j = 0;
        for (; j <= n - 8; j += 8) {
            const auto v = _mm256_loadu_ps(p + j);
            if (_mm256_movemask_ps(_mm256_cmp_ps(v, v, _CMP_UNORD_Q))) return true;
        }
        for (; j < n; ++j) if (std::isnan(p[j])) return true;
        return false;
    }

    static uint32_t sortable_desc(uint32_t bits, uint32_t zero_max) {
        // Canonicalize only the key: comparisons tie both zero signs (and subnormals with DAZ).
        if ((bits & 0x7fffffffU) <= zero_max) bits = 0;
        // Nonnegatives precede negatives; their IEEE magnitude bits run in the opposite direction.
        return (bits >> 31) ? bits : bits ^ 0x7fffffffU;
    }

    struct RadixCand {
        uint32_t key;
        Cand cand;
    };
    std::vector<RadixCand> radix_, radix_tmp_;

    bool radix_candidates(LogitShards logits, int n) {
        bool unordered = false;
        logits.spans(0, n, [&](const float* p, int m) { unordered = unordered || has_nan_span(p, m); });
        if (unordered) return false;
        radix_.clear();
        radix_.reserve(n);
        radix_tmp_.resize(n);
        size_t pos[4][256]{};
        const uint32_t zero_max = (_mm_getcsr() & _MM_DENORMALS_ZERO_MASK) ? 0x007fffffU : 0;
        int at = 0;
        logits.spans(0, n, [&](const float* p, int m) {
            for (int j = 0; j < m; ++j) {
                const uint32_t key = sortable_desc(std::bit_cast<uint32_t>(p[j]), zero_max);
                radix_.push_back({key, {p[j], at + j}});
                for (int b = 0; b < 4; ++b) ++pos[b][(key >> (8 * b)) & 255];
            }
            at += m;
        });
        // Each pass scatters forward from the previous order, so equal keys retain increasing global IDs.
        for (int b = 0; b < 4; ++b) {
            size_t start = 0;
            for (size_t& bucket : pos[b]) {
                const size_t count = bucket;
                bucket = start;
                start += count;
            }
            for (const auto& c : radix_) radix_tmp_[pos[b][(c.key >> (8 * b)) & 255]++] = c;
            radix_.swap(radix_tmp_);
        }
        cand_.resize(n);
        for (int i = 0; i < n; ++i) cand_[i] = radix_[i].cand;
        return true;
    }

    __attribute__((target("avx2,no-fma")))
    static float max_avx2(const float* logits, int n) {
        float mx = -INFINITY;
        __m256 vmax = _mm256_set1_ps(mx);
        int i = 0;
        // MAXPS prefers its second operand on ties and unordered comparisons, as std::max prefers its first.
        for (; i <= n - 8; i += 8) vmax = _mm256_max_ps(_mm256_loadu_ps(logits + i), vmax);
        float lane[8];
        _mm256_storeu_ps(lane, vmax);
        for (float v : lane) mx = std::max(mx, v);
        for (; i < n; ++i) mx = std::max(mx, logits[i]);
        // Lane order is not id order. The only equal floats with different bits are signed zeroes.
        if (mx == 0.f)
            for (int j = 0; j < n; ++j)
                if (logits[j] == 0.f) return logits[j];
        return mx;
    }

    static float max_avx2_shards(const LogitShards& logits, int at, int n) {
        float mx = -INFINITY;
        logits.spans(at, n, [&](const float* p, int m) { mx = std::max(mx, max_avx2(p, m)); });
        return mx;
    }

    __attribute__((target("avx2,no-fma")))
    static double weight_run_avx2(const float* logits, float* q, int n, float mx, float inv) {
        const __m256 max_logit = _mm256_set1_ps(mx), inv_temp = _mm256_set1_ps(inv);
        __m256d sums = _mm256_setzero_pd();
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256 x = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(logits + i), max_logit), inv_temp);
            const __m256 valid = _mm256_cmp_ps(x, _mm256_set1_ps(-87.f), _CMP_GE_OQ);
            // The same separately rounded operations as exp_below_0; mask before the float-to-int conversion.
            const __m256 t = _mm256_mul_ps(_mm256_and_ps(x, valid), _mm256_set1_ps(1.44269504089f));
            const __m256 bias = _mm256_set1_ps(12582912.f);
            const __m256 rounded = _mm256_sub_ps(_mm256_add_ps(t, bias), bias);
            const __m256 f = _mm256_mul_ps(_mm256_sub_ps(t, rounded), _mm256_set1_ps(0.69314718056f));
            __m256 p = _mm256_set1_ps(1.f / 5040.f);
            for (float c : {1.f / 720.f, 1.f / 120.f, 1.f / 24.f, 1.f / 6.f, 0.5f, 1.f, 1.f})
                p = _mm256_add_ps(_mm256_mul_ps(p, f), _mm256_set1_ps(c));
            const __m256i bits = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(rounded),
                                                                   _mm256_set1_epi32(127)), 23);
            const __m256 weights = _mm256_and_ps(valid, _mm256_mul_ps(p, _mm256_castsi256_ps(bits)));
            _mm256_storeu_ps(q + i, weights);
            // Same four double lanes as the scalar path: the first four ids, then the next four, never combined first.
            sums = _mm256_add_pd(sums, _mm256_cvtps_pd(_mm256_castps256_ps128(weights)));
            sums = _mm256_add_pd(sums, _mm256_cvtps_pd(_mm256_extractf128_ps(weights, 1)));
        }
        for (int j = i; j < n; ++j) q[j] = exp_below_0((logits[j] - mx) * inv);
        if (i + 4 <= n) {
            sums = _mm256_add_pd(sums, _mm256_cvtps_pd(_mm_loadu_ps(q + i)));
            i += 4;
        }
        double lane[4];
        _mm256_storeu_pd(lane, sums);
        return finish_run(q, i, n, lane);
    }
    // The caller is thread 0. Publish each job with a generation; each worker publishes its own result with
    // the same generation. Only idle workers park, so successive passes need not wait for an OS wakeup.
    class SamplePool {
    public:
        explicit SamplePool(int threads) : threads_(threads) {
            try {
                for (int i = 1; i < threads_; ++i) workers_[i].thread = std::thread([this, i] { work(i); });
            } catch (...) {
                stop();
                throw;
            }
        }
        ~SamplePool() { stop(); }

        float max(const float* logits, int n, int nr) { return max(LogitShards(logits, n), n, nr); }
        float max(LogitShards logits, int n, int nr) {
            dispatch({logits, nullptr, nullptr, n, nr});
            float mx = workers_[0].mx;
            // Slices are in token order. Each max_avx2 already chose its first zero on a tie;
            // std::max keeps the first of those slice maxima, even if its zero has a different sign.
            for (int i = 1; i < threads_; ++i) mx = std::max(mx, workers_[i].mx);
            return mx;
        }
        bool prefilter(LogitShards logits, int at, int n, float threshold, std::vector<Cand>& heap) {
            // Bound replay work and allocate on the caller, never in a worker. If a frozen threshold
            // lets too much of a slice through, retry with the moving threshold on the caller.
            for (int i = 0; i < threads_; ++i) workers_[i].filtered.reserve(2048);
            Job job{logits, nullptr, nullptr, n, 0, threshold};
            job.filter_at = at;
            dispatch(job);
            for (int i = 0; i < threads_; ++i) if (!workers_[i].filter_ready) return false;
            // Chunks and survivors are in ID order. The real heap threshold can only rise from the frozen one.
            for (int i = 0; i < threads_; ++i)
                for (const Cand& c : workers_[i].filtered)
                    if (c.logit > heap.front().logit) replace_worst(heap, c.logit, c.id);
            return true;
        }

        void weights(LogitShards logits, float* q, double* runs, int n, int nr, float mx, float inv) {
            dispatch({logits, q, runs, n, nr, mx, inv});
        }

    private:
        struct Job {
            LogitShards logits;
            float* q;
            double* runs;   // null for the max pass
            int n, nr;
            float mx = 0.f, inv = 0.f;
            int filter_at = -1;
        };
        struct alignas(64) Worker {
            std::thread thread;
            std::atomic<uint64_t> done{0};
            float mx = 0.f;
            bool filter_ready = false;
            std::vector<Cand> filtered;
        };
        static constexpr uint64_t kStop = UINT64_MAX;
        static constexpr auto kSpin = std::chrono::microseconds(50);

        void slice(int i) {
            if (job_.filter_at >= 0) {
                auto& worker = workers_[i];
                worker.filtered.clear();
                worker.filter_ready = true;
                const int start = job_.filter_at;
                const int len = job_.n - start;
                int at = start + (int) ((int64_t) len * i / threads_);
                const int end = start + (int) ((int64_t) len * (i + 1) / threads_);
                job_.logits.spans(at, end - at, [&](const float* p, int m) {
                    if (worker.filter_ready)
                        worker.filter_ready = collect_span<false>(p, m, at, job_.mx, worker.filtered);
                    at += m;
                });
                return;
            }
            const int first = job_.nr * i / threads_, last = job_.nr * (i + 1) / threads_;
            const int at = first * kSumRun, end = last == job_.nr ? job_.n : last * kSumRun;
            if (!job_.runs) {
                workers_[i].mx = max_avx2_shards(job_.logits, at, end - at);
            } else {
                float scratch[kSumRun];
                for (int r = first; r < last; ++r) {
                    const int off = r * kSumRun, n = std::min(kSumRun, end - off);
                    job_.runs[r] = weight_run_avx2(job_.logits.run(off, n, scratch), job_.q + off, n, job_.mx, job_.inv);
                }
            }
        }

        void work(int i) {
            uint64_t seen = 0;
            for (;;) {
                uint64_t next = generation_.load(std::memory_order_acquire);
                if (next == seen) {
                    const auto until = Clock::now() + kSpin;
                    do {
                        _mm_pause();
                        next = generation_.load(std::memory_order_acquire);
                    } while (next == seen && Clock::now() < until);
                    if (next == seen) {
                        std::unique_lock<std::mutex> lk(mu_);
                        ++sleeping_;
                        wake_.wait(lk, [&] { return (next = generation_.load(std::memory_order_acquire)) != seen; });
                        --sleeping_;
                    }
                }
                if (next == kStop) return;
                // Inherit the caller's floating-point controls even if they changed since the pool started.
                _mm_setcsr(mxcsr_);
                slice(i);
                workers_[i].done.store(seen = next, std::memory_order_release);
            }
        }

        void publish(uint64_t next) {
            bool notify;
            {
                std::lock_guard<std::mutex> lk(mu_);   // no lost wakeup between a worker's predicate and its wait
                generation_.store(next, std::memory_order_release);
                notify = sleeping_ != 0;
            }
            if (notify) wake_.notify_all();
        }

        void dispatch(Job job) {
            job_ = job;
            mxcsr_ = _mm_getcsr();
            const uint64_t next = generation_.load(std::memory_order_relaxed) + 1;
            publish(next);
            slice(0);
            const auto until = Clock::now() + kSpin;
            for (int i = 1; i < threads_; ++i)
                while (workers_[i].done.load(std::memory_order_acquire) != next) {
                    if (Clock::now() < until) _mm_pause();
                    else std::this_thread::yield();   // also let an oversubscribed worker run
                }
        }

        void stop() {
            publish(kStop);
            for (int i = 1; i < threads_; ++i)
                if (workers_[i].thread.joinable()) workers_[i].thread.join();
        }

        const int threads_;
        Worker workers_[8];
        Job job_{};
        unsigned mxcsr_ = 0;
        alignas(64) std::atomic<uint64_t> generation_{0};
        std::mutex mu_;
        std::condition_variable wake_;
        int sleeping_ = 0;
    };
    std::unique_ptr<SamplePool> sample_pool_;

    SamplePool* sample_pool(int nr) {
        const int threads = mt_sample_threads();
        if (threads == 0 || nr < threads) return nullptr;
        if (!sample_pool_) sample_pool_ = std::make_unique<SamplePool>(threads);
        return sample_pool_.get();
    }
    bool top_k_candidates(LogitShards logits, int n, int k, SamplePool* pool = nullptr) {
        cand_.clear();
        cand_.reserve(k);
        bool ordered = true;
        int at = 0;
        logits.spans(0, k, [&](const float* p, int m) {
            for (int j = 0; ordered && j < m; ++j) {
                ordered = !std::isnan(p[j]);
                if (ordered) cand_.push_back({p[j], at + j});
            }
            at += m;
        });
        if (!ordered) return false;
        std::make_heap(cand_.begin(), cand_.end(), by_logit);
        // Seed a useful threshold before farming out a suffix, if a pool is selected.
        const int end = pool ? std::min(n, std::max(k, k <= 64 ? 8192 : 16384)) : n;
        const auto scan = [&](int count) {
            logits.spans(at, count, [&](const float* p, int m) {
                if (ordered) ordered = top_k_span(p, m, at, cand_);
                at += m;
            });
        };
        scan(end - k);
        if (ordered && end < n && !pool->prefilter(logits, end, n, cand_.front().logit, cand_)) scan(n - end);
        if (!ordered) return false;
        std::sort_heap(cand_.begin(), cand_.end(), by_logit);
        return true;
    }

    bool fast_candidates(LogitShards logits, int n, size_t k, const Sampling& s) {
        if (k < (size_t) n) {
            // Four workers paid off on large rows with small heaps. For larger heaps, serial replay and
            // rechecking a less selective frozen threshold outweighed the shorter scan.
            auto* pool = n >= 131072 && k <= 64 && mt_sample_threads() == 4 ? sample_pool(n_runs(n)) : nullptr;
            return top_k_candidates(logits, n, (int) k, pool);
        }
        if (s.top_p < 1.f) return radix_candidates(logits, n);
        if (s.top_p >= 1.f && s.min_p > 0.f) return min_p_candidates(logits, n, s.min_p);
        return false;
    }

#else
    class SamplePool;
#endif

    // A token with probability softmax(logits / temperature): runs of kSumRun weights and their sums, the draw's run
    // by the runs' sums, its token by the sums in id order inside it.
    template <bool UseAvx2 = false>
    int draw_all(const float* logits, int n_vocab, const Sampling& s, std::mt19937_64& rng,
                 SamplePool* pool = nullptr) {
        return draw_all<UseAvx2>(LogitShards(logits, n_vocab), n_vocab, s, rng, pool);
    }
    template <bool UseAvx2 = false>
    int draw_all(LogitShards logits, int n_vocab, const Sampling& s, std::mt19937_64& rng,
                 [[maybe_unused]] SamplePool* pool = nullptr) {
        float mx = -INFINITY;
#if defined(STRATA_POLY_HAVE_AVX2_SAMPLE)
        const int nr = n_runs(n_vocab);
        if constexpr (UseAvx2) mx = pool ? pool->max(logits, n_vocab, nr) : max_avx2_shards(logits, 0, n_vocab);
        else
#endif
            logits.spans(0, n_vocab, [&](const float* p, int n) {
                for (int i = 0; i < n; ++i) mx = std::max(mx, p[i]);
            });
        const float inv = 1.f / s.temperature;
        // nothing to draw from (every token taken out), or a temperature so small its scale overflows: the most likely
        if (!std::isfinite(mx) || !std::isfinite(inv)) return greedy(logits, n_vocab);
        q_.resize((size_t) n_vocab);
        float* q = q_.data();
        double sum = 0.0;
#if defined(STRATA_POLY_HAVE_AVX2_SAMPLE)
        if (pool) {
            runs_.resize(nr);
            pool->weights(logits, q, runs_.data(), n_vocab, nr, mx, inv);
            // Keep the same order as the single-threaded path, regardless of worker completion order.
            for (double run : runs_) sum += run;
        } else
#endif
        {
            runs_.clear();
            float scratch[kSumRun];
            for (int at = 0; at < n_vocab; at += kSumRun) {
                const int end = std::min(n_vocab, at + kSumRun);
                const float* in = logits.run(at, end - at, scratch);
                double run;
#if defined(STRATA_POLY_HAVE_AVX2_SAMPLE)
                if constexpr (UseAvx2) run = weight_run_avx2(in, q + at, end - at, mx, inv);
                else
#endif
                {
                    for (int i = at; i < end; ++i) q[i] = exp_below_0((in[i - at] - mx) * inv);
                    // in doubles, as the scan below adds them: a run's sum is the mass the scan finds in it.  Four sums
                    // the loop can keep apart: one would wait on each add.
                    double lane[4] = {};
                    int i = at;
                    for (; i + 4 <= end; i += 4)
                        for (int j = 0; j < 4; ++j) lane[j] += q[i + j];
                    run = finish_run(q, i, end, lane);
                }
                runs_.push_back(run);
                sum += run;
            }
        }
        double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * sum;
        size_t r = 0;
        while (r + 1 < runs_.size() && u >= runs_[r]) u -= runs_[r++];
        const int at = (int) r * kSumRun, end = std::min(n_vocab, at + kSumRun);
        double cum = 0.0;
        int last = at;
        for (int i = at; i < end; ++i) {
            if (!(q[i] > 0.f)) continue;
            cum += q[i];
            last = i;
            if (cum > u) return i;
        }
        return last;   // u at the very top of the run, by rounding
    }

    static bool penalizes(const Sampling& s) {
        return s.penalty_last_n != 0 &&
               (s.penalty_repeat != 1.f || s.penalty_freq != 0.f || s.penalty_present != 0.f);
    }

    // on pen_, the logits' copy
    void penalize(const Sampling& s, const std::vector<int32_t>& history) {
        const size_t n = s.penalty_last_n < 0 ? history.size() : std::min(history.size(), (size_t) s.penalty_last_n);
        seen_.clear();
        for (size_t i = history.size() - n; i < history.size(); ++i) ++seen_[history[i]];
        for (const auto& [id, count] : seen_) {
            float& l = pen_[(size_t) id];
            l = l <= 0.f ? l * s.penalty_repeat : l / s.penalty_repeat;
            l -= (float) count * s.penalty_freq + s.penalty_present;
        }
    }

    void softmax() {
        p_.resize(cand_.size());
        float mx = cand_[0].logit;
        for (const Cand& c : cand_) mx = std::max(mx, c.logit);
        double sum = 0.0;
        for (size_t i = 0; i < cand_.size(); ++i) sum += p_[i] = std::exp((double) (cand_[i].logit - mx));
        for (double& p : p_) p /= sum;
    }

    std::vector<Cand> cand_;
    std::vector<float> pen_;
    std::vector<double> p_;
    std::vector<float> q_;          // draw_all()'s weights
    std::vector<double> runs_;      // and their runs' sums
    std::unordered_map<int32_t, int> seen_;
};

bool parse_ids(const char* s, std::vector<int32_t>& out) {
    out.clear();
    while (*s == ' ') ++s;
    while (*s != '\0') {
        char* end = nullptr;
        const long long v = std::strtoll(s, &end, 10);
        if (end == s || v < 0 || v > INT32_MAX) return false;
        out.push_back((int32_t) v);
        s = end;
        while (*s == ' ') ++s;
        if (*s == ',') ++s;
        else if (*s != '\0') return false;
    }
    return !out.empty();
}

uint64_t fnv1a(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

// A request's pictures: strata-vision's records (tools/vision/strata_vision.cpp), one after the other in the
// order of the prompt.
struct Pictures {
    std::vector<float> rows;
    std::vector<strata::poly::Image> at;
};

// Reads a request's pictures and finds their places: each takes the next run of `pad` in ids, a token a row.
// Those ids then become numbers below zero made from the picture, so that the conversation cache tells a picture
// from another one of the same size.  Returns what is wrong, or nothing.
std::string take_pictures(const std::string& path, int32_t pad, int n_embd, std::vector<int32_t>& ids, Pictures& out) {
    struct Record {
        int n, nx;
        size_t off;
    };
    std::vector<Record> records;
    out = Pictures{};
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "cannot open " + path;
    std::string err;
    for (;;) {
        int32_t hdr[5];   // 'SVE1', rows, rows of a line, lines, a row's floats
        const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
        if (got == 0) break;
        if (got != 5 || hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[1] > 1 << 20 || hdr[2] < 1 || hdr[3] < 1 ||
            (int64_t) hdr[2] * hdr[3] != hdr[1] || hdr[4] != n_embd) {
            err = "bad embeddings file (expected strata-vision records of width " + std::to_string(n_embd) + ")";
            break;
        }
        const size_t off = out.rows.size(), count = (size_t) hdr[1] * (size_t) n_embd;
        out.rows.resize(off + count);
        if (std::fread(out.rows.data() + off, sizeof(float), count, f) != count) {
            err = "short embeddings file";
            break;
        }
        records.push_back({hdr[1], hdr[2], off});
    }
    std::fclose(f);
    if (!err.empty()) return err;

    size_t i = 0;
    for (size_t k = 0; k < records.size(); ++k) {
        const Record& r = records[k];
        while (i < ids.size() && ids[i] != pad) ++i;
        for (int j = 0; j < r.n; ++j)
            if (i + (size_t) j >= ids.size() || ids[i + (size_t) j] != pad)
                return "picture " + std::to_string(k + 1) + " has " + std::to_string(r.n) +
                       " rows and the prompt fewer places for it";
        const float* rows = out.rows.data() + r.off;
        const int32_t grid[2] = {r.n, r.nx};
        const uint64_t h = fnv1a(rows, (size_t) r.n * (size_t) n_embd * sizeof(float), fnv1a(grid, sizeof grid));
        for (int j = 0; j < r.n; ++j)
            ids[i + (size_t) j] = -1 - (int32_t) ((h + (uint64_t) j * 0x9E3779B97F4A7C15ull) >> 33);
        out.at.push_back({(int64_t) i, r.n, r.nx, rows});
        i += (size_t) r.n;
    }
    if (std::find(ids.begin() + (std::ptrdiff_t) i, ids.end(), pad) != ids.end())
        return "the prompt has more pictures than the embeddings file";
    if (!ids.empty() && ids.back() < 0) return "a prompt cannot end in a picture";
    return {};
}

// stdin on its own thread, so a STOP is seen while a request runs
class Lines {
public:
    Lines() : th_([this] { read(); }) { th_.detach(); }

    std::string pop() {
        std::unique_lock<std::mutex> l(m_);
        cv_.wait(l, [this] { return !q_.empty(); });
        std::string s = std::move(q_.front());
        q_.pop_front();
        return s;
    }
    std::atomic<bool> stop{false};

private:
    void read() {
        std::string l;
        while (std::getline(std::cin, l)) {
            if (!l.empty() && l.back() == '\r') l.pop_back();
            if (l == "STOP") stop.store(true);
            else push(l);
        }
        push("QUIT");
    }
    void push(std::string s) {
        { std::lock_guard<std::mutex> l(m_); q_.push_back(std::move(s)); }
        cv_.notify_one();
    }

    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::string> q_;
    std::thread th_;
};

// What the conversation cache is told on the command line.
struct CacheFlags {
    CacheOptions o;
    long long min_free_mib = 2560;   // parking leaves this much physical RAM free
    bool park_auto = false;          // --conversation-cache-mib auto: park_mib from the RAM free once loaded
};

struct Session {
    Engine& engine;
    std::vector<int32_t> eos;
    CacheFlags flags;
    Conversations<Engine> kept;   // the conversation in the engine, and the parked ones
    Sampler sampler;
    std::mt19937_64 rng{std::random_device{}()};
    const std::vector<int32_t>* follow = nullptr;   // --follow: the answer's tokens, taken in place of the picks
    LogitShards picked_from;             // the logits of the last token picked
    long long asked = 0, reused = 0;   // prompt tokens of every request, and those of them not read again
    // Guesses at the tokens to come, checked a window at a time (Engine::window).  They come from the block some
    // files carry for it (Engine::draft), and from the conversation: when the last tokens repeat an earlier stretch
    // of it, what followed there is the guess.  The policy learns from the windows so far, their hits and their
    // time, which of the two pays.  It and the repeats are the other engine's (strata/spec).
    int most;                             // the tokens of a window at most; 1: no guesses
    bool look;                            // guess from repeats
    strata::spec::SuffixDrafter repeats;
    strata::spec::DraftPolicy policy;
    Guesses guesses;                      // whether the block is asked in a round, and for how many (guesses.hpp)

    // the most tokens of a window whose guesses come from the block one by one (--draft-max: one more than the
    // guesses), and STRATA_DRAFT_LOG's file
    int draft_most = kBlockWindow;
    FILE* draft_log = [] {
        const char* p = std::getenv("STRATA_DRAFT_LOG");
        return p && *p ? std::fopen(p, "w") : nullptr;
    }();

    Session(Engine& e, std::vector<int32_t> eos_ids, const CacheFlags& f, int lookup)
        : engine(e), eos(std::move(eos_ids)), flags(f), kept(e, with_floor(f)),
          most(lookup > 0 || e.drafts() ? std::min<int>(e.max_window(), strata::spec::DraftPolicy::kMaxT) : 1),
          look(lookup > 0 && most > 1),
          repeats(std::max(lookup, 3), 64, (size_t) e.max_context() + 4096), policy(most) {}

    static CacheOptions with_floor(const CacheFlags& f) {
        CacheOptions o = f.o;
        o.log = stderr;
        o.admit = [floor = (uint64_t) f.min_free_mib << 20](size_t bytes) {
            return strata::core::conversation_memory_admit(strata::core::available_host_bytes(), bytes, floor);
        };
        return o;
    }

    bool is_eos(int32_t t) const { return std::find(eos.begin(), eos.end(), t) != eos.end(); }

    struct Result {
        int64_t produced = 0, resume = 0, read = 0;
        int64_t guessed = 0, guessed_right = 0;
        double prompt_ms = 0, decode_ms = 0;
        const char* finish = "length";
    };

    // Reads the prompt and generates.  on_token gets every token, the end-of-sequence one included.  The rows of
    // the prompt's pictures have ids below zero (take_pictures()); `pad` is the token they stand in for.
    template<class OnToken, class OnProgress>
    Result generate(const std::vector<int32_t>& ids, const Pictures& pictures, int32_t pad, int64_t turn_at,
                    int64_t max_new, const Sampling& s, const std::atomic<bool>& stop, OnToken on_token,
                    OnProgress on_progress) {
        Result r;
        const int64_t n = (int64_t) ids.size();
        Clock::time_point t0 = Clock::now(), shown = t0;   // bringing a parked conversation back is prompt time
        engine.images(pictures.at.data(), (int) pictures.at.size());
        r.resume = kept.resume(ids);
        engine.request_budget(n, max_new);
        if (const size_t freed = engine.trim_kv(n)) {
            const int had = engine.cached_experts();
            engine.mind_vram();
            std::fprintf(stderr, "strata-poly: the attention caches gave back %.2f GiB that this request and the one "
                                 "before do not reach; the expert cache %d -> %d experts\n",
                         double(freed) / double(1ull << 30), had, engine.cached_experts());
        }
        kept.turn_at(turn_at);
        asked += n;
        reused += r.resume;
        on_progress(r.resume, n, 0.0, true);
        if (s.seed != 0) rng.seed(s.seed);

        // The last token goes in alone, for the logits that come with it.  The tokens before it go in as many at
        // a time as the engine takes.  A stretch of prompt without pictures goes in several calls' worth at once,
        // which the engine reads faster than the calls (read()), and the checkpoints due inside are the engine's
        // to write.  A stretch with a picture in it goes in eval() calls, a picture whole, up to the checkpoint;
        // the text before and after that picture is read like a prompt without pictures.
        const bool pictures_any = !pictures.at.empty();
        std::vector<std::pair<int64_t, uint8_t*>> due;
        std::vector<Engine::Mark> marks;
        for (int64_t i = r.resume; i < n;) {
            if (stop.load()) {
                r.finish = "cancel";
                break;
            }
            const bool last = i == n - 1;
            // How far the text from i runs: to the next picture's first row, or to the last token, which goes in
            // alone.  read() takes no row of a picture, so only a run of text can go through it.  A run shorter
            // than a call keeps to eval(): its pieces are the calls it would take anyway.
            int64_t picture_at = n;
            bool in_picture = false;
            for (const auto& im : pictures.at) {
                if (i >= im.at && i < im.at + im.n) in_picture = true;
                else if (im.at > i && im.at < picture_at) picture_at = im.at;
            }
            const int64_t text_run = in_picture ? 0 : std::min<int64_t>(picture_at, n - 1) - i;
            const bool text = !pictures_any || text_run >= engine.max_rows();
            const int64_t room = std::min<int64_t>({text ? text_run : n - 1 - i,
                                                    text ? engine.max_read() : engine.max_rows()});
            const int64_t m = last ? 1 : text ? room : engine.whole(i, kept.until_checkpoint(i, room));
            kept.before(i, last);
            if (text && !last) {
                kept.inside(i, m, due);
                marks.clear();
                for (const auto& d : due) marks.push_back({(int) d.first, d.second});
                // A long prompt is one read.  Between its layers the read says how far it is, and a request that
                // was stopped gives it up there: the conversation is then at its last checkpoint.
                const std::function<bool(int, int)> turn = [&](int done, int of) {
                    if (stop.load()) return false;
                    if (ms_since(shown) >= 500.0) {
                        on_progress(i + m * done / of, n, ms_since(t0), false);
                        shown = Clock::now();
                    }
                    return true;
                };
                if (!engine.read(ids.data() + i, (int) m, marks.data(), (int) marks.size(), &turn)) {
                    kept.rewind();
                    r.finish = "cancel";
                    break;
                }
            } else {
                if (last) engine.end_read();   // the last token, as the answer's, with the whole expert cache
                engine.eval(ids.data() + i, (int) m, last);
            }
            kept.read(ids.data() + i, m);
            i += m;
            r.read += m;
            if (ms_since(shown) >= 500.0 || last) {
                on_progress(i, n, ms_since(t0), false);
                shown = Clock::now();
            }
        }
        engine.end_read();
        kept.prompt_was(n);
        r.prompt_ms = ms_since(t0);
        if (std::strcmp(r.finish, "cancel") == 0) return r;

        t0 = Clock::now();
        std::vector<int32_t> history = kept.seq();
        std::replace_if(history.begin(), history.end(), [](int32_t t) { return t < 0; }, pad);
        if (look) {
            repeats.reset();
            repeats.append(history.data(), history.size());
        }
        const auto pick = [&](LogitShards logits) {
            picked_from = logits;
            if (follow && r.produced < (int64_t) follow->size()) return (*follow)[(size_t) r.produced];
            return (int32_t) sampler.pick(logits, engine.n_vocab(), s, history, rng);
        };
        // Shows a token.  False when the answer ends with it.
        const auto show = [&](int32_t t) {
            on_token(t);
            ++r.produced;
            history.push_back(t);
            if (look) repeats.append(t);
            if (is_eos(t)) r.finish = "stop";
            else if (stop.load()) r.finish = "cancel";
            else return r.produced < max_new;
            return false;
        };
        if (max_new > 0) {
            int32_t w[strata::spec::DraftPolicy::kMaxT], d[strata::spec::DraftPolicy::kMaxT];
            const int block_window = engine.guesses_at_once() ? most : draft_most;
            int32_t t = pick(engine.logits_view());   // picked, and not shown yet
            while (show(t)) {
                // t goes into the model now, and with it guesses at what follows when there are any that pay
                const Clock::time_point round = Clock::now();
                const bool room = engine.pos() + most <= engine.max_context();
                const int offered = look && room ? repeats.propose(most - 1, w + 1) : 0;
                const int match = repeats.last_match();
                const int widest = match >= kCopyMatch ? most : std::min(most, block_window);   // this round's window
                const int k = std::min(offered, widest - 1);
                // A repeat that fills the window, from a match of a length that has been right nine times in ten,
                // is taken as it is: the block would mostly say the same, and asking it takes time.  Otherwise the
                // block guesses, each guess from the one before, while a guess more pays (Guesses).
                const bool blocks = engine.drafts() && room && !(k == widest - 1 && policy.lookup_rate(match) >= 0.9);
                const bool ask = guesses.begin(blocks, policy, engine.guesses_at_once());
                // the round's time, as the policy counts it: a window of `in` tokens wrote n of them
                const auto count = [&](int in, int n) {
                    return guesses.end(in, n, ms_since(round), engine.took_record());
                };
                strata::spec::DraftPolicy::Pick use = policy.choose(1, k, match);
                if (draft_log && engine.drafts() && room) {
                    // STRATA_DRAFT_LOG: the block's every guess of the round, written beside the token they follow,
                    // and the token fed alone, so that the guesses can be checked against another implementation's
                    // at every position of a plain decode
                    std::fprintf(draft_log, "%lld %d", (long long) engine.pos(), t);
                    int32_t from = t;
                    for (int n_d = 0; n_d < std::min(most, block_window) - 1; ++n_d) {
                        float p = 0.f;
                        const Clock::time_point asked_at = Clock::now();
                        from = engine.draft(from, n_d, &p);
                        std::fprintf(draft_log, " %d:%.4f:%.2f", from, p, ms_since(asked_at));
                    }
                    std::fputc('\n', draft_log);
                    std::fflush(draft_log);
                    use = {false, 1};
                } else if (ask) {
                    int n_d = 0;
                    for (int32_t from = t; n_d < std::min(most, block_window) - 1 && guesses.wants(n_d); from = d[n_d++]) {
                        float p = 0.f;
                        const Clock::time_point asked_at = Clock::now();
                        d[n_d] = engine.draft(from, n_d, &p);
                        if (!guesses.takes(n_d, p, ms_since(asked_at))) break;
                    }
                    use = policy.choose(1 + n_d, k, match);
                }
                if (use.t == 1) {
                    engine.eval(&t, 1, true);
                    kept.read(&t, 1);
                    t = pick(engine.logits_view());
                    policy.observe(false, 1, 0, 0, count(1, 1));
                    continue;
                }
                w[0] = t;
                if (!use.lookup) std::copy(d, d + use.t - 1, w + 1);
                engine.window(w, use.t);
                // logits_of(i) is what follows w[i].  A guess that is what was picked has been through the model
                // already; the token an answer ends with is shown and never fed, as without guesses.
                int right = 0;
                bool more = true;
                t = pick(engine.logits_view_of(0));
                while (right < use.t - 1 && t == w[right + 1] && (more = show(t))) t = pick(engine.logits_view_of(++right));
                engine.keep(right + 1);
                kept.read(w, right + 1);
                r.guessed += use.t - 1;
                r.guessed_right += right + (more ? 0 : 1);
                policy.observe(use.lookup, use.t, right, match, count(use.t, right + 1));
                if (!more) break;
            }
        }
        r.decode_ms = ms_since(t0);
        return r;
    }
};

// GEN <max_new> [key=value ...] <id,id,...>, or GENI with the file of the prompt's pictures ahead of the ids and
// the key image_pad, the token whose runs in the ids are the pictures' places.  turn_at is the place in the ids
// where the prompt's last turn begins (the server knows the template's turn tokens): a checkpoint goes there.
bool parse_gen(const std::string& line, long long& max_new, Sampling& s, int32_t& pad, int64_t& turn_at,
               std::string& pictures, std::vector<int32_t>& ids) {
    const bool geni = line.rfind("GENI ", 0) == 0;
    char* p = nullptr;
    max_new = std::strtoll(line.c_str() + (geni ? 5 : 4), &p, 10);
    if (max_new < 1) return false;
    pad = -1;
    turn_at = -1;
    for (;;) {   // key=value tokens, then the file and the ids
        while (*p == ' ') ++p;
        const char* start = p;
        while (*p != '\0' && *p != ' ') ++p;
        const std::string tok(start, (size_t) (p - start));
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) {
            p = const_cast<char*>(start);
            break;
        }
        const std::string key = tok.substr(0, eq);
        const char* v = tok.c_str() + eq + 1;
        if (key == "temperature") s.temperature = std::strtof(v, nullptr);
        else if (key == "top_p") s.top_p = std::strtof(v, nullptr);
        else if (key == "top_k") s.top_k = std::atoi(v);
        else if (key == "min_p") s.min_p = std::strtof(v, nullptr);
        else if (key == "penalty_last_n") s.penalty_last_n = std::atoi(v);
        else if (key == "penalty_repeat") s.penalty_repeat = std::strtof(v, nullptr);
        else if (key == "penalty_freq") s.penalty_freq = std::strtof(v, nullptr);
        else if (key == "penalty_present") s.penalty_present = std::strtof(v, nullptr);
        else if (key == "seed") s.seed = std::strtoull(v, nullptr, 10);
        else if (key == "image_pad") pad = (int32_t) std::atoi(v);
        else if (key == "turn_at") turn_at = std::strtoll(v, nullptr, 10);
        // other keys belong to the other engine and are skipped
    }
    pictures.clear();
    if (geni) {
        const char* end = std::strchr(p, ' ');
        if (!end || end == p || pad < 0) return false;
        pictures.assign(p, (size_t) (end - p));
        p = const_cast<char*>(end);
    }
    return parse_ids(p, ids);
}

int serve(Session& ss) {
    Engine& engine = ss.engine;
    engine.trim();
    std::printf("INFO context=%d expert_slots=%d expert_cache_mib=%lld pool_workers=%d conversation_cache_mib=%lld "
                "conversation_cache_slots=%d conversation_cache_min_free_mib=%lld vram_free_mib=%lld vram_elastic=1 "
                "batch_slots=0 engine=" STRATA_VERSION "\n",
                engine.max_context(), engine.cached_experts(), (long long) (engine.cached_gib() * 1024.0),
                engine.threads(), (long long) ss.flags.o.park_mib, ss.flags.o.park_slots, ss.flags.min_free_mib,
                (long long) engine.vram_free_mib());
    std::printf("READY %d stop\n", engine.max_context());
    std::fflush(stdout);

    static Lines lines;   // its thread may still be in a read when this function returns
    Pictures pictures;    // the engine reads the last request's until the next one's are set
    // the experts' use (--expert-profile): as if it was last saved long ago, so that the first answer saves it
    Clock::time_point saved = Clock::now() - std::chrono::milliseconds((long long) kProfileSaveMs);
    for (;;) {
        const std::string line = lines.pop();
        if (line == "QUIT") break;
        if (line.empty()) continue;
        lines.stop.store(false);   // a STOP that came between requests is stale
        long long max_new = 0;
        Sampling s;
        std::vector<int32_t> ids;
        int32_t pad = -1;
        int64_t turn_at = -1;
        std::string file;
        // VRAM [reserve_mib], the server's POST /v1/vram: the expert cache sized again between requests, to leave
        // that much VRAM to other programs; alone, back to what the engine started with
        if (line.rfind("VRAM", 0) == 0 && (line.size() == 4 || line[4] == ' ')) {
            char* end = nullptr;
            const bool bare = line.find_first_not_of(' ', 4) == std::string::npos;
            const long long reserve = bare ? -1 : std::strtoll(line.c_str() + 4, &end, 10);
            if (!bare && (end == line.c_str() + 4 || reserve < 0 || reserve > (1LL << 24))) {
                std::printf("ERR expected: VRAM [reserve_mib]\n");
                std::fflush(stdout);
                continue;
            }
            try {
                const Clock::time_point t0 = Clock::now();
                const int before = engine.cached_experts();
                // The operator's resize is the one thing a freeze gives way to (STRATA_FREEZE_EXPERTS):
                // the cache it leaves is what every request after reads, and stays frozen again.
                engine.unfreeze_experts();
                engine.resize_cache((int) reserve);
                engine.refreeze_experts();
                const long long free_mib = (long long) engine.vram_free_mib();
                std::fprintf(stderr, "strata-poly: VRAM %d MiB kept free: the expert cache %d -> %d of %d experts "
                                     "(%.2f of %.2f GiB), %lld MiB free now, in %.0f ms\n",
                             engine.reserve_mib(), before, engine.cached_experts(), engine.full_experts(),
                             engine.cached_gib(), engine.full_gib(), free_mib, ms_since(t0));
                std::printf("VRAM reserve_mib=%d expert_slots=%d expert_slots_full=%d expert_cache_mib=%lld "
                            "expert_cache_full_mib=%lld vram_free_mib=%lld prompt_chunk=%d\n",
                            engine.reserve_mib(), engine.cached_experts(), engine.full_experts(),
                            (long long) (engine.cached_gib() * 1024.0), (long long) (engine.full_gib() * 1024.0),
                            free_mib, engine.max_rows());
            } catch (const std::exception& e) {
                std::printf("ERR VRAM: %s\n", e.what());
            }
            std::fflush(stdout);
            continue;
        }
        // Disk sessions are the Strata engine's.  Refused in the session protocol's own words: a bare ERR is a
        // reply out of step there, and the server ended this engine for it (issue 114).
        if (line.rfind("SAVE ", 0) == 0 || line.rfind("RESTORE ", 0) == 0) {
            std::printf("SERR invalid 0 strata-poly keeps no disk sessions\n");
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("GEN ", 0) != 0 && line.rfind("GENI ", 0) != 0) {
            std::printf("ERR expected: GEN <max_new> <id,id,...> or GENI <max_new> image_pad=<id> <file> <id,id,...>\n");
            std::fflush(stdout);
            continue;
        }
        if (!parse_gen(line, max_new, s, pad, turn_at, file, ids)) {
            std::printf("ERR bad request\n");
            std::fflush(stdout);
            continue;
        }
        const long long n = (long long) ids.size();
        if (n + max_new > engine.max_context()) {
            std::printf("ERR prompt (%lld tokens) + max_new (%lld) exceeds the context (%d)\n", n, max_new,
                        engine.max_context());
            std::fflush(stdout);
            continue;
        }
        if (std::any_of(ids.begin(), ids.end(), [&](int32_t t) { return t >= engine.n_vocab(); })) {
            std::printf("ERR a token id is outside the vocabulary\n");
            std::fflush(stdout);
            continue;
        }
        std::string wrong;
        if (file.empty()) pictures = Pictures{};
        else if (!engine.sees()) wrong = "this model does not read pictures";
        else wrong = take_pictures(file, pad, engine.n_embd(), ids, pictures);
        if (!wrong.empty()) {
            std::printf("ERR %s\n", wrong.c_str());
            std::fflush(stdout);
            continue;
        }

        const strata::poly::Stats before = engine.stats();
        int64_t resume = 0;
        Session::Result r;
        try {
            const int had = engine.cached_experts();
            if (engine.mind_vram())
                std::fprintf(stderr, "strata-poly: the expert cache %d -> %d experts (%.2f GiB) for the VRAM free "
                                     "now, %lld MiB left\n",
                             had, engine.cached_experts(), engine.cached_gib(), (long long) engine.vram_free_mib());
            r = ss.generate(
                ids, pictures, pad, turn_at, max_new, s, lines.stop,
                [&](int32_t t) {
                    std::printf("T %d\n", (int) t);
                    std::fflush(stdout);
                },
                [&](int64_t at, int64_t total, double ms, bool first) {
                    if (first) {
                        resume = at;
                        std::printf("RESUME %lld\n", (long long) at);
                    } else {
                        std::printf("PP %lld %lld %.0f %.1f\n", (long long) at, (long long) total, ms,
                                    ms > 0.0 ? 1000.0 * (double) (at - resume) / ms : 0.0);
                    }
                    std::fflush(stdout);
                });
        } catch (const std::exception& e) {
            // the engine's state is unknown now: the conversation it was reading is lost
            ss.kept.drop();
            try { engine.reset(); } catch (const std::exception&) {}
            std::printf("ERR %s\n", e.what());
            std::fflush(stdout);
            continue;
        }
        // STRATA_REQUEST_LINES=1: one stdout line per finished request, like Strata's own engine (the same summary, to
        // the log on stderr so echo_requests picks it up): prompts, cached, fresh tokens read, and both rates.  Any
        // drafts go in the tail (the server reads them from that; DONE below is what it uses for its figures).
        const double pp = r.prompt_ms > 0 ? 1000.0 * r.read / r.prompt_ms : 0.0;
        const double tg = r.decode_ms > 0 ? 1000.0 * r.produced / r.decode_ms : 0.0;
        std::fprintf(stderr, "strata serve: prompt %lld tokens = %lld reused + %lld read in %.0f ms (%.1f tok/s), %lld generated in %.0f ms (%.1f tok/s)",
                     n, (long long) r.resume, (long long) r.read, r.prompt_ms, pp, (long long) r.produced, r.decode_ms, tg);
        if (r.guessed > 0)   // MTP drafts: the ones guessed right of the total guesses made
            std::fprintf(stderr, ", drafts accepted %lld of %lld\n", (long long) r.guessed_right, (long long) r.guessed);
        else
            std::fprintf(stderr, "\n");
        // DONE <generated> <prompt> <prompt ms> <decode ms> <finish> <drafts accepted> <drafts offered> <reused>
        //      <experts from VRAM> <experts> <RAM blobs> <file blobs> <file MB> <prompt tokens read> <offloaded>
        const strata::poly::Stats& now = engine.stats();
        // the cache's share of the experts looked up while answering: a prompt batch's go through VRAM either way
        const long long hits = now.gpu_experts - before.gpu_experts;
        const long long misses = now.cpu_experts - before.cpu_experts;
        std::printf("DONE %lld %lld %.1f %.1f %s %lld %lld %lld %lld %lld 0 0 0.0 %lld 0\n", (long long) r.produced, n,
                    r.prompt_ms, r.decode_ms, r.finish, (long long) r.guessed_right, (long long) r.guessed,
                    (long long) r.resume, hits, hits + misses, (long long) r.read);
        std::fflush(stdout);
        engine.trim();
        ss.kept.release();
        if (ms_since(saved) >= kProfileSaveMs) {
            try {
                engine.save_profile();
            } catch (const std::exception& e) {   // the next start's cache is the worse for it, this run is not
                std::fprintf(stderr, "strata-poly: %s\n", e.what());
            }
            saved = Clock::now();
        }
    }
    std::fprintf(stderr, "strata-poly: %lld of %lld prompt tokens were not read again (%.1f%%); %zu conversations "
                         "parked in %zu MiB, %zu pushed out; %lld MiB of VRAM free at the end\n",
                 ss.reused, ss.asked, ss.asked > 0 ? 100.0 * (double) ss.reused / (double) ss.asked : 0.0,
                 ss.kept.parked(), ss.kept.parked_bytes() >> 20, ss.kept.evictions(), (long long) engine.vram_free_mib());
    return 0;
}

// The n most likely next tokens with their probabilities, to hold against another engine's on the same prompt.
void print_top(const float* logits, int n_vocab, int n) {
    std::vector<int> order((size_t) n_vocab);
    for (int i = 0; i < n_vocab; ++i) order[(size_t) i] = i;
    n = std::min(n, n_vocab);
    std::partial_sort(order.begin(), order.begin() + n, order.end(),
                      [logits](int a, int b) { return logits[a] > logits[b]; });
    const float top = logits[order[0]];
    double sum = 0.0;
    for (int i = 0; i < n_vocab; ++i) sum += std::exp((double) (logits[i] - top));
    std::fprintf(stderr, "top");
    for (int i = 0; i < n; ++i)
        std::fprintf(stderr, " %d:%.6g", order[(size_t) i], std::exp((double) (logits[order[(size_t) i]] - top)) / sum);
    std::fprintf(stderr, "\n");
}

int once(Session& ss, const std::vector<int32_t>& ids, const Pictures& pictures, int32_t pad, long long max_new,
         const Sampling& s, int top_probs) {
    std::atomic<bool> stop{false};
    std::string out;
    std::vector<float> top_logits;
    const Session::Result r = ss.generate(
        ids, pictures, pad, -1, max_new, s, stop,
        [&](int32_t t) {
            if (top_probs > 0) {
                const int vocab = ss.engine.n_vocab();
                const float* p = ss.picked_from.ptr[0];
                if (ss.picked_from.split()) {
                    top_logits.resize(vocab);
                    ss.picked_from.copy(0, vocab, top_logits.data());
                    p = top_logits.data();
                }
                print_top(p, vocab, top_probs);
            }
            out += (out.empty() ? "" : ",") + std::to_string(t);
        },
        [](int64_t, int64_t, double, bool) {});
    std::printf("%s\n", out.c_str());
    const strata::poly::Stats& st = ss.engine.stats();
    const double experts = (double) std::max<int64_t>(st.gpu_experts + st.cpu_experts, 1);
    std::fprintf(stderr,
                 "prompt %lld tokens %.1f tok/s, generated %lld tokens %.2f tok/s (%s); experts from VRAM %.1f%%, "
                 "CPU experts %.1f ms/token, router wait %.1f ms/token, %lld experts swapped into VRAM, "
                 "%lld left out, %lld of %lld guessed tokens right\n",
                 (long long) r.read, r.prompt_ms > 0 ? 1000.0 * (double) r.read / r.prompt_ms : 0.0,
                 (long long) r.produced, r.decode_ms > 0 ? 1000.0 * (double) (r.produced - 1) / r.decode_ms : 0.0,
                 r.finish, 100.0 * (double) st.gpu_experts / experts, st.cpu_ms / (double) std::max<int64_t>(st.tokens, 1),
                 st.route_wait_ms / (double) std::max<int64_t>(st.tokens, 1), (long long) st.swapped_experts,
                 (long long) st.tail_experts, (long long) r.guessed_right, (long long) r.guessed);
    return 0;
}

void usage() {
    std::fprintf(stderr,
                 "usage: strata-poly --model FILE.gguf (--serve | --tokens ID,ID,... [--max-new N])\n"
                 "  --max-context N        tokens the attention caches hold (default 8192)\n"
                 "  --threads N            CPU threads for the experts that are not in VRAM (default: 70%% of the usable\n"
                 "                         CPUs; all of them in a container with a CPU quota)\n"
                 "  --vram-reserve-mib N   VRAM left free beside the expert cache, 256 at least (default: a\n"
                 "                         thirty-second of the card, 256 to 768, or a sixteenth, 512 to 1024,\n"
                 "                         when the PC's free RAM is within 4 GiB of the model's files, and then\n"
                 "                         kept whole; else half of it after the first request)\n"
                 "  --vram-pool            claim the card's VRAM once at load (what is free but for the reserve above,\n"
                 "                         which is then the margin left outside), keep it for the whole run and move\n"
                 "                         it between the expert cache and the attention caches as the context grows\n"
                 "                         and shrinks, in 2 MiB pieces; nothing is given back to the card (needs VMM)\n"
                 "  --expert-profile FILE  expert use counts: read to choose the cached experts, written back on\n"
                 "                         exit and by --serve after an answer, every 10 s at most\n"
                 "  --no-gpu-experts       keep every routed expert on the CPU\n"
                 "  --any-node             on a PC with several NUMA nodes, let the CPU threads run on any of them\n"
                 "                         (default: on the node whose memory holds most of the experts)\n"
                 "  --window N             the most tokens that go through the model at once while an answer is\n"
                 "                         written: the one that is known and guesses at the ones after it, which\n"
                 "                         count when they turn out right (1 = no guesses; default 8, of which\n"
                 "                         the block guesses 3)\n"
                 "  --lookup N             guess what followed an earlier repeat of the last N or more tokens\n"
                 "                         (default 3, 0 = never)\n"
                 "  --no-draft             do not run the block that guesses ahead\n"
                 "  --draft-model FILE     Inkling DSpark or DFlash2 drafter matching the target profile\n"
                 "  --draft-max N          the most guesses a window takes from a block that makes them one by one\n"
                 "                         (default 3)\n"
                 "  --draft-vocab N        the block guesses among the vocabulary's first N tokens (default:\n"
                 "                         all of it; 0 = all)\n"
                 "  --no-graphs            launch a token's kernels one by one (default: a layer's are recorded once\n"
                 "                         as a CUDA graph and replayed)\n"
                 "  --kv-whole             give the attention caches VRAM for the whole context at load (default: as\n"
                 "                         the conversation grows, the expert cache having the rest until then)\n"
                 "  --kv fmt               fp16 or q8_0 (Inkling default); formats retain their arithmetic\n"
                 "  --expert-swaps N       while an answer is written, up to N experts it keeps using are on their way\n"
                 "                         into VRAM, in place of cached ones it uses less (default 64, 0 = the cache\n"
                 "                         stays as it was loaded)\n"
                 "  --ram-experts-mib N    hold N MiB of RAM for the experts outside VRAM, during answers too: the ones\n"
                 "                         used most lately; the rest stay in the file cache for other programs to take,\n"
                 "                         and are read back when a token needs them (default: all of them when they\n"
                 "                         fit in the RAM that is free, else what is free less 4 GiB; -1: all of them)\n"
                 "  --lock-experts         lock the experts outside VRAM in RAM, so the system cannot drop them from the\n"
                 "                         file cache when other programs want the memory (Linux: up to ulimit -l)\n"
                 "  --prompt-batch N       prompt tokens read at a time (default 1024); about 1.4 MiB of VRAM each\n"
                 "  --stage-mib N          VRAM the experts outside the cache pass through in a prompt batch (default\n"
                 "                         128 on an NVIDIA card where a longer read widens it, else 2048; never more\n"
                 "                         than a layer's experts take); with less, more of them are copied after the\n"
                 "                         layer has routed\n"
                 "  --stage-ahead N        from N tokens, a batch copies those experts before it routes (default 1024,\n"
                 "                         0 = never)\n"
                 "  --stage-read-mib N     a prompt read of several batches grows the staging buffer to N MiB (at\n"
                 "                         most a layer's experts) with VRAM the expert cache lends it until the\n"
                 "                         answer starts (default 2048 with the 128 MiB --stage-mib default; 0 = never)\n"
                 "  --cpu-share F          under that, the share of those experts the CPU computes meanwhile, the\n"
                 "                         ones the fewest tokens chose (default: as the times say; 0 = none)\n"
                 "  --prompt-cache N       checkpoints kept of a conversation, about 150 MB of RAM each (default 6;\n"
                 "                         0 = a prompt is read from its start unless it goes on from the last token)\n"
                 "  --prompt-cache-every N a checkpoint every N prompt tokens, besides the one at a prompt's end\n"
                 "                         (default 2048, 0 = none)\n"
                 "  --conversation-cache-mib N   RAM for parked conversations, so that several can take turns\n"
                 "                         without being read again (default 0 = off; auto: 40%% of the RAM free\n"
                 "                         once loaded, above the floor below, at most 8192)\n"
                 "  --conversation-cache-slots N        parked conversations at most (default 4)\n"
                 "  --conversation-cache-min-tokens N   a conversation shorter than this is not parked (default 1024)\n"
                 "  --conversation-cache-min-free-mib N park only while this much physical RAM stays free (default\n"
                 "                         2560)\n"
                 "  --eos-ids ID,ID,...    tokens that end a reply (default: the GGUF's eos, eot and eom)\n"
                 "  --temperature F --top-k N --top-p F --min-p F --seed N   sampling for --tokens (default greedy)\n"
                 "  --images FILE          with --tokens: the prompt's pictures, as strata-vision writes them\n"
                 "  --image-pad ID         the token whose runs in --tokens are the pictures' places, a token a row\n"
                 "  --dump-layers          print a checksum of every layer's stages to stderr\n"
                 "  --top-probs N          with --tokens: print the N most likely ids of every step to stderr\n"
                 "  --follow ID,ID,...     with --tokens: write these tokens in place of the ones picked, for\n"
                 "                         --top-probs of the same answer under other settings\n"
                 "  --tail-skip N          an expert outside VRAM that every token of a window ranks at place N+1\n"
                 "                         or later among its experts is left out: faster, and the answers move a\n"
                 "                         little (default 0 = none is)\n"
                 "  --skip-weight F        in place of --tail-skip: an expert outside VRAM that every token of a\n"
                 "                         window weighs under F of its experts' weight is left out (default 0 = off)\n"
                 "environment: STRATA_ROUTE_TAIL_SKIP=N  in place of --tail-skip (0 turns it off)\n"
                 "environment: STRATA_FREEZE_EXPERTS=1  hold the split of the routed experts between the card\n"
                 "                         and the CPU still, so the same request gives the same greedy answer\n"
                 "                         bit for bit; with guesses on, add --window 1 for a repeat everywhere\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::string runtime_config_error;
    if (!strata::core::runtime_environment_ok(runtime_config_error)) {
        std::fprintf(stderr, "strata-poly: %s\n", runtime_config_error.c_str());
        return 2;
    }
    if (std::getenv("STRATA_BATCH_MTP")) {
        std::fputs("strata-poly: STRATA_BATCH_MTP is native Qwen only; remove it from the Inkling environment\n", stderr);
        return 2;
    }
    Options o;
    CacheFlags cache;
    Sampling s;
    bool want_serve = false;
    long long max_new = 32;
    int top_probs = 0, lookup = 3, image_pad = -1, draft_max = 0;
    std::string images;
    std::vector<int32_t> ids, eos, follow;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "strata-poly: %s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") o.model = val();
        else if (a == "--serve") want_serve = true;
        else if (a == "--max-context") o.max_context = std::atoi(val());
        else if (a == "--threads") o.threads = std::atoi(val());
        else if (a == "--vram-reserve-mib") o.vram_reserve_mib = std::atoi(val());
        else if (a == "--vram-pool") o.vram_pool = true;
        else if (a == "--expert-profile") o.profile = val();
        else if (a == "--no-gpu-experts") o.gpu_experts = false;
        else if (a == "--any-node") o.stay_near = false;
        else if (a == "--lock-experts") o.lock_experts = true;
        else if (a == "--no-graphs") o.graphs = false;
        else if (a == "--kv-whole") o.kv_grow = false;
        else if (a == "--kv") {
            const std::string fmt = val();
            if (fmt == "fp16") o.kv_format = KvFmt::kFp16;
            else if (fmt == "q8_0") o.kv_format = KvFmt::kQ8_0;
            else {
                std::fprintf(stderr, "strata-poly: --kv %s: unknown format (use fp16 or q8_0)\n",
                             fmt.c_str());
                std::exit(2);
            }
        }
        else if (a == "--window") o.window = std::atoi(val());
        else if (a == "--lookup") lookup = std::atoi(val());
        else if (a == "--draft-max") draft_max = std::atoi(val());
        else if (a == "--no-draft") o.draft = false;
        else if (a == "--draft-model") o.draft_model = val();
        else if (a == "--expert-swaps") o.expert_swaps = std::atoi(val());
        else if (a == "--ram-experts-mib") o.ram_experts_mib = std::atoll(val());
        else if (a == "--tail-skip") o.tail_skip = std::atoi(val());
        else if (a == "--skip-weight") o.skip_weight = (float) std::atof(val());
        else if (a == "--tp") o.tp = std::atoi(val());
        else if (a == "--batch" || a == "--slots" || a == "--batch-mtp" || a == "--check-batch") {
            std::fprintf(stderr, "strata-poly: %s is retired: Inkling uses one sequence per engine; use replicas for concurrency\n", a.c_str());
            return 2;
        }
        else if (a == "--draft-vocab") o.draft_vocab = std::atoi(val());
        else if (a == "--prompt-batch") o.prompt_batch = std::atoi(val());
        else if (a == "--stage-mib") o.stage_mib = std::atoi(val());
        else if (a == "--stage-ahead") o.stage_ahead = std::atoi(val());
        else if (a == "--stage-read-mib") o.stage_read_mib = std::atoi(val());
        else if (a == "--cpu-share") o.cpu_share = (float) std::atof(val());
        else if (a == "--prompt-cache") cache.o.checkpoints = std::atoi(val());
        else if (a == "--prompt-cache-every") cache.o.every = std::atoll(val());
        else if (a == "--conversation-cache-mib") {
            const std::string v = val();
            cache.park_auto = v == "auto";
            cache.o.park_mib = cache.park_auto ? 0 : std::atoll(v.c_str());
        }
        else if (a == "--conversation-cache-slots") cache.o.park_slots = std::atoi(val());
        else if (a == "--conversation-cache-min-tokens") cache.o.park_min = std::atoll(val());
        else if (a == "--conversation-cache-min-free-mib") cache.min_free_mib = std::atoll(val());
        else if (a == "--dump-layers") o.dump = true;
        else if (a == "--images") images = val();
        else if (a == "--image-pad") image_pad = std::atoi(val());
        else if (a == "--top-probs") top_probs = std::atoi(val());
        else if (a == "--max-new") max_new = std::atoll(val());
        else if (a == "--temperature") s.temperature = std::strtof(val(), nullptr);
        else if (a == "--top-k") s.top_k = std::atoi(val());
        else if (a == "--top-p") s.top_p = std::strtof(val(), nullptr);
        else if (a == "--min-p") s.min_p = std::strtof(val(), nullptr);
        else if (a == "--seed") s.seed = std::strtoull(val(), nullptr, 10);
        else if (a == "--tokens" || a == "--eos-ids" || a == "--follow") {
            if (!parse_ids(val(), a == "--tokens" ? ids : a == "--eos-ids" ? eos : follow)) {
                std::fprintf(stderr, "strata-poly: %s takes token ids separated by commas\n", a.c_str());
                return 2;
            }
        } else {
            if (a != "--help" && a != "-h") std::fprintf(stderr, "strata-poly: unknown option %s\n", a.c_str());
            usage();
            return 2;
        }
    }
    if (o.model.empty() || (!want_serve && ids.empty()) || max_new < 1) {
        usage();
        return 2;
    }
    // over --tail-skip, as Strata's engine reads it: =0 turns a model's default off
    if (const char* v = std::getenv("STRATA_ROUTE_TAIL_SKIP")) o.tail_skip = std::atoi(v);
    const long long most = 1LL << 24;   // MiB: 16 TiB
    if (cache.o.checkpoints < 0 || cache.o.every < 0 || cache.o.park_mib < 0 || cache.o.park_mib > most ||
        cache.o.park_slots < 0 || cache.o.park_slots > 1024 || cache.o.park_min < 0 || cache.min_free_mib < 0 ||
        cache.min_free_mib > most) {
        std::fprintf(stderr, "strata-poly: a cache option is negative or too large\n");
        return 2;
    }

    std::unique_ptr<Engine> loaded;
    try {
        const Clock::time_point t0 = Clock::now();
        loaded = Engine::open(o);
        Engine& engine = *loaded;
        std::fprintf(stderr, "strata-poly: loaded in %.1f s; %d of %d routed experts in VRAM (%.1f GiB), %d CPU threads\n",
                     ms_since(t0) / 1000.0, engine.cached_experts(), engine.total_experts(), engine.cached_gib(),
                     engine.threads());
        if (engine.ram_experts_mib() >= 0)
            std::fprintf(stderr, "strata-poly: %lld MiB of RAM for the %.1f GiB of experts outside VRAM; the others "
                                 "come from the file cache when a token needs them (--ram-experts-mib, -1 for all)\n",
                         (long long) engine.ram_experts_mib(), engine.outside_gib());
        if (o.skip_weight > 0)
            std::fprintf(stderr, "strata-poly: skip weight %.3f: an expert outside VRAM that every token of a window "
                                 "weighs under %.1f%% of its experts' weight is left out (in place of --tail-skip)\n",
                         o.skip_weight, 100.0 * o.skip_weight);
        else if (o.tail_skip > 0)
            std::fprintf(stderr, "strata-poly: tail skip %d: an expert outside VRAM that every token of a window ranks "
                                 "at place %d or later among its experts is left out; STRATA_ROUTE_TAIL_SKIP=0 turns "
                                 "it off\n",
                         o.tail_skip, o.tail_skip + 1);
        // Pages on another node than the threads are read at about two thirds of the speed.  The file cache puts a
        // page on the node of whatever read it first, so a file read back by something else lands on any.
        const bool far = engine.numa_share() > 0.0 && engine.numa_share() < 0.95;
        if (engine.numa_node() >= 0)
            std::fprintf(stderr, "strata-poly: the CPU threads stay on NUMA node %d, which has %.0f%% of the experts' "
                                 "pages%s\n", engine.numa_node(), 100.0 * engine.numa_share(),
                         far ? "; the rest is read from another node, more slowly" : "");
        else if (far)
            std::fprintf(stderr, "strata-poly: the experts' pages are on several NUMA nodes, %.0f%% on the fullest; "
                                 "the CPU reads the ones far from it more slowly\n", 100.0 * engine.numa_share());
        if (eos.empty())
            for (const char* key : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
                                    "tokenizer.ggml.eom_token_id"}) {
                const int64_t id = engine.meta_u(key, -1);
                if (id >= 0 && std::find(eos.begin(), eos.end(), (int32_t) id) == eos.end()) eos.push_back((int32_t) id);
            }
        // A fixed 8 GiB on a PC whose RAM the model's file already fills pushed that file out of the file cache.
        // Sized as Strata's engine sizes it (#3493); admit() still keeps min_free_mib free at every park.
        if (cache.park_auto && want_serve && cache.o.checkpoints > 0 && cache.o.park_slots > 0) {
            cache.o.park_mib = strata::core::auto_conversation_cache_mib(strata::core::available_host_bytes(),
                                                                        cache.min_free_mib);
            if (cache.o.park_mib > 0)
                std::fprintf(stderr, "strata-poly: conversation cache sized from the free RAM: %lld MiB for up to %d "
                                     "parked conversations (--conversation-cache-mib N sets it, 0 turns it off)\n",
                             (long long) cache.o.park_mib, cache.o.park_slots);
            else
                std::fprintf(stderr, "strata-poly: conversation cache off: not enough free RAM to park conversations "
                                     "(--conversation-cache-mib N asks for one anyway)\n");
        }
        Session ss(engine, eos, cache, lookup);
        if (draft_max > 0) ss.draft_most = std::min(draft_max + 1, strata::spec::DraftPolicy::kMaxT);
        int rc = 0;
        if (want_serve) {
            rc = serve(ss);
        } else if ((long long) ids.size() + max_new > engine.max_context()) {
            throw std::runtime_error("the prompt and --max-new together exceed --max-context");
        } else {
            Pictures pictures;
            if (!images.empty()) {
                if (!engine.sees()) throw std::runtime_error("this model does not read pictures");
                if (image_pad < 0) throw std::runtime_error("--images needs --image-pad");
                const std::string wrong = take_pictures(images, image_pad, engine.n_embd(), ids, pictures);
                if (!wrong.empty()) throw std::runtime_error(wrong);
            }
            if (!follow.empty()) ss.follow = &follow;
            rc = once(ss, ids, pictures, image_pad, max_new, s, top_probs);
        }
        engine.save_profile();
        return rc;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-poly: %s\n", e.what());
        if (want_serve) {
            std::printf("ERR %s\n", e.what());
            std::fflush(stdout);
        }
        return 1;
    }
}
