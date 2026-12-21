// src/core/verify.cpp - see include/strata/core/verify.hpp.
#include "strata/core/batch_rows.hpp"
#include "strata/core/qwen4_affine_gu_profile.hpp"
#include "strata/kernels/dflash_qwen.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/verify.hpp"
#include "strata/core/swift_cycle.hpp"
#include "swift_early.hpp"
#include "strata/kernels/qwen4_phase_trace.hpp"
#include "strata/core/loop_plan.hpp"
#include "strata/core/loop_device_gfx906.hpp"
#include "strata/core/remote_expert_opt.hpp"
#include "strata/core/dma_batch.hpp"
#include "strata/core/spec_prob.hpp"

#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/qwen4_kquant_policy.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/route_prior.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/qwen4_q8_policy.hpp"
#include "strata/core/qwen4_dense_w4_profile.hpp"
#include "strata/kernels/qwen4_micro_trace.hpp"
#include "strata/kernels/native_gr_postops.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/core/progress.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <stdexcept>
#include <atomic>
#include <map>
#include <mutex>
#include <charconv>
#include <string>
#include <optional>
#include <thread>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <immintrin.h>

namespace strata::core {
namespace {

// Only exact snapshots and packed sidecars use local ordinals. Resident
// tables, DIRECT512 masks and kernel dispatch always use physical layers.
inline int expert_layer(int device, int lb, int i) {
    return cycle::enabled() ? cycle::layer(device, i) : lb + i;
}
inline uint64_t exact_owner_mask(int device, int lb) {
    return cycle::enabled() ? cycle::mask(device) : uint64_t(0x3ff) << lb;
}

constexpr float EPS = 1e-6f;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
const bool g_dbg = std::getenv("STRATA_VERIFY_DEBUG") != nullptr;
inline bool g_lfuse() { static const bool on = [] { const char* v = std::getenv("STRATA_LFUSE"); return v != nullptr && v[0] == '1'; }(); return on; }
// STRATA_ROUTE_RESIDENT=<margin logits> (+ STRATA_ROUTE_RESIDENT_RANKS=lo-hi, default 6-9): residency-biased routing.
struct RouteResidentCfg;
RouteResidentCfg& route_resident_cfg();
struct RouteResidentCfg {
    float margin = 0.0f;
    int lo = 6, hi = 9;
    // #1578: one counter block per GPU.  A layer split inits a verifier per stage; a block allocated on whichever device
    // was current at the first init is unreachable from the other stage's kernels without P2P (illegal memory access).
    // The Verifier asks for its device's block in init (outside graph capture) and keeps the pointer: a launch never
    // picks the block by the host thread's current device.  nullptr (the allocation failed): the kernel runs without counters.
    std::mutex mu;
    std::map<int, unsigned long long*> blocks;
    unsigned long long* stats_on(int dev) {
        if (margin <= 0.0f || dev < 0) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        const auto it = blocks.find(dev);
        if (it != blocks.end()) return it->second;
        unsigned long long* p = nullptr;
        {
            const OnDevice on(dev);
            if (cudaMalloc((void**) &p, 8 * sizeof(unsigned long long)) != cudaSuccess ||
                cudaMemset(p, 0, 8 * sizeof(unsigned long long)) != cudaSuccess) {
                (void) cudaGetLastError();
                if (p != nullptr) cudaFree(p);
                p = nullptr;
                std::fprintf(stderr, "route-resident: the counters could not be allocated on GPU %d; it runs without them\n", dev);
            }
        }
        if (blocks.empty()) {
            std::atexit([] {
                RouteResidentCfg& c = route_resident_cfg();
                for (const auto& kv : c.blocks) {
                    if (kv.second == nullptr) continue;
                    unsigned long long h[8] = {};
                    if (cudaSetDevice(kv.first) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess ||
                        cudaMemcpy(h, kv.second, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        (void) cudaGetLastError();
                        continue;
                    }
                    char who[32] = "";
                    if (c.blocks.size() > 1) std::snprintf(who, sizeof who, " (GPU %d)", kv.first);
                    std::fprintf(stderr, "route-resident%s: margin=%g ranks=%d-%d windows T>8 (prompt reads): tail_nonres=%llu swaps=%llu (%.1f%%) nonres_entries before=%llu after=%llu\n",
                                 who, c.margin, c.lo, c.hi, h[0], h[1], h[0] ? 100.0 * h[1] / h[0] : 0.0, h[2], h[3]);
                    std::fprintf(stderr, "route-resident%s: margin=%g ranks=%d-%d windows T<=8 (decode): tail_nonres=%llu swaps=%llu (%.1f%%) nonres_entries before=%llu after=%llu\n",
                                 who, c.margin, c.lo, c.hi, h[4], h[5], h[4] ? 100.0 * h[5] / h[4] : 0.0, h[6], h[7]);
                }
            });
        }
        blocks[dev] = p;
        return p;
    }
};
RouteResidentCfg& route_resident_cfg() {
    static RouteResidentCfg c;
    static const bool parsed = [] {
        if (const char* v = std::getenv("STRATA_ROUTE_RESIDENT")) c.margin = (float) std::atof(v);
        if (const char* v = std::getenv("STRATA_ROUTE_RESIDENT_RANKS")) std::sscanf(v, "%d-%d", &c.lo, &c.hi);
        return true;
    }();
    (void) parsed;
    return c;
}
inline bool g_lfuse_gate() { static const bool on = [] { const char* v = std::getenv("STRATA_LFUSE_GATE"); return v == nullptr || v[0] != '0'; }(); return on; }
inline bool g_lfuse_pair() { static const bool on = [] { const char* v = std::getenv("STRATA_LFUSE_PAIR"); return v == nullptr || v[0] != '0'; }(); return on; }
inline bool g_qdedup() { static const bool on = [] { const char* v = std::getenv("STRATA_VERIFY_QDEDUP"); return v != nullptr && std::atoi(v) != 0; }(); return on; }
// S26 STRATA_QFUSE=1: activation q8_1 images written by their producers (the GDN output norm) - the same bytes
// fork F4 (Eddoursul): 2-4 token dense projections read an interleaved copy of the q8_1 activations (bitwise the same
// outputs); STRATA_MMVQ_IL=0 keeps native_mmvq's multi-column kernels
inline bool g_mmvq_il() { static const bool on = [] { const char* v = std::getenv("STRATA_MMVQ_IL"); return v == nullptr || v[0] != '0'; }(); return on; }
// 143-amdk: STRATA_QFUSE_HC - only the hyper-connection read writes its consumer's q8_1 image (not the GDN recurrence): gfx12 default (=0 / 1 forces off / on)
inline bool g_qfuse_hc() {
#if defined(STRATA_USE_HIP)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QFUSE_HC");
        if (v != nullptr) return std::atoi(v) != 0;
        int dev = 0;
        cudaDeviceProp p;
        return cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
               strata::kernels::gfx_arch_is_gfx12(p.gcnArchName);
    }();
    return on;
#else
    return false;
#endif
}
// fork 34a35db + b063c13 (Eddoursul), STRATA_SIDE_MIXER=1 / =2 (opt-in): the mixer's work that reads only the layer's
// input on branches of the window's graph (bitwise the same outputs); 0 / unset = in line, and no branch stream is created
inline int g_side_mixer() { static const int m = [] { const char* v = std::getenv("STRATA_SIDE_MIXER"); return v ? std::max(0, std::min(2, std::atoi(v))) : 0; }(); return m; }
inline bool g_qfuse() { static const bool on = [] { const char* v = std::getenv("STRATA_QFUSE"); return v != nullptr && std::atoi(v) != 0; }(); return on; }
#define VDBG(...) do { if (g_dbg) { std::fprintf(stderr, "verify dbg: " __VA_ARGS__); std::fflush(stderr); } } while (0)

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

// #649 (HIP, opt-in A/Bs for the gfx1030 verify timeouts; CUDA never reads them)
//   STRATA_VERIFY_COHERENT=1  the handshake words and rows in explicitly coherent (fine-grained) host memory
//   STRATA_DOORBELL_STORE=1   the GPU stores each step's ring instead of read-modify-writing it over PCIe
bool env_on(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != 0 && e[0] != '0';
}
#if defined(STRATA_USE_HIP)
const bool g_coherent = env_on("STRATA_VERIFY_COHERENT");
const bool g_doorbell_store = env_on("STRATA_DOORBELL_STORE");
#endif
const bool g_trace = env_on("STRATA_VERIFY_TRACE");
// These gfx906 experiments require the literal value "1"; absent, "0", and other values stay off.
bool gfx906_opt_in(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && value[0] == '1' && value[1] == '\0';
}
// Empty PCIe-stage idea: closed PR #2223. Runtime gfx906/wave64 guards are local additions.
// Snapshot per verifier before graph capture, not from the first device queried by the process.
bool gfx906_wave64_device(int device) {
    if (device < 0) return false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return prop.warpSize == 64 && strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx906");
}

const bool g_no_multi_gr = env_on("STRATA_NO_MULTI_GR");   // #783 PR-g: per-token GR reads/writes and generic-T kernels again
const bool g_no_batch_kv = env_on("STRATA_NO_BATCH_KV_STEP");   // #783 PR-d: per-token K/V and indexer appends again
// STRATA_BATCH_SELF_COMMIT=1 (opt-in): a batch window whose rows are each another slot's one token keeps them itself,
// as a one-token window does (record_window): the GDN conv histories and states advance inside the window graph, and
// no commit graph runs after it.  Such a window's commit is unconditional (each slot keeps its one row), and the rest
// of the commit graph only repeats what the window wrote: the indexer tails are put back and appended again from the
// same rows, the PLE histories are put back to the window's own snapshot.
const bool g_batch_self_commit = env_on("STRATA_BATCH_SELF_COMMIT");
// STRATA_QSA_SLOTS=1 (opt-in): in a batch window, a QSA layer's block scores, top-k and attention run as one launch
// each over the window's rows (up to 8 per launch, each row reading its own slot's indexer keys and K/V) instead of
// one call per row; every row is computed by the same kernel with the same arithmetic as its own call.  Not with a
// streamed KV cache (a row's block resolve could evict the blocks an earlier row of the same slot selected).
const bool g_qsa_slots = env_on("STRATA_QSA_SLOTS");

// every row of a batch window is another slot's (no slot has proposal rows)
bool one_row_per_slot(const int* rows, int S) {
    for (int i = 0; i < S; ++i)
        for (int j = i + 1; j < S; ++j)
            if (rows[i] == rows[j]) return false;
    return S >= 1;
}
bool batch_self_commits(const int* rows, int S) { return g_batch_self_commit && one_row_per_slot(rows, S); }

// The shared expert runs on its own stream, forked off and joined back per layer (`sh_fork` in record_window).  The
// overlap pays off on CUDA, where it was added (cfd3b72).  On HIP a cross-stream event dependency costs more than the
// shared expert takes to run, so there the fork starts off: same binary, same 48,067-token prompt, three runs each on a
// Radeon AI PRO R9700 (gfx1201, ROCm 6.4.3), the fork off decodes at 62.9 t/s against 43.4 t/s with it on.  The
// profiler turns the fork off to time the stages, so a profiled run never showed that.  #816 reports the same fall on a
// gfx1030 (RX 6800, Windows, 42.5 -> 56.4 t/s).  STRATA_SH_STREAM overrides either default: `=1` forks, `=0` does not.
// Strix Halo (gfx1151, unified memory) is the exception: the fork pays there (+1.8% UD-IQ4_XS, +6.7% UD-Q4_K_XL decode
// at 8K, ids identical), so the gfx1151 arch table sets STRATA_SH_STREAM=1.  Read on first use, after that table ran.
bool sh_stream_on() {
    static const bool on = [] {
        if (const char* v = std::getenv("STRATA_SH_STREAM")) return v[0] != '0';
#if defined(STRATA_USE_HIP)
        return false;
#else
        return true;
#endif
    }();
    return on;
}

// A one-token window always keeps its token, so its graph advances the sequence state itself (the GDN conv history
// and recurrence state) and Verifier::commit launches no commit graph after it (eddoursul's fork, F7).  CUDA only:
// HIP keeps the commit graph after every window (STRATA_ONE_TOKEN_COMMIT=0 does too).
// The head's hyper-connection read for the window's tokens in one launch set (CUDA; HIP keeps gr_read per token;
// STRATA_HEAD_MIX_MULTI=0 does too): bitwise the same sums.
bool head_mix_multi_enabled() {
#if defined(STRATA_USE_HIP)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HEAD_MIX_MULTI");   // HIP: opt-in (=1)
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HEAD_MIX_MULTI");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
#endif
}

// 143-amdk: the wait for a host flag folded into the copy that follows it (wait_copy_i32_from_mapped,
// copy_rows_from_mapped_after): same reads, same values, one kernel node fewer each.  A dependent kernel costs ~2.4 us in a
// gfx1201 graph whatever it does; measured on gfx12 only, so it is on there by default.  STRATA_FUSE_WAIT=0 / 1 forces it
// off / on (HIP builds; a CUDA build never fuses).
bool fuse_wait_on() {
#if defined(STRATA_USE_HIP)
    static const int env = [] {
        const char* v = std::getenv("STRATA_FUSE_WAIT");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        per_dev[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#else
    // CUDA: STRATA_FUSE_WAIT=1 folds both waits (the plan's and the CPU rows'), =2 only the plan's, =0 neither.  Turing
    // default 2 (RTX 2080 Ti, Flash-Next Q2_0, two runs each: +0.6..+1.4 % decode); the rows' version makes every row
    // block of the copy poll the flag over PCIe and was -1.5 % there, so it stays opt-in.
    static const int env = [] { const char* v = std::getenv("STRATA_FUSE_WAIT"); return v != nullptr ? std::atoi(v) : -1; }();
    if (env >= 0) return env == 1 || env == 2;
    return false;
#endif
}
// 143-amdk's rows version of the folded wait (copy_rows_from_mapped_after): HIP with fuse_wait_on, CUDA STRATA_FUSE_WAIT=1
bool fuse_rows_on() {
#if defined(STRATA_USE_HIP)
    return fuse_wait_on();
#else
    static const bool on = [] { const char* v = std::getenv("STRATA_FUSE_WAIT"); return v != nullptr && std::atoi(v) == 1; }();
    return on;
#endif
}

// 143-amdk: STRATA_FUSE_CONVAB=1 - the GDN conv and the a/b projections in one launch.  Opt-in: measured -0.3% on gfx1201 (the a/b dot chain is the longer one).
bool fuse_convab_on() {
#if defined(STRATA_USE_HIP)
    static const bool on = [] { const char* v = std::getenv("STRATA_FUSE_CONVAB"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
#else
    return false;
#endif
}

// 143-amdk: STRATA_FUSE_HITS - moe_hit_add folded into the combine (gfx12 default; =0 / 1 forces off / on)
bool fuse_hits_on() {
#if defined(STRATA_USE_HIP)
    static const int env = [] { const char* v = std::getenv("STRATA_FUSE_HITS"); return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        per_dev[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#else
    return false;
#endif
}

bool one_token_self_commit() {
#if defined(STRATA_USE_HIP)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ONE_TOKEN_COMMIT");   // HIP: opt-in (=1)
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ONE_TOKEN_COMMIT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
#endif
}

bool mapped(size_t bytes, void** h, void** d) {
#if defined(STRATA_USE_HIP)
    if (g_coherent) {
        if (hipHostMalloc(h, bytes, hipHostMallocMapped | hipHostMallocCoherent |
                                        (peer_portable() ? hipHostMallocPortable : 0)) != hipSuccess)
            return false;
        std::memset(*h, 0, bytes);
        return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
    }
#endif
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped | (peer_portable() ? cudaHostAllocPortable : 0)) != cudaSuccess) return false;   // multi-GPU: portable only with a peer - the peer card writes its rows into them
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

strata::kernels::QsaShapes shapes_of(const ModelGeometry& g) { return qsa_shapes(g); }

const WeightRef* need(const LayerView& v, const char* suffix, std::string& err) {
    const WeightRef* r = v.get(suffix);
    if (r == nullptr && err.empty()) err = v.name(suffix) + " is missing";
    return r;
}

bool native_of(const WeightRef* w, const std::string& name, std::string& err) {
    if (w == nullptr) return false;
    const auto dense_shape=qwen4_dense_w4::selected_shape(name);
    if(dense_shape.selected && !qwen4_dense_w4::weight_valid(*w,dense_shape)){
        err="verify: missing or invalid explicit W4 bank: "+name;return false;
    }
    if (w->native_data == nullptr) {
        err = "verify: " + name + " is not served natively (run with --native)";
        return false;
    }
    return true;
}

}  // namespace

namespace {
std::atomic<const Verifier*> g_diag_verifier{nullptr};
void diag_active_verifier(std::FILE* f) {
    if (const Verifier* v = g_diag_verifier.load()) v->diag(f);
}
// #267: every live verifier (a layer split has one per stage), for the release before the engine ends
constexpr int kLiveMax = 16;
std::atomic<Verifier*> g_live[kLiveMax];
// Do not let destruction reclaim a registered verifier during watchdog release.
// Only the fatal callback and unregistration take this lock, never a window.
std::mutex g_live_teardown;
void release_live_verifiers(std::FILE* f) {
    const std::lock_guard<std::mutex> guard(g_live_teardown);
    for (auto& slot : g_live) if (auto* v=slot.load()) v->signal_gpu_waits();
    for (auto& slot : g_live)
        if (Verifier* v = slot.load()) {
            const Clock::time_point t0 = Clock::now();
            const bool done = v->release_gpu_waits(5000);
            if (f != nullptr)
                std::fprintf(f, "strata: released the verify window's GPU waits (#267): the GPU %s\n",
                             done ? ("finished in " + std::to_string((long long) ms_since(t0)) + " ms").c_str()
                                  : "did not finish within 5 s");
        }
    if (f != nullptr) std::fflush(f);
}
// #649: the host side of STRATA_VERIFY_TRACE - a ring of the last kTraceN handshake events of every verifier
struct TraceEv {
    int64_t t_ns;
    const void* who;
    int64_t window, step, layer, aux;
    uint32_t seq, flag, a, b;
    const char* what;
};
constexpr uint64_t kTraceN = 4096;
TraceEv g_trace_ring[kTraceN];
std::atomic<uint64_t> g_trace_next{0};
int64_t trace_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}
std::string released_note(bool drained) {
    return drained ? "; its GPU waits were released and the GPU finished (#267)"
                   : "; its GPU waits were released but the GPU did not finish within 5 s (#267)";
}
// #267 test hook: STRATA_TEST_VERIFY_STALL=N withholds the last layer's flag in the N-th window (1-based), so the
// GPU spins on a flag nobody raises - the bounded window wait and the release are then what ends it.  Unset: never.
const int64_t g_test_stall = [] {
    const char* e = std::getenv("STRATA_TEST_VERIFY_STALL");
    return e != nullptr ? (int64_t) std::atoll(e) : (int64_t) 0;
}();
// The overlapped split's hand-off wait on the GPU is bounded: STRATA_SPLIT_WAIT_MS (default 30000, 0 = no bound).
// The host's own per-layer wait (20 s, #267) normally ends a stalled window first; this bound is the backstop for
// a host that is gone (a killed process must not leave a kernel spinning on its card).
const unsigned long long g_split_wait_ns = [] {
    const char* e = std::getenv("STRATA_SPLIT_WAIT_MS");
    if (e && cycle::enabled()) {
        // A cyclic failure may encounter several consecutive waits. Never
        // accept an unbounded wait or a larger budget than the default.
        unsigned ms = 0;
        const char* end = e + std::strlen(e);
        const auto parsed = std::from_chars(e, end, ms);
        if (parsed.ec != std::errc{} || parsed.ptr != end || !ms || ms > 30000) return 0ull;
        return ms * 1000000ull;
    }
    return (unsigned long long) (e != nullptr ? std::atoll(e) : 30000) * 1000000ull;
}();
// test hook: STRATA_TEST_HANDOFF_DROP=N - the writing stage's N-th window (1-based) leaves its hand-off flag down, as
// if the publish were lost; the reading stage's bounded wait (or the host's) must then end the window cleanly.
const int64_t g_test_drop = [] {
    const char* e = std::getenv("STRATA_TEST_HANDOFF_DROP");
    return e != nullptr ? (int64_t) std::atoll(e) : (int64_t) 0;
}();
}  // namespace

// Acyclic logical edges despite the physical 3 -> 0 wrap. All consumers
// are bounded, one owner stream per device. Keep storage until ALL owner
// graphs have disappeared; a failed drain must never recycle the mapping.
struct Verifier::CycleBox {
    struct Wire {
        alignas(64) uint32_t ready;
        alignas(64) uint32_t error[80];
        alignas(64) float rows[8*(5*2048+4)];
    };
    Wire* host = nullptr;
    Wire* dev[4] = {};
    std::atomic<bool> lost{false};
    ~CycleBox() { if (host && !lost.load()) cudaFreeHost(host); }
    void release() {
        lost.store(true);
        for (int i=0;i<cycle::edges;++i) __atomic_store_n(&host[i].ready,UINT32_MAX,__ATOMIC_RELEASE);
    }
};

bool Verifier::cycle_prepare(std::string& err) {
    if (!cycle_box_) {
        auto box=std::make_shared<CycleBox>();
        constexpr size_t bytes=cycle::edges*sizeof(CycleBox::Wire);
        if (cudaHostAlloc((void**)&box->host,bytes,cudaHostAllocMapped|cudaHostAllocPortable)!=cudaSuccess) {
            err="cycle: host allocation";return false;
        }
        std::memset(box->host,0,bytes);
        int k=0;
        for (auto v=this;v;v=v->next_,++k) {
            const OnDevice on(k);
            if(k>=4 || v->device_!=k || !SwiftEarly::selected(k) || !v->hcount_d_ || v->released_ ||
               !v->ar_on() || v->lb_!=10*k || v->le_!=10*k+10 || v->max_t_>8 ||
               cudaHostGetDevicePointer((void**)&box->dev[k],box->host,0)!=cudaSuccess) {
                err="cycle: expected four ordered resident owners";return false;
            }
        }
        if(k!=4) {err="cycle: incomplete chain";return false;}
        for (auto v=this; v; v=v->next_) {
            v->cycle_box_ = box;
            v->cycle_cancel_.store(box.get(), std::memory_order_release);
        }
        std::fprintf(stderr,"SWIFT_CYCLE visits=%d edges=%d groups=4 rx=1\n",cycle::visits,cycle::edges);
    }
    if(cycle_box_->lost.load() || released_) {err="cycle: previous window failed";return false;}
    for(int i=0;i<cycle::edges;i++) {
        auto& e=cycle_box_->host[i];
        std::memset(e.error,0,sizeof(e.error));
        __atomic_store_n(&e.ready,0u,__ATOMIC_RELEASE);
    }
    _mm_sfence();
    // A concurrent watchdog can have raised the words during the reset.
    if (cycle_box_->lost.load() || released_) { err="cycle: released during preparation"; return false; }
    return true;
}

void Verifier::signal_gpu_waits() {
    released_.store(true);
    if (auto* box = cycle_cancel_.load(std::memory_order_acquire)) box->release();
    ep_helper_.signal();
    dense_peers_.signal();
    if (auto* world = ep_window_cancel_.load(std::memory_order_acquire)) world->signal();
    // the words the spin kernels read (wait_flag_ge, wait_flag_ge_or) are mapped host memory, so a store here
    // reaches them with no API call; UINT32_MAX is past every ring.  (E-6's skip words are device memory, but
    // wait_flag_ge_or also returns on its flag.)  A host function raising flag B later only raises.
    for (uint32_t* p : {h_flag_, h_flagA_, h_flagB_, hflag_in_h_})   // + an overlapped split's hand-off wait
        if (p != nullptr) *(volatile uint32_t*) p = UINT32_MAX;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    _mm_sfence();
}

bool Verifier::release_gpu_waits(int timeout_ms) {
    // service()/done() can get here before control returns to the Loop driver.
    // Its peers may be waiting for this same host thread. Wake every registered
    // wait word before any device switch or stream query on this fatal path.
    if (loop_steps_ && always_publish_)
        for (auto& slot : g_live) if (auto* v=slot.load()) v->signal_gpu_waits();
    signal_gpu_waits();
    trace_ev("RELEASE", -1, -1, timeout_ms);
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    for (cudaStream_t s : {cs_, copy_}) {
        if (s == nullptr) continue;
        for (;;) {
            const auto state=cudaStreamQuery(s);
            if (state==cudaSuccess) break;
            if (state!=cudaErrorNotReady) return false;
            if (hs_triggered_ < hs_launched_) {   // STRATA_GFX906_HEAD_SPLIT: a released window's head still needs its slots
                std::string e2;
                (void) hs_poll(e2);
            }
            if (ms_since(t0) > timeout_ms) {
                trace_ev("RELEASE-NOT-DRAINED", -1, -1, (int64_t) ms_since(t0));
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    if (!ep_helper_.drain(std::max(0, timeout_ms - (int)ms_since(t0))) ||
        !dense_peers_.drain(std::max(0, timeout_ms - (int)ms_since(t0)))) return false;
    if (auto* world = ep_window_cancel_.load(std::memory_order_acquire))
        if (!world->drain(std::max(0, timeout_ms - (int)ms_since(t0)))) return false;
    trace_ev("RELEASE-DRAINED", -1, -1, (int64_t) ms_since(t0));   // aux: ms the GPU took to finish once released
    return true;
}

void Verifier::trace_ev(const char* what, int64_t step, int64_t layer, int64_t aux) const {
    if (!g_trace) return;
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    TraceEv& e = g_trace_ring[g_trace_next.fetch_add(1) % kTraceN];
    e = {trace_now_ns(), this, windows, step, layer, aux, rd(h_seq_), rd(h_flag_), rd(h_flagA_), rd(h_flagB_), what};
}

void Verifier::trace_dump(std::FILE* f) const {
    if (!g_trace || f == nullptr) return;
    static const char* names[kProfPer] = {"pre", "hc-read0", "qkv gemv", "conv", "ab", "z", "rec", "kv-idx",
                                          "k/v rope", "kv append", "q", "scores+topk", "kv-resolve", "attention",
                                          "gate", "", "out-proj", "router+ring", "shared", "waitA", "VRAM hits", "waitB",
                                          "PCIe grp", "waitCPU", "combine", "", "head", "", "", "", "", "", ""};
    const uint64_t end = g_trace_next.load();
    const uint64_t n = end < 160 ? end : 160;
    std::fprintf(f, "strata verify trace (#649): the last %llu handshake events (host clock, us before the last; "
                    "words: seq = GPU rang, flag = CPU served, A = plan, B = copies)\n", (unsigned long long) n);
    const int64_t t_last = n ? g_trace_ring[(end - 1) % kTraceN].t_ns : 0;
    for (uint64_t i = end - n; i < end; ++i) {
        const TraceEv& e = g_trace_ring[i % kTraceN];
        if (e.what == nullptr) continue;
        std::fprintf(f, "  %10.1f %-20s v%p window %lld step %lld layer %lld aux %lld | seq %u flag %u A %u B %u\n",
                     (double) (t_last - e.t_ns) / 1000.0, e.what, e.who, (long long) e.window, (long long) e.step,
                     (long long) e.layer, (long long) e.aux, e.seq, e.flag, e.a, e.b);
    }
    if (trace_h_ == nullptr || g_ == nullptr) return;
    // the breadcrumbs: every stamp point the GPU passed in this window (ns of the GPU clock after the window's first)
    unsigned long long t0 = ~0ull;
    for (size_t i = 0; i < trace_n_; ++i) {
        const unsigned long long t = *(const volatile unsigned long long*) (trace_h_ + i);
        if (t != 0 && t < t0) t0 = t;
    }
    if (t0 == ~0ull) {
        std::fprintf(f, "strata verify trace: no GPU breadcrumb in this window (the GPU never started it)\n");
        return;
    }
    int64_t last_l = -1;
    for (int64_t l = 0; l <= g_->n_layers; ++l)
        for (int i = 0; i < kProfPer; ++i)
            for (int grp = 0; grp < 2; ++grp)
                if (trace_h_[(size_t) ((l * kProfPer + i) * 2 + grp)] != 0) last_l = l;
    std::fprintf(f, "strata verify trace: GPU breadcrumbs (us after the window's first), the GPU got as far as layer "
                    "%lld:\n", (long long) last_l);
    for (int64_t l = std::max<int64_t>(0, last_l - 2); l <= std::min<int64_t>(g_->n_layers, last_l + 1); ++l)
        for (int grp = 0; grp < 2; ++grp) {
            std::string line;
            char b[64];
            for (int i = 0; i < kProfPer; ++i) {
                const unsigned long long t = trace_h_[(size_t) ((l * kProfPer + i) * 2 + grp)];
                if (t == 0) continue;
                std::snprintf(b, sizeof b, " %s(%d)=%.1f", names[i], i, (double) (t - t0) / 1000.0);
                line += b;
            }
            if (!line.empty())
                std::fprintf(f, "  layer %lld group %d:%s\n", (long long) l, grp, line.c_str());
        }
    std::fflush(f);
}

void Verifier::diag(std::FILE* f) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    // #251: outside a verify stage these are the LAST window's numbers (it finished), not the stalled work's
    const char* where = progress().where.load();
    const bool current = where != nullptr && std::strncmp(where, "verify window", 13) == 0;
    std::fprintf(f, "  verify window%s: %d tokens at position %lld, host at layer step %u; the GPU rang %u; flags: "
                    "served %u, plan (A) %u, copies (B) %u\n", current ? "" : " (last window, not the current stage)",
                 last_t_, (long long) last_pos0_, cur_layer_ + 1, rd(h_seq_), rd(h_flag_), rd(h_flagA_), rd(h_flagB_));
    trace_dump(f);   // #649: STRATA_VERIFY_TRACE=1 only
}

Verifier::~Verifier() {
    const OnDevice owner(device_);
    const Verifier* self = this;
    g_diag_verifier.compare_exchange_strong(self, nullptr);
    {
        const std::lock_guard<std::mutex> guard(g_live_teardown);
        for (auto& slot : g_live) {
            Verifier* me = this;
            slot.compare_exchange_strong(me, nullptr);
        }
    }
    ep_helper_.signal();
    dense_peers_.signal();
    ep_window_cancel_.store(nullptr, std::memory_order_release);
    if (ep_window_) ep_window_->signal();
    if (cs_ && (!SwiftEarly::selected(device_) || cudaStreamSynchronize(cs_) != cudaSuccess)) {
        owner_lost_ = true;
        if (cycle_box_) cycle_box_->release();
        if (swift_early_) swift_early_->abort_window();
    }
    (void)ep_helper_.drain(5000);
    (void)dense_peers_.drain(5000);
    if (ep_window_) (void)ep_window_->drain(5000);
    if (sh_cs_) cudaStreamSynchronize(sh_cs_);
    strata::kernels::qwen4_micro_trace_finish(device_);
    strata::kernels::qwen4_phase_trace_finish(device_);
    for (auto& e : exec_)
        if (e) cudaGraphExecDestroy(e);
    for (auto& e : sample_exec_)
        if (e) cudaGraphExecDestroy(e);
    for (auto& e : top_exec_)
        if (e) cudaGraphExecDestroy(e);
    for (auto& group : long_exec_)
        for (auto& e : group) if (e) cudaGraphExecDestroy(e);
    for (auto& e : exec_nr_)
        if (e) cudaGraphExecDestroy(e);
    if (commit_exec_) cudaGraphExecDestroy(commit_exec_);
    for (auto& kv : exec_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    for (auto& kv : commit_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    if (q8_sources_) {
        const OnDevice on(device_);
        cudaFree(q8_sources_);
    }
    if (down5_bank_) {
        const OnDevice on(device_);
        cudaFree(down5_bank_);
    }
    if (tail56_bank_) {
        const OnDevice on(device_);
        cudaFree(tail56_bank_);
    }
    if (arena_b_) cudaFree(arena_b_);
    if (h_commitb_) cudaFreeHost(h_commitb_);
    if (qcnt_) cudaFree(qcnt_);
    if (d_spec_) cudaFree(d_spec_);
    if (logit_bias_device_) cudaFree(logit_bias_device_);
    if (cs_ && cs_ != ext_stream_) cudaStreamDestroy(cs_);   // set_stream: the stage's stream, shared, not ours
    if (sh_cs_) cudaStreamDestroy(sh_cs_);
    if (copy_) { cudaStreamSynchronize(copy_); cudaStreamDestroy(copy_); }
    if (side_) cudaStreamDestroy(side_);
    if (side2_) cudaStreamDestroy(side2_);
    for (cudaEvent_t e : {mfork_, mjoin_, pfork_, pjoin_})
        if (e) cudaEventDestroy(e);
    if (sink_ev_) cudaEventDestroy(sink_ev_);
    if (commit_done_) cudaEventDestroy(commit_done_);
    if (ev_done_) cudaEventDestroy(ev_done_);
    if (ev_commit_) cudaEventDestroy(ev_commit_);
    if (prof_pin_) cudaFreeHost(prof_pin_);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    for (cudaStream_t s : df_side_)
        if (s) cudaStreamDestroy(s);
    if (df_fork_) cudaEventDestroy(df_fork_);
    for (cudaEvent_t e : df_join_)
        if (e) cudaEventDestroy(e);
    hs_free();   // STRATA_GFX906_HEAD_SPLIT
    if (arena_) cudaFree(arena_);
    if (hcount_d_) cudaFree(hcount_d_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_commit_, h_ple_, h_out_, h_x_, h_ids_, h_w_, h_seq_, h_flag_, h_ymiss_,
                     h_flagA_, h_plan_, h_flagB_, h_plan_err_, h_nf_, herr_h_, hdrop_h_, h_bal_};
    for (void* h : hosts)
        if (h) cudaFreeHost(h);
}

bool Verifier::set_logit_bias(const std::vector<float>& bias, std::string& err) {
    if (next_ && !next_->set_logit_bias(bias, err)) return false;
    if (le_ < g_->n_layers) return true;
    const OnDevice on_device(device_);
    if (!bias.empty() && bias.size() != (size_t) n_vocab_) {
        err = "logit_bias vocabulary size mismatch"; return false;
    }
    if (bias != logit_bias_host_ && !bias.empty()) {
        const size_t bytes = bias.size() * sizeof(float);
        if ((!logit_bias_device_ && cudaMalloc((void**) &logit_bias_device_, bytes) != cudaSuccess) ||
            cudaMemcpy(logit_bias_device_, bias.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "cannot upload logit_bias"; return false;
        }
    }
    logit_bias_host_ = bias;
    sampling_.logit_bias = bias.empty() ? nullptr : logit_bias_device_;
    return true;
}

bool Verifier::init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
                    const NativeHead* head, int max_t, std::string& err) {
    if (cycle::enabled() && !g_split_wait_ns) {
        err = "cycle: STRATA_SPLIT_WAIT_MS must be an integer in 1..30000";
        return false;
    }
    g_diag_verifier.store(this);
    diag_verify_fn().store(&diag_active_verifier);
    bool registered=false;
    for (auto& slot : g_live) {
        Verifier* none = nullptr;
        if (slot.load() == this || slot.compare_exchange_strong(none, this)) { registered=true; break; }
    }
    if (cycle::enabled() && !registered) { err="cycle: verifier exceeds the #267 peer registry"; return false; }
    if (loop_steps_ && always_publish_ && !registered) { err="Loop verifier exceeds the #267 peer registry"; return false; }
    release_gpu_fn().store(&release_live_verifiers);
    const bool device_ok = cudaGetDevice(&device_) == cudaSuccess;   // this stage's actual device
    // Dynamic PCIe balancing can request a nonempty share; retain its original graph.
    no_pcie_group_ = device_ok && bal_ == nullptr && gfx906_opt_in("STRATA_NO_PCIE_GROUP") && gfx906_wave64_device(device_);
    // The existing no-PCIe path rejects nonempty plans before publishing or DMA.
    omit_pcie_staging_ = no_pcie_group_ && gfx906_opt_in("STRATA_VERIFY_NO_PCIE_STAGING");
    rr_stats_ = route_resident_cfg().stats_on(device_);   // STRATA_ROUTE_RESIDENT: this GPU's counters, outside graph capture
    strata::kernels::fused_gr_check();   // once per card: which bitwise-equal hyper-connection read runs there
    strata::kernels::fused_gr_persist_init();   // opt-in STRATA_HC_PERSIST=1 (HIP)
    wt_ = &wt;
    g_ = &g;
    ss_ = &ss;
    hits_ = hits;
    head_ = head;
    max_t_ = max_t;
    sampling_.greedy = true;      // a fresh verifier samples greedily until set_sampling says otherwise
    sampling_.temperature = 0.0f;
    if (max_t < 2 || max_t > strata::kernels::kVerifyMaxT || max_t > strata::kernels::cpu::MAXT) {
        err = "verify: the window must hold 2.." + std::to_string(strata::kernels::kVerifyMaxT) + " tokens";
        return false;
    }
    if (hits.d_res == nullptr || hits.cache_base == nullptr || hits.blob <= 0) {
        err = "verify: needs the profile-filled VRAM expert tier (--expert-profile and --expert-cache); with "
              "--expert-cache auto, no VRAM was left for it - the 'no VRAM is left for the expert cache' line above "
              "says how much is short and what makes room (a smaller --max-context, --kv q4_0, a smaller prepared "
              "subset via --mtp-draft-vocab FILE, images on the CPU)";
        return false;
    }
    std::string why;
    if (!layer_verify_compatible(why)) {
        err = "verify: " + why + " (the verify window reproduces the default native decode path)";
        return false;
    }
    if (!strata::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr) || ss.k != strata::core::kCompiledGeometry.n_expert_used || g.ssm_state_size != 128 ||
        g.ssm_d_conv != 4) {
        err = "verify: geometry differs from the artifact's";
        return false;
    }
    if (le_ < 0) le_ = g.n_layers;
    if (lb_ < 0 || lb_ >= le_ || le_ > g.n_layers || (lb_ > 0 && hand_in_ == nullptr) ||
        (le_ < g.n_layers && hand_out_ == nullptr)) {
        err = "verify: the stage's layer range or its hand-off buffers are wrong";
        return false;
    }
    if (loop_steps_) {
        if (loop_count_ != le_-lb_ || !ext_stream_ || split_ || hflag_in_d_ || hflag_out_d_) {
            err = "verify: Loop needs an ordered serial visit with an owner stream";
            return false;
        }
        for (int i=0; i<loop_count_; ++i) {
            const auto& step=loop_steps_[i];
            if (step.layer!=lb_+i || step.qsa!=is_qsa_layer(g,step.layer) ||
                step.slot<0 || step.slot>=(step.qsa ? ss.qsa_alloc : ss.gdn_alloc)) {
                err = "verify: Loop visit does not match the owner session";
                return false;
            }
        }
    }
    // Exact opt-in: compact only the four verifier-owned GDN histories, never session state or QSA storage.
    const bool stage_history = loop_steps_ || gfx906_opt_in("STRATA_VERIFY_STAGE_HISTORY");
    if (stage_history && (g.qsa_interval <= 0 || g.ssm_conv_channels <= 0 || g.ssm_v_heads <= 0)) {
        err = "verify: invalid geometry for stage-local GDN history";
        return false;
    }
    int64_t history_layers = g.n_gdn_layers();
    gdn_history_ord0_ = 0;
    if (stage_history) {
        int64_t first = 0, count = 0, total = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (is_qsa_layer(g, l)) continue;
            if (l < lb_) ++first;
            else if (l < le_) ++count;
            ++total;
        }
        // Check signed ordinals before casting allocation sizes. A QSA-only stage legitimately has count == 0.
        if (total != history_layers || first < 0 || first > total || count < 0 || count > total - first) {
            err = "verify: invalid stage-local GDN history range";
            return false;
        }
        gdn_history_ord0_ = first;
        history_layers = count;
    }
    const WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { err = "verify: output.weight is missing"; return false; }
    n_vocab_ = wo->ne1;

    const strata::kernels::QsaShapes s = shapes_of(g);
    cap_ = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    max_blocks_ = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    attn_scratch_floats_ = (int64_t) strata::kernels::qsa_decode_attn_scratch_floats(cap_, s);

    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
    const uint64_t C = (uint64_t) g.ssm_conv_channels, ZV = (uint64_t) g.ssm_value_dim, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t IQ = (uint64_t) g.idx_q_heads, ID = (uint64_t) g.idx_key_dim;
    const uint64_t nG = (uint64_t) history_layers, nQ = (uint64_t) g.n_qsa_layers();
    const uint64_t HS = (uint64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM;
    const uint64_t TS = (uint64_t) (s.idx_block - 1) * ID;
    const int max_in = (int) std::max<uint64_t>(std::max<uint64_t>(N, ZV), NH * HD);

    // ---- mapped staging
    bool ok = mapped(T * 4, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(T * strata::kernels::kStepCount * 4, (void**) &h_step_, (void**) &m_step_) &&
              mapped(T * (NH + NKV + IQ) * 4, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped((2 + T) * 4 + 16, (void**) &h_commit_, (void**) &m_commit_) &&
              mapped(T * N * 4, (void**) &h_ple_, (void**) &m_ple_) &&
              mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_) &&
              mapped((size_t) strata::kernels::kVerifyMaxT * strata::kernels::kNonfiniteBlocks * 4, (void**) &h_nf_,
                     (void**) &m_nf_) &&
              mapped(T * N * 4, (void**) &h_x_, (void**) &m_x_) &&
              mapped(T * K * 4, (void**) &h_ids_, (void**) &m_ids_) &&
              mapped(T * K * 4, (void**) &h_w_, (void**) &m_w_) &&
              mapped(64, (void**) &h_seq_, (void**) &m_seq_) &&
              mapped(64, (void**) &h_flag_, (void**) &m_flag_) &&
              mapped(64, (void**) &h_flagA_, (void**) &m_flagA_) &&
              mapped(64, (void**) &h_flagB_, (void**) &m_flagB_) &&
              mapped(64, (void**) &h_plan_err_, (void**) &m_plan_err_) &&
              mapped(T * K * N * 4, (void**) &h_ymiss_, (void**) &m_ymiss_);
    if (!ok) { err = "verify: mapped staging allocation failed"; return false; }
    if (bal_ != nullptr) {   // set_pcie_balance: four stamp words per (layer, group)
        if (!mapped((size_t) g.n_layers * 2 * 4 * 8, (void**) &h_bal_, (void**) &m_bal_)) {
            err = "verify: mapped balance stamps allocation failed";
            return false;
        }
        bal_p_.assign((size_t) g.n_layers * 2, 0.0);
        bal_nc_.assign((size_t) g.n_layers * 2, 0);
        bal_np_.assign((size_t) g.n_layers * 2, 0);
        bal_ok_.assign((size_t) g.n_layers * 2, 0);
        bal_->on = true;
    }
    // the GPU plan: counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) | ptr2(cap u64) | start2(cap+1)
    {
        const int64_t cap = (int64_t) (T * K);
        const int64_t i32 = 4 + (cap + 1) + cap + cap;
        const int64_t ptr_off = (i32 + 1) & ~1ll;
        plan_i32_ = ptr_off + 4 * cap + (cap + 1) + 1;
        if (!mapped((size_t) plan_i32_ * 4 * 2 + 64, (void**) &h_plan_, (void**) &m_plan_)) {
            err = "verify: mapped plan allocation failed";
            return false;
        }
        sink_.counts = h_plan_;
        sink_.start = h_plan_ + 4;
        sink_.dst = sink_.start + cap + 1;
        sink_.tok = sink_.dst + cap;
        sink_.ptr = (unsigned long long*) (h_plan_ + ptr_off);
        sink_.ptr2 = sink_.ptr + cap;
        sink_.start2 = h_plan_ + ptr_off + 4 * cap;
        sink_.cap = cap;
        sink_.publish = &Verifier::publish_plan;
        sink_.fetch = &Verifier::fetch_dma;
        sink_.ctx = this;
    }

    // ---- the device arena: the same sequence counted, then carved
    auto carve = [&](Bump& b) {
        tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(T * strata::kernels::kStepCount);
        pos_ = b.take<int32_t>(T * (NH + NKV + IQ)); commit_ = b.take<int32_t>(2 + T);
        ple_ = b.take<float>(T * N); emb_ = b.take<float>(T * N); R_ = b.take<float>(T * HC * N);
        mixed_ = b.take<float>(T * N); bo_ = b.take<float>(T * N);
        // DFlash2 target taps [T][5][N], only when they are computed (the arena, and so the expert cache, is unchanged otherwise)
        taps_ = taps_on() ? b.take<float>(T * (uint64_t) strata::kernels::dflash_qwen::kTaps * N) : nullptr;
        inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
        lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); xn_ = b.take<float>(T * HC * N);
        hcs_ = b.take<unsigned>(strata::kernels::kFusedGrSyncWords);
        if(qwen4_dense_w4::requested() &&
           strata::kernels::native_q8_1_bytes(max_in,int(T))<strata::kernels::qwen4_dense_activation_bytes(4096,int(T),8))
            throw std::runtime_error("dense W4 verifier A8 image exceeds owner scratch");
        xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes(max_in, (int) T));
        dense_qkv_xq_ = qwen4_dense_w4::config().gdn_qkv_only
            ? b.take<uint8_t>(strata::kernels::qwen4_dense_activation_bytes(2048,int(T),8)) : nullptr;
        sh_xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes(max_in, (int) T));
        xil_ = b.take<uint8_t>(strata::kernels::native_q8_1_il_bytes(max_in, 4));
        qkv_L_ = b.take<float>(nG * T * C); h_L_ = b.take<float>(nG * T * C);
        gate_L_ = b.take<float>(nG * T * HV); beta_L_ = b.take<float>(nG * T * HV);
        z_ = b.take<float>(T * ZV); y_ = b.take<float>(T * ZV); y_dummy_ = b.take<float>(T * ZV);
        qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
        kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
        idx_raw_L_ = b.take<float>(nQ * T * ID); qidx_ = b.take<float>(T * IQ * ID);
        scores_ = b.take<float>(T * (uint64_t) max_blocks_); sel_ = b.take<int32_t>(T * (uint64_t) cap_);
        attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
        attn_scratch_ = b.take<float>(T * (uint64_t) attn_scratch_floats_);
        tail_snap_ = b.take<float>(nQ * TS);
        logits_ = b.take<float>(T * (uint64_t) g.n_expert); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
        shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N); hit_out_ = b.take<float>(T * K * N);
        hit_slot_ = b.take<int32_t>(T * K); hit_dst_ = b.take<int32_t>(T * K); hit_count_ = b.take<int32_t>(4);
        plan_ = b.take<int32_t>(2 * ((uint64_t) plan_i32_ + 16));
        // Keep a valid pointer for the empty plan; planner capacity and its fail-closed check are unchanged.
        staging_ = b.take<uint8_t>(omit_pcie_staging_ ? 256 :
            (uint64_t) kStagingBlobs * strata::kernels::cpu::expert_layout().max_blob);
        hit_xq_ = b.take<uint8_t>(T * (N / 32) * 34); hit_xs_ = b.take<float>(T * (N / 32));
        nat_xq_ = b.take<uint8_t>(T * (N / 32) * 36);
        affine_xq_ = qwen4_affine_gu::requested()
            ? b.take<uint8_t>(2 * qwen4_affine_gu::activation_bytes((int)T)) : nullptr;
        hit_scratch_ = b.take<uint8_t>(std::max<uint64_t>(
            strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff),
            strata::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff)));
        head_mixed_ = b.take<float>(T * N); head_inj_ = b.take<float>(HC);
        sh_bf16_ = b.take<uint16_t>(T * N); sh_gate_ = b.take<float>(T * (uint64_t) g.n_ff);
        sh_up_ = b.take<float>(T * (uint64_t) g.n_ff); sh_g_ = b.take<float>(T + 4);
        head_logits_ = b.take<float>(T * (uint64_t) n_vocab_);
        arg_scratch_ = b.take<uint8_t>(strata::kernels::argmax_rows_scratch_bytes((int) T));
        one_ = b.take<int32_t>(4);
        hist_snap_ = b.take<float>(T * HS);
        ple_key_ = b.take<float>(T * (uint64_t) strata::kernels::NG_HC_DIM); ple_val_ = b.take<float>(T * N);
    };
    Bump count;
    carve(count);
    if (cudaMalloc(&arena_, count.used) != cudaSuccess) {
        err = "verify: the device arena (" + std::to_string(count.used >> 20) + " MiB) does not fit";
        return false;
    }
    cudaMemset(arena_, 0, count.used);
    if ((hflag_out_d_ != nullptr || cycle::enabled()) && hcount_d_ == nullptr) {   // the overlapped split's hand-off counter
        if (cudaMalloc((void**) &hcount_d_, 64) != cudaSuccess) { err = "verify: hand-off counter allocation failed"; return false; }
        cudaMemset(hcount_d_, 0, 64);
        if (!mapped(64, (void**) &hdrop_h_, (void**) &hdrop_d_)) { err = "verify: hand-off test word allocation failed"; return false; }
    }
    if (hflag_in_d_ != nullptr && herr_h_ == nullptr &&
        !mapped(64, (void**) &herr_h_, (void**) &herr_d_)) { err = "verify: hand-off error word allocation failed"; return false; }
    if (g_trace && trace_h_ == nullptr) {   // #649: the breadcrumbs, mapped so they read while the GPU hangs
        trace_n_ = (size_t) (g.n_layers + 1) * kProfPer * 2;
        if (!mapped(trace_n_ * 8, (void**) &trace_h_, (void**) &trace_m_)) {
            (void) cudaGetLastError();
            trace_h_ = trace_m_ = nullptr;
            trace_n_ = 0;
        }
#if defined(STRATA_USE_HIP)
        std::fprintf(stderr, "strata verify trace (#649): on; coherent words %s, doorbell %s, HIP_HOST_COHERENT=%s "
                             "HSA_ENABLE_SDMA=%s GPU_MAX_HW_QUEUES=%s\n", g_coherent ? "explicit" : "default",
                     g_doorbell_store ? "stored" : "incremented", std::getenv("HIP_HOST_COHERENT") ? std::getenv("HIP_HOST_COHERENT") : "-",
                     std::getenv("HSA_ENABLE_SDMA") ? std::getenv("HSA_ENABLE_SDMA") : "-",
                     std::getenv("GPU_MAX_HW_QUEUES") ? std::getenv("GPU_MAX_HW_QUEUES") : "-");
#else
        std::fprintf(stderr, "strata verify trace (#649): on\n");
#endif
    }
    prof_on_ = std::getenv("STRATA_VERIFY_PROFILE") != nullptr;
    if (!moe_capture_.init(device_, (int)lb_, (int)le_, (int)g.n_embd, (int)g.n_ff,
                           (int)ss.k, (int)g.n_expert, max_t_, !loop_steps_, err)) return false;
    if (prof_on_) {
        const size_t np = (size_t) g.n_layers * kProfPer + 4;
        if (cudaMalloc((void**) &prof_, np * 8) != cudaSuccess) { prof_on_ = false; prof_ = nullptr; cudaGetLastError(); }
        else { cudaMemset(prof_, 0, np * 8); prof_h_.assign(np, 0); }
    }
    Bump real;
    real.base = (uint8_t*) arena_;
    carve(real);
    if (Qwen4DensePeers::selective_requested()) {
        if (g.n_layers != 40 || N != 2048 || C != 8192 || ZV != 4096 || NH*2*HD != 8192 || n_vocab_ != 248320) {
            err="verify: selective TP output geometry differs"; return false;
        }
        if (!dense_peers_.prepare_outputs(device_, max_t_, nG*T*C, T*NH*2*HD, T*ZV,
                device_==3 ? T*(uint64_t)n_vocab_ : 0, qkv_L_, qfull_, z_, head_logits_, err)) return false;
    }
    {
        const int32_t one = 1;
        if (cudaMemcpy(one_, &one, sizeof one, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "verify: the arena could not be set";
            return false;
        }
    }
    sink_.staging = (unsigned long long) staging_;
    sink_.staging_cap = kStagingBlobs;
    if (omit_pcie_staging_)
        std::fprintf(stderr, "strata verify: omitted empty PCIe staging on GPU %d: %llu bytes saved\n", device_,
            (unsigned long long) ((uint64_t) kStagingBlobs * strata::kernels::cpu::expert_layout().max_blob - 256));
    (void) TS;
    // STRATA_PIPED_CONCURRENT=1 (opt-in): a prompt can run on the same GPU while the batch windows run, so the windows'
    // streams get the device's highest priority (HIP: the default priority, as the drafter's)
    auto make_stream = [](cudaStream_t* s) -> cudaError_t {
        return cudaStreamCreateWithFlags(s, cudaStreamNonBlocking);
    };
    bool copy_made = false;
    if (!copy_made && make_stream(&copy_) != cudaSuccess) {
        err = "verify: copy stream create failed";
        return false;
    }
    if (ext_stream_ != nullptr) cs_ = ext_stream_;   // set_stream (pipelined windows): the stage's shared stream
    else if (make_stream(&cs_) != cudaSuccess) cs_ = nullptr;
    if (cs_ == nullptr || make_stream(&sh_cs_) != cudaSuccess) {
        err = "verify: stream create failed";
        return false;
    }
    if (cudaEventCreateWithFlags(&commit_done_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "verify: event create failed";
        return false;
    }
    {   // STRATA_DF_BRANCH=1 (opt-in): the mixer's side branches.  Off by default: on Linux (open modules, GSP) a
        // stage's window with the branches stopped inside its graph when an NVML query (nvidia-smi) came between
        // requests (2x RTX 3090 and 2x RTX 2080 Ti, #905); never seen on Windows.  0 / unset: one stream, as before
        const char* v = std::getenv("STRATA_DF_BRANCH");
        df_branch_ = v != nullptr && std::atoi(v) != 0;
        if (df_branch_ && df_fork_ == nullptr) {
            bool okb = cudaEventCreateWithFlags(&df_fork_, cudaEventDisableTiming) == cudaSuccess;
            for (int i = 0; i < 2 && okb; ++i)
                okb = cudaStreamCreateWithFlags(&df_side_[i], cudaStreamNonBlocking) == cudaSuccess &&
                      cudaEventCreateWithFlags(&df_join_[i], cudaEventDisableTiming) == cudaSuccess;
            if (!okb) { cudaGetLastError(); df_branch_ = false; }
        }
    }
    if (cycle::enabled() && (g.n_layers != 40 || device_ < 0 || device_ > 3 || lb_ != 10*device_ || le_ != lb_+10)) {
        err = "verify: cyclic expert residency requires four ten-slot owners";
        return false;
    }
    // Check whether 100% of this owner's experts are resident in its VRAM cache.
    // When true, every layer plans on device and writes directly into parts_ without any CPU doorbells,
    // wait_flag_ge spins, PCIe empty launches, or moe_hit_add copies.
    all_resident_ = false;
    ar_off_ = false;
    h_res_ = hits.h_res;
    if (h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    if (hits.h_res != nullptr && hits.d_res != nullptr && hits.cache_base != nullptr) {
        const char* v_ar = std::getenv("STRATA_VERIFY_ALL_RESIDENT");
        if (v_ar == nullptr || std::atoi(v_ar) != 0) {
            bool all_ok = true;
            for (int i = 0; i < le_ - lb_ && all_ok; ++i) {
                const int l = expert_layer(device_, lb_, i);
                for (int64_t e = 0; e < g.n_expert; ++e) {
                    if (hits.h_res[l * g.n_expert + e] < 0) {
                        all_ok = false;
                        break;
                    }
                }
            }
            all_resident_ = all_ok;
        }
    }
    if (g_side_mixer() > 0 &&
        (cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&mfork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&mjoin_, cudaEventDisableTiming) != cudaSuccess ||
        cudaStreamCreateWithFlags(&side2_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&pfork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pjoin_, cudaEventDisableTiming) != cudaSuccess)) {
        err = "verify: the mixer branch's stream / events could not be created";
        return false;
    }
    // E-6: a layer whose routed experts are all resident is planned on the device (STRATA_VERIFY_DEVICE_PLAN=1: on;
    // exact, but neutral on RIBPC 1-2 GPUs: off by default)
    {
        const char* v = std::getenv("STRATA_VERIFY_DEVICE_PLAN");
        // (not with set_always_publish: the device table may lag the host's while windows are in flight)
        device_plan_ = !all_resident_ && !always_publish_ && (v != nullptr && std::atoi(v) != 0);
    }
    // (halo's STRATA_VERIFY_RESIDENT=1 is this window's all_resident_ graph above, which 0.1.39 has on by default)
    if (g_qfuse() || g_qfuse_hc()) {   // S26: the HC read's q8_1 group counters, zeroed once (each launch leaves them zero)
        if (cudaMalloc((void**) &qcnt_, sizeof(unsigned) * (size_t) (g.n_embd / 32)) != cudaSuccess ||
            cudaMemset(qcnt_, 0, sizeof(unsigned) * (size_t) (g.n_embd / 32)) != cudaSuccess) {
            cudaGetLastError();
            if (qcnt_) cudaFree(qcnt_);
            qcnt_ = nullptr;
        }
    }
    if (all_resident_ || device_plan_) {
        bool ok2 = true;
        if (device_plan_)
            ok2 = cudaMalloc((void**) &skip_, 64) == cudaSuccess && cudaMemset(skip_, 0, 64) == cudaSuccess;
        if (ok2 && hits.slot_off != nullptr && hits.n_slots > 0) {
            ok2 = cudaMalloc((void**) &slot_off_d_, (size_t) hits.n_slots * sizeof(unsigned long long)) == cudaSuccess &&
                  cudaMemcpy(slot_off_d_, hits.slot_off, (size_t) hits.n_slots * sizeof(unsigned long long),
                             cudaMemcpyHostToDevice) == cudaSuccess;
        }
        if (!ok2) { cudaGetLastError(); all_resident_ = false; device_plan_ = false; }
    }
    direct512_layers_ = 0;
#if defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
    const bool iq4 = gfx906_opt_in("STRATA_IQ4_DIRECT512");
    const bool q4 = gfx906_opt_in("STRATA_Q4_DIRECT512");
    const bool q5 = gfx906_opt_in("STRATA_Q5_DIRECT512");
    const bool q8 = gfx906_opt_in("STRATA_Q8_DIRECT512");
    if (iq4 || q4 || q5 || q8) {
        const auto& layout = strata::kernels::cpu::expert_layout();
        if (device_ok && gfx906_wave64_device(device_) && g.n_layers == 40 && g.n_expert == 256 &&
            g.n_embd == 2048 && g.n_ff == 512 && ss.k == 8 && hits.n_slots > 0 && hits.n_slots <= INT32_MAX &&
            layout.native && layout.fmt.size() == 40 && layout.bytes.size() == 40 &&
            (!hits.slot_off || slot_off_d_) && !qwen4_affine_gu::requested() && !gfx906_opt_in("STRATA_Q4_KQUANT_REUSE")) {
            for (int i = 0; i < le_ - lb_; ++i) {
                const int l = expert_layer(device_, lb_, i);
                const auto& f = layout.fmt[l];
                const bool selected = q8 ? f.gu_type == 8 && f.d_type == 8 : l < 8 ? iq4 && f.gu_type == 23 :
                                      l < 32 ? q4 && f.gu_type == 12 : q5 && f.gu_type == 13;
                if (selected && strata::kernels::qwen4_direct512_layout(f) && f.bytes == layout.bytes[l] &&
                    (slot_off_d_ || size_t(hits.blob) >= f.bytes)) direct512_layers_ |= uint64_t(1) << l;
            }
        }
        std::fprintf(stderr, "strata: direct512 dev=%d storage=[%lld,%lld) slots=%lld offsets=%d init_resident=%d eligible=0x%010llx\n",
            device_, (long long)lb_, (long long)le_, (long long)hits.n_slots, !!slot_off_d_, all_resident_,
            (unsigned long long)direct512_layers_);
    }
#endif
    const char* micro_trace_env = std::getenv("STRATA_Q4_MICRO_TRACE");
    if (qwen4_affine_gu::config().error) { err = qwen4_affine_gu::config().error; return false; }
    if (qwen4_affine_gu::requested()) {
        if (!kQ4Lite || g.n_layers != 40 || g.n_embd != 2048 || g.n_expert != 256 ||
            g.n_ff != 512 || max_t_ < 2 || max_t_ > 8 || !all_resident_ || !affine_xq_ ||
            split_ || batch_rec_ || loop_steps_ || always_publish_ || ext_stream_ || remote_opt_ ||
            adapt_gate_ || df_branch_ || g_side_mixer() || Qwen4EpWindow::requested() ||
            Qwen4EpHelper::requested() || Qwen4DensePeers::requested() ||
            gfx906_opt_in("STRATA_QWEN4_TREE")) {
            err = "verify: native Q4 affine GU requires immutable resident main40 owners and one capacity2..8 target";
            return false;
        }
        const auto& layout = strata::kernels::cpu::expert_layout();
        if (!layout.native || layout.fmt.size() != 40) {
            err = "verify: native Q4 affine GU lost the source format inventory"; return false;
        }
        for (int64_t l = lb_; l < le_; ++l) {
            const auto& f = layout.fmt[(size_t)l];
            if (!qwen4_affine_gu::source_layout_valid(l,
                    strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff))) {
                err = "verify: invalid source format for native Q4 affine GU"; return false;
            }
        }
    }
    if (micro_trace_env && std::strcmp(micro_trace_env, "0") && std::strcmp(micro_trace_env, "1")) {
        err = "verify: STRATA_Q4_MICRO_TRACE must be exactly 0 or 1"; return false;
    }
    if (strata::kernels::qwen4_micro_trace_requested() && (!qwen4_micro_pipeline_requested() ||
        qwen4_micro_pipeline_setting() != 4 || max_t_ != 8 ||
        !std::getenv("STRATA_DFLASH2_T") || std::strcmp(std::getenv("STRATA_DFLASH2_T"), "8"))) {
        err = "verify: diagnostic micro trace requires fixed T8 and four requested groups"; return false;
    }
    const char* phase_env = std::getenv("STRATA_Q4_PHASE_TRACE");
    if (phase_env && std::strcmp(phase_env, "0") && std::strcmp(phase_env, "1")) {
        err = "verify: STRATA_Q4_PHASE_TRACE must be exactly 0 or 1"; return false;
    }
    if (strata::kernels::qwen4_phase_trace_requested() &&
        (!qwen4_micro_pipeline_requested() || qwen4_micro_pipeline_setting() != 4 || max_t_ != 8 ||
         !std::getenv("STRATA_DFLASH2_T") || std::strcmp(std::getenv("STRATA_DFLASH2_T"), "0") ||
         !std::getenv("STRATA_DFLASH2"))) {
        err = "verify: phase observer requires selected adaptive DFlash2, MICRO4 and capacity8";
        return false;
    }
    if (qwen4_micro_pipeline_requested()) {
        const int groups = qwen4_micro_pipeline_setting();
        if ((groups != 2 && groups != 4) || !kQ4Lite || g.n_layers != 40 || g.n_embd != 2048 ||
            max_t_ < 2 || max_t_ > 8 || device_ < 0 || device_ > 3 || lb_ != device_ * 10 ||
            le_ != lb_ + 10 || !all_resident_ || batch_rec_ || loop_steps_ || always_publish_ ||
            ext_stream_ || remote_opt_ || adapt_gate_ || df_branch_ || g_side_mixer() ||
            prof_on_ || trace_m_ || h_bal_ || g_test_stall || Qwen4EpWindow::requested() ||
            Qwen4EpHelper::requested() || Qwen4DensePeers::requested() || gfx906_opt_in("STRATA_QWEN4_TREE") ||
            (lb_ > 0 && (!hflag_in_h_ || !hflag_in_d_)) ||
            (le_ < g.n_layers && (!hflag_out_h_ || !hflag_out_d_ || !hcount_d_))) {
            err = "verify: micro-pipeline requires resident flagged PP4 owners and capacity2..8; excludes other peer, tree, profiler and CPU paths";
            return false;
        }
        std::fprintf(stderr, "strata micro-pipeline: GPU%d layers%lld..%lld, up to%d groups/window; retained histories and full-window commit\n",
                     device_, (long long)lb_, (long long)le_, groups);
        if (strata::kernels::qwen4_micro_trace_requested() && !strata::kernels::qwen4_micro_trace_prepare(device_, err)) return false;
        if (strata::kernels::qwen4_phase_trace_requested() &&
            !strata::kernels::qwen4_phase_trace_prepare(device_, sh_stream_on(), err)) return false;
    }

    std::fprintf(stderr, "strata verify: window up to %d tokens, %.1f MiB of device buffers%s\n", max_t,
                 (double) count.used / 1048576.0,
                 all_resident_ ? " (100% VRAM resident: zero-doorbell graph)" : "");
    return true;
}

const float* Verifier::final_R(int t) const { return R_ + (size_t) t * (size_t) (g_->hc * g_->n_embd); }

#include "verify_target_head.inc"
#include "verify_swift_early.inc"

// ================================ THE WINDOW, AS CAPTURED ================================
//
// Plan v0.3 P6 (split window): with `groups_ == 2` the window's tokens are cut into two groups A = [0, T/2 up) and
// B = the rest, and the stream is ordered
//
//     pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B) | post(1,A) pre(2,A) | ...
//
// so the CPU computes A's experts of layer l while the GPU runs B's mixer and router of layer l, and B's experts
// while the GPU combines A and runs A's layer l+1.  B's mixer only needs A's mixer of the same layer (K/V, GDN
// state), never A's experts, so nothing waits that did not wait before.  Every token's arithmetic is unchanged.
bool Verifier::record_window(int T, cudaStream_t cs, std::string& err) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const WeightTable& wt = *wt_;
    SessionState& ss = *ss_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, C = g.ssm_conv_channels, ZV = g.ssm_value_dim;
    const int64_t HV = g.ssm_v_heads, HK = g.ssm_k_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const int64_t IQ = g.idx_q_heads, ID = g.idx_key_dim, NE = g.n_expert, MT = max_t_;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    const int64_t TS = (s.idx_block - 1) * ID;
    const bool ple_on = ss.ple.ready() && ple_stage();
    auto Rt = [&](int t) { return R_ + (size_t) t * HC * N; };
    const bool micro_requested = qwen4_micro_pipeline_requested();
    const int G = micro_requested ? qwen4_micro_pipeline_groups(T, qwen4_micro_pipeline_setting()) :
                                   (split_ && T >= 2 && !batch_rec_) ? 2 : 1;
    const bool cyclic=cycle::enabled();
    if(cyclic && (!cycle_box_ || !micro_requested || g_split_wait_ns==0)) {err="cycle: missing bounded edges";return false;}
    const bool micro = micro_requested && (G > 1 || cyclic);
    const bool tile_requested = fused_gr_tile32_requested();
    const bool tile_window = tile_requested && !batch_rec_ && !loop_steps_ && !remote_opt_ && !prof_on_ &&
                             !qcnt_ && hcs_ && strata::kernels::cpu::expert_layout().native;
    int tile_reads[2]{};
    const bool micro_trace = qwen4_micro_trace_requested() && T == 8;
    auto micro_stamp = [&](MicroTracePhase phase, int group = -1) {
        if (micro_trace) qwen4_micro_trace_phase(phase, group, step_ + kStepPos, cs);
    };
    const bool phase_trace = qwen4_phase_trace_requested();
    const bool phase_width = phase_trace && (T == 2 || T == 3);
    auto phase_stamp = [&](Q4Phase phase, int layer = -1, const int32_t* route_ids = nullptr) {
        if (phase_width || (phase_trace && phase == Q4Phase::StageEntry))
            qwen4_phase_trace_mark(phase, T, layer, step_ + kStepPos, cs, route_ids);
    };
    if (micro_requested && (G < 1 || G > 4 || !ar_on() || batch_rec_ || loop_steps_ || df_branch_ || g_side_mixer() ||
                  prof_on_ || trace_m_ || h_bal_ || g_test_stall)) {
        err = "verify: micro-pipeline lost its ordinary all-resident window contract";
        return false;
    }
    if (micro_requested)
        std::fprintf(stderr, "strata micro-pipeline capture: GPU%d T%d groups%d min2rows=1\n", device_, T, G);
    const bool ep4 = ep_window_ && ep_window_->active(T);
    if (qwen4_affine_gu::requested() && (!ar_on() || !affine_xq_ || G < 1 || G > 4 ||
        (!micro && G > 2) || ep4 || ep_helper_.enabled() || dense_peers_.enabled())) {
        err = "verify: native Q4 affine GU lost its resident plan and storage contract";
        return false;
    }
    if (ep4 && (!ep_window_eligible() || G != 1)) {
        err = "verify: Qwen4 EP window requires one immutable resident PP4 sequence";
        return false;
    }
    if (ep_helper_.enabled() && (!ep_helper_eligible() || G != 1)) {
        err = "verify: Qwen4 EP helper requires one ordinary resident window";
        return false;
    }
    if (dense_peers_.enabled() && (!dense_peers_eligible() || G != 1)) {
        err = "verify: Qwen4 dense peers require one ordinary unbranched window";
        return false;
    }
    // Pipelined windows must wait for the host verdict/snapshot fence before mutating state.
    const bool self_commit = T == 1 && !always_publish_ && !batch_rec_ && !g_qfuse() && one_token_self_commit();   // see Verifier::commit
    static const bool dec_batch = [] { const char* v = std::getenv("STRATA_DEC_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
    // fork 34a35db: the GDN gates and the QSA indexer beside the projections (STRATA_SIDE_MIXER=1; 0 / unset = in line)
    const int side_mixer_mode = loop_steps_ ? 0 : g_side_mixer();
    const bool side_mixer = side_mixer_mode >= 1;
    const bool side_proj = side_mixer_mode >= 2 && !batch_rec_;   // fork b063c13: the GDN gate projection, the QSA queries
    const auto& dense_config=qwen4_dense_w4::config();
    if(dense_config.requested && (dense_config.error || !kQ4Lite || g.n_layers!=40 ||
       T<1 || T>8 || side_mixer_mode || df_branch_ || dense_peers_.enabled() || batch_rec_ || loop_steps_)){
        err="verify: explicit dense W4 requires admitted Qwen4 linear PP4 without alternate dense branches";return false;
    }
    // A wide window can contain several two-row MICRO groups. xq_ is local
    // to the current group, while QKV history must retain the preceding rows.
    static const bool gdn_front_requested = [] {
        const char* e = std::getenv("STRATA_GDN_FRONT");
        const char* policy = std::getenv("STRATA_Q4_Q8_POLICY");
        return e && e[0] == '1' && !e[1] && policy && policy[0] == '1' && !policy[1];
    }();
    static const int micro_gdn = [] {
        const char* e = std::getenv("STRATA_GDN_MICRO2");
        return e && (*e == '1' || *e == '2') && !e[1] ? *e - '0' : 0;
    }();
    const bool gdn_front = gdn_front_requested && kQ4Lite && g.n_layers == 40 &&
        (G == 1 || micro) && !loop_steps_ && !batch_rec_ && !side_mixer &&
        !df_branch_ && !dense_config.requested && !dense_peers_.enabled() &&
        !ep4 && !ep_helper_.enabled() && !prof_on_ && !trace_m_;
    auto branch = [&](cudaEvent_t e, cudaStream_t from, cudaStream_t to, const char* what) {
        if (cudaEventRecord(e, from) == cudaSuccess && cudaStreamWaitEvent(to, e, 0) == cudaSuccess) return true;
        err = std::string("verify: the mixer branch could not ") + what;
        return false;
    };
    // a batch window's rows each read their own slot's indexer: in line there
    const bool sidem = side_mixer && !batch_rec_;
    auto stamp = [&](int64_t l, int i, int grp) {
        if (prof_on_ && grp == 0) gpu_stamp(prof_, (int) (l * kProfPer + i), cs);
        if (trace_m_ != nullptr) gpu_stamp(trace_m_, (int) ((l * kProfPer + i) * 2 + grp), cs);   // #649
    };
    int tb_[4] = {0, (T + 1) / 2}, te_[4] = {G == 2 ? (T + 1) / 2 : T, T};
    if (micro) for (int group = 0; group < G; ++group) {
        tb_[group] = qwen4_micro_pipeline_begin(T, G, group);
        te_[group] = qwen4_micro_pipeline_begin(T, G, group + 1);
    }
    // Each microbatch consumes its resident plan before the next layer/group.
    auto plan_slot = [&](int group) { return micro ? 0 : group; };
    // One predicate for both plan suppression and consumption. MICRO uses
    // the local group width, not the enclosing verification window.
    auto direct512 = [&](int64_t l, int n) {
        // Only ordinary run() drains and validates the mapped route error.
        return !batch_rec_ && direct512_layers_ && (direct512_layers_ & (uint64_t(1) << l)) &&
               ar_on() && !ep4 && !ep_helper_.enabled() && n >= 1 && n <= 4;
    };
    // Require the selected exact path on a width change (including T1).
    if (!exact_slots_.empty()) {
        for (int group=0; group<G; ++group)
            if (!direct512(expert_layer(device_,lb_,0),te_[group]-tb_[group]) ||
                direct512_layers_!=exact_owner_mask(device_,lb_)) {
                err="verify: exact owner lost its direct resident schedule";
                return false;
            }
    }
    // S26 STRATA_LFUSE=1: where the shared expert's gate / scale fusions apply (the paths they replace are the ones taken)
    auto lfuse_on = [&](int n) {
        return g_lfuse() && ar_on() && native_moe_combine_enabled() && dec_batch && n > 1 && n <= 8 &&
               shared_expert_native_bf16_enabled();
    };
    bool sg_gated_[4] = {};   // per group: the combine applies the shared gate
    if (!batch_rec_) groups_[T] = G;
    // Programmatic dependent launch (pdl.hpp; sm_90+, opt-in: STRATA_DF_PDL=1): the window's quantizations and dense
    // projections may start while the kernel before them finishes, loading their weights before they wait for its
    // output.  Only a launch whose predecessors in the graph are all kernels gets programmatic edges; every value is
    // the same as without them.
    struct PdlScope {
        bool prev;
        explicit PdlScope(bool on) : prev(pdl_scope()) { pdl_scope() = on; }
        ~PdlScope() { pdl_scope() = prev; }
    } pdl_window(G == 1 && pdl_supported());
    // STRATA_DF_BRANCH: mixer work that reads only the layer's input runs on a side stream inside the graph.  fork(i)
    // makes side i depend on everything captured on `cs` so far, join(i) makes `cs` depend on everything captured on
    // side i: a branch never races with what came before its fork or after its join.  Not in a split or batch window,
    // nor under the stage profiler (whose stamps are on `cs`).
    const bool br = !loop_steps_ && df_branch_ && G == 1 && !batch_rec_ && !prof_on_ && !side_mixer;   // STRATA_SIDE_MIXER wins
    auto fork = [&](int i) {
        cudaEventRecord(df_fork_, cs);
        cudaStreamWaitEvent(df_side_[i], df_fork_, 0);
    };
    auto join = [&](int i) {
        cudaEventRecord(df_join_[i], df_side_[i]);
        cudaStreamWaitEvent(cs, df_join_[i], 0);
    };
    const int64_t nQall = g.n_qsa_layers();
    // a batch window: row t is slot t, whose state lives in its own session
    auto slot_ss = [&](int t) -> SessionState& { return batch_rec_ ? *slots_[(size_t) brow_[t]] : ss; };
    const int hrow0 = batch_rec_ ? row_base_ : 0;   // a slot group's own hand-off rows
    // STRATA_BATCH_SELF_COMMIT: the window keeps its rows (no commit graph, nothing to snapshot for one)
    const bool keep_rows = batch_rec_ && batch_self_commits(brow_, T);

    // ---- the window's inputs, from mapped staging.  With branches the steps and positions (first read by the first
    // layer's mixer) cross PCIe on side 1 beside the embedding and the first hyper-connection read.
    copy_i32_from_mapped(tok_, m_tok_, T, cs);
    bool inputs_pending = false;
    cudaStream_t in_s = cs;
    if (br) {
        fork(1);
        in_s = df_side_[1];
        inputs_pending = true;
    }
    copy_i32_from_mapped(step_, m_step_, (int64_t) T * kStepCount, in_s);
    copy_i32_from_mapped(pos_, m_pos_, (int64_t) MT * (NH + NKV + IQ), in_s);
    micro_stamp(MicroTracePhase::StageEntry);
    phase_stamp(Q4Phase::StageEntry);
    // per-ROW positions of the K rows [t][NKV] and the indexer query rows [t][IQ] (for batched RoPE)
    const int32_t* pos_k = pos_ + MT * NH;
    const int32_t* pos_i = pos_ + MT * (NH + NKV);

    // ---- the embeddings, broadcast to the hc streams - or, in a later stage of a layer split, the previous stage's
    // residual, pending write and inject (see set_stage)
    const int64_t HB = Verifier::handoff_floats(g);
    if (lb_ > 0 && !micro) {
        const float* hin = hand_in_ + (size_t) hrow0 * HB;   // the group's rows: [R][bo][inj] contiguous
        // the overlapped split: this graph was launched before the previous stage finished - wait for its hand-off
        if (hflag_in_d_ != nullptr && !batch_rec_) wait_handoff(hflag_in_d_, 1u, herr_d_, g_split_wait_ns, cs);
        phase_stamp(Q4Phase::WaitDone);
        copy_from_mapped(R_, hin, (int64_t) T * HC * N, cs);
        if (!loop_steps_) {
            copy_from_mapped(bo_, hin + (size_t) T * HC * N, (int64_t) T * N, cs);
            copy_from_mapped(inj2_, hin + (size_t) T * (HC + 1) * N, (int64_t) T * HC, cs);
        }
    } else if (lb_ > 0) {
        // A group waits and copies only its own rows just before this stage.
    } else if (const NativeEmbed* ne = native_embed()) {       // plan v0.3 P6: the GGUF-form table
        ne->gather_dev(tok_, T, emb_, cs);
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    } else {
        const WeightRef* w = wt.find("token_embd.weight");
        if (w == nullptr || w->codebook_iq4nl || (w->code_bits != 2 && w->code_bits != 4 && w->code_bits != 8)) {
            err = "verify: token_embd.weight is missing or not an S2/S4/S8 tensor";
            return false;
        }
        const auto* codes = (const uint8_t*) w->data;
        const auto* scales = (const float*) (codes + w->codes_bytes);
        const auto* offsets = w->has_offset ? (const float*) (codes + w->codes_bytes + w->scales_bytes) : nullptr;
        const uint64_t row_codes = (uint64_t) (w->ne0 / (8 / w->code_bits));
        const uint64_t row_groups = (uint64_t) (w->ne0 / w->group_elems);
        embedding_gather_dev(codes, scales, offsets, tok_, T, w->ne0, w->code_bits, w->code_bias, w->group_elems,
                             row_codes, row_groups, emb_, cs);
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    }
    if (lb_ == 0) phase_stamp(Q4Phase::WaitDone);
    phase_stamp(Q4Phase::PayloadDone);
    auto loop_ok = [&](hipError_t rc, const char* phase) {
        if (rc == hipSuccess) return true;
        err=std::string("verify Loop ")+phase+": "+hipGetErrorString(rc);
        return false;
    };
    if (loop_message_ && !loop_ok(loop_rows_->import_message(loop_message_,T),"message")) return false;
    // Only the two repeated native visits opt in. Recompute from this replay's
    // message after import, on the owner stream; children/prefill never consume this scratch.
    const bool stacked_mixers = loop_steps_ && !batch_rec_ && G == 1 &&
        loop_rows_->decode_mixer_stack_for(loop_steps_,loop_count_,T);
    if (stacked_mixers &&
        !loop_ok(loop_rows_->prepare_decode_mixer_stack(loop_steps_,loop_count_,T),"mixer stack")) return false;

    // per-layer state indices (GDN and QSA layers are numbered separately)
    std::vector<int64_t> gdn_idx((size_t) g.n_layers, -1), qsa_idx((size_t) g.n_layers, -1);
    {
        int64_t qi = 0, gi = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (cyclic) {
                if (cycle::owner(l)!=device_) continue;
                if (is_qsa_layer(g,l)) qsa_idx[l]=cycle::qidx(l);
                else gdn_idx[l]=cycle::gidx(l);
            } else if (is_qsa_layer(g, l)) qsa_idx[(size_t) l] = qi++;
            else gdn_idx[(size_t) l] = gi++;
        }
    }

#if defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
    static const bool front_on = gfx906_opt_in("STRATA_QSA_FRONT") && gfx906_opt_in("STRATA_Q4_Q8_POLICY") &&
                                 gfx906_opt_in("STRATA_Q4_INDEX512");
    // Reject the whole odd window, including any trailing pairs in T5/T7.
    const bool qsa_pairs = front_on && qwen4_micro_pipeline_setting() == 4 && T >= 2 && T <= 8 && T == 2 * G &&
        !loop_steps_ && !batch_rec_ && !side_mixer && !df_branch_ && !dense_config.requested && !dense_peers_.enabled() &&
        !ep4 && !ep_helper_.enabled() && !phase_trace && !micro_trace && g.n_layers == 40 && N == 2048 &&
        NH == 16 && HD == 256 && NKV == 2 && IQ == 4 && ID == 128;
    static const bool rope2 = gfx906_opt_in("STRATA_SWIFT_ROPE2");
    int front_pairs = 0, rope_pairs = 0;
#endif
    // ---------------------------------------------------------------- pre(l, group): up to the ring
    auto pre = [&](int64_t l, int grp) -> bool {
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        const LoopStep* loop = loop_steps_ ? loop_steps_+(l-lb_) : nullptr;
        stamp(l, 0, grp);
        phase_stamp(Q4Phase::LayerBegin, int(l));
        const LayerView v(wt, l);
        const char* pfx[2] = {"hc_attn_", "hc_ffn_"};
        const WeightRef *wn[2], *wd[2], *wu[2], *wi[2];
        for (int h = 0; h < 2; ++h) {
            wn[h] = need(v, (std::string(pfx[h]) + "norm.weight").c_str(), err);
            wd[h] = need(v, (std::string(pfx[h]) + "down.weight").c_str(), err);
            wu[h] = need(v, (std::string(pfx[h]) + "up.weight").c_str(), err);
            wi[h] = need(v, (std::string(pfx[h]) + "inject.weight").c_str(), err);
            if (!wn[h] || !wd[h] || !wu[h] || !wi[h]) return false;

        }
        // the previous layer's FFN write, folded into this layer's first read (a control vector after it has
        // already applied it)
        bool pending = l > 0 && !cvec().covers(l - 1) &&
                       (!loop || (l>lb_ && !loop_steps_[l-lb_-1].save_message_after));
        if (loop && (loop->save_anchor_before || loop->mixer_before)) {
            if (pending) gr_write_multi(Rt(tb),bo_+tb*N,inj2_+tb*HC,gs,Rt(tb),n,cs);
            pending=false;
            if (!loop_ok(loop_rows_->before(*loop,Rt(tb),n,0,stacked_mixers),"pre-layer adapter")) return false;
        }
        auto lora=[&](LoopTarget target,const float* x,int x_stride,float* y,int y_stride) {
            return !loop || !loop->lora || loop_ok(loop_rows_->add(*loop,target,x,x_stride,y,y_stride,n),"LoRA");
        };
        if (l == 1 && ple_on) {
            if (grp == 0) {
                if (ar_on()) wait_flag_ge(m_flag_, 1, cs);
                copy_from_mapped(ple_, m_ple_, (int64_t) T * N, cs);
            }
            float* normalized = (float*) ((uint8_t*) ss.ple.scratch + ple_block_scratch_bytes());
            static const bool ple_batch_env = [] {
                const char* e = std::getenv("STRATA_PLE_BATCH");
                return !e || e[0] != '0';
            }();
            const bool ple_batch_kv = ple_batch_env && dec_batch && n > 1 && ss.ple.w.key_bf16 != nullptr &&
                                      ss.ple.w.value_bf16 != nullptr && ple_native_bf16_enabled() &&
                                      ple_native_postops_enabled();
            // S25 (STRATA_PLE_BATCH=1): the key and value projections depend only on each row's n-gram embedding, so
            // the group's rows run through the multi-row forms of the same kernels (the weights read once); every
            // row's arithmetic is the single-row call's. The history-dependent rest stays row by row.
            static const bool ple_batch = [] { const char* e = std::getenv("STRATA_PLE_BATCH"); return e && e[0] == '1'; }();
            PleWeights pw = ss.ple.w;
            const bool nkey = pw.key_native_data != nullptr && pw.key_bf16 == nullptr;
            const bool batched = !ple_batch_kv && ple_batch && n > 1 && (pw.key_bf16 != nullptr || nkey) && ple_native_bf16_enabled();
            if (ple_batch_kv) {
                try {
                    bf16_gemv_fp32_mmvf_multi(ple_ + (size_t) tb * N, N, ss.ple.w.key_bf16,
                                              xn_ + (size_t) tb * HC * N, HC * N, N, HC * N, n, cs);
                    bf16_gemv_fp32_mmvf_multi(ple_ + (size_t) tb * N, N, ss.ple.w.value_bf16,
                                              z_ + (size_t) tb * N, N, N, N, n, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE multi: ") + e.what();
                    return false;
                }
            } else if (batched) {
                try {
                    if (pw.key_bf16 != nullptr)
                        bf16_gemv_fp32_mmvf_multi(ple_ + tb * N, N, pw.key_bf16, ple_key_ + (size_t) tb * NG_HC_DIM,
                                                  NG_HC_DIM, N, NG_HC_DIM, n, cs);
                    else {
                        native_quantize_q8_1(ple_ + tb * N, xq_, (int) N, n, cs);
                        native_mmvq(pw.key_native_type, pw.key_native_data, xq_, ple_key_ + (size_t) tb * NG_HC_DIM,
                                    (int) N, NG_HC_DIM, n, cs);
                    }
                    bf16_gemv_fp32_mmvf_multi(ple_ + tb * N, N, pw.value_bf16, ple_val_ + tb * N, N, N, N, n, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE batch: ") + e.what();
                    return false;
                }
            }
            // STRATA_DF_PLE (opt-in: STRATA_DF_PLE=1): the window's post-projection steps in one pass, bitwise the per-token loop
            // below (the norms divide at run time as its norms do; the history advances token by token), which also
            // writes the commit's history snapshots.  Scratch: layer 0's expert rows, combined by now, and the
            // hyper-connection read's `lo_`, which the read below rewrites.
            static const bool ple_post_env = [] {
                const char* e = std::getenv("STRATA_DF_PLE");
                return e != nullptr && std::atoi(e) != 0;
            }();
            const bool ple_post = ple_batch_kv && ple_post_env && !batch_rec_;
            // #783 PR-g (stuchapin909): the window's residual writes in one launch (STRATA_NO_MULTI_GR=1: per token)
            const bool multi_write = !ple_post && dec_batch && !g_no_multi_gr && n > 1;
            if (multi_write) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
            if (ple_post) {
                float* qn = parts_ + (size_t) tb * K * N;           // n x 10240 (K * N = 25600 per row)
                float* gated = hit_out_ + (size_t) tb * K * N;      // n x 10240
                float* pgate = lo_ + (size_t) tb * g.hc_lr;         // n x 4
                try {
                    if (gr_native_mmvf_enabled())   // gr_write's native write for the n rows in one launch
                        native_gr_post_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, Rt(tb), (int) N, (int) HC, n, HC * N,
                                             N, HC, cs);
                    else
                        for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                    native_ple_postops_batch_snap(xn_ + (size_t) tb * HC * N, Rt(tb), z_ + (size_t) tb * N, ss.ple.hist,
                                                  ss.ple.w, qn, gated, pgate, n, hist_snap_ + (size_t) tb * HS, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE (window): ") + e.what();
                    return false;
                }
            } else
            for (int t = tb; t < te; ++t) {
                if (batched) { pw.pre_key = ple_key_ + (size_t) t * NG_HC_DIM; pw.pre_value = ple_val_ + t * N; }
                if (!multi_write) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                PleOut po;
                po.normalized = normalized;
                po.result = Rt(t);
                float* hist = batch_rec_ ? slot_ss(t).ple_hist : ss.ple.hist;   // the row's own history
                try {
                    if (ple_batch_kv) {
                        ple_block_projected(xn_ + (size_t) t * HC * N, z_ + (size_t) t * N, Rt(t), hist,
                                            ss.ple.w, po, ss.ple.scratch, cs);
                    } else {
                        ple_block(ple_ + t * N, Rt(t), hist, pw, po, ss.ple.scratch, cs);
                    }
                    ple_history_advance(hist, normalized, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE: ") + e.what();
                    return false;
                }
                if (!keep_rows) copy_from_mapped(hist_snap_ + (size_t) t * HS, hist, HS, cs);
            }
            pending = false;
        }
        bool hc_capture_ok = true;
        auto gr_read_group = [&](int half, bool apply, float* inj_prev, float* inj_out) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = tb; t < te; ++t) {
                FusedGrArgs& a = fa[t - tb];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = apply;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj_prev + t * HC;
                a.w_norm = (const float*) wn[half]->data;
                a.w_down = (const uint16_t*)wd[half]->data;
                a.w_up = (const uint16_t*)wu[half]->data;
                a.w_inject = (const uint16_t*)wi[half]->data;
                a.q8_down = (const uint8_t*) wd[half]->hc_q8; a.q8_up = (const uint8_t*) wu[half]->hc_q8;
                a.q8_inject = (const uint8_t*) wi[half]->hc_q8;
                a.s_down = wd[half]->q8_scale; a.s_up = wu[half]->q8_scale;
                a.w_down_pad = (const uint16_t*) wd[half]->hc_pad; a.w_inject_pad = (const uint16_t*) wi[half]->hc_pad;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.inject_out = inj_out + t * HC; a.mixed = mixed_ + t * N;
                if (qcnt_ != nullptr) {   // S26 STRATA_QFUSE: the consumer's q8_1 image written by the read itself
                    a.q8_cnt = qcnt_;
                    if (half == 0) a.q8_mixed = xq_ + (size_t) (t - tb) * (N / 32) * 36;
                    else if (strata::kernels::cpu::expert_layout().native) a.q8_mixed = nat_xq_ + (size_t) t * (N / 32) * 36;
                }
            }
            if (!moe_capture_.hc().before((int)l,half,T,tb,n,G,!batch_rec_&&!loop_steps_&&!remote_opt_,fa,cs,err)) {
                hc_capture_ok=false;return false;
            }
            // Tile32 owns only a two-row group. Attention scratch starts at
            // zero; routed MoE and legacy QDEDUP both read absolute rows tb..te.
            // Do not change the forked shared expert's private quantization.
            const bool tile = tile_window && n == 2;
            if (tile) {
                constexpr size_t block_bytes = 36;
                const size_t stride = (N / 32) * block_bytes;
                uint8_t* dst = half ? nat_xq_ + (size_t) tb * stride : xq_;
                for (int k = 0; k < n; ++k) fa[k].q8_mixed = dst + k * stride;
            }
            phase_stamp(half == 0 ? Q4Phase::Hc0Begin : Q4Phase::Hc1Begin, int(l));
            bool q8_written=false;
            if (!strata::kernels::fused_gr_read_persist(fa,n,cs))
                q8_written=fused_gr_read_multi(fa,n,xn_+(size_t)tb*HC*N,cs,(prof_on_&&grp==0)?prof_:nullptr,
                                             (int)(l*kProfPer+(half==0?27:30)),hcs_);
            if (tile && q8_written) ++tile_reads[half];
            phase_stamp(half == 0 ? Q4Phase::Hc0Done : Q4Phase::Hc1Done, int(l));
            if (!moe_capture_.hc().after((int)l,half,T,fa,cs,err)) { hc_capture_ok=false;return false; }
            return q8_written;
        };
        const bool q8_attn = gr_read_group(0, pending, inj2_, inj_);   // true: xq_ holds mixed's q8_1 (STRATA_QFUSE)
        if (!hc_capture_ok) return false;
        // DFlash2: the first read of layer l folded layer l-1's FFN write into R, so R is layer l-1's full residual here
        if (const int tk = strata::kernels::dflash_qwen::tap_of_layer(l - 1); tk >= 0 && taps_ != nullptr) {
            constexpr int KT = strata::kernels::dflash_qwen::kTaps;
            float* dst = taps_ + ((size_t) tb * KT + tk) * N;
            if constexpr (strata::kernels::dflash_qwen::kBlockInput) {
                if (tap_graph(T) && tb == 0 && n == 2)
                    swift_early_->capture(device_, tk, mixed_, cs);
                // Qwen4's checkpoint consumes the mixed, normalized block input.
                // gr_read_group has materialized mixed_ on this stream already.
                if (cudaMemcpy2DAsync(dst, (size_t) KT * N * sizeof(float), mixed_ + (size_t) tb * N,
                        (size_t) N * sizeof(float), (size_t) N * sizeof(float), n, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                    err = "verify: Qwen4 DFlash2 block-input tap copy";
                    return false;
                }
            } else {
                strata::kernels::dflash_qwen::hc_stream_mean(Rt(tb), n, (int) HC, (int) N, dst, (int64_t) KT * N, cs);
            }
        }
        {   // measurement only: STRATA_DUMMY_NODES=k adds k empty kernel nodes per layer (what one node costs in a window)
            static const int dummy = [] { const char* e = std::getenv("STRATA_DUMMY_NODES"); return e != nullptr ? std::atoi(e) : 0; }();
            for (int d = 0; d < dummy; ++d) gpu_noop(cs);
        }
        if (inputs_pending) {   // the window's steps and positions, before the first mixer reads them
            join(1);
            inputs_pending = false;
        }
        stamp(l, 1, grp);
        phase_stamp(Q4Phase::MixerBegin, int(l));
        float* xm = mixed_ + tb * N;
        bool il_ready = false;   // xil_ holds xq_'s interleaved copy (reset whenever xq_ is rewritten)
        // a projection input's q8_1 blocks and their interleaved copy in one launch (native_quantize_q8_1_il, the same
        // bytes): Turing default (+0.5..+1 % decode, two launches fewer per GDN layer and per QSA layer); STRATA_QIL=0 / 1
        // forces it off / on
        auto quant_in = [&](const float* x, int n_in) {

#if !defined(STRATA_USE_HIP)
            static const int qil_env = [] { const char* v = std::getenv("STRATA_QIL"); return v != nullptr ? std::atoi(v) : -1; }();
            const bool qil = qil_env > 0;
            if (qil && n >= 2 && n <= 4 && g_mmvq_il()) {
                strata::kernels::native_quantize_q8_1_il(x, xq_, xil_, n_in, n, cs);
                il_ready = true;
                return;
            }
#endif
            native_quantize_q8_1(x, xq_, n_in, n, cs);
            il_ready = false;
        };
        auto mm = [&](const WeightRef* w, float* out, int n_in, int n_out) {

            if (g_mmvq_il() && strata::kernels::native_mmvq_il_supported(w->native_type, n, n_out)) {
                if (!il_ready && n >= 2) {   // one column reads the plain q8_1 blocks
                    strata::kernels::native_q8_1_interleave(xq_, xil_, n_in, n, cs);
                    il_ready = true;
                }
                strata::kernels::native_mmvq_il(w->native_type, w->native_data, xq_, xil_, out, n_in, n_out, n, cs);
            } else {
                native_mmvq(w->native_type, w->native_data, xq_, out, n_in, n_out, n, cs);
            }
        };
        try {
            if (!is_qsa_layer(g, l)) {
                // ======================= GDN =======================
                const WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                *wout = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                *wsa = need(v, "ssm_a", err);
                if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                if (!native_of(wqkv, v.name("attn_qkv.weight"), err) || !native_of(wg, v.name("attn_gate.weight"), err) ||
                    !native_of(wout, v.name("ssm_out.weight"), err))
                    return false;
                // Use the same packed Q8_1 columns in xq_, on the projection's original stream (and event edges).
                auto gdn_seg = [&](const WeightRef* w, float* out, int n_in, int n_out, cudaStream_t s) {
                    return native_gdn_segments(w->native_type, w->native_data, xq_, out, n_in, n_out, n, s);
                };
                auto gdn_mm = [&](const WeightRef* w, float* out, int n_in, int n_out) {
                    if (!gdn_seg(w, out, n_in, n_out, cs)) mm(w, out, n_in, n_out);
                };
                float* z = z_ + (size_t) tb * ZV;
                const int64_t gi = gdn_idx[(size_t) l];
                float* state = ss.gdn_state + (size_t) (loop ? loop->slot : gi - ss.gdn_ord0) * gdn_floats;
                float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                float* qkv = qkv_L_ + (size_t) (gi - gdn_history_ord0_) * MT * C;
                float* hb = h_L_ + (size_t) (gi - gdn_history_ord0_) * MT * C;
                float* gate = gate_L_ + (size_t) (gi - gdn_history_ord0_) * MT * HV;
                float* beta = beta_L_ + (size_t) (gi - gdn_history_ord0_) * MT * HV;
                if (sidem) {   // the gates (a few blocks, latency-bound) beside the projections, joined below
                    if (!branch(mfork_, cs, side_, "fork")) return false;
                    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                 (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                 (int) HV, n, side_);
                    if (cudaEventRecord(mjoin_, side_) != cudaSuccess) { err = "verify: the GDN gates' branch could not join"; return false; }
                }
                if (!q8_attn) quant_in(xm, (int) N);
                LoopRows::GdnAttention adapted_gdn;
                // Native single-group W1/W2 only. Prefill, split/batched windows, profiled/side-stream
                // routes and all other tensor/layout contracts retain the original target-specific calls.
                const bool adapted_shape = loop && loop->lora && loop_rows_ && G == 1 && tb == 0 && n == T &&
                    (n == 1 || n == 2) && always_publish_ && !batch_rec_ && !prof_on_ && !trace_m_ &&
                    !br && !sidem && !side_proj && N == 2560 && C == 10240 && ZV == 6144 && HV == 48 && HK == 16 &&
                    wqkv->native_type == 14 && wg->native_type == 14 && wout->native_type == 8 &&
                    wa->kind == WeightKind::Bf16InF32 && wb->kind == WeightKind::Bf16InF32 &&
                    wa->ne0 == N && wa->ne1 == HV && wb->ne0 == N && wb->ne1 == HV &&
                    wa->bytes == 245760 && wb->bytes == 245760 && wa->data && wb->data &&
                    wdt->kind == WeightKind::F32 && wsa->kind == WeightKind::F32 &&
                    wdt->bytes == 192 && wsa->bytes == 192 && wdt->data && wsa->data;
                if (adapted_shape) {
                    loop_gfx906::GdnAttentionIO io{xm, int(N), qkv, z, gate, beta, int(C), int(ZV), int(HV),
                        static_cast<const uint16_t*>(wa->data), static_cast<const uint16_t*>(wb->data),
                        static_cast<const float*>(wdt->data), static_cast<const float*>(wsa->data)};
                    if (!loop_ok(loop_rows_->prepare_gdn_attention(*loop,io,n,cs,adapted_gdn),"GDN attention prepare"))
                        return false;
                }
                if (side_proj) {   // the gate projection (compute-bound for i-quants) beside qkv and the conv
                    // the branch reads F4's interleaved copy too (written on cs before the fork; bitwise native_mmvq's
                    // output), and qkv is recorded before the branch's launch, so its grid is dispatched first and the
                    // conv / recurrence that wait for it start sooner (z is read only after the recurrence)
                    const bool g_il = g_mmvq_il() && strata::kernels::native_mmvq_il_supported(wg->native_type, n, (int) ZV);
                    if (g_il && !il_ready && n >= 2) {
                        strata::kernels::native_q8_1_interleave(xq_, xil_, (int) N, n, cs);
                        il_ready = true;
                    }
                    if (!branch(pfork_, cs, side2_, "fork")) return false;
                    gdn_mm(wqkv, qkv + (size_t) tb * C, (int) N, (int) C);
                    if (!gdn_seg(wg, z, (int) N, (int) ZV, side2_)) {
                        if (g_il) strata::kernels::native_mmvq_il(wg->native_type, wg->native_data, xq_, xil_, z,
                                                                  (int) N, (int) ZV, n, side2_);
                        else native_mmvq(wg->native_type, wg->native_data, xq_, z, (int) N, (int) ZV, n, side2_);
                    }
                    if (cudaEventRecord(pjoin_, side2_) != cudaSuccess) { err = "verify: the gate projection's branch could not join"; return false; }
                }
                if (br) {   // STRATA_DF_BRANCH: a/b and z beside q/k/v and the conv; all of them read only this layer's input
                    fork(0);
                    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                 (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                 (int) HV, n, df_side_[0]);
                    fork(1);
                    if (!gdn_seg(wg, z, (int) N, (int) ZV, df_side_[1]))
                        native_mmvq(wg->native_type, wg->native_data, xq_, z, (int) N, (int) ZV, n, df_side_[1]);
                }
                const bool paired = gdn_front && (n == 1 || n == 2) && N == 2048 && C == 8192 && ZV == 4096 &&
                    wqkv->native_type == 8 && wqkv->ne0 == N && wqkv->ne1 == C &&
                    wg->native_type == 8 && wg->ne0 == N && wg->ne1 == ZV &&
                    native_gdn_front(wqkv->native_data, wg->native_data, xq_, qkv + size_t(tb)*C, z, n, cs);
                // Admit only after the actual paired launch. Both modes fuse the
                // two-row gate/conv and produce group-local Q8; 2 also tiles the recurrence.
                const bool m2 = micro_gdn && paired && n == 2 && HK == 16 && HV == 32;
                const bool fuse_ab = m2 || ((!loop || !loop->lora) && fuse_convab_on() && !br && !batch_rec_ && !prof_on_ && !sidem);
                if (dense_peers_.active(n)) {
                    if (!dense_peers_.front((int)l, n, xq_, qkv + (size_t)tb*C, z, nullptr, cs, err)) return false;
                } else if(dense_config.gdn_qkv_only) {
#if defined(STRATA_HIP_GFX906)
                    // Keep xq_ (including HC's fused Q8_1 result) and il_ready
                    // intact. The later original gate must not consume our
                    // same-sized but numerically different native A8 image.
                    if(N!=2048 || C!=8192 || !dense_qkv_xq_ ||
                       !strata::kernels::qwen4_dense_prepare_f32(xm,int(N),n,8,dense_qkv_xq_,cs) ||
                       !strata::kernels::qwen4_dense_w4_mm(wqkv->dense_w4,dense_qkv_xq_,qkv+(size_t)tb*C,
                           int(N),int(C),n,int(C),8,6,cs)){
                        err="verify: selective GDN QKV W4A8 prepare/projection failed";return false;
                    }
                    qwen4_dense_w4::note_selected(dense_config,qwen4_dense_w4::Consumer::VerifierRecord,int(l));
#else
                    err="verify: selective GDN QKV requires gfx906";return false;
#endif
                } else if (!paired && !side_proj) gdn_mm(wqkv, qkv + (size_t) tb * C, (int) N, (int) C);   // with side_proj: above, first
                if (adapted_gdn) {
                    if (!loop_ok(loop_rows_->gdn_attention_qkv(adapted_gdn),"GDN prepared QKV B")) return false;
                } else if (!lora(LoopTarget::GdnQkv,xm,N,qkv+tb*C,C)) return false;
                stamp(l, 2, grp);
                if (batch_rec_) {   // contiguous rows may be proposals for the same slot
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        const float* cx = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats +
                                          (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                        gdn_conv_l2_multi(cx, qkv + (size_t) first * C, (const float*) wc->data,
                                          hb + (size_t) first * C, (int) C, (int) (2 * HK), EPS, t - first, cs, 0,
                                          keep_rows);
                    }
                } else
                // a one-token window keeps its token: it advances the conv history and the state itself (commit)
                if (fuse_ab)   // 143-amdk: the conv and the a/b projections in one launch
                    gdn_conv_ab_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, tb, self_commit,
                                      xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                      (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                      (int) HV, cs, m2);
                else
                gdn_conv_l2_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs, tb,
                                  self_commit);
                stamp(l, 3, grp);
                if (br) {   // gate, beta and z, before the recurrence reads them
                    join(0);
                    join(1);
                } else {
                if (adapted_gdn) {
                    if (!loop_ok(loop_rows_->gdn_attention_ab(adapted_gdn),"GDN exact AB consumer")) return false;
                } else if (loop && loop->lora) {
                    float* ga=gate+tb*HV;
                    float* be=beta+tb*HV;
                    bf16_gemv_fp32_mmvf_multi(xm,N,(const uint16_t*)wa->data,ga,HV,N,HV,n,cs);
                    bf16_gemv_fp32_mmvf_multi(xm,N,(const uint16_t*)wb->data,be,HV,N,HV,n,cs);
                    if (!lora(LoopTarget::GdnA,xm,N,ga,HV) || !lora(LoopTarget::GdnB,xm,N,be,HV) ||
                        !loop_ok(loop_gfx906::gdn_ab(ga,be,(const float*)wdt->data,(const float*)wsa->data,HV,n,cs),"GDN gates")) return false;
                } else
                if (!fuse_ab && !sidem)   // the gates: the HIP fused conv kernel (143-amdk) or the side mixer's branch, else here
                gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                             (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N, (int) HV,
                             n, cs);
                stamp(l, 4, grp);
                if (!paired && !side_proj && !dense_peers_.active(n)) gdn_mm(wg, z, (int) N, (int) ZV);
                stamp(l, 5, grp);
                phase_stamp(Q4Phase::GdnRecBegin, int(l));
                if (side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                    err = "verify: the gate projection's branch could not join";
                    return false;
                }
                if (adapted_gdn) {
                    if (!loop_ok(loop_rows_->gdn_attention_z(adapted_gdn),"GDN prepared Z B")) return false;
                } else if (!lora(LoopTarget::GdnZ,xm,N,z,ZV)) return false;
                if (sidem && cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                    err = "verify: the GDN gates' branch could not join";
                    return false;
                }
                }
                // the recurrence from the untouched state over tokens [0, te); outputs only for this group's
                static const bool gdn_groups_on = [] {   // STRATA_BATCH_GDN_GROUPS=1, all slots in one launch
                    const char* v = std::getenv("STRATA_BATCH_GDN_GROUPS");
                    return v != nullptr && std::atoi(v) != 0;
                }();
                if (batch_rec_ && gdn_groups_on && te - tb <= 8) {
                    strata::kernels::GdnGroups gg;
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        gg.state[gg.n] = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats;
                        gg.first[gg.n] = first;
                        gg.ntok[gg.n] = t - first;
                        ++gg.n;
                    }
                    strata::kernels::gdn_step_norm_groups(gg, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS,
                                                          y_, (int) HK, (int) HV, false, cs);
                } else
                if (batch_rec_) {   // each slot's recurrence over its own proposed-token group
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        float* stx = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats;
                        gdn_step_norm_multi(stx, hb + (size_t) first * C, (int) C, gate + (size_t) first * HV,
                                            beta + (size_t) first * HV, z_ + (size_t) first * ZV,
                                            (const float*) wnm->data, EPS, y_ + (size_t) first * ZV,
                                            (int) HK, (int) HV, t - first, keep_rows ? one_ : nullptr, cs, 0);
                    }
                } else
                gdn_step_norm_multi(state, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_, (int) HK,
                                    (int) HV, te, self_commit ? one_ : nullptr, cs, tb, (m2 || g_qfuse()) ? (void*) xq_ : nullptr,
                                    m2 && micro_gdn == 2);
                stamp(l, 6, grp);
                phase_stamp(Q4Phase::GdnRecDone, int(l));
                // STRATA_QFUSE: done above by gdn_step_norm_multi - but a batch's per-slot recurrence passes it no q8_1
                // destination (#1139: the out-projection read stale bytes), so that case quantizes here as without it
                if ((!m2 && !g_qfuse()) || batch_rec_) quant_in(y_ + (size_t) tb * ZV, (int) ZV);
                else il_ready = false;
                if (dense_peers_.out_active(n)) {
                    if (!dense_peers_.out((int)l, n, xq_, bo_ + tb*N, cs, err)) return false;
                } else gdn_mm(wout, bo_ + tb * N, (int) ZV, (int) N);
                if (!lora(LoopTarget::GdnOut,y_+tb*ZV,ZV,bo_+tb*N,N)) return false;
            } else {
                // ======================= QSA =======================
                const int64_t qi = qsa_idx[(size_t) l];
                const int64_t qsi=loop ? ss.qsa_ord0+loop->slot : qi;
                const QsaState& st = ss.qsa_states[qsi];
                const WeightRef *wik = need(v, "indexer.k_proj.weight", err), *wq = need(v, "attn_q.weight", err),
                                *wk = need(v, "attn_k.weight", err), *wv = need(v, "attn_v.weight", err),
                                *wo = need(v, "attn_output.weight", err), *wiq = need(v, "indexer.q_proj.weight", err),
                                *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                *wiqn = need(v, "indexer.q_norm.weight", err), *wikn = need(v, "indexer.k_norm.weight", err);
                if (!wik || !wq || !wk || !wv || !wo || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                if (!native_of(wq, v.name("attn_q.weight"), err) || !native_of(wk, v.name("attn_k.weight"), err) ||
                    !native_of(wv, v.name("attn_v.weight"), err) || !native_of(wo, v.name("attn_output.weight"), err))
                    return false;
                auto norm_rope_on = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos,
                                        cudaStream_t sx) {
                    if (native_qsa_enabled()) native_qsa_rms_norm_weighted(data, (const float*) norm->data, data, cols, rows, EPS, sx);
                    else rms_norm_weighted(data, (const float*) norm->data, rows, cols, EPS, sx);
                    if (native_rope_enabled()) native_rope_apply(data, data, rows, cols, (int) s.n_rot, rope_scaling(), pos, sx);
                    else rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st.cos_tab, st.sin_tab, pos, sx);
                };
                // #783 PR-f (stuchapin909): the per-head RMSNorm and the rope in one launch, bit-identical to the pair
                // (rope_parity check 6); STRATA_NO_NORM_ROPE=1 keeps the two; off on HIP until its parity check passes
                const bool fuse_nr = native_qsa_enabled() && native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);
                auto norm_rope = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos) {
                    if (fuse_nr && native_norm_rope_usable(cols, (int) s.n_rot)) {
                        native_qsa_rms_norm_rope(data, cols, (const float*) norm->data, data, rows, cols, (int) s.n_rot, EPS,
                                                 rope_scaling(), pos, cs);
                        return;
                    }
                    norm_rope_on(data, norm, rows, cols, pos, cs);
                };
                float* idx_raw = idx_raw_L_ + (size_t) qi * MT * ID;
                // the per-token GEMVs / norms / RoPEs / copies of this layer as one launch over the
                // window's rows each - row-wise identical arithmetic (STRATA_DEC_BATCH=0: token by token)
                // STRATA_DF_QB_Q4 (default on since 0.1.45; STRATA_DF_QB_Q4=0 gives the old token-by-token path): a Q4_0 KV cache
                // takes the batched window too - its one per-token extra, the query's rotation, is row-wise and the batched
                // path rotates (270650e).  The generated ids are identical (p620 gfx1201, A4000 sm_86, P100 sm_60, short and
                // long prompts), and the 6-token verify graph is 1950 nodes instead of 2610 (#2403: an RX 6900 XT faulted in
                // the first verify graph launch with --kv q4_0 + KV streaming + MTP; whether the graph size is the cause is
                // not confirmed)
                static const bool qb_q4 = [] {
                    const char* e = std::getenv("STRATA_DF_QB_Q4");
                    return e == nullptr || std::atoi(e) != 0;
                }();
                const bool qb = dec_batch && n > 1 && native_qsa_enabled() && native_rope_enabled() && (!st.kv_q4 || qb_q4);
                if (phase_width && !qb) {
                    err = "verify: QSA phase detail requires the selected batched native norm/RoPE path";
                    return false;
                }
                if (!q8_attn) quant_in(xm, (int) N);
                phase_stamp(Q4Phase::QsaInputDone, int(l));
                // STRATA_DF_BRANCH: the query side (q and its norm/RoPE/rotation on side 0, the indexer query on side 1)
                // beside the K/V side; the indexer query joins before the block scores, the query before attention
                const bool qbr = br && qb;
                if (dense_peers_.active(n) && !dense_peers_.front((int)l, n, xq_, qfull_ + tb*NH*2*HD,
                        kcur_ + tb*NKV*HD, vcur_ + tb*NKV*HD, cs, err)) return false;
                if (qbr) {
                    fork(0);
                    native_mmvq(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N,
                                (int) (NH * 2 * HD), n, df_side_[0]);
                    copy_rows_strided(qcur_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, (int64_t) n * NH, HD, 2 * HD,
                                      df_side_[0]);
                    norm_rope_on(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH, df_side_[0]);
                    if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, df_side_[0]);   // <Hq, Hk> = <q, k>
                    fork(1);
                    bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID,
                                              IQ * ID, N, IQ * ID, n, df_side_[1]);
                    norm_rope_on(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ, df_side_[1]);
                }
                // STRATA_SIDE_MIXER=1 / =2 (fork Eddoursul 34a35db + b063c13): the indexer's key projection,
                // the tail's snapshot, its keys appended, its query projection, norm and RoPE, the block scores and the
                // top-k read only the mixer's input and the indexer's own state - =1 runs them on a branch beside the
                // attention's projections; =2 also the queries' chain on a second branch.  Each step below is
                // the in-line code with its stream as a parameter; with the switch off they run on cs in the same order
                // as before (STRATA_DF_BRANCH, the same idea for fewer of these steps, is off whenever this is on).
                auto norm_rope_s = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos, cudaStream_t ns) {
                    if (fuse_nr && native_norm_rope_usable(cols, (int) s.n_rot)) {
                        native_qsa_rms_norm_rope(data, cols, (const float*) norm->data, data, rows, cols, (int) s.n_rot, EPS,
                                                 rope_scaling(), pos, ns);
                        return;
                    }
                    norm_rope_on(data, norm, rows, cols, pos, ns);
                };
                bool fused_front = false, fused_rope = false;
#if defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
                auto q8_matrix = [](const WeightRef* w, int in, int out) {
                    return w->native_type == 8 && w->native_data && w->ne0 == in && w->ne1 == out;
                };
                // Admit all three fusions together before skipping any original projection.
                if (qsa_pairs && qb && n == 2 && q8_matrix(wq, 2048, 8192) && q8_matrix(wk, 2048, 512) &&
                    q8_matrix(wv, 2048, 512) && q8_matrix(wo, 4096, 2048) && wiq->data && wik->data &&
                    wiq->ne0 == N && wik->ne0 == N && wiq->ne1 == 512 && wik->ne1 == 128) {
                    fused_front = native_qsa_front2(wq->native_data, wk->native_data, wv->native_data, xq_,
                                                    qfull_ + tb * 8192, kcur_ + tb * 512, vcur_ + tb * 512, cs);
                    if (fused_front) {
                        bf16_qsa_index2(mixed_ + tb * N, (const uint16_t*) wiq->data, (const uint16_t*) wik->data,
                                        qidx_ + tb * 512, idx_raw + tb * 128, cs);
                        // Both projections actually issued on cs. qsa_pairs excludes LoRA loops,
                        // batch slots and odd windows; stage_inputs repeats positions across heads.
                        auto gamma = [](const WeightRef* w, int width) {
                            return w->data && w->kind == WeightKind::F32 && w->elements == width &&
                                   w->bytes == sizeof(float) * width;
                        };
                        if (rope2 && !fuse_nr && s.n_rot == 64 && g.qsa_interval == 4 && !remote_opt_ &&
                            !sidem && !side_proj && !qbr && gamma(wqn, HD) && gamma(wkn, HD) && gamma(wiqn, ID)) {
                            fused_rope = native_front_rope2(qfull_ + tb * 8192, qcur_ + tb * 4096,
                                kcur_ + tb * 512, qidx_ + tb * 512, (const float*) wqn->data, (const float*) wkn->data,
                                (const float*) wiqn->data, pos_ + tb * NH, pos_k + tb * NKV, pos_i + tb * IQ,
                                EPS, rope_scaling(), cs);
                            if (fused_rope && ++rope_pairs == 1)
                                std::fprintf(stderr, "SWIFT_ROPE2 capture dev=%d T=%d groups=%d\n", device_, T, G);
                        }
                    }
                }
#endif
                auto idx_key = [&](cudaStream_t ns) {
                    if (qb) bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wik->data, idx_raw + tb * ID, ID, N, ID, n, ns);
                    else for (int t = tb; t < te; ++t)
                        bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wik->data, idx_raw + t * ID, (int) N, (int) ID, ns);
                };
                auto idx_snap = [&](cudaStream_t ns) {
                    if (batch_rec_) {   // snapshot each slot's indexer tail before its first proposed row
                        for (int t = tb; t < te && !keep_rows; ++t)
                            if (t == tb || brow_[t] != brow_[t - 1])
                                copy_from_mapped(tail_snap_b_ + ((size_t) brow_[t] * nQall + qi) * TS,
                                                 slot_ss(t).qsa_states[qi].idx_tail, TS, ns);
                    } else
                    if (grp == 0) copy_from_mapped(tail_snap_ + (size_t) qi * TS, st.idx_tail, TS, ns);
                };
                auto idx_append = [&](cudaStream_t ns) {
                    if (dec_batch && !g_no_batch_kv && !batch_rec_) {
                        const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                        native_qsa_indexer_append_steps(idx_raw + tb * ID, step_ + tb * kStepCount + kStepPos, kStepCount,
                                                        n, 0, (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                        rope_scaling(), ns);
                    } else {
                        for (int t = tb; t < te; ++t) {
                            const QsaState& sx = slot_ss(t).qsa_states[qsi];
                            const QsaIndexerBuffers ib{sx.idx_tail, sx.idx_dead, sx.idx_pooled, sx.idx_block_pos};
                            native_qsa_indexer_append(idx_raw + t * ID, step_ + t * kStepCount + kStepPos, 0,
                                                      (const float*) wikn->data, EPS, ib, s, sx.max_cells,
                                                      rope_scaling(), ns);
                        }
                    }
                };
                auto idx_query = [&](cudaStream_t ns) {
                    if (qb) {
                        if (!fused_front)
                            bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID,
                                                      IQ * ID, N, IQ * ID, n, ns);
                        phase_stamp(Q4Phase::QsaIndexProjectionDone, int(l));
                        if (!fused_rope)
                            norm_rope_s(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ, ns);
                    } else
                        for (int t = tb; t < te; ++t) {
                            float* qx = qidx_ + t * IQ * ID;
                            bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wiq->data, qx, (int) N, (int) (IQ * ID), ns);
                            norm_rope_s(qx, wiqn, (int) IQ, (int) ID, pos_ + t * NH, ns);
                        }
                    phase_stamp(Q4Phase::QsaIndexQueryDone, int(l));
                };
                auto idx_select = [&](cudaStream_t ns) {
                    qsa_block_scores(st.idx_pooled, st.idx_dead, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n, max_blocks_,
                                     s, scores_ + (size_t) tb * max_blocks_, ns, -1,
                                     cycle::enabled() && ar_on());
                    qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n, max_blocks_, cap_, s,
                                   sel_ + (size_t) tb * cap_, ns, -1,
                                   long_select_ ? attn_scratch_ + (size_t) tb * attn_scratch_floats_ : nullptr,
                                   n * attn_scratch_floats_);
                    phase_stamp(Q4Phase::QsaSelectDone, int(l));
                };
                // the attention's queries: the projection (mm on cs, which may read F4's interleaved copy; on a branch
                // F4's kernel too, its copy written on cs before the fork - bitwise the same), the q/gate
                // split with norm and RoPE, the rotation
                const bool q_il = side_proj && g_mmvq_il() &&
                                  strata::kernels::native_mmvq_il_supported(wq->native_type, n, (int) (NH * 2 * HD));
                auto q_chain = [&](cudaStream_t ns) -> bool {
                    if (fused_front || dense_peers_.active(n)) { /* projection already joined; keep norm/RoPE below */ }
                    else if (ns == cs) mm(wq, qfull_ + tb * NH * 2 * HD, (int) N, (int) (NH * 2 * HD));
                    else if (q_il) strata::kernels::native_mmvq_il(wq->native_type, wq->native_data, xq_, xil_,
                                                                   qfull_ + tb * NH * 2 * HD, (int) N, (int) (NH * 2 * HD), n, ns);
                    else native_mmvq(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N,
                                     (int) (NH * 2 * HD), n, ns);
                    if (!lora(LoopTarget::QsaQ,xm,N,qfull_+tb*NH*2*HD,NH*2*HD)) return false;
                    phase_stamp(Q4Phase::QsaQueryProjectionDone, int(l));
                    if (qb) {
                        if (fused_rope) { /* qcur_ ready; keep optional rotation below */ }
                        else if (fuse_nr) {   // the q/gate split reads q straight out of the q|gate rows (stride 2 * HD)
                            native_qsa_rms_norm_rope(qfull_ + tb * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data,
                                                     qcur_ + tb * NH * HD, (int) (n * NH), (int) HD, (int) s.n_rot, EPS,
                                                     rope_scaling(), pos_ + tb * NH, ns);
                        } else {
                            copy_rows_strided(qcur_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, (int64_t) n * NH, HD, 2 * HD, ns);
                            norm_rope_s(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH, ns);
                        }
                        if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, ns);   // <Hq, Hk> = <q, k>
                    } else {
                        for (int t = tb; t < te; ++t) {
                            float* qc = qcur_ + t * NH * HD;
                            if (fuse_nr) {
                                native_qsa_rms_norm_rope(qfull_ + t * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data, qc,
                                                         (int) NH, (int) HD, (int) s.n_rot, EPS, rope_scaling(), pos_ + t * NH, ns);
                            } else {
                                if (cudaMemcpy2DAsync(qc, (size_t) HD * 4, qfull_ + t * NH * 2 * HD, (size_t) HD * 2 * 4,
                                                      (size_t) HD * 4, (size_t) NH, cudaMemcpyDeviceToDevice, ns) != cudaSuccess) {
                                    err = "verify: the q/gate split failed";
                                    return false;
                                }
                                norm_rope_s(qc, wqn, (int) NH, (int) HD, pos_ + t * NH, ns);
                            }
                            if (st.kv_rot) fwht256_inplace_cuda(qc, NH, ns);   // <Hq, Hk> = <q, k>
                        }
                    }
                    phase_stamp(Q4Phase::QsaQueryDone, int(l));
                    return true;
                };
                if (sidem) {
                    if (!branch(mfork_, cs, side_, "fork")) return false;
                    idx_key(side_);
                    idx_snap(side_);
                    idx_append(side_);
                    idx_query(side_);
                    idx_select(side_);
                    if (cudaEventRecord(mjoin_, side_) != cudaSuccess) { err = "verify: the indexer's branch could not join"; return false; }
                }
                if (side_proj) {   // the queries beside the keys and values (fork b063c13)
                    if (q_il && !il_ready && n >= 2) {   // the copy before the fork (mm(wk) / mm(wv) on cs reuse it)
                        strata::kernels::native_q8_1_interleave(xq_, xil_, (int) N, n, cs);
                        il_ready = true;
                    }
                    if (!branch(pfork_, cs, side2_, "fork") || !q_chain(side2_)) return false;
                    if (cudaEventRecord(pjoin_, side2_) != cudaSuccess) { err = "verify: the queries' branch could not join"; return false; }
                }
                if (!sidem && !fused_front) idx_key(cs);
                stamp(l, 7, grp);
                if (!fused_front && !dense_peers_.active(n)) {
                    mm(wk, kcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD));
                    mm(wv, vcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD));
                }
                if (!lora(LoopTarget::QsaK,xm,N,kcur_+tb*NKV*HD,NKV*HD) ||
                    !lora(LoopTarget::QsaV,xm,N,vcur_+tb*NKV*HD,NKV*HD)) return false;
                if (fused_rope) { /* kcur_ ready before KV rotation/store */ }
                else if (qb) norm_rope(kcur_ + tb * NKV * HD, wkn, (int) (n * NKV), (int) HD, pos_k + tb * NKV);
                else for (int t = tb; t < te; ++t) norm_rope(kcur_ + t * NKV * HD, wkn, (int) NKV, (int) HD, pos_ + t * NH);
                if (st.kv_rot) {   // K and V rotated before they are stored (kv_q4.hpp)
                    fwht256_inplace_cuda(kcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                } else if (st.kv_hybrid) {   // K8V4: only V is rotated
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                }
                stamp(l, 8, grp);
                phase_stamp(Q4Phase::QsaKvDone, int(l));
                if (!sidem) idx_snap(cs);
                // #783 PR-d (stuchapin909): the window's K/V cells in one launch per pool instead of one per token (a
                // batch's rows each have their own K/V, so that case keeps the loop)
                if (dec_batch && !g_no_batch_kv && !batch_rec_) {
                    const int32_t* step_b = step_ + tb * kStepCount;
                    const float* kc_b = kcur_ + tb * NKV * HD;
                    const float* vc_b = vcur_ + tb * NKV * HD;
                    if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer.cpp)
                        // #1188: a streamed state's host copy gets the window's cells too, as the per-token path below
                        // writes them - without it a block that was not resident when its cells were appended came
                        // back from the host copy without them, and free generation degenerated into repetition
                        const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                        const bool mirror = st.host.present();
                        kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_b, kStepCount,
                                           kc_b, kc_b, (int) (NKV * HD), n, s, cs, mirror ? &hk : nullptr);
                        kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, step_b, kStepCount, n, vc_b, vc_b, s, cs,
                                           mirror ? &hv : nullptr);
                    } else if (st.kv_q4)
                        kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, step_b, kStepCount, n, kc_b, vc_b, s, cs,
                                           &st.host);
                    else if (st.kv_int8)
                        kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_b, kStepCount,
                                           kc_b, vc_b, (int) (NKV * HD), n, s, cs, &st.host);
                    else
                        for (int t = tb; t < te; ++t)
                            kv_append_step(st.k_pool, st.v_pool, st.page_table, step_ + t * kStepCount,
                                           kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &st.host);
                } else
                for (int t = tb; t < te; ++t) {
                    const QsaState& st = slot_ss(t).qsa_states[qsi];   // the row's own K/V (ss's outside a batch)
                    const int32_t* step_t = step_ + t * kStepCount;
                    if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer.cpp)
                        const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                        const bool mirror = st.host.present();   // streamed: the host copy too
                        kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t,
                                          kcur_ + t * NKV * HD, kcur_ + t * NKV * HD, s, cs, mirror ? &hk : nullptr);
                        kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, step_t, vcur_ + t * NKV * HD,
                                          vcur_ + t * NKV * HD, s, cs, mirror ? &hv : nullptr);
                    } else if (st.kv_q4)
                        kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, step_t, kcur_ + t * NKV * HD,
                                          vcur_ + t * NKV * HD, s, cs, &st.host);
                    else if (st.kv_int8)
                        kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t,
                                          kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &st.host);
                    else
                        kv_append_step(st.k_pool, st.v_pool, st.page_table, step_t, kcur_ + t * NKV * HD,
                                       vcur_ + t * NKV * HD, s, cs, &st.host);
                }
                if (!sidem) idx_append(cs);
                phase_stamp(Q4Phase::QsaStateDone, int(l));
                stamp(l, 9, grp);
                if (qbr) {
                    join(1);   // the indexer query, for the block scores
                } else {
                    if (!side_proj && !q_chain(cs)) return false;
                    if (!sidem) idx_query(cs);
                }
                stamp(l, 10, grp);
                bool streamed = false;   // a streamed KV cache keeps the per-row resolve-then-attend order
                if (batch_rec_ && g_qsa_slots)
                    for (int t = tb; t < te; ++t) streamed = streamed || slot_ss(t).qsa_states[qi].kv_mode == 1;
                // STRATA_BATCH_ATTN_ROWS=1: the window's rows in ONE launch per step - scores with each row's
                // own indexer keys, the top-k over all rows (row-independent), attention with each row's own pools -
                // instead of 3-4 one-row launches per row; the same per-row arithmetic.  Not with KV streaming
                // (qsa_kv_resolve has work per slot then).
                static const bool attn_rows = [] {
                    const char* v = std::getenv("STRATA_BATCH_ATTN_ROWS");
                    return v != nullptr && std::atoi(v) != 0;
                }();
                bool rows_ok = batch_rec_ && attn_rows && te - tb <= strata::kernels::kAttnRowsMax;
                for (int t = tb; rows_ok && t < te; ++t) rows_ok = slot_ss(t).qsa_states[qi].kv_mode != 1;
                if (rows_ok) {
                    const int n_rows = te - tb;
                    strata::kernels::QsaScoreRows sr;
                    strata::kernels::QsaAttnPoolsRows pr;
                    sr.n = pr.n = n_rows;
                    for (int t = tb; t < te; ++t) {
                        const QsaState& sx = slot_ss(t).qsa_states[qsi];
                        sr.pooled[t - tb] = sx.idx_pooled;
                        sr.dead[t - tb] = sx.idx_dead;
                        pr.p[t - tb] = qsa_attn_pools(sx);
                    }
                    qsa_block_scores_rows(sr, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n_rows, max_blocks_, s,
                                          scores_ + (size_t) tb * max_blocks_, cs);
                    qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n_rows, max_blocks_, cap_,
                                   s, sel_ + (size_t) tb * cap_, cs);
                    qsa_decode_attn_batch_rows(qcur_ + tb * NH * HD, pr, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount,
                                               cap_, s, attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                               attn_ + tb * NH * HD, n_rows, cs);
                } else
                if (batch_rec_ && g_qsa_slots && !streamed) {
                    // the rows' block scores, top-k and attention, up to 8 rows per launch.  The rows only read
                    // their slots' keys and K/V here and write their own scores/sel/scratch/attn rows, so running
                    // each step for all rows before the next is the per-row loop's result
                    for (int t0 = tb; t0 < te; t0 += kQsaAttnMaxSlots) {
                        const int m = std::min(te - t0, kQsaAttnMaxSlots);
                        const float* pooled[kQsaAttnMaxSlots];
                        const float* dead[kQsaAttnMaxSlots];
                        QsaAttnSlotPools px;
                        for (int i = 0; i < m; ++i) {
                            const QsaState& sx = slot_ss(t0 + i).qsa_states[qsi];
                            pooled[i] = sx.idx_pooled;
                            dead[i] = sx.idx_dead;
                            px.p[i] = qsa_attn_pools(sx);
                        }
                        // a launcher that would not run the per-row call's kernel launches nothing: per-row calls
                        if (!qsa_block_scores_slots(pooled, dead, qidx_ + t0 * IQ * ID, step_ + t0 * kStepCount, m,
                                                    max_blocks_, s, scores_ + (size_t) t0 * max_blocks_, cs))
                            for (int t = t0; t < t0 + m; ++t)
                                qsa_block_scores(pooled[t - t0], dead[t - t0], qidx_ + t * IQ * ID, step_ + t * kStepCount,
                                                 1, max_blocks_, s, scores_ + (size_t) t * max_blocks_, cs);
                        qsa_block_topk(scores_ + (size_t) t0 * max_blocks_, step_ + t0 * kStepCount, m, max_blocks_,
                                       cap_, s, sel_ + (size_t) t0 * cap_, cs);
                        if (!qsa_decode_attn_slots(qcur_ + t0 * NH * HD, px, sel_ + (size_t) t0 * cap_,
                                                   step_ + t0 * kStepCount, cap_, s,
                                                   attn_scratch_ + (size_t) t0 * attn_scratch_floats_,
                                                   attn_ + t0 * NH * HD, m, cs))
                            for (int t = t0; t < t0 + m; ++t)
                                qsa_decode_attn_batch(qcur_ + t * NH * HD, px.p[t - t0], sel_ + (size_t) t * cap_,
                                                      step_ + t * kStepCount, cap_, s,
                                                      attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                                      attn_ + t * NH * HD, 1, cs);
                    }
                } else if (batch_rec_) {   // each row selects and attends over its own slot's K/V
                    for (int t = tb; t < te; ++t) {
                        const QsaState& sx = slot_ss(t).qsa_states[qsi];
                        qsa_block_scores(sx.idx_pooled, sx.idx_dead, qidx_ + t * IQ * ID, step_ + t * kStepCount, 1,
                                         max_blocks_, s, scores_ + (size_t) t * max_blocks_, cs);
                        qsa_block_topk(scores_ + (size_t) t * max_blocks_, step_ + t * kStepCount, 1, max_blocks_, cap_, s,
                                       sel_ + (size_t) t * cap_, cs);
                        qsa_kv_resolve(sx, *g_, sel_ + (size_t) t * cap_, step_ + t * kStepCount, 1, cap_, cs);
                        const QsaAttnPools px = qsa_attn_pools(sx);
                        qsa_decode_attn_batch(qcur_ + t * NH * HD, px, sel_ + (size_t) t * cap_, step_ + t * kStepCount,
                                              cap_, s, attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                              attn_ + t * NH * HD, 1, cs);
                    }
                } else {
                if (!sidem) idx_select(cs);
                else if (cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                    err = "verify: the indexer's branch could not join";
                    return false;
                }
                if (side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                    err = "verify: the queries' branch could not join";
                    return false;
                }
                stamp(l, 11, grp);
                // KV streaming: the n selections' blocks resident (device-side, inside the graph)
                qsa_kv_resolve(st, *g_, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, n, cap_, cs);
                stamp(l, 12, grp);
                phase_stamp(Q4Phase::QsaAttnBegin, int(l));
                if (qbr) join(0);   // the query, for attention
                const QsaAttnPools pools = qsa_attn_pools(st);
                qsa_decode_attn_batch(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, cap_,
                                      s, attn_scratch_ + (size_t) tb * attn_scratch_floats_, attn_ + tb * NH * HD, n, cs);
                }
                stamp(l, 13, grp);
                phase_stamp(Q4Phase::QsaAttnDone, int(l));
                if (st.kv_rot || st.kv_hybrid) fwht256_inplace_cuda(attn_ + tb * NH * HD, (int64_t) n * NH, cs);   // back: H^-1 = H
#if defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
                if (fused_front) {
                    native_qsa_gate_q8_2(attn_ + tb * 4096, qfull_ + tb * 8192, xq_, cs);
                    il_ready = false;
                    if (++front_pairs == 1)
                        std::fprintf(stderr, "QSA_FRONT capture dev=%d T=%d groups=%d qkv=1 index=1 gate=1\n", device_, T, G);
                } else
#endif
                if (qb) native_qsa_gate_apply(attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, attn32_ + tb * NH * HD,
                                              (int) (n * NH), (int) HD, cs);
                else
                for (int t = tb; t < te; ++t) {
                    if (native_qsa_enabled())
                        native_qsa_gate_apply(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, attn32_ + t * NH * HD,
                                              (int) NH, (int) HD, cs);
                    else
                        qsa_gate_apply_f32(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, s, attn32_ + t * NH * HD, cs);
                }
                stamp(l, 14, grp);
                phase_stamp(Q4Phase::QsaGateDone, int(l));
                if (!fused_front) quant_in(attn32_ + tb * NH * HD, (int) (NH * HD));
                phase_stamp(Q4Phase::QsaOutputInputDone, int(l));
                if (dense_peers_.out_active(n)) {
                    if (!dense_peers_.out((int)l, n, xq_, bo_ + tb*N, cs, err)) return false;
                } else mm(wo, bo_ + tb * N, (int) (NH * HD), (int) N);
                if (!lora(LoopTarget::QsaOut,attn32_+tb*NH*HD,NH*HD,bo_+tb*N,N)) return false;
            }
        } catch (const std::exception& e) {
            err = "verify layer " + std::to_string(l) + ": " + e.what();
            return false;
        }
        stamp(l, 16, grp);
        phase_stamp(Q4Phase::MixerDone, int(l));
        const bool q8_ffn = gr_read_group(1, true, inj_, inj2_);   // true: nat_xq_ holds the MoE input's q8_1 (STRATA_QFUSE)
        if (!hc_capture_ok) return false;
        stamp(l, 32, grp);   // the profile only: the FFN-side read ends here, the router starts
        // with CPU experts in the window the shared expert forks off once the doorbell is published (it no longer
        // competes with it for the GPU's first microseconds); STRATA_SH_FORK_LATE=0 forks at the top as before
        static const bool sh_fork_late_env = [] {
            const char* e = std::getenv("STRATA_SH_FORK_LATE");
            return !e || e[0] != '0';
        }();
        const bool adapted = loop && loop->lora;
        const bool sh_fork = !adapted && sh_stream_on() && !prof_on_ && sh_cs_ != nullptr && ev_fork_ != nullptr && ev_join_ != nullptr;
        const bool sh_fork_late = sh_fork && sh_fork_late_env && !ar_on();
        cudaStream_t sh_stream = sh_fork ? sh_cs_ : cs;
        if (sh_fork && !sh_fork_late) {
            cudaEventRecord(ev_fork_, cs);
            cudaStreamWaitEvent(sh_cs_, ev_fork_, 0);
        }
        // the window's rows routed in 2 launches (one router GEMV reading the weight once, one
        // top-10) instead of 2 per token; every row's arithmetic is the single-token call's (STRATA_DEC_BATCH=0: old)
        const WeightRef* w_router = v.get("ffn_gate_inp.weight");
        // S26 STRATA_LFUSE=1: the shared expert's gate row rides in the router GEMV launch, its sigmoid + row scale
        // move into the combine, gate + up share one launch (all bitwise; resident combine path, 2-8 rows only)
        const WeightRef* w_sgi = !adapted && lfuse_on(n) && g_lfuse_gate() ? v.get("ffn_gate_inp_shexp.weight") : nullptr;
        bool sg_ready = false;
        // gfx906 STRATA_GFX906_ROUTER_CHAIN: router GEMV + top-10 + doorbell publish in one launch, bitwise the launches
        // below (router_chain_fused); not with what rewrites ids_ / w_ between them or skips the bell
        bool chain = false;
        {
            static const float rp = [] { const char* v = std::getenv("STRATA_ROUTE_PRIOR"); return v ? (float) std::atof(v) : 0.0f; }();
            if (!adapted && dec_batch && (n == 1 || n == 2) && w_router != nullptr && native_router_enabled() && NE == 512 && K == 10 &&
                w_sgi == nullptr && !ar_on() && !device_plan_ && rp <= 0.0f && route_resident_cfg().margin <= 0.0f &&
                hcs_ != nullptr) {
                const bool all = remote_opt_ != nullptr || always_publish_;
                const int32_t* layer_res = hits_.d_res != nullptr ? (hits_.d_res + l * g.n_expert) : nullptr;
                try {
                    chain = router_chain_fused(xm, (const uint16_t*) w_router->data, logits_ + tb * NE, ids_ + tb * K,
                                               w_ + tb * K, n, all ? 2 : 1, layer_res, (int) g.n_expert, m_x_ + tb * N,
                                               m_ids_ + tb * K, all ? m_w_ + tb * K : nullptr, m_seq_, hcs_ + 48, cs);
                } catch (const std::exception& e) { err = "verify router chain: " + std::string(e.what()); return false; }
            }
        }
        if (adapted) {
            if (!w_router || NE!=512 || K!=10) { err="verify Loop: router weights or geometry"; return false; }
            try {
                bf16_gemv_fp32_mmvf_multi(xm,N,(const uint16_t*)w_router->data,logits_+tb*NE,NE,N,NE,n,cs);
                if (!lora(LoopTarget::Router,xm,N,logits_+tb*NE,NE)) return false;
                native_router_top10_multi(logits_+tb*NE,ids_+tb*K,w_+tb*K,n,cs);
            } catch (const std::exception& e) { err=std::string("verify Loop router: ")+e.what(); return false; }
        } else
        if (chain) {
        } else if (dec_batch && n > 1 && w_router != nullptr && native_router_enabled() && NE == 512 && K == 10) {
            try {
                if (w_sgi != nullptr)
                    sg_ready = bf16_gemv_fp32_mmvf_multi_aux(mixed_ + tb * N, N, (const uint16_t*) w_router->data,
                                                             logits_ + tb * NE, NE, N, NE, n,
                                                             (const uint16_t*) w_sgi->data, sh_g_ + tb, 1, cs);
                if (!sg_ready)
                bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE, N,
                                          NE, n, cs);
                native_router_top10_multi(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
            } catch (const std::exception& e) { err = "verify router: " + std::string(e.what()); return false; }
        } else if (dec_batch) {
            // gfx906: the Coder's 256-expert router (the native router is 512 x 10 only) for the whole window in one
            // multi-column BF16 projection and one top-k, bitwise the per-token calls (route_window_parity); ~3 ms
            // of a ~55 ms verify window on 2x MI50.  STRATA_ROUTE_PER_TOKEN=1: the per-token calls.
            if (!moe_route_window(wt, g, l, K, ss.moe, mixed_ + tb * N, logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n,
                                  cs, err))
                return false;
        } else
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = ss.moe;
            mb.logits = logits_ + t * NE; mb.ids = ids_ + t * K; mb.weights = w_ + t * K;
            if (!moe_route(wt, g, l, K, mb, mixed_ + t * N, cs, err, nullptr)) return false;
        }
        // STRATA_ROUTE_PRIOR=lambda (opt-in, changes the output): the top-10 picked again with a logit bonus for the
        // resident experts; the weights stay the router's (route_prior.cu)
        static const float route_prior = [] { const char* v = std::getenv("STRATA_ROUTE_PRIOR"); return v ? (float) std::atof(v) : 0.0f; }();
        if (!chain && route_prior > 0.0f && NE == 512 && K == 10 && hits_.d_res != nullptr)
            route_prior_top10(logits_ + tb * NE, hits_.d_res + l * g.n_expert, route_prior, ids_ + tb * K, w_ + tb * K, n, cs);
        if (!chain && route_resident_cfg().margin > 0.0f && NE == 512 && K == 10 && hits_.d_res != nullptr) {
            // STRATA_ROUTE_RESIDENT: after the router, before the plan/doorbell read ids_/w_ (opt-in, changes the output)
            try {
                native_route_resident(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, hits_.d_res + l * g.n_expert, n,
                                      route_resident_cfg().margin, route_resident_cfg().lo, route_resident_cfg().hi,
                                      rr_stats_ != nullptr ? rr_stats_ + (n <= 8 ? 4 : 0) : nullptr, cs);
            } catch (const std::exception& e) { err = "verify route-resident: " + std::string(e.what()); return false; }
        }
        if (ep4 || ep_helper_.enabled()) {
            // Each rank plans only its expert stripe after the Q8_1 image is
            // ready. All ranks return unweighted contributions in original slots.
        } else if (ar_on()) {
            if (!direct512(l, n)) resident_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                          hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                          plan_ + (size_t) plan_slot(grp) * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, nullptr, 0, cs, m_plan_err_);
        } else {
            if (device_plan_)   // E-6: every routed expert resident: this group's plan without the host
                resident_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                              hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                              plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, skip_ + grp,
                              (uint32_t) ((l - lb_) * G + grp + 1), cs);
            if (chain) {
                // published by router_chain_fused
            } else
#if defined(STRATA_USE_HIP)
            if (g_doorbell_store)   // #649 A/B: the step's ring stored, not incremented over PCIe
                doorbell_publish_value(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
                                       m_ids_ + tb * K, m_w_ + tb * K, m_seq_, (uint32_t) ((l - lb_) * G + grp + 1), cs);
            else
#endif
            // #578: the helper GPUs reduce with the routing weights - publish them; set_always_publish: the rows
            // whatever the device's residency table says (pipelined windows)
            if (remote_opt_ || always_publish_)
                doorbell_publish(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
                                 m_ids_ + tb * K, m_w_ + tb * K, m_seq_, cs);
            else {
                const int32_t* layer_res = hits_.d_res != nullptr ? (hits_.d_res + l * g.n_expert) : nullptr;
                doorbell_publish_res(xm, ids_ + tb * K, layer_res, (int) g.n_expert, (int64_t) n * N, (int64_t) n * K,
                                     m_x_ + tb * N, m_ids_ + tb * K, m_seq_, cs);
            }
            if (sh_fork_late) {
                cudaEventRecord(ev_fork_, cs);
                cudaStreamWaitEvent(sh_cs_, ev_fork_, 0);
            }
        }
        stamp(l, 17, grp);
        phase_stamp(Q4Phase::RouterDone, int(l), ids_ + tb*K);
        // These two main-stream markers retain the ordered partition. With a
        // fork they bound only the dispatch gap, never shared arithmetic.
        phase_stamp(Q4Phase::SharedBegin, int(l));
        bool qdedup = false;   // STRATA_VERIFY_QDEDUP took effect: the experts' q8_1 image of xm is already made
        {
            const WeightRef *wgi = need(v, "ffn_gate_inp_shexp.weight", err), *wsg = need(v, "ffn_gate_shexp.weight", err),
                            *wsu = need(v, "ffn_up_shexp.weight", err), *wsd = need(v, "ffn_down_shexp.weight", err);
            if (!wgi || !wsg || !wsu || !wsd) return false;
            if (!native_of(wsg, v.name("ffn_gate_shexp.weight"), err) || !native_of(wsu, v.name("ffn_up_shexp.weight"), err) ||
                !native_of(wsd, v.name("ffn_down_shexp.weight"), err))
                return false;
            NativeSharedWeights nsw;
            nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
            nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
            nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
            nsw.q8_1 = sh_fork ? sh_xq_ : xq_;
            if (phase_width)
                qwen4_phase_trace_mark(Q4Phase::SharedWorkBegin, T, int(l), step_ + kStepPos, sh_stream);
            // STRATA_VERIFY_QDEDUP=1 (not with the forked shared-expert stream, which quantizes into its own buffer): the
            // experts' q8_1 image of xm is made first and the shared expert's gate/up read it (quantize_q8_1_rows and
            // native_quantize_q8_1 write the same bytes)
            qdedup = g_qdedup() && !sh_fork && strata::kernels::cpu::expert_layout().native;
            if (qdedup && !q8_ffn) quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            if (!shared_expert_native_bf16_enabled()) {
                if (dec_batch) f32_to_bf16_bulk(mixed_ + tb * N, sh_bf16_ + tb * N, (int64_t) n * N, sh_stream);   // contiguous rows
                else for (int t = tb; t < te; ++t) f32_to_bf16_bulk(mixed_ + t * N, sh_bf16_ + t * N, N, sh_stream);
            }
            try {
                if (adapted) {
                    float* sg=sh_gate_+tb*g.n_ff;
                    float* su=sh_up_+tb*g.n_ff;
                    float* dst=shared_+tb*N;
                    const int ff=(int)g.n_ff;
                    native_quantize_q8_1(xm,nsw.q8_1,N,n,cs);
                    native_mmvq(nsw.gate_type,nsw.gate_data,nsw.q8_1,sg,N,ff,n,cs);
                    native_mmvq(nsw.up_type,nsw.up_data,nsw.q8_1,su,N,ff,n,cs);
                    if (!lora(LoopTarget::SharedGate,xm,N,sg,ff) || !lora(LoopTarget::SharedUp,xm,N,su,ff) ||
                        !loop_ok(loop_gfx906::swiglu(sg,su,n*ff,cs),"shared SwiGLU")) return false;
                    native_quantize_q8_1(sg,nsw.q8_1,ff,n,cs);
                    native_mmvq(nsw.down_type,nsw.down_data,nsw.q8_1,dst,ff,N,n,cs);
                    if (!lora(LoopTarget::SharedDown,sg,ff,dst,N)) return false;
                    bf16_gemv_fp32_mmvf_multi(xm,N,(const uint16_t*)wgi->data,sh_g_+tb,1,N,1,n,cs);
                    if (!loop_ok(loop_gfx906::shared_scale(dst,sh_g_+tb,N,n,cs),"shared scale")) return false;
                } else
                shared_expert_multi(n, xm, sh_bf16_ + tb * N, nsw, (const uint16_t*) wgi->data, sh_gate_ + (size_t) tb * g.n_ff,
                                    sh_up_ + (size_t) tb * g.n_ff, sh_g_ + tb, shared_ + tb * N, N, g.n_ff, sh_stream,
                                    qdedup ? (const void*) (nat_xq_ + (size_t) tb * (N / 32) * 36) : nullptr,
                                    (sg_ready ? 1 : 0) | (lfuse_on(n) && g_lfuse_pair() ? 2 : 0));
                sg_gated_[grp] = sg_ready;
            } catch (const std::exception& e) {
                err = std::string("verify shared expert: ") + e.what();
                return false;
            }
            if (phase_width)
                qwen4_phase_trace_mark(Q4Phase::SharedWorkDone, T, int(l), step_ + kStepPos, sh_stream);
            if (sh_fork) cudaEventRecord(ev_join_, sh_cs_);
        }
        phase_stamp(Q4Phase::SharedDone, int(l));
        if (strata::kernels::cpu::expert_layout().native) {
            if (!qdedup)
                if (!q8_ffn) quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
        } else
            quantize_q8_0_scaled(xm, hit_xq_ + (size_t) tb * (N / 32) * 34, hit_xs_ + (size_t) tb * (N / 32), (int64_t) n * N, cs);
        if (ep4 && !ep_window_->publish((int)l, n, nat_xq_ + (size_t)tb * (N / 32) * 36, ids_ + tb * K, cs, err)) return false;
        if (qwen4_affine_gu::active_layer(l)) {
            // W4A4 quantizes the finite FP32 mixed activation. The shared
            // expert still uses native Q8_1. Each plan slot owns its image.
            auto* prepared = affine_xq_ + (size_t)plan_slot(grp) * qwen4_affine_gu::activation_bytes(max_t_);
            const bool prepared_ok = qwen4_affine_gu::w4a4_prepare_entry()(xm, n, N, prepared, max_t_, cs);
            if (!prepared_ok) {
                err = "verify: native Q4 activation preparation failed"; return false;
            }
        }
        if (!ep_helper_.publish((int)l, n, nat_xq_ + (size_t)tb * (N / 32) * 36, ids_ + tb * K, cs, err)) return false;
        stamp(l, 18, grp);
        return true;
    };

    // ---------------------------------------------------------------- post(l, group): experts, combine
    static const bool fuse_head_gr_env = [] {
        const char* e = std::getenv("STRATA_FUSE_HEAD_GR");
        return e && e[0] == '1';
    }();
#if defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
    static const bool q4_kquant_reuse = [] {
        const char* e = std::getenv("STRATA_Q4_KQUANT_REUSE");
        if (!e || e[0] != '1' || e[1]) return false;
        // Explicit native expert experiments keep their established dispatch.
        for (const char* name : {"STRATA_EXPERT_V2", "STRATA_EXPERT_V2K", "STRATA_GROUPED_V1",
                 "STRATA_EXP_MODE", "STRATA_EXPDEC", "STRATA_HIP_SWIGLU_FUSED", "STRATA_OLD_IQ_MMVQ",
                 "STRATA_NO_SUB16_GU", "STRATA_TSUM"})
            if (std::getenv(name)) return false;
        return true;
    }();
#endif
    const bool fuse_head_gr = !loop_steps_ && fuse_head_gr_env && (le_ == g.n_layers) && (head_ != nullptr && head_->loaded()) &&
                              !cvec().covers(g.n_layers - 1);
    auto post = [&](int64_t l, int grp) -> bool {
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        const uint32_t ring = (uint32_t) ((l - lb_) * G + grp + 1);
        const int64_t cap = (int64_t) n * K, capx = (int64_t) max_t_ * K;
        int32_t* pl = plan_ + (size_t) plan_slot(grp) * (size_t) (plan_i32_ + 16);
        const int32_t* p_counts = pl;
        const int32_t* p_start = pl + 4;
        const int32_t* p_dst = p_start + capx + 1;
        const int32_t* p_tok = p_dst + capx;
        const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        const unsigned long long* p_ptr = (const unsigned long long*) (pl + ptr_off);
        const unsigned long long* p_ptr2 = p_ptr + capx;
        const int32_t* p_start2 = pl + ptr_off + 4 * capx;
        float* hit_out = hit_out_ + (size_t) tb * K * N;
        float* all_parts = ep4 ? ep_window_->parts(device_) : parts_;
        float* parts_out = all_parts + (size_t) tb * K * N;
        const auto& lay = strata::kernels::cpu::expert_layout();
        // plan v0.3 P6: the VRAM groups now; the PCIe groups once the copy engine has landed them in staging.
        // `gy`: the native launch's groups side by side (0: cap, one block row per possible group).
        auto grouped = [&](const unsigned long long* gp, const int32_t* gs, const int32_t* gn, int64_t gy, float* dst_buf) {
            if (lay.native) {
                // the layer's GGUF formats (i-quant gate/up, Q2_0 / IQ4_NL down)
                const auto& f = lay.fmt[(size_t) l];
                const NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
#if defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
                // This seam is local to the full-resident verifier. EP helper
                // graphs keep their native dispatch until a composition gate.
                if (q4_kquant_reuse && ar_on() && G == 1 && gy == 0) {
                    const auto p = qwen4_kquant_policy(f.gu_type, f.d_type, f.n_embd, f.n_ff, n, cap, cap);
                    if (p.rows && native_qwen4_kquant_grouped(L, gp, gs, gn, p_dst, p_tok, cap, cap,
                            nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, dst_buf, cs,
                            {p.rows, p.rows, p.activation_lds, p.activation_lds}, 0)) {
                        static const bool reported = [] {
                            std::fprintf(stderr, "strata: STRATA_Q4_KQUANT_REUSE=1: measured local Qwen4 expert reuse active (T2/4/8)\n");
                            return true;
                        }();
                        (void)reported;
                        return;
                    }
                }
#endif
                Q4PhaseExpertScope phase_scope(phase_width, T, int(l), step_ + kStepPos, cs);
                native_expert_grouped(L, gp, gs, gn, p_dst, p_tok, cap, cap,
                                      nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, dst_buf, cs, gy);
            } else {
                moe_grouped_s2(gp, gs, gn, p_dst, p_tok, cap, cap, hit_xq_ + (size_t) tb * (N / 32) * 34,
                               hit_xs_ + (size_t) tb * (N / 32), hit_scratch_, dst_buf, cs);
            }
        };
        bool hits_in_combine = false;
        if (ar_on()) {
            stamp(l, 19, grp);
            phase_stamp(Q4Phase::RoutedBegin, int(l));
            if (qwen4_affine_gu::active_layer(l)) {
                const auto& f = lay.fmt[(size_t)l];
                NativeExpertLayout runtime;
                const auto original = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
                const size_t plane = ((size_t)cap * 512 * sizeof(float) + 255) & ~size_t(255);
                auto* scratch = static_cast<uint8_t*>(hit_scratch_);
                Qwen4AffineGuOutput gu{reinterpret_cast<float*>(scratch),
                    reinterpret_cast<float*>(scratch + plane), 512, 1};
                auto* hidden = scratch + 3 * plane;
                const auto* prepared = affine_xq_ + (size_t)plan_slot(grp) * qwen4_affine_gu::activation_bytes(max_t_);
                if (!qwen4_affine_gu::runtime_layout(l, original, runtime)) {
                    err = "verify: native Q4 expert runtime layout failed"; return false;
                }
                // Same launches and short-circuit failure order. The opt-in
                // observer also needs these seams on transformed expert banks;
                // phase_stamp is inactive when runtime tracing is disabled.
                const auto affine_phase = [&](bool ok, Q4Phase phase) {
                    if (ok) phase_stamp(phase, int(l));
                    return ok;
                };
                const bool expert_ok = affine_phase(qwen4_affine_gu::w4a4_gu_entry()(p_ptr, p_start, p_counts, p_tok, (int)cap, (int)cap,
                        prepared, max_t_, gu, cs), Q4Phase::RoutedGuDone) &&
                      affine_phase(qwen4_affine_gu::w4a4_swiglu_entry()(gu, p_start, p_counts, (int)cap, hidden, cs),
                        Q4Phase::RoutedHqDone) &&
                      qwen4_affine_gu::w4a4_down_entry()(p_ptr, p_start, p_counts, p_dst, (int)cap, (int)cap,
                        hidden, parts_out, N, cs);
                if (!expert_ok) {
                    err = "verify: native Q4 affine expert chain failed"; return false;
                }
            } else if (ep4) {
                if (!ep_window_->owner((int)l, n, nat_xq_ + (size_t)tb * (N / 32) * 36,
                                      ids_ + tb * K, hit_scratch_, cs, err) ||
                    !ep_window_->join((int)l, cs, err)) return false;
            } else if (ep_helper_.enabled()) {
                if (!ep_helper_.owner((int)l, n, nat_xq_ + (size_t)tb * (N / 32) * 36,
                                      ids_ + tb * K, hit_scratch_, cs, err) ||
                    !ep_helper_.join((int)l, cs, err)) return false;
#if defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
            } else if (direct512(l, n)) {
                Q4PhaseExpertScope phase_scope(phase_width, T, int(l), step_ + kStepPos, cs);
                // Keep physical l for Furnace/Edge and source guards; only the bank is compact.
                const int i = cycle::enabled() ? cycle::slot(int(l)) : int(l);
                if (cycle::enabled() ? down5_bank_ && i < 8 : down5_layer(l)) {
                    const size_t first = size_t(i-down5_first_)*256;
                    native_qwen4_down5(int(l),lay.fmt[l].gu_type,ids_+tb*K,n,hits_.d_res+l*NE,hits_.cache_base,
                        slot_off_d_,down5_bank_+first*kDown5Bytes,
                        down5_sources_+first,nat_xq_+size_t(tb)*(N/32)*36,
                        hit_scratch_,parts_out,m_plan_err_,cs);
                } else if (cycle::enabled() ? tail56_bank_ && i >= 8 : tail56_layer(l)) {
                    const size_t first = size_t(i-tail56_first_)*256;
                    native_qwen4_tail56(lay.fmt[l].gu_type,ids_+tb*K,n,hits_.d_res+l*NE,hits_.cache_base,
                        slot_off_d_,tail56_bank_+first*kTail56Bytes,
                        tail56_sources_+first,nat_xq_+size_t(tb)*(N/32)*36,
                        hit_scratch_,parts_out,m_plan_err_,cs);
                } else {
                    native_qwen4_direct512(lay.fmt[l].gu_type, ids_ + tb * K, n, hits_.d_res + l * NE, int(hits_.n_slots),
                        hits_.cache_base, slot_off_d_, hits_.blob, nat_xq_ + (size_t)tb * (N / 32) * 36,
                        hit_scratch_, parts_out, m_plan_err_, cs,
                        q8_sources_ ? q8_sources_ + 256 * (cycle::enabled() ? i : int(l-lb_)) : nullptr);
                }
#endif
            } else grouped(p_ptr, p_start, p_counts, 0, parts_out);
            stamp(l, 20, grp);
            phase_stamp(Q4Phase::RoutedDownDone, int(l));
        } else {
            if (device_plan_) {   // E-6: skipped when the device planned this group (all its experts resident)
                wait_flag_ge_or(m_flagA_, ring, skip_ + grp, cs);
                copy_i32_from_mapped_unless(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, skip_ + grp, ring, cs);
            } else {
                if (fuse_wait_on() && !prof_on_ && m_bal_ == nullptr) {   // 143-amdk: one launch for the wait and the copy
                    wait_copy_i32_from_mapped(m_flagA_, ring, pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
                } else {
                if (m_bal_ != nullptr)   // set_pcie_balance: the GPU's share starts as the plan arrives
                    wait_flag_ge_stamped(m_flagA_, ring, nullptr, m_bal_ + ((l - lb_) * 2 + grp) * 4, cs);
                else
                    wait_flag_ge(m_flagA_, ring, cs);              // the pool published this group's GPU plan
                copy_i32_from_mapped(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
                }
            }
            stamp(l, 19, grp);
            grouped(p_ptr, p_start, p_counts, 0, hit_out);
            stamp(l, 20, grp);
            if (!no_pcie_group_) {
                if (device_plan_) wait_flag_ge_or(m_flagB_, ring, skip_ + grp, cs);
                else if (m_bal_ != nullptr)   // set_pcie_balance: the PCIe part starts
                    wait_flag_ge_stamped(m_flagB_, ring, m_bal_ + ((l - lb_) * 2 + grp) * 4 + 1, nullptr, cs);
                else wait_flag_ge(m_flagB_, ring, cs);                 // the PCIe share is in staging (DMA) or mapped
                if (sink_.pcie_mode == 2) {                            // stage it with a copy kernel, then point at staging
                    const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
                    uint8_t* stage = staging_ + (size_t) (grp * per) * lay.max_blob;
                    fetch_blobs(p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), (int) per, cs);
                    rebase_ptrs((unsigned long long*) p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), cs);
                }
                stamp(l, 21, grp);
                // the PCIe share is pcie_frac of the misses: a few groups when the cache is cold, usually none (always none at
                // pcie_frac 0), so its launch is kPcieGroupRows block rows striding over the groups, not cap of them
                grouped(p_ptr2, p_start2, p_counts + 2, kPcieGroupRows, hit_out);
            }
            stamp(l, 22, grp);
            if (device_plan_) {   // no CPU share when the device planned the group: its rows are zeros
                wait_flag_ge_or(m_flag_, ring, skip_ + grp, cs);
                copy_or_zero_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (long long) n * K * N,
                                         skip_ + grp, ring, cs);
            } else {
                const bool fuse_rows = fuse_rows_on() && !prof_on_ && !remote_opt_ && dec_batch && m_bal_ == nullptr;   // 143-amdk
                if (!fuse_rows) {
                    if (m_bal_ != nullptr)   // set_pcie_balance: ... and ends as it waits for the CPU's rows
                        wait_flag_ge_stamped(m_flag_, ring, m_bal_ + ((l - lb_) * 2 + grp) * 4 + 2, nullptr, cs);
                    else
                        wait_flag_ge(m_flag_, ring, cs);           // the CPU's share is in the mapped rows
                }
                stamp(l, 23, grp);
                if (remote_opt_)   // #578: the helper's rows come back reduced; skip them as well
                    remote_opt_->copy_rows(parts_out, m_ymiss_ + (size_t) tb * K * N, tb, n, p_dst, p_counts + 1, cs);
                else if (fuse_rows)   // the wait folded into the copy's blocks
                    copy_rows_from_mapped_after(m_flag_, ring, parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                                p_dst, p_counts + 1, cs);
                else if (dec_batch)   // only the CPU rows cross PCIe (p_dst[0, counts[1]) = the GPU's own rows)
                    copy_rows_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                          p_dst, p_counts + 1, cs);
                else
                    copy_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K * N, cs);
            }
            // 143-amdk: the add of the GPU's hit rows is done by the combine that follows (one launch fewer)
            hits_in_combine = fuse_hits_on() && !prof_on_ && !remote_opt_ && !sg_gated_[grp] && dec_batch && n > 1 &&
                              native_moe_combine_enabled() && n <= 8 &&
                              native_moe_combine_hits_supported(all_parts + (size_t) tb * K * N, shared_ + tb * N, bo_ + tb * N, N, K, n);
            if (!hits_in_combine) moe_hit_add(parts_out, hit_out, p_dst, p_counts + 1, cap, N, cs);
        }
        // Same condition as `sh_fork` above, which is per group and out of scope here: wait only when the fork
        // actually ran (a wait on an event never recorded is a no-op, but saying it outright reads better).
        if (sh_stream_on() && !prof_on_ && sh_cs_ != nullptr && ev_fork_ != nullptr && ev_join_ != nullptr) {
            cudaStreamWaitEvent(cs, ev_join_, 0);
        }
        phase_stamp(Q4Phase::SharedJoinDone, int(l));
        if (sg_gated_[grp]) {   // STRATA_LFUSE: the shared expert's gate was not applied: the combine applies it (all rows are hits)
            try {
                native_moe_combine_multi_hits_gated(parts_out, w_ + tb * K, shared_ + tb * N, sh_g_ + tb, bo_ + tb * N, N, K, n, cs);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        if (hits_in_combine) {
            try {
                native_moe_combine_multi_hits_added(all_parts + (size_t) tb * K * N, hit_out, p_dst, p_counts + 1, w_ + tb * K,
                                                    shared_ + tb * N, bo_ + tb * N, N, K, n, cs);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        if (dec_batch && n > 1 && native_moe_combine_enabled()) {   // one launch for the window's rows
            try {
                native_moe_combine_multi(all_parts + (size_t) tb * K * N, w_ + tb * K, shared_ + tb * N, bo_ + tb * N, N, K, n, cs);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = ss.moe;
            mb.weights = w_ + t * K; mb.shared = shared_ + t * N;
            if (!moe_combine_parts(g, l, K, mb, all_parts + (size_t) t * K * N, bo_ + t * N, cs, err)) return false;
        }
        if (remote_opt_) remote_opt_->combine(bo_ + tb * N, y_dummy_ + tb * N, tb, n,
                              device_plan_ ? skip_ + grp : nullptr, ring, cs);
        if (!moe_capture_.record((int)l, T, tb, n, G, !batch_rec_ && !loop_steps_ && !remote_opt_,
                                 sg_gated_[grp], ar_on(), mixed_ + tb * N, ids_ + tb * K,
                                 w_ + tb * K, shared_ + tb * N, sh_g_ + tb, bo_ + tb * N, cs, err)) return false;
        stamp(l, 24, grp);
        phase_stamp(Q4Phase::CombineDone, int(l));
        const LoopStep* loop = loop_steps_ ? loop_steps_+(l-lb_) : nullptr;
        if (l == g.n_layers - 1 || (loop && (loop->save_message_after || l+1==le_))) {
            if (!fuse_head_gr) {
                if (dec_batch && !g_no_multi_gr) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
                else for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                if (cvec().covers(l)) cvec_apply(Rt(tb), l, n, HC * N, nullptr, 0, nullptr, 0, false, cs);
            }
        } else if (cvec().covers(l)) {
            cvec_apply(Rt(tb), l, n, HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, true, cs);
        }
        if (loop && loop->save_message_after && !loop_ok(loop_rows_->after(*loop,Rt(tb),n),"save message")) return false;
        phase_stamp(Q4Phase::LayerDone, int(l));
        return true;
    };

    auto report_tile = [&] {
        if (!tile_requested) return;
        int pairs = 0;
        for (int grp = 0; grp < G; ++grp) pairs += te_[grp] - tb_[grp] == 2;
        std::fprintf(stderr, "strata hc: device%d HC5 tile32 record T%d groups=%d attn=%d ffn=%d n2_groups=%d layers=%d\n",
                     device_, T, G, tile_reads[0], tile_reads[1], pairs, int(le_ - lb_));
    };
    const bool early_pair = verdict_.enabled && top_active(T) && T >= 4;
    if (early_pair && (!micro || G*2 != T || te_[0] != 2 || fuse_head_gr)) {
        err = "Swift early requires materialized paired final residuals"; return false;
    }
    if (micro) {
        // One FIFO per card. Each visit finishes all its groups before the
        // same owner is revisited four stages later. No inter-queue spin.
        for (int pass=0; pass<(cyclic?cycle::passes:1); ++pass) for (int grp = 0; grp < G; ++grp) {
            const int visit=4*pass+device_;
            const auto first=cyclic?cycle::begin(device_,pass):lb_;
            const auto limit=cyclic?cycle::end(device_,pass):le_;
            auto edges=cyclic?cycle_box_->dev[device_]:nullptr;
            const int tb = tb_[grp], n = te_[grp] - tb;
            micro_stamp(MicroTracePhase::GroupEntry, grp);
            if (first > 0 && cyclic) {
                cycle_receive(Rt(tb),bo_+tb*N,inj2_+tb*HC,edges[visit-1].rows,tb,n,T,
                              &edges[visit-1].ready,grp+1,edges[visit-1].error,g_split_wait_ns,cs);
                micro_stamp(MicroTracePhase::WaitDone, grp);
            } else if (first > 0) {
                const float* hin = hand_in_ + (size_t)hrow0 * HB;
                wait_handoff(hflag_in_d_, uint32_t(grp + 1), herr_d_, g_split_wait_ns, cs);
                micro_stamp(MicroTracePhase::WaitDone, grp);
                copy_from_mapped(Rt(tb), hin + (size_t)tb * HC * N, (int64_t)n * HC * N, cs);
                copy_from_mapped(bo_ + tb * N, hin + (size_t)T * HC * N + (size_t)tb * N, (int64_t)n * N, cs);
                copy_from_mapped(inj2_ + tb * HC, hin + (size_t)T * (HC + 1) * N + (size_t)tb * HC, (int64_t)n * HC, cs);
            }
            if (first == 0) micro_stamp(MicroTracePhase::WaitDone, grp);
            micro_stamp(MicroTracePhase::PayloadDone, grp);
            if (!pre(first, grp)) return false;
            for (int64_t l = first; l < limit; ++l) {
                if (!post(l, grp)) return false;
                if (l + 1 < limit && !pre(l + 1, grp)) return false;
            }
            micro_stamp(MicroTracePhase::ComputeDone, grp);
            if (early_pair && grp == 0 && limit==g.n_layers) {
                // No pending residual, no changes to canonical scratch, flags or final head.
                const auto* hn = wt.find("output_hc_norm.weight");
                const auto* hd = wt.find("output_hc_down.weight");
                const auto* hu = wt.find("output_hc_up.weight");
                if (!hn || !hd || !hu || !head_ || !head_->loaded()) {
                    err = "Swift early: missing final mixer or target"; return false;
                }
                // A native Q8 vocabulary head does NOT imply a Q8 HC mixer. Follow
                // the same materialized-R dispatch as the unmodified final head.
                const bool q8 = hd->hc_q8 && hu->hc_q8;
                const bool multi = q8 || head_mix_multi_enabled();
                if (!q8 && (hn->kind != WeightKind::F32 || hd->kind != WeightKind::Bf16InF32 ||
                            hu->kind != WeightKind::Bf16InF32 || !hn->data || !hd->data || !hu->data)) {
                    err = "Swift early: invalid BF16 final mixer"; return false;
                }
                auto* sync = verdict_.scratch3 + 64;
                auto* packed = reinterpret_cast<uint8_t*>(sync + kEarlySync);
                auto* xn = reinterpret_cast<float*>(packed + kEarlyInput);
                auto* mixed = xn + 8*HC*N;
                auto* lo = mixed + 8*N;
                auto* rs = lo + 8*g.hc_lr;
                if (multi) {
                    FusedGrArgs fa[kFusedGrMaxT]{};
                    for (int t = 0; t < T; ++t) {
                        auto& a = fa[t];
                        // The later residuals do not exist yet. With apply=false
                        // the final mixer reads each R independently, never writes it.
                        a.R = Rt(t%2); a.R_out = Rt(t%2); a.apply = false;
                        a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                        a.w_up = (const uint16_t*) hu->data;
                        if (q8) {
                            a.q8_down = (const uint8_t*) hd->hc_q8; a.q8_up = (const uint8_t*) hu->hc_q8;
                        }
                        a.eps = EPS; a.lo = lo + t*g.hc_lr; a.rs = rs + t*HC; a.mixed = mixed + t*N;
                    }
                    fused_gr_read_multi(fa, T, xn, cs, nullptr, 0, sync);
                } else {
                    BlockBuffers bb{};
                    auto* workspace = reinterpret_cast<uint8_t*>(verdict_.scratch3) + kEarlyScalarOffset;
                    gr_workspace_init(gs, workspace, bb.gr);
                    for (int t = 0; t < 2; ++t) {
                        bb.R = Rt(t); bb.mixed = mixed + t*N;
                        if (!lm_head_mix(wt, g, bb, cs, err)) return false;
                    }
                }
                native_quantize_q8_1(mixed, packed, (int)N, 2, cs);
                head_split_publish(packed, kEarlyInput, verdict_.producer+48, verdict_.producer, verdict_.scratch3, cs);
            }
            if (limit < g.n_layers) {
                float* hout = cyclic ? edges[visit].rows : hand_out_ + (size_t)hrow0 * HB;
                handoff_publish_parts(hout + (size_t)tb * HC * N, Rt(tb), (int64_t)n * HC * N,
                    hout + (size_t)T * HC * N + (size_t)tb * N, bo_ + tb * N, (int64_t)n * N,
                    hout + (size_t)T * (HC + 1) * N + (size_t)tb * HC, inj2_ + tb * HC, (int64_t)n * HC,
                    hcount_d_, cyclic?&edges[visit].ready:hflag_out_d_, uint32_t(grp + 1), cs, g_test_drop > 0 ? hdrop_d_ : nullptr);
            }
            micro_stamp(MicroTracePhase::PublishDone, grp);
        }
        if (le_ < g.n_layers) {
            report_tile();
            micro_stamp(MicroTracePhase::StageDone);
            return true; // do not lower ready back to1
        }
    } else {
        for (int grp = 0; grp < G; ++grp)
            if (!pre(lb_, grp)) return false;
        for (int64_t l = lb_; l < le_; ++l)
            for (int grp = 0; grp < G; ++grp) {
                if (!post(l, grp)) return false;
                if (l + 1 < le_ && !pre(l + 1, grp)) return false;
            }
    }
    report_tile();
    if (le_ < g.n_layers) {   // a layer split's earlier stage: hand the residual on, no head
        float* hout = hand_out_ + (size_t) hrow0 * HB;
        if (loop_steps_) {
            copy_from_mapped(hout,R_,(int64_t)T*HC*N,cs);
            return true;
        }
        if (hflag_out_d_ != nullptr && !batch_rec_) {   // the overlapped split: payload + the next stage's flag
            phase_stamp(Q4Phase::HandoffBegin);
            handoff_publish(hout, R_, (int64_t) T * HC * N, bo_, (int64_t) T * N, inj2_, (int64_t) T * HC, hcount_d_,
                            hflag_out_d_, cs, g_test_drop > 0 ? hdrop_d_ : nullptr);   // the test word only with the hook on
            phase_stamp(Q4Phase::HandoffDone);
            phase_stamp(Q4Phase::StageDone);
            return true;
        }
        copy_from_mapped(hout, R_, (int64_t) T * HC * N, cs);
        copy_from_mapped(hout + (size_t) T * HC * N, bo_, (int64_t) T * N, cs);
        copy_from_mapped(hout + (size_t) T * (HC + 1) * N, inj2_, (int64_t) T * HC, cs);
        return true;
    }

    // ---- the head, T columns, and the argmax of each
    stamp(g.n_layers, 0, 0);
    phase_stamp(Q4Phase::HeadBegin, int(g.n_layers));
    {
        const WeightRef *hn = wt.find("output_hc_norm.weight"), *hd = wt.find("output_hc_down.weight"),
                        *hu = wt.find("output_hc_up.weight");
        if (!hn || !hd || !hu) { err = "verify: an output_hc_* weight is missing"; return false; }
        // S25 (STRATA_HC_Q8=1): the final mixer from the GGUF's Q8_0 projections too, through the same multi read
        // (no pending write, no inject)
        const bool mix_q8 = hd->hc_q8 != nullptr && hu->hc_q8 != nullptr && head_ != nullptr && head_->loaded();
        if (mix_q8) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                FusedGrArgs& a = fa[t];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = false;
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.w_inject = nullptr;
                a.q8_down = (const uint8_t*) hd->hc_q8; a.q8_up = (const uint8_t*) hu->hc_q8;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.mixed = head_mixed_ + t * N;
            }
            fused_gr_read_multi(fa, T, xn_, cs, nullptr, 0, hcs_);
        }
        else if (fuse_head_gr) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                FusedGrArgs& a = fa[t];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = true;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj2_ + t * HC;
                a.w_norm = (const float*) hn->data;
                a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data;
                a.w_inject = nullptr;
                a.eps = EPS;
                a.lo = lo_ + t * g.hc_lr;
                a.rs = rs_ + t * HC;
                a.inject_out = head_inj_;
                a.mixed = head_mixed_ + t * N;
            }
            fused_gr_read_multi(fa, T, xn_, cs, nullptr, 0, hcs_);
        } else if (head_mix_multi_enabled() && head_ != nullptr && head_->loaded()) {
            // the final mixer, the window's tokens in one read (fused_gr_read_multi without the pending write: the
            // last layer's write was done above; its sums are gr_read's)
            if (hn->kind != WeightKind::F32 || hd->kind != WeightKind::Bf16InF32 || hu->kind != WeightKind::Bf16InF32) {
                err = "verify: the output_hc_* weights have the wrong engine forms";
                return false;
            }
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = Rt(t); fa[t].R_out = Rt(t); fa[t].apply = false;
                fa[t].w_norm = (const float*) hn->data; fa[t].w_down = (const uint16_t*) hd->data;
                fa[t].w_up = (const uint16_t*) hu->data; fa[t].eps = EPS;
                fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC; fa[t].mixed = head_mixed_ + t * N;
            }
            fused_gr_read_multi(fa, T, xn_, cs, nullptr, 0, hcs_);
        } else {
            for (int t = 0; t < T; ++t) {
                BlockBuffers bb = ss.block;
                bb.R = Rt(t);
                bb.mixed = head_mixed_ + t * N;
                if (head_ != nullptr && head_->loaded()) {
                    if (!lm_head_mix(wt, g, bb, cs, err)) return false;
                } else if (!lm_head(wt, g, bb, head_logits_ + (size_t) t * n_vocab_, cs, err)) {
                    return false;
                }
            }
        }
        phase_stamp(Q4Phase::HeadMixDone, int(g.n_layers));
        if (head_ != nullptr && head_->loaded()) {
            try {
                native_quantize_q8_1(head_mixed_, xq_, (int) N, T, cs);
                phase_stamp(Q4Phase::HeadInputDone, int(g.n_layers));
                const bool sampled_tp = sample_active(T);
                if (top_active(T) || sampled_tp) {
                    head_split_publish(xq_, T*kTopInput, hs_in_d_, hs_seq_d_, hs_ctr_, cs);
                    if (!target_rows(head_->weights(), xq_, head_logits_, T, cs))
                        throw std::runtime_error("target TP4: local Q8 rows unavailable");
                    if (sampled_tp) {
                        logits_nonfinite_rows(head_logits_, T, kTopRows, sample_local_->flags[0][0], cs);
                        if (!sample20_shard(head_logits_, T, 0, sample_scratch_[0], sample_local_, cs))
                            throw std::runtime_error("target TP4: local sampled selection failed");
                    } else head_pick(head_logits_, T, kTopRows, arg_scratch_, static_cast<HeadPick*>(top_local_), cs);
                }
                // Comparator: execute the original full head on the very same input.
                if ((top_active(T) && !top_check_) || (sampled_tp && !sample_audit_)) {
                    // Shard selection complete. Do not materialize full logits.
                } else if (dense_peers_.active(T)) {
                    if (!dense_peers_.head(T, xq_, head_logits_, cs, err)) return false;
                } else if (hs_n_ > 0 && !batch_rec_ && T <= kHsMaxT) {   // STRATA_GFX906_HEAD_SPLIT: bitwise the rows below
                    const NativeHead::Split& sp = head_->split();
                    strata::kernels::HeadSplitLinks L;
                    L.n = hs_m_;
                    for (int k = 0; k <= hs_m_; ++k) L.b[k] = sp.b[k];
                    for (int k = 0; k < hs_m_; ++k) L.done[k] = hs_done_ + 16 * k;
                    strata::kernels::head_split_publish(xq_, (int) T * (int) (N / 32) * 36, hs_in_d_, hs_seq_d_, hs_ctr_, cs);
                    if (!strata::kernels::native_q6_k_head_rows(head_->weights(), xq_, head_logits_, (int) N, sp.b[0],
                                                                (int) n_vocab_, T, cs))
                        throw std::runtime_error("the split head's own rows did not launch");
                    strata::kernels::head_split_gather(L, hs_ctr_, hs_stage_, kHsMaxT, head_logits_, T, (int) n_vocab_,
                                                       hs_err_d_, hs_stat_, cs);
                } else
                if (g_mmvq_il() && strata::kernels::native_mmvq_il_supported(head_->type(), (int) T, (int) n_vocab_)) {
                    if (T >= 2) strata::kernels::native_q8_1_interleave(xq_, xil_, (int) N, (int) T, cs);
                    strata::kernels::native_mmvq_il(head_->type(), head_->weights(), xq_, xil_, head_logits_, (int) N,
                                                    (int) n_vocab_, (int) T, cs);
                } else
                native_mmvq(head_->type(), head_->weights(), xq_, head_logits_, (int) N, (int) n_vocab_, T, cs);
            } catch (const std::exception& e) {
                err = std::string("verify head: ") + e.what();
                return false;
            }
        }
        phase_stamp(Q4Phase::HeadDotDone, int(g.n_layers));
        // Greedy, the default, is recorded here as before (no extra launch or sync per window). A request that
        // samples or penalizes is sampled again host-side after the replay (run()) with its own parameters and a
        // fresh draw counter: a captured sampler would bake them in and replay the same draws forever.
        // gfx906 STRATA_GFX906_ARGMAX_NF (default on): the guard below on the pick's reads (one pass, one launch)
        static const bool argmax_nf = [] { const char* v = std::getenv("STRATA_GFX906_ARGMAX_NF"); return v == nullptr || std::atoi(v) != 0; }();
        const bool nf_fused = argmax_nf && argmax_rows_wanted() && nan_guard_on() && T <= strata::kernels::kVerifyMaxT;
        const bool compact = (top_active(T) && !top_check_) || (sample_active(T) && !sample_audit_);
        if (compact) {
            // Host merges the mapped picks after all four streams finish.
        } else if (nf_fused) {
            strata::kernels::argmax_rows_nf(head_logits_, T, (int) n_vocab_, arg_scratch_, m_out_, m_nf_, cs);
        } else if (argmax_rows_wanted()) {   // sm_80 to sm_89: the pick over many blocks a row (bitwise the one-block kernel's)
            argmax_rows(head_logits_, T, (int) n_vocab_, arg_scratch_, m_out_, cs);
        } else {
            SamplerParams sp;
            sp.greedy = true;
            sp.temperature = 0.0f;
            sample_tokens(head_logits_, T, (int) n_vocab_, nullptr, 0, sp, m_out_, cs);
        }
        // #879: whether each row's logits are all finite, beside the pick (read after the window's own sync)
        if (!compact && nan_guard_on() && !nf_fused) strata::kernels::logits_nonfinite_rows(head_logits_, T, (int) n_vocab_, m_nf_, cs);
    }
    stamp(g.n_layers, 1, 0);
    micro_stamp(MicroTracePhase::StageDone);
    phase_stamp(Q4Phase::HeadPickDone, int(g.n_layers));
    phase_stamp(Q4Phase::StageDone);
    return true;
}

std::string Verifier::profile_report() {
    if (!prof_on_ || prof_windows_ == 0) return std::string();
    static const char* names[kProfPer] = {"-", "hc-read0", "q8+qkv/q-idx gemv", "conv", "ab", "z", "rec", "q8+kv-idx",
                                          "k/v+norm-rope", "kv+idx append", "q+q-idx", "scores+topk", "kv-resolve",
                                          "attention", "gate", "", "out-proj", "router+plan+bell", "shared+quant",
                                          "waitA", "VRAM hits", "waitB", "PCIe grp", "waitCPU", "copy+combine",
                                          "(gap)", "head", "  hc0 norm", "  hc0 down", "  hc0 up", "  hc1 norm", "  hc1 down", "  hc1 up"};
    std::string out;
    char b[80];
    double total = 0;
    for (int k = 0; k < 2; ++k) {
        out += k == 0 ? " GDN layers:" : " | QSA layers:";
        for (int i = 0; i < kProfPer; ++i) {
            if (prof_sum_[k][i] <= 0) continue;
            total += prof_sum_[k][i];
            std::snprintf(b, sizeof b, " %s %.2f", names[i], prof_sum_[k][i] / 1e6 / (double) prof_windows_);
            out += b;
        }
    }
    std::snprintf(b, sizeof b, " | total %.2f ms/window over %lld windows", total / 1e6 / (double) prof_windows_, (long long) prof_windows_);
    out += b;
    for (auto& r : prof_sum_) for (double& d : r) d = 0;
    prof_windows_ = 0;
    return out;
}

// #871: is the zero-doorbell graph right for the next window?  Only while every owned expert is in VRAM now
// (the host table is the one the device copy was uploaded from; a loan, a VRAM shrink or a swap in flight has
// marked some -1).  Not: the doorbell graph, which asks the pool for what the device does not hold.
void Verifier::refresh_ar() {
    if (!all_resident_ || h_res_ == nullptr || g_ == nullptr) return;
    const int64_t ne = g_->n_expert;
    const int64_t count = (le_ < 0 ? g_->n_layers : le_) - lb_;
    int32_t lo = 0;
    for (int i = 0; i < count; ++i) {
        const int32_t* r = h_res_ + expert_layer(device_, lb_, i) * ne;
        for (int64_t e = 0; e < ne; ++e) lo = std::min(lo, r[e]);
    }
    const bool off = lo < 0;
    if (off != ar_off_) {
        ar_off_ = off;
        std::fprintf(stderr, "strata verify: layers [%lld, %lld) %s\n", (long long) lb_, (long long) (le_ < 0 ? g_->n_layers : le_),
                     off ? "have experts out of VRAM (a prompt loan, a shrink or a swap): the doorbell graph runs the windows"
                         : "are 100% VRAM resident again: the zero-doorbell graph");
    }
}

void Verifier::hs_free() {
    // The same-device comparison verifier is never initialized on real PP4.
    // Both setup paths acquire their first resource before creating helpers.
    if (!hs_done_ && !hs_in_h_ && !hs_ctr_ && !hs_stage_ && !hs_stat_ &&
        !hs_seq_h_ && !hs_err_h_ && !top_results_ && !verdict_.host) return;
    const OnDevice owner(device_);
    const NativeHead::Split* sp = head_ != nullptr ? &head_->split() : nullptr;
    bool drained = !owner_lost_ && SwiftEarly::selected(device_);
    for (int k = 0; k < 3; ++k) {
        HeadSplitPeer& p = hs_[k];
        if (p.s || top_bank_[k] || (sp && k < sp->n)) {
            const OnDevice on(sp && sp->n ? sp->dev[k] : k);
            if (helper_lost_[k] || !SwiftEarly::selected(sp && sp->n ? sp->dev[k] : k) ||
                (p.s && cudaStreamSynchronize(p.s) != cudaSuccess && top_bank_[k])) {
                // Lost device: the helper might still address the mailbox.
                // Leave its allocations to process teardown, not a later retry.
                helper_lost_[k] = true;
                drained = false;
                continue;
            }
            if (k == 0) {
                if (verdict_.graph) cudaGraphExecDestroy(verdict_.graph);
                if (verdict_.scratch0) cudaFree(verdict_.scratch0);
                if (verdict_.bank) cudaFree(verdict_.bank);
            }
            for (auto& e : sample_peer_[k]) {
                if (e) cudaGraphExecDestroy(e);
                e = nullptr;
            }
            if (sample_scratch_[k+1]) cudaFree(sample_scratch_[k+1]);
            sample_scratch_[k+1] = nullptr;
            for (auto& e : top_peer_[k]) {
                if (e) cudaGraphExecDestroy(e);
                e = nullptr;
            }
            if (top_bank_[k]) cudaFree(top_bank_[k]);
            top_bank_[k] = nullptr;
            for (auto& row : p.exec)
                for (auto& e : row)
                    if (e) cudaGraphExecDestroy(e);
            for (void* d : {(void*) p.xq, (void*) p.y, (void*) p.words})
                if (d) cudaFree(d);
            if (p.s) cudaStreamDestroy(p.s);
        }
        p = HeadSplitPeer{};
    }
    drained = drained && SwiftEarly::selected(device_);
    for (void* d : {(void*) hs_done_, (void*) hs_stage_, (void*) hs_ctr_, (void*) hs_stat_})
        if (d && drained) cudaFree(d);
    hs_stat_ = nullptr;
    if (verdict_.scratch3 && drained) cudaFree(verdict_.scratch3);
    if (verdict_.host && drained) cudaFreeHost(verdict_.host);
    verdict_ = {};
    if (sample_scratch_[0] && drained) cudaFree(sample_scratch_[0]);
    sample_scratch_[0] = nullptr;
    if (sample_host_ && drained) cudaFreeHost(sample_host_);
    sample_local_ = sample_host_ = nullptr;
    if (top_results_ && drained) cudaFreeHost(top_results_);
    if (!drained) std::fprintf(stderr, "target TP4: helper teardown failed; retaining mapped buffers until exit\n");
    top_results_ = top_local_ = nullptr;
    top_ready_ = false;
    for (void* h : {(void*) hs_in_h_, (void*) hs_seq_h_, (void*) hs_err_h_})
        if (h && drained) cudaFreeHost(h);
    hs_done_ = nullptr; hs_stage_ = nullptr; hs_ctr_ = nullptr;
    hs_in_h_ = nullptr; hs_in_d_ = nullptr; hs_seq_h_ = hs_seq_d_ = nullptr; hs_err_h_ = hs_err_d_ = nullptr;
    hs_n_ = hs_m_ = 0;
}

// gfx906 STRATA_GFX906_HEAD_SPLIT: the split head's buffers and every slot's peer graphs (once, before the first
// capture). A failure leaves the head unsplit (said once).
bool Verifier::hs_setup(std::string& err) {
    (void) err;
    if (hs_tried_ || head_ == nullptr || !head_->loaded() || head_->split().n == 0 || le_ < g_->n_layers ||
        head_->device() != device_)
        return true;
    hs_tried_ = true;
    const NativeHead::Split& sp = head_->split();
    auto fail = [&](int dev, const char* what) {
        (void) cudaGetLastError();
        hs_free();
        std::fprintf(stderr, "strata verify: the split head on CUDA%d failed (%s): the head stays on CUDA%d\n", dev,
                     what, device_);
        return true;
    };
    const int N = (int) g_->n_embd, MT = kHsMaxT, xqb = MT * (N / 32) * 36;
    // (zero fills on a stream of their own, synced alone: a device-wide sync here could wait for a window that waits for
    // this thread, e.g. a prelaunched stage of an overlapped split)
    auto unc = [](void** p, size_t bytes, cudaStream_t s) {
        if (hipExtMallocWithFlags(p, bytes, hipDeviceMallocUncached) != hipSuccess) { (void) hipGetLastError(); *p = nullptr; return false; }
        return hipMemsetAsync(*p, 0, bytes, s) == hipSuccess;
    };
    auto host = [](size_t bytes, void** h) {
        if (cudaHostAlloc(h, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) { *h = nullptr; return false; }
        std::memset(*h, 0, bytes);
        return true;
    };
    {
        const OnDevice on(device_);
        cudaStream_t zs = nullptr;
        const bool ok = cudaStreamCreateWithFlags(&zs, cudaStreamNonBlocking) == cudaSuccess &&
            unc((void**) &hs_done_, 64 * (size_t) sp.m, zs) &&
            unc((void**) &hs_stage_, sizeof(float) * MT * (size_t) (n_vocab_ - sp.b[0]), zs) &&
            cudaMalloc((void**) &hs_ctr_, 64) == cudaSuccess && cudaMemsetAsync(hs_ctr_, 0, 64, zs) == cudaSuccess &&
            cudaMalloc((void**) &hs_stat_, 64) == cudaSuccess && cudaMemsetAsync(hs_stat_, 0, 64, zs) == cudaSuccess &&
            host((size_t) xqb, (void**) &hs_in_h_) && host(64, (void**) &hs_seq_h_) && host(64, (void**) &hs_err_h_) &&
            cudaHostGetDevicePointer(&hs_in_d_, hs_in_h_, 0) == cudaSuccess &&
            cudaHostGetDevicePointer((void**) &hs_seq_d_, hs_seq_h_, 0) == cudaSuccess &&
            cudaHostGetDevicePointer((void**) &hs_err_d_, hs_err_h_, 0) == cudaSuccess && cudaStreamSynchronize(zs) == cudaSuccess;
        if (zs) cudaStreamDestroy(zs);
        if (!ok) return fail(device_, "buffers");
    }
    int max_rows = 0;
    for (int j = 0; j < sp.m; ++j) max_rows = std::max(max_rows, sp.b[j + 1] - sp.b[j]);
    const size_t rb = head_->row_bytes();
    for (int k = 0; k < sp.n; ++k) {
        const OnDevice on(sp.dev[k]);
        HeadSplitPeer& p = hs_[k];
        if (cudaStreamCreateWithFlags(&p.s, cudaStreamNonBlocking) != cudaSuccess ||
            cudaMalloc((void**) &p.xq, (size_t) xqb) != cudaSuccess ||
            cudaMalloc((void**) &p.y, sizeof(float) * MT * (size_t) max_rows) != cudaSuccess ||
            cudaMalloc((void**) &p.words, 128) != cudaSuccess || cudaMemsetAsync(p.words, 0, 128, p.s) != cudaSuccess ||
            cudaHostGetDevicePointer(&p.hin_d, hs_in_h_, 0) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &p.hseq_d, hs_seq_h_, 0) != cudaSuccess || cudaStreamSynchronize(p.s) != cudaSuccess)
            return fail(sp.dev[k], "buffers");
        for (int j = 0; j < sp.m; ++j)
            for (int T = 1; T <= kHsMaxT; ++T) {
                const int rows = sp.b[j + 1] - sp.b[j];
                if (cudaStreamBeginCapture(p.s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return fail(sp.dev[k], "capture");
                bool ok = true;
                try {
                    strata::kernels::head_split_peer_in(p.hin_d, p.hseq_d, p.xq, T * (N / 32) * 36, p.words, p.s);
                    ok = strata::kernels::native_q6_k_head_rows((const uint8_t*) sp.w[k] + rb * (size_t) (sp.b[j] - sp.b[0]),
                                                                p.xq, p.y, N, rows, rows, T, p.s);
                    strata::kernels::head_split_peer_out(p.y, rows, T, hs_stage_ + (size_t) (sp.b[j] - sp.b[0]) * MT,
                                                         p.words, p.words + 16, hs_done_ + 16 * j, p.s);
                } catch (const std::exception&) {
                    ok = false;
                }
                cudaGraph_t graph = nullptr;
                const cudaError_t ce = cudaStreamEndCapture(p.s, &graph);
                const bool inst = ok && ce == cudaSuccess && cudaGraphInstantiate(&p.exec[j][T], graph, nullptr, nullptr, 0) == cudaSuccess;
                if (graph) cudaGraphDestroy(graph);
                if (!inst) { p.exec[j][T] = nullptr; return fail(sp.dev[k], "peer graph"); }
            }
    }
    hs_n_ = sp.n;
    hs_m_ = sp.m;
    return true;
}

bool Verifier::hs_card_busy(int dev) const {
    for (auto& slot : g_live)
        if (const Verifier* v = slot.load(); v != nullptr && v != this && v->device_ == dev && v->fl_active_) return true;
    return false;
}

// the host side: once the window graph has published its head input, every slot's graph on its own candidate, the
// candidates without a window in flight first
bool Verifier::hs_poll(std::string& err) {
    if (hs_triggered_ >= hs_launched_) return true;
    {
        const auto now = std::chrono::steady_clock::now();
        if (hs_last_poll_.time_since_epoch().count() != 0) {
            const double g = std::chrono::duration<double, std::milli>(now - hs_last_poll_).count();
            if (g < 50.0) { hs_gap_sum_ += g; hs_gap_max_ = std::max(hs_gap_max_, g); ++hs_gaps_; }
        }
        hs_last_poll_ = now;
    }
    if (*(volatile uint32_t*) hs_seq_h_ != (uint32_t) (hs_triggered_ + 1)) return true;
    hs_last_poll_ = {};
    const NativeHead::Split& sp = head_->split();
    int pick[2] = {-1, -1}, np = 0;
    for (int pass = 0; pass < 2 && np < hs_m_; ++pass)
        for (int k = 0; k < hs_n_ && np < hs_m_; ++k) {
            if (pick[0] == k) continue;
            if (hs_card_busy(sp.dev[k]) != (pass == 1)) continue;
            pick[np++] = k;
            if (pass == 1) ++hs_busy_picks_;
        }
    for (int j = 0; j < hs_m_; ++j) {
        HeadSplitPeer& p = hs_[pick[j]];
        const OnDevice on(sp.dev[pick[j]]);
        const cudaError_t le = cudaGraphLaunch(p.exec[j][hs_T_], p.s);
        if (le != cudaSuccess) {
            err = std::string("verify: split head: peer launch: ") + cudaGetErrorString(le);
            return false;
        }
        (void) cudaStreamQuery(p.s);
    }
    ++hs_triggered_;
    return true;
}

std::string Verifier::head_split_report() const {
    if (top_ready_) return "target TP4 compact windows=" + std::to_string(top_seq_ - sample_windows_) +
        (sample_enabled_ ? " sampled20=" + std::to_string(sample_windows_) : "");
    if (hs_n_ == 0) return std::string();
    unsigned long long st[3] = {0, 0, 0};
    if (hs_stat_ != nullptr) {
        const OnDevice on(device_);
        if (cudaMemcpy(st, hs_stat_, sizeof st, cudaMemcpyDeviceToHost) != cudaSuccess) (void) cudaGetLastError();
    }
    char b[256];
    std::snprintf(b, sizeof b, "%llu heads, %lld slots on busy cards, gather wait avg %.1f max %.1f us, host poll gap "
                  "(gaps under 50 ms) avg %.2f max %.2f ms", (unsigned long long) hs_triggered_, (long long) hs_busy_picks_,
                  st[2] ? (double) st[0] / (double) st[2] / 25.0 : 0.0, (double) st[1] / 25.0,
                  hs_gaps_ ? hs_gap_sum_ / (double) hs_gaps_ : 0.0, hs_gap_max_);
    return b;
}

bool Verifier::hs_failed(std::string& err) const {
    if (hs_n_ == 0 || hs_err_h_ == nullptr || *(const volatile uint32_t*) hs_err_h_ == 0) return false;
    err = "verify: the split head (STRATA_GFX906_HEAD_SPLIT) waited 15 s for a peer; the window was not used";
    return true;
}

bool Verifier::ep_helper_eligible() const {
    return g_ && g_->n_layers == 40 && g_->n_embd == 2048 && g_->n_ff == 512 && g_->n_expert == 256 &&
           ss_ && ss_->k == 8 && ar_on() && !batch_rec_ && !split_ && !loop_steps_ && !remote_opt_ &&
           !always_publish_ && !ext_stream_ && !adapt_gate_ && !hflag_in_h_ && !hflag_out_h_;
}

bool Verifier::dense_peers_eligible() const {
    return ep_helper_eligible() && !df_branch_ && g_side_mixer() == 0 && !Qwen4EpHelper::requested() &&
           (!Qwen4DensePeers::selective_requested() || !Qwen4EpWindow::requested());
}

bool Verifier::ep_window_eligible() const {
    return ep_helper_eligible() && !df_branch_ && g_side_mixer() == 0 &&
           !Qwen4EpHelper::requested() && !Qwen4DensePeers::requested();
}

#if defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
bool Verifier::prepare_exact(bool down, bool tail, bool q8, size_t arena_bytes, size_t reserve, std::string& err) {
    using namespace strata::kernels;
    const OnDevice on(device_);
    const auto reject = [&](const char* reason) {
        err = "exact DIRECT512 owner " + std::to_string(device_) + ": " + reason;
        return false;
    };
    int current = -1;
    const bool reference = q8 && !cycle::enabled() && max_t_ >= 1 && max_t_ <= 2;
    if (cudaGetDevice(&current) != cudaSuccess || current != device_ || device_ < 0 || device_ > 3 ||
        lb_ != 10*device_ || le_ != lb_+10 || (!reference && (max_t_ != 8 || qwen4_micro_pipeline_setting() != 4)) ||
        !ar_on() || (q8 == (down || tail)) || q8_sources_ || !exact_slots_.empty() || down5_bank_ || tail56_bank_ || !hits_.cache_base || !h_res_ || !hits_.d_res || !hits_.slot_off ||
        hits_.n_slots != 2560 || !slot_off_d_ || !m_plan_err_ || !cs_ || !hit_scratch_ || !nat_xq_ ||
        native_expert_scratch_bytes(max_t_*8,512) < size_t(max_t_)*8*(3*512*sizeof(float)+16*36))
        return reject("requires fresh MICRO4 resident original owner");
    for (auto exec : exec_) if (exec) return reject("capture already started");
    for (auto exec : exec_nr_) if (exec) return reject("nonresident capture already started");
    const auto& layout = strata::kernels::cpu::expert_layout();
    if (!layout.native || layout.fmt.size()!=40 || layout.bytes.size()!=40 ||
        hits_.slot_off[0] || hits_.slot_off[2560]!=arena_bytes)
        return reject("inconsistent native bank extents");
    if (direct512_layers_ != exact_owner_mask(device_,lb_)) return reject("incomplete DIRECT512 mask");
    std::array<unsigned long long,2560> offsets;
    if (cudaMemcpy(offsets.data(),slot_off_d_,sizeof offsets,cudaMemcpyDeviceToHost)!=cudaSuccess ||
        !std::equal(offsets.begin(),offsets.end(),hits_.slot_off)) return reject("slot offsets mismatch");
    auto& slots=exact_slots_;
    slots.resize(2560);
    std::array<bool,2560> seen{};
    for (int i=0; i<10; i++) {
        const int l=expert_layer(device_,lb_,i);
        auto* row=slots.data()+i*256;
        if (cudaMemcpy(row,hits_.d_res+l*256,256*sizeof(int32_t),cudaMemcpyDeviceToHost)!=cudaSuccess ||
            !std::equal(row,row+256,h_res_+l*256)) return reject("resident map mismatch");
        const auto& f=layout.fmt[l];
        if (!(direct512_layers_ & (uint64_t(1)<<l)) || !qwen4_direct512_layout(f) ||
            f.gu_type!=(q8 ? 8 : l<8?23:l<32?12:13) || f.d_type!=(q8 ? 8 : l<32?13:14) || f.bytes!=layout.bytes[l])
            return reject("DIRECT512 format disagrees with selected bank");
        for (int e=0;e<256;e++) {
            int slot=row[e];
            if (unsigned(slot)>=2560 || seen[slot]) return reject("missing or duplicate slot");
            seen[slot]=true;
            const auto begin=hits_.slot_off[slot], end=hits_.slot_off[slot+1];
            if ((begin&3) || begin>end || end>arena_bytes || end-begin<f.bytes)
                return reject("invalid resident slot extent");
        }
    }
    exact_reserve_=reserve;
    if (q8) {
        // Never rebuild a second weight bank. Resolve source identity from the
        // validated immutable map before capture, not from mutable route IDs.
        std::array<const uint8_t*,2560> sources;
        for (size_t j=0; j<sources.size(); ++j) sources[j]=hits_.cache_base+offsets[slots[j]];
        size_t free=0, total=0;
        if (cudaMemGetInfo(&free,&total)!=cudaSuccess || free<reserve || free-reserve<sizeof sources ||
            cudaMalloc((void**)&q8_sources_,sizeof sources)!=cudaSuccess ||
            cudaMemcpyAsync(q8_sources_,sources.data(),sizeof sources,cudaMemcpyHostToDevice,cs_)!=cudaSuccess ||
            cudaStreamSynchronize(cs_)!=cudaSuccess || cudaMemGetInfo(&free,&total)!=cudaSuccess || free<reserve)
            return reject("Q8 source map upload or owner reserve failed");
        std::fprintf(stderr,"Q8_DIRECT512 owner=%d slots=2560 mask=%010llx arena=%zu metadata=%zu free=%zu floor=%zu\n",
                     device_,(unsigned long long)direct512_layers_,arena_bytes,sizeof sources,free,reserve);
    }
    if (down) {
        down5_first_=cycle::enabled() ? 0 : int(lb_);
        const int limit=cycle::enabled() ? 8 : std::min(32,int(le_));
        const size_t bank_bytes=size_t(limit-down5_first_)*256*kDown5Bytes;
        const size_t map_bytes=size_t(limit-down5_first_)*256*sizeof(const uint8_t*);
        const size_t bytes=bank_bytes+map_bytes+sizeof(uint32_t);
        size_t before=0, after=0, total=0;
        // As with draft head TP4, keep the configured floor plus lazy graph/BLAS
        // headroom. There is no full-size staging copy during conversion.
        const size_t floor=reserve+(512ull<<20);
        if (cudaMemGetInfo(&before,&total)!=cudaSuccess || before<bytes || before-bytes<floor) {
            std::fprintf(stderr,"DOWN5_EXACT_REJECT dev=%d free=%zu required=%zu floor=%zu\n",device_,before,bytes,floor);
            return reject("insufficient free VRAM before sidecar allocation");
        }
        if (cudaMalloc((void**)&down5_bank_,bytes)!=cudaSuccess) return reject("allocation failed");
        down5_sources_=reinterpret_cast<const uint8_t**>(down5_bank_+bank_bytes);
        auto* status=reinterpret_cast<uint32_t*>(down5_bank_+bank_bytes+map_bytes);
        if (cudaMemsetAsync(status,0,sizeof *status,cs_)!=cudaSuccess) return reject("pack status init");
        for (int i=down5_first_;i<limit;i++) {
            const int l=cycle::enabled() ? cycle::layer(device_,i) : i;
            const size_t first=size_t(i-down5_first_)*256;
            if (!qwen4_down5_pack(hits_.d_res+l*256,hits_.cache_base,slot_off_d_,layout.fmt[l].down_off,
                                  down5_bank_+first*kDown5Bytes,down5_sources_+first,status,cs_))
                return reject("pack launch");
        }
        uint32_t failed=1;
        if (cudaStreamSynchronize(cs_)!=cudaSuccess ||
            cudaMemcpy(&failed,status,sizeof failed,cudaMemcpyDeviceToHost)!=cudaSuccess || failed)
            return reject("pack failed or invalid slot");
        if (cudaMemGetInfo(&after,&total)!=cudaSuccess || after<floor) return reject("post-pack reserve");
        std::fprintf(stderr,"DOWN5_EXACT_READY dev=%d %s=[%d,%d) down_bytes=%zu metadata=%zu free_before=%zu "
                            "free_after=%zu startup_floor=%zu gu=original schedule=MICRO4-PW0\n",
                     device_,cycle::enabled()?"slots":"layers",down5_first_,limit,bank_bytes,bytes-bank_bytes,before,after,floor);
    }
    if (tail && (cycle::enabled() || device_==3)) {
        tail56_first_=cycle::enabled() ? 8 : 32;
        const int limit=cycle::enabled() ? 10 : 40;
        const size_t bank_bytes=size_t(limit-tail56_first_)*256*kTail56Bytes;
        const size_t map_bytes=size_t(limit-tail56_first_)*256*sizeof(const uint8_t*);
        const size_t bytes=bank_bytes+map_bytes+sizeof(uint32_t);
        size_t before=0, after=0, total=0;
        // As with draft head TP4, keep the configured floor plus lazy graph/BLAS
        // headroom. There is no full-size staging copy during conversion.
        const size_t floor=reserve+((down ? 512ull : 256ull)<<20);
        if (cudaMemGetInfo(&before,&total)!=cudaSuccess || before<bytes || before-bytes<floor) {
            std::fprintf(stderr,"TAIL56_EXACT_REJECT dev=%d free=%zu required=%zu floor=%zu\n",device_,before,bytes,floor);
            return reject("insufficient free VRAM before sidecar allocation");
        }
        if (cudaMalloc((void**)&tail56_bank_,bytes)!=cudaSuccess) return reject("allocation failed");
        tail56_sources_=reinterpret_cast<const uint8_t**>(tail56_bank_+bank_bytes);
        auto* status=reinterpret_cast<uint32_t*>(tail56_bank_+bank_bytes+map_bytes);
        if (cudaMemsetAsync(status,0,sizeof *status,cs_)!=cudaSuccess) return reject("pack status init");
        for (int i=tail56_first_;i<limit;i++) {
            const int l=cycle::enabled() ? cycle::layer(device_,i) : i;
            const size_t first=size_t(i-tail56_first_)*256;
            if (!qwen4_tail56_pack(hits_.d_res+l*256,hits_.cache_base,slot_off_d_,
                                  tail56_bank_+first*kTail56Bytes,tail56_sources_+first,status,cs_))
                return reject("pack launch");
        }
        uint32_t failed=1;
        if (cudaStreamSynchronize(cs_)!=cudaSuccess ||
            cudaMemcpy(&failed,status,sizeof failed,cudaMemcpyDeviceToHost)!=cudaSuccess || failed)
            return reject("pack failed or invalid slot");
        if (cudaMemGetInfo(&after,&total)!=cudaSuccess || after<floor) return reject("post-pack reserve");
        std::fprintf(stderr,"TAIL56_EXACT_READY dev=%d %s=[%d,%d) tail_bytes=%zu metadata=%zu free_before=%zu "
                            "free_after=%zu startup_floor=%zu schedule=MICRO4-PW0\n",
                     device_,cycle::enabled()?"slots":"layers",tail56_first_,limit,bank_bytes,bytes-bank_bytes,before,after,floor);
    }
    return true;
}
#endif

bool Verifier::prepare_qwen4_ep_window(std::string& err) {
    if (!Qwen4EpWindow::requested()) return true;
    if (ep_window_) return ep_window_->enabled();
    if (lb_ != 0) { err = "verify: EP window startup must begin at the first PP4 owner"; return false; }
    std::array<Qwen4EpWindow::Stage, 4> info{};
    std::array<Verifier*, 4> owners{};
    Verifier* stage = this;
    for (int d = 0; d < 4; ++d) {
        if (!stage) { err = "verify: EP window requires four linked owners"; return false; }
        const OnDevice on(stage->device_);
        stage->refresh_ar();
        owners[d] = stage;
        info[d] = {stage->device_, (int)stage->lb_, (int)stage->le_, stage->max_t_,
                   &stage->hits_, stage->ep_window_eligible()};
        stage = stage->next_;
    }
    if (stage) { err = "verify: EP window has more than four owners"; return false; }
    auto world = std::make_shared<Qwen4EpWindow>();
    if (!world->setup(info, err)) return false;
    for (auto* owner : owners) {
        owner->ep_window_ = world;
        owner->ep_window_cancel_.store(world.get(), std::memory_order_release);
    }
    return true;
}

bool Verifier::capture(int T, std::string& err) {
    if (Qwen4EpWindow::requested() && !ep_window_) {
        err = "verify: EP window must be prepared during serve startup";
        return false;
    }
    cudaGraphExec_t& exec_t = window_exec(T);
    if (exec_t != nullptr) return true;
    if (ep_window_ && !ep_window_->capture(T, err)) return false;
    if (!ep_helper_.setup(device_, (int)lb_, (int)le_, max_t_, hits_, ep_helper_eligible(), err) ||
        !ep_helper_.capture(T, err)) return false;
    if (ep_helper_.enabled()) parts_ = ep_helper_.parts();
    if (!dense_peers_.setup(device_, (int)lb_, (int)le_, max_t_, *wt_, *g_, head_, dense_peers_eligible(), err) ||
        (!dense_peers_.selective() && !dense_peers_.capture(T, err))) return false;
    const auto loop_start = loop_steps_ ? Clock::now() : Clock::time_point{};
    if (!hs_setup(err)) return false;   // (allocations: not inside the capture)
    {   // said before the capture: a process that exits inside it (#1275: Windows, 313 MiB free) leaves this line as the trace
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess)
            std::fprintf(stderr, "strata verify: capturing the %d-token window (%zu MiB of VRAM free)\n", T, free_b >> 20);
        else
            (void) cudaGetLastError();
    }
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin capture failed";
        return false;
    }
    std::string rerr;
    const bool ok = record_window(T, cs_, rerr);
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        err = rerr;
        return false;
    }
    if (ce != cudaSuccess) {
        err = std::string("verify: end capture: ") + cudaGetErrorString(ce);
        return false;
    }
    if (ep_window_ && !ep_window_->validate_owner_graph(device_, T, graph, err)) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (!dense_peers_.validate_owner_graph(T,graph,err)) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
#if defined(STRATA_USE_HIP)   // 143-amdk: the same listing on HIP (kernel names by hipKernelNameRefByPtr); STRATA_VERIFY_NODES=2 also lists the first nodes in graph order
    if (std::getenv("STRATA_VERIFY_NODES") != nullptr) {
        size_t nn = 0;
        hipGraphGetNodes(graph, nullptr, &nn);
        std::vector<hipGraphNode_t> nodes(nn);
        hipGraphGetNodes(graph, nodes.data(), &nn);
        std::map<std::string, int> kinds;
        std::string seq;
        size_t shown = 0;
        for (hipGraphNode_t nd : nodes) {
            hipGraphNodeType ty;
            hipGraphNodeGetType(nd, &ty);
            std::string name = "type" + std::to_string((int) ty);
            if (ty == hipGraphNodeTypeKernel) {
                hipKernelNodeParams kp{};
                if (hipGraphKernelNodeGetParams(nd, &kp) == hipSuccess && kp.func != nullptr) {
                    const char* fn = hipKernelNameRefByPtr(kp.func, nullptr);
                    if (fn != nullptr) name = fn;
                }
            } else if (ty == hipGraphNodeTypeMemcpy) name = "memcpy";
            else if (ty == hipGraphNodeTypeMemset) name = "memset";
            ++kinds[name];
            if (std::atoi(std::getenv("STRATA_VERIFY_NODES")) >= 2 && shown++ < 400) seq += "\n  " + name.substr(0, 110);
        }
        std::vector<std::pair<int, std::string>> v;
        for (auto& [k2, c] : kinds) v.push_back({c, k2});
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "strata verify: the %d-token window graph has %zu nodes:", T, nn);
        for (size_t i = 0; i < v.size() && i < 80; ++i) std::fprintf(stderr, "\n %4d x %.110s", v[i].first, v[i].second.c_str());
        std::fprintf(stderr, "\n%s\n", seq.c_str());
    }
#endif
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)   // a CUDA debug listing (node types, kernel names)
    if (std::getenv("STRATA_VERIFY_NODES") != nullptr) {   // what the window graph holds
        size_t nn = 0;
        cudaGraphGetNodes(graph, nullptr, &nn);
        std::vector<cudaGraphNode_t> nodes(nn);
        cudaGraphGetNodes(graph, nodes.data(), &nn);
        std::map<std::string, int> kinds;
        for (cudaGraphNode_t nd : nodes) {
            cudaGraphNodeType ty;
            cudaGraphNodeGetType(nd, &ty);
            std::string name = "type" + std::to_string((int) ty);
            if (ty == cudaGraphNodeTypeKernel) {
                cudaKernelNodeParams kp{};
                if (cudaGraphKernelNodeGetParams(nd, &kp) == cudaSuccess) {
                    if (kp.func != nullptr) { const char* fn = hipKernelNameRefByPtr(kp.func, nullptr); if (fn) name = fn; }
                }
            } else if (ty == cudaGraphNodeTypeMemcpy) name = "memcpy";
            else if (ty == cudaGraphNodeTypeMemset) name = "memset";
            ++kinds[name];
            if (std::atoi(std::getenv("STRATA_VERIFY_NODES")) >= 2) std::fprintf(stderr, "strata verify node T=%d: %.150s\n", T, name.c_str());
        }
        std::vector<std::pair<int, std::string>> v;
        for (auto& [k2, c] : kinds) v.push_back({c, k2});
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "strata verify: the %d-token window graph has %zu nodes:", T, nn);
        for (size_t i = 0; i < v.size() && i < 120; ++i) std::fprintf(stderr, " %d x %.150s;", v[i].first, v[i].second.c_str());
        std::fprintf(stderr, "\n");
#if CUDART_VERSION >= 12030   // the programmatic (PDL) edges: CUDA allows them only from a kernel node to a kernel node
        size_t ne = 0;
#if CUDART_VERSION >= 13000
        cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &ne);
#else
        cudaGraphGetEdges_v2(graph, nullptr, nullptr, nullptr, &ne);
#endif
        std::vector<cudaGraphNode_t> from(ne), to(ne);
        std::vector<cudaGraphEdgeData> ed(ne);
#if CUDART_VERSION >= 13000
        const cudaError_t ge = cudaGraphGetEdges(graph, from.data(), to.data(), ed.data(), &ne);
#else
        const cudaError_t ge = cudaGraphGetEdges_v2(graph, from.data(), to.data(), ed.data(), &ne);
#endif
        size_t prog = 0, bad = 0;
        for (size_t i = 0; ge == cudaSuccess && i < ne; ++i) {
            if (ed[i].type != cudaGraphDependencyTypeProgrammatic) continue;
            ++prog;
            cudaGraphNodeType ta, tb2;
            if (cudaGraphNodeGetType(from[i], &ta) != cudaSuccess || cudaGraphNodeGetType(to[i], &tb2) != cudaSuccess ||
                ta != cudaGraphNodeTypeKernel || tb2 != cudaGraphNodeTypeKernel)
                ++bad;
        }
        if (ge != cudaSuccess) cudaGetLastError();
        std::fprintf(stderr, "strata verify: %zu edges, %zu programmatic (PDL), %zu of them not kernel to kernel%s\n", ne,
                     prog, bad, ge != cudaSuccess ? " (the edge query failed)" : "");
#endif
    }
#endif
    const bool made = instantiate_evicting(exec_t, graph, {}, "verify: instantiate: ", err);
    cudaGraphDestroy(graph);
    if (!made) return false;
    const cudaError_t ue = cudaGraphUpload(exec_t, cs_);
    const cudaError_t us = cudaStreamSynchronize(cs_);
    if (top_chain_ && (ue != cudaSuccess || us != cudaSuccess)) {
        err = "target TP4: owner graph upload/sync failed on GPU" + std::to_string(device_);
        cudaGraphExecDestroy(exec_t);
        exec_t = nullptr;
        return false;
    }
    // Bind direct-return peer graphs only after owner capture has closed.
    if (dense_peers_.selective() && (ue != cudaSuccess || us != cudaSuccess || !dense_peers_.capture(T,err))) {
        if (err.empty()) err="verify: selective owner graph upload failed";
        cudaGraphExecDestroy(exec_t); exec_t=nullptr; return false;
    }
    std::fprintf(stderr, "strata verify: captured the %d-token window (upload %s, sync %s)\n", T,
                 cudaGetErrorString(ue), cudaGetErrorString(us));
    if (loop_steps_)
        std::fprintf(stderr,"STRATA_LOOP_CAPTURE device=%d layer=%lld pass=%d rows=%d ms=%.2f\n",
                     device_,(long long)lb_,loop_steps_[0].pass,T,ms_since(loop_start));
    // First-request pipeline preparation captures every shape on each stage/parity.
    // Completed graphs are progress; a single stalled capture still has the ordinary watchdog deadline.
    if (ue == cudaSuccess && us == cudaSuccess) progress_beat();

    else if (loop_steps_ && always_publish_) { err="known-wave target graph upload failed"; return false; }
    return true;
}

bool Verifier::capture_commit(std::string& err) {
    if (commit_exec_ != nullptr) return true;
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim, MT = max_t_;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        copy_i32_from_mapped(commit_, m_commit_, 2 + MT, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        // engine-latency (STRATA_COMMIT_BATCH, default on; =0 keeps the per-layer loop): every GDN layer's conv history and
        // state in two launches instead of two per layer (~70 graph nodes fewer; the same arithmetic per layer, bitwise).
        // The commit runs between a window and the draft round, which on HIP waits for it.
        static const bool commit_batch = [] { const char* e = std::getenv("STRATA_COMMIT_BATCH"); return !e || e[0] != '0'; }();
        bool gdn_batched = false;
        if (commit_batch && !loop_steps_) {
            int64_t n_gdn = 0;
            bool norms_ok = true;   // the per-layer loop checks each layer's ssm_norm.weight: keep that check
            for (int64_t j = lb_; j < le_ && norms_ok; ++j)
                if (const auto l=cycle::enabled()?cycle::layer(device_,j-lb_):j; !is_qsa_layer(g, l)) {
                    ++n_gdn;
                    norms_ok = need(LayerView(*wt_, l), "ssm_norm.weight", err) != nullptr;
                }
            if (!norms_ok) ok = false;
            else if (n_gdn > 0)
                gdn_batched = gdn_commit_layers(
                    ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats, (int64_t) gdn_floats,
                    (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size, qkv_L_ + (size_t) (gdn_index - gdn_history_ord0_) * MT * C,
                    MT * C, h_L_ + (size_t) (gdn_index - gdn_history_ord0_) * MT * C, MT * C, gate_L_ + (size_t) (gdn_index - gdn_history_ord0_) * MT * HV,
                    beta_L_ + (size_t) (gdn_index - gdn_history_ord0_) * MT * HV, MT * HV, (int) C, (int) g.ssm_k_heads, (int) HV, (int) MT,
                    (int) n_gdn, commit_, cs_);
        }
        // the QSA layers' tail restore + indexer append, one launch for all of them (one block per layer)
        bool qsa_batched = false;
        if (commit_batch && !loop_steps_ && ok && !g_no_batch_kv) {
            QsaIndexerLayers il;
            int nq = 0;
            int64_t mc = -1;
            bool fits = true;
            for (int64_t j = lb_, qi = qsa_index; j < le_ && fits; ++j) {
                const auto l=cycle::enabled()?cycle::layer(device_,j-lb_):j;
                if (!is_qsa_layer(g, l)) continue;
                const WeightRef* wikn = need(LayerView(*wt_, l), "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; fits = false; break; }
                const QsaState& st = ss.qsa_states[qi];
                if (nq >= QsaIndexerLayers::kMax || (mc >= 0 && st.max_cells != mc)) { fits = false; break; }
                mc = st.max_cells;
                il.gamma[nq] = (const float*) wikn->data;
                il.tail_src[nq] = tail_snap_ + (size_t) qi * TS;
                il.tail[nq] = st.idx_tail; il.dead[nq] = st.idx_dead; il.pooled[nq] = st.idx_pooled;
                il.block_pos[nq] = st.idx_block_pos;
                ++nq;
                ++qi;
            }
            if (ok && fits && nq > 0) {
                native_qsa_indexer_append_steps_layers(idx_raw_L_ + (size_t) qsa_index * MT * ID, MT * ID, commit_ + 2, 1,
                                                       (int) MT, 0, EPS, il, nq, s, mc, rope_scaling(), cs_);
                qsa_batched = true;
            }
        }
        for (int64_t j = lb_; j < le_ && ok; ++j) {
            const auto l=cycle::enabled()?cycle::layer(device_,j-lb_):j;
            const LayerView v(*wt_, l);
            const auto* loop=loop_steps_ ? loop_steps_+(l-lb_) : nullptr;
            if (is_qsa_layer(g, l) && qsa_batched) {
                ++qsa_index;
            } else if (!is_qsa_layer(g, l) && gdn_batched) {
                ++gdn_index;
            } else if (!is_qsa_layer(g, l)) {
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                float* state = ss.gdn_state + (size_t) (loop ? loop->slot : gdn_index - ss.gdn_ord0) * gdn_floats;
                float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                const float* qkv = qkv_L_ + (size_t) (gdn_index - gdn_history_ord0_) * MT * C;
                gdn_conv_commit(conv, qkv, (int) C, commit_, cs_);
                gdn_step_norm_multi(state, h_L_ + (size_t) (gdn_index - gdn_history_ord0_) * MT * C, (int) C, gate_L_ + (size_t) (gdn_index - gdn_history_ord0_) * MT * HV,
                                    beta_L_ + (size_t) (gdn_index - gdn_history_ord0_) * MT * HV, z_, (const float*) wnm->data, EPS, y_dummy_,
                                    (int) g.ssm_k_heads, (int) HV, (int) MT, commit_, cs_,
                                    (int) MT);   // S26: t_out_begin = MT - the replay's outputs (y_dummy_) are never read
                ++gdn_index;
            } else {
                const QsaState& st = ss.qsa_states[loop ? ss.qsa_ord0+loop->slot : qsa_index];
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                copy_from_mapped(st.idx_tail, tail_snap_ + (size_t) qsa_index * TS, TS, cs_);
                const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                if (!g_no_batch_kv) {
                    native_qsa_indexer_append_steps(idx_raw_L_ + (size_t) qsa_index * MT * ID, commit_ + 2, 1, (int) MT, 0,
                                                    (const float*) wikn->data, EPS, ib, s, st.max_cells, rope_scaling(), cs_);
                } else {
                    for (int64_t t = 0; t < MT; ++t)
                        native_qsa_indexer_append(idx_raw_L_ + (size_t) (qsa_index * MT + t) * ID, commit_ + 2 + t, 0,
                                                  (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                  rope_scaling(), cs_);
                }
                ++qsa_index;
            }
        }
        if (ok && ss.ple.ready() && ple_stage()) copy_indexed(ss.ple.hist, hist_snap_, HS, commit_ + 1, HS, cs_);
    } catch (const std::exception& e) {
        err = std::string("verify commit: ") + e.what();
        ok = false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess || cudaGraphInstantiate(&commit_exec_, graph, 0) != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("verify: commit capture: ") + cudaGetErrorString(ce);
        return false;
    }
    cudaGraphDestroy(graph);
    if (top_chain_) {
        const auto upload = cudaGraphUpload(commit_exec_, cs_);
        const auto sync = cudaStreamSynchronize(cs_);
        if (upload != cudaSuccess || sync != cudaSuccess) {
            err = "target TP4: commit graph upload/sync failed on GPU" + std::to_string(device_);
            cudaGraphExecDestroy(commit_exec_);
            commit_exec_ = nullptr;
            return false;
        }
    } else if (loop_steps_ && always_publish_ &&
        (cudaGraphUpload(commit_exec_,cs_)!=cudaSuccess || cudaStreamSynchronize(cs_)!=cudaSuccess)) {
        err="known-wave commit graph upload failed"; return false;
    }
    return true;
}

void Verifier::stage_inputs(int T, const int32_t* tokens, int64_t pos0) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    int32_t* const pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* const pi = pk + (size_t) max_t_ * g.n_head_kv;
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos0 + t, s);
        const int32_t pos_t = (int32_t) (pos0 + t);
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = pos_t;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = pos_t;
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = pos_t;
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    // the overlapped split: the next stage's graph is launched after this, and must see THIS window's raise
    if (hflag_out_h_ != nullptr) *(volatile uint32_t*) hflag_out_h_ = 0;
    if (herr_h_ != nullptr) *(volatile uint32_t*) herr_h_ = 0;
    if (hdrop_h_ != nullptr) *(volatile uint32_t*) hdrop_h_ = (g_test_drop > 0 && windows + 1 == g_test_drop) ? 1u : 0u;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    _mm_sfence();
    last_t_ = T;
    last_pos0_ = pos0;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
    staged_ = true;
}

void Verifier::collect_profile() {
    cudaMemcpy(prof_h_.data(), prof_, prof_h_.size() * 8, cudaMemcpyDeviceToHost);
    accumulate_profile(prof_h_.data());
}

void Verifier::accumulate_profile(const unsigned long long* stamps) {
    const ModelGeometry& g = *g_;
    const int64_t L = g.n_layers;
    auto at = [&](int64_t l, int i) { return stamps[(size_t) (l * kProfPer + i)]; };
    // D8: the derived columns below read stamps the hc-read kernels write themselves or the next
    // layer's first.  A slot no kernel stamped is 0 and its unsigned difference wrapped to ~1e19 ns -
    // which is why (gap)/head/hc0 printed ~1e14 ms per window.  A missing or out-of-order stamp now
    // contributes nothing.
    const auto gap = [](unsigned long long to, unsigned long long from) {
        return (from != 0 && to != 0 && to >= from) ? (double) (to - from) : 0.0;
    };
    // only this stage's layers [lb_, le_) are ever stamped (a layer split); the head only on the last stage
    for (int64_t l = lb_; l < le_; ++l) {
        const int kind = is_qsa_layer(g, l) ? 1 : 0;
        unsigned long long prev = at(l, 0);
        for (int i = 1; i <= 24; ++i) {
            const unsigned long long x = at(l, i);
            if (x == 0 || x < prev) continue;
            prof_sum_[kind][i] += (double) (x - prev);
            prev = x;
        }
        {   // the FFN-side read split like hc-read0: norm 30, down 31, up 32; what is left of 17 is the router, plan, doorbell
            const double n1 = gap(at(l, 30), at(l, 16)), d1 = gap(at(l, 31), at(l, 30)), u1 = gap(at(l, 32), at(l, 31));
            if (n1 > 0 && d1 > 0 && u1 > 0) {
                prof_sum_[kind][30] += n1;
                prof_sum_[kind][31] += d1;
                prof_sum_[kind][32] += u1;
                prof_sum_[kind][17] -= gap(at(l, 32), at(l, 16));
            }
        }
        if (l + 1 < le_) prof_sum_[kind][25] += gap(at(l + 1, 0), at(l, 24));
        const double dn = gap(at(l, 27), at(l, 0)), dd = gap(at(l, 28), at(l, 27)), du = gap(at(l, 1), at(l, 28));
        if (dn > 0 && dd > 0 && du > 0) {   // the split exists: show it split, not twice
            prof_sum_[kind][27] += dn;      // hc-read0: norm
            prof_sum_[kind][28] += dd;      //           down
            prof_sum_[kind][29] += du;      //           up (through both halves, as before)
            prof_sum_[kind][1] -= gap(at(l, 1), at(l, 0));   // (hc-read0 shown split)
        }
    }
    if (le_ == L) prof_sum_[0][26] += gap(at(L, 1), at(L, 0));
    ++prof_windows_;
}

// 0.1.43 (STRATA_ADAPT_OVERLAP): hold the host until the adaptive tier's copies up to `layer` have landed.  The wait
// is a spin on an atomic the copy stream's host functions raise (no driver call here); 20 s is the window's own limit.
bool Verifier::adapt_gate_wait(int32_t layer, std::string& err) {
    const Clock::time_point t0 = Clock::now();
    uint32_t spins = 0;
    while (adapt_gate_->reached() < layer) {
        _mm_pause();
        if ((++spins & 1023u) != 0) continue;
        if (Clock::now() - t0 > std::chrono::seconds(20)) {
            err = "verify: the adaptive tier's copies for layer " + std::to_string(layer) + " never landed" +
                  released_note(release_gpu_waits(5000));
            return false;
        }
    }
    ms_gate += ms_since(t0);
    return true;
}

bool Verifier::handoff_failed(std::string& err) const {
    if (cycle_box_) {
        // Cancellation raises ready without producing data or a timeout bit.
        if (cycle_box_->lost.load() || released_) { err="cycle: released window"; return true; }
        for (int i=(device_+3)%4;i<cycle::edges;i+=4) for (auto fault : cycle_box_->host[i].error) if (fault) {
            err="cycle: timeout on edge "+std::to_string(i); return true;
        }
    }
    if (herr_h_ == nullptr || *(const volatile uint32_t*) herr_h_ == 0) return false;
    err = "verify: layer split: the hand-off into layer " + std::to_string(lb_) + " did not arrive within " +
          std::to_string(g_split_wait_ns / 1000000ull) + " ms (STRATA_SPLIT_WAIT_MS); the window was not used. "
          "STRATA_SPLIT_OVERLAP=0 runs the serial order";
    trace_ev("HANDOFF-TIMEOUT", -1, lb_, (int64_t) (g_split_wait_ns / 1000000ull));
    return true;
}

bool Verifier::chain_overlap() const {
    return next_ != nullptr && hflag_out_h_ != nullptr && hflag_out_d_ != nullptr && hcount_d_ != nullptr &&
           next_->hflag_in_h_ == hflag_out_h_ && next_->device_ != device_ && !next_->ple_stage();
}

bool Verifier::prelaunch(int T, const int32_t* tokens, int64_t pos0, std::string& err) {
    const OnDevice on_device(device_);
    if (Qwen4DensePeers::selective_requested()) { err="verify: selective TP excludes early PP prelaunch"; return false; }
    prelaunched_ = 0;
    cudaGraphExec_t exec_t = window_exec(T);   // #871: the variant the previous stage refreshed
    if (T < 1 || T > max_t_ || exec_t == nullptr) { err = "verify: prelaunch before the window was captured"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    if (pos0 + T > ss_->qsa_states[ss_->qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    const Clock::time_point t0 = Clock::now();
    stage_inputs(T, tokens, pos0);
    if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    trace_ev("WINDOW-PRE", -1, -1, pos0 * 16 + T);
    ms_host += ms_since(t0);
    if (h_bal_ != nullptr) std::memset(h_bal_, 0, (size_t) bal_p_.size() * 4 * 8);   // this window's stamps only
    if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    // 0.1.43: the same gate run() applies before it launches (the adaptive tier's copies land first)
    if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && ar_on() &&
        !adapt_gate_wait((int32_t) g_->n_layers, err)) return false;
    if (!ep_helper_.launch(T, hits_, ep_helper_eligible(), err) ||
            !dense_peers_.launch(T, dense_peers_eligible(), err)) return false;
    const cudaError_t le = cudaGraphLaunch(exec_t, cs_);
    trace_ev("LAUNCHED", -1, -1, (int64_t) le);
    if (le != cudaSuccess) { ep_helper_.signal(); dense_peers_.signal(); err = std::string("verify: launch: ") + cudaGetErrorString(le); return false; }
    hs_note_launch(T);
    (void) cudaStreamQuery(cs_);
    prelaunched_ = T;
    return true;
}

// The root outlives every prelaunch thread and recursive owner. A failed
// launch, verification or partial commit must not reuse the epoch. Signal
// every cyclic wait before any potentially blocking draft/helper drain.
struct Verifier::TargetRound {
    Verifier* root;
    bool complete = false;
    ~TargetRound() {
        if (!root || complete) return;
        for (auto* stage = root; stage; stage = stage->next_) {
            stage->top_poisoned_ = true;
            if (cycle::enabled()) stage->signal_gpu_waits();
        }
        if (root->swift_early_) root->swift_early_->abort_window();
        for (auto* stage = root; stage; stage = stage->next_) {
            if (stage->top_ready_ && !stage->top_drain())
                std::fprintf(stderr, "target TP4: helper drain failed; restart required\n");
        }
    }
};

bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err) {
    if (top_poisoned_) { err = "target TP4: previous window failed; restart required"; return false; }
    if (lb_ != 0 || (!top_chain_ && !cycle::enabled())) return run_window(T, tokens, pos0, pool, user, out, err);
    TargetRound round{this};
    try {
        if (cycle::enabled() && !cycle_prepare(err)) return false;
        round.complete = run_window(T, tokens, pos0, pool, user, out, err);
    } catch (const std::exception& e) {
        err = std::string("target TP4: window exception: ") + e.what();
    } catch (...) {
        err = "target TP4: unknown window exception";
    }
    return round.complete;
}

bool Verifier::run_window(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                          std::string& err) {
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    // Owner0 owns the window guard. Each stage drains its three foreign
    // peer tails before recursion; errors still cancel the whole epoch.
    struct EpWindowRound {
        Qwen4EpWindow* world = nullptr;
        bool complete = false;
        ~EpWindowRound() { if (world && !complete) { world->signal(); (void)world->drain(5000); } }
        bool finish(std::string& error) {
            if (world && !world->finish(error)) return false;
            complete = true;
            return true;
        }
    } ep_round;
    struct DenseStageRound {
        Qwen4DensePeers* peers=nullptr;
        bool complete=false;
        ~DenseStageRound() { if (peers && !complete) { peers->signal(); (void)peers->drain(5000); } }
    } dense_round;
    if (exact_rejected_) { err="verify: exact owner reserve failed; restart the engine"; return false; }
    if (primary_commit_live_) { err = "verify: primary commit must drain before the next run"; return false; }
    last_batch_ = false;
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    // the overlapped split launched this stage's window already: keep the graph variant (#871) chosen for it then,
    // or this thread would serve the window as the other variant
    const bool pre = prelaunched_ == T;
    prelaunched_ = 0;
    if (!pre && pre_launch_ && !pre_launch_(cs_, err)) return false;   // (a prelaunched window's was served with the first stage's)
    if (!pre) refresh_ar();
    if (!pre && lb_ == 0 && (!exact_slots_.empty() || qwen4_micro_pipeline_requested() || Qwen4DensePeers::requested() || Qwen4EpHelper::requested() ||
                             (Qwen4EpWindow::requested() && T >= 2))) {
        // A peer setup allocates on every participant. Prepare the complete
        // PP chain before any graph can spin on a cross-device phase: the
        // usual one-stage lookahead may otherwise allocate on an active peer.
        bool captured = false;
        for (Verifier* stage = this; stage != nullptr; stage = stage->next_) {
            const OnDevice on_stage(stage->device_);
            stage->refresh_ar();
            // Even a permutation with no -1 entries invalidates the immutable sidecar.
            if (!exact_slots_.empty()) {
                bool same = stage->exact_slots_.size()==2560 && stage->h_res_;
                for (int i=0; same && i<10; ++i) {
                    const int l=expert_layer(stage->device_,stage->lb_,i);
                    same = !std::memcmp(stage->h_res_+l*256,stage->exact_slots_.data()+i*256,256*sizeof(int32_t));
                }
                if (!same) {
                    err="verify: exact DIRECT512 resident mapping changed";
                    return false;
                }
            }
            if (qwen4_micro_pipeline_requested() && (!stage->ar_on() || stage->released_.load() ||
                stage->primary_commit_live_ || (stage->next_ && !stage->chain_overlap()))) {
                err = "verify: micro-pipeline owner lost residency, lifecycle or flagged successor";
                return false;
            }
            if (ep_window_ && ep_window_->active(T) && !stage->ep_window_eligible()) {
                err = "verify: EP window owner eligibility changed";
                return false;
            }
            // Choose before prelaunch, including on restore. The device checks
            // individual row lengths when the window crosses the boundary.
            stage->long_select_ = cycle::enabled() && stage->ar_on() && pos0 + T > 65536 &&
                strata::kernels::qsa_long_topk_requested();
            if (stage->long_select_ && !stage->window_exec(T))
                std::fprintf(stderr, "QSA_LONG capture owner=%d T=%d scratch=%lld\n",
                             stage->device_, T, (long long)stage->attn_scratch_floats_);
            captured = captured || stage->window_exec(T) == nullptr ||
                       stage->commit_exec_ == nullptr;
            if (!stage->capture(T, err) || !stage->capture_commit(err)) return false;
        }
        // Include the last owner and commit graphs, which are instantiated
        // after the peer captures. No capacity queries on warmed windows.
        if (captured && !exact_slots_.empty()) {
            for (Verifier* owner=this;owner;owner=owner->next_) {
                const OnDevice on(owner->device_);
                size_t free=0,total=0;
                int current=-1;
                if (cudaGetDevice(&current)!=cudaSuccess || current!=owner->device_ ||
                    cudaMemGetInfo(&free,&total)!=cudaSuccess || free<owner->exact_reserve_) {
                    exact_rejected_=true; // Graphs now exist; never bypass this rejection on a warm retry.
                    std::fprintf(stderr,"EXACT_RESERVE_REJECT dev=%d free=%zu floor=%zu\n",
                                 owner->device_,free,owner->exact_reserve_);
                    err="verify: exact DIRECT512 post-capture owner reserve failed";
                    return false;
                }
            }
        }
        if (captured && top_chain_ && !top_capacity(false, err)) return false;
        if (captured && ep_window_ && !ep_window_->check_capacity(err)) return false;
        if (captured && dense_peers_.selective() && !dense_peers_.check_capacity(err)) return false;
    }
    if (!capture(T, err) || !capture_commit(err)) return false;
    const bool chain = chain_overlap();
    if (dense_peers_.selective() && (pre || chain || !dense_peers_eligible())) {
        err="verify: selective TP requires serial PP4 stage ownership"; return false;
    }
    if (ep_window_ && ep_window_->active(T) && (pre || chain || !ep_window_eligible())) {
        err = "verify: EP window excludes prelaunch and split overlap";
        return false;
    }
    const auto stage_dflash_taps = [&]() {
        // Both split schedules publish this stage's rows. Enqueue behind its graph,
        // before descending into the next stage; commit tags only the kept rows
        // after sink_ev_ has completed. In particular, the chain path returns
        // before the ordinary completion below and must not skip the tap owners.
        namespace dq = strata::kernels::dflash_qwen;
        if (!dq::sink_enabled() || taps_ == nullptr) return true;
        const int64_t le = le_ < 0 ? g.n_layers : le_;
        bool owns = false;
        for (int k = 0; k < dq::kTaps; ++k)
            owns = owns || (owns_tap(dq::kTapLayers[k] + 1));
        if (!owns) return true;
        if (sink_ev_ == nullptr && cudaEventCreateWithFlags(&sink_ev_, cudaEventDisableTiming) != cudaSuccess) {
            err = "verify: DFlash2 taps event";
            return false;
        }
        for (int k = 0; k < dq::kTaps; ++k)
            if (owns_tap(dq::kTapLayers[k] + 1))
                dq::sink_stage_rows(taps_ + (size_t) k * g.n_embd, T, (int64_t) dq::kTaps * g.n_embd, (int) g.n_embd, k, pos0, cs_);
        if (cudaEventRecord(sink_ev_, cs_) != cudaSuccess) { err = "verify: DFlash2 taps event record"; return false; }
        return true;
    };
    if (chain) {   // capture the next stage's window here, on this thread, so the helper only stages and launches
        const OnDevice on_next(next_->device_);
        next_->refresh_ar();                     // #871: the variant its prelaunch and its run() will both use
        if (!next_->capture(T, err) || !next_->capture_commit(err)) return false;
    }
    VDBG("captured; staging\n");
    const Clock::time_point t0 = Clock::now();
    if (!pre && !staged_) stage_inputs(T, tokens, pos0);
    staged_ = false;
    const bool do_ple = ss.ple.ready() && ple_stage();
    uint32_t ple_rows[kVerifyMaxT * PLE_N_HEADS];
    if (do_ple) {
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, ple_rows + t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
            ss.ple.table->prefetch_rows(ple_rows + t * PLE_N_HEADS);
        }
    }
    if (!pre) {
        if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);   // #649: this window's breadcrumbs only
        std::atomic_thread_fence(std::memory_order_seq_cst);
        trace_ev("WINDOW", -1, -1, pos0 * 16 + T);
        ms_host += ms_since(t0);
        VDBG("staged; launching\n");
        if (h_bal_ != nullptr) std::memset(h_bal_, 0, (size_t) bal_p_.size() * 4 * 8);   // this window's stamps only
        if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
        // 0.1.43: with the all-resident graph the host serves no layer, so nothing can hold a layer back: every copy first
        if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && ar_on() &&
            !adapt_gate_wait((int32_t) g.n_layers, err)) return false;
        if (ep_window_ && ep_window_->active(T)) {
            if (lb_ == 0) {
                ep_round.world = ep_window_.get();
                if (!ep_window_->launch(T, err)) return false;
            } else if (!ep_window_->running(T)) {
                err = "verify: EP owner entered without a matching root window";
                return false;
            }
            if (!ep_window_->launch_stage(device_, T, err)) return false;
        }
        if (dense_peers_.selective() && dense_peers_.active(T)) dense_round.peers=&dense_peers_;
        if (!ep_helper_.launch(T, hits_, ep_helper_eligible(), err) ||
            !dense_peers_.launch(T, dense_peers_eligible(), err)) return false;
        const cudaError_t le = cudaGraphLaunch(window_exec(T), cs_);
        trace_ev("LAUNCHED", -1, -1, (int64_t) le);
        if (le != cudaSuccess) { ep_helper_.signal(); dense_peers_.signal(); err = std::string("verify: launch: ") + cudaGetErrorString(le); return false; }
        hs_note_launch(T);
        (void) cudaStreamQuery(cs_);
        VDBG("launched\n");
    }
    // The overlapped split: the next stage's window is staged and launched on a helper thread while this thread
    // serves this stage's layers; its graph waits on the GPU for this stage's hand-off flag.  The guard joins the
    // helper on every return, and on an early return (an error after the launch) releases the next stage's GPU
    // waits so no spin kernel outlives the window (#267).
    struct NextLaunch {
        Verifier* next = nullptr;
        std::thread th;
        bool ok = true;
        bool handed = false;
        std::exception_ptr thrown;
        std::string err;
        bool join(std::string& e) {
            if (th.joinable()) th.join();
            if (thrown) std::rethrow_exception(thrown);
            if (!ok) e = err;
            return ok;
        }
        ~NextLaunch() {
            if (th.joinable()) th.join();
            if (next != nullptr && !handed) (void) next->release_gpu_waits(5000);
        }
    } nl;
    if (chain) {
        nl.next = next_;
        nl.th = std::thread([&nl, T, tokens, pos0] {
            try { nl.ok = nl.next->prelaunch(T, tokens, pos0, nl.err); }
            catch (...) { nl.thrown = std::current_exception(); }
        });
    }
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    const int64_t steps = (le_ - lb_) * G;
    const bool test_stall = g_test_stall > 0 && windows + 1 == g_test_stall;   // #267 test hook (off: false)
    if (ar_on() && !test_stall) {
        if (do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            _mm_sfence();
            *flag = 1;
            ms_host += ms_since(tp);
        } else {
            *flag = 1;
        }
    } else
    for (int64_t k = 0; k < steps; ++k) {
        const int64_t l = lb_ + k / G;
        const int grp = (int) (k % G);
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify window: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            _mm_pause();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
                const cudaError_t q = cudaStreamQuery(cs_);
                if (q != cudaErrorNotReady && *seq < want) {
                    trace_ev("NEVER-RANG", k, l, (int64_t) q);
                    trace_dump(stderr);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return false;
                }
            }
            if (now - a > std::chrono::seconds(20)) {
                // #267: the caller ends the engine; no spin kernel may outlive it
                trace_ev("TIMEOUT", k, l, (int64_t) cudaStreamQuery(cs_));
                if (g_trace) {
                    diag(stderr);   // the words and the breadcrumbs before the release ...
                    const bool drained = release_gpu_waits(5000);
                    trace_dump(stderr);   // ... and after it: did the GPU move once its waits were raised?
                    err = "verify: timed out at layer " + std::to_string(l) + released_note(drained);
                    return false;
                }
                err = "verify: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return false;
            }
        }
        const Clock::time_point b = Clock::now();
        if (g_trace) trace_ev("RANG", k, l, (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
        VDBG("layer %lld rang\n", (long long) l);
        if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && l >= 0 &&
            (size_t) l < adapt_gate_->has.size() && adapt_gate_->has[(size_t) l] != 0 &&
            !adapt_gate_wait((int32_t) l, err)) return false;
        cur_layer_ = want - 1;
        set_plan_slot(grp);
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window: the CPU experts of layer", l);
        if (remote_opt_) remote_opt_->begin(h_w_ + (size_t) tb * ss.k, tb, n);
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        if (remote_opt_) remote_opt_->end();
        VDBG("layer %lld served\n", (long long) l);
        if (g_trace) trace_ev(*(volatile uint32_t*) h_flagA_ == want ? "SERVED" : "SERVED-NO-PLAN-YET", k, l,
                              (int64_t) ms_since(b));   // aux: ms the CPU experts took
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        if (h_bal_ != nullptr) {   // set_pcie_balance: the step's plan, its CPU and its PCIe experts
            const size_t bi = (size_t) ((k / G) * 2 + grp);
            bal_ok_[bi] = *(volatile uint32_t*) h_flagA_ == want;
            bal_nc_[bi] = bal_ok_[bi] ? sink_.cpu_jobs : 0;
            bal_np_[bi] = bal_ok_[bi] ? sink_.counts[2] : 0;
            sink_.cpu_jobs = 0;
        }
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        // Layer 1's pre(1, 0) copies h_ple_ -> ple_ after Layer 0's wait_flag_ge(m_flag_, 1).
        // By collecting PLE here at k == 0 (after publishing flagA/flagB for Layer 0 so the GPU can run
        // Layer 0's VRAM experts, and before raising *flag = 1), the NVMe PLE reads overlap with both
        // MtpDrafter::draft and Layer 0's attention + router + expert execution!
        if (k == 0 && do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            _mm_sfence();
            ms_host += ms_since(tp);
        }
        if (!(test_stall && k + 1 == steps)) *flag = want;
        if (h_bal_ != nullptr) bal_p_[(size_t) ((k / G) * 2 + grp)] = ms_since(b);
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
    }
    // (#646 staged the next stage's inputs here; 0.1.39b keeps the layer split's order: each stage stages its own)
    if (chain) {
        // The overlapped split: no host sync between the stages.  The next stage's GPU starts on this stage's flag;
        // this thread goes straight to serving the next stage's layers, and syncs this stage once the chain is done.
        if (!nl.join(err)) return false;
        if (!stage_dflash_taps()) return false;
        nl.handed = true;
        ++windows;
        const bool ok = next_->run(T, tokens, pos0, pool, next_user_, out, err);
        // A failed successor may never publish the input for our next pass.
        // Wake the entire shared box before synchronizing this owner.
        if (!ok && cycle_box_) cycle_box_->release();
        const OnDevice back(device_);
        const cudaError_t se = cudaStreamSynchronize(cs_);
        if (copy_used_) {
            cudaStreamSynchronize(copy_);
            copy_used_ = false;
        }
        if (!ok) {
            ep_helper_.signal(); dense_peers_.signal();
            (void)ep_helper_.drain(5000); (void)dense_peers_.drain(5000);
            return false;
        }
        if (se != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(se); return false; }
        if (!ep_helper_.finish(err) || !dense_peers_.finish(err)) return false;
        if (handoff_failed(err)) return false;   // a middle stage of three or more: its own hand-in
        if (ar_on() && h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {   // #871, as below
            *(volatile uint32_t*) h_plan_err_ = 0;
            err = "verify: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
            return false;
        }
        commit_pending_ = false;
        if (prof_on_ && G == 1) collect_profile();
        if (!moe_capture_.finish(T, pos0, tokens, head_sampling_, ar_on(), cs_, err)) return false;
        return true;
    }
    progress_at("verify window: waiting for the GPU to finish the window (flags A/B/M raised)", (int64_t) T);
    // #267: a window the GPU never finishes (a spin kernel that never sees its flag) holds the host here; the stall
    // watchdog then releases every verifier's GPU waits (release_live_verifiers) before it ends the engine, so no
    // spin kernel outlives the process - the case that left Windows GPUs "lost" until a power cycle.  The wait
    // itself stays a blocking sync: a cudaStreamQuery poll here cost IQ3_S ~3% decode (a core calling the driver
    // beside the expert workers).
    while (hs_triggered_ < hs_launched_) {   // STRATA_GFX906_HEAD_SPLIT: the slots launch once the head input is out
        if (!hs_poll(err)) return false;
        if (hs_triggered_ < hs_launched_ && cudaStreamQuery(cs_) != cudaErrorNotReady) break;
        _mm_pause();
    }
    // Even if helper submission fails midway, drain the already running
    // head owner here. TargetRound drains all helpers on either failure.
    const bool distributed = top_active(T) || sample_active(T);
    const bool target_submitted = !distributed || top_launch(T, err);
    trace_ev("SYNC", -1, -1, 0);
    const cudaError_t se = cudaStreamSynchronize(cs_);
    trace_ev("SYNCED", -1, -1, (int64_t) se);
    if (se != cudaSuccess) {
        owner_lost_ = true;
        err = std::string("verify: ") + cudaGetErrorString(se); return false;
    }
    if (!target_submitted || (distributed && !top_finish(T, err))) return false;
    if (verdict_.enabled && T >= 4 && top_active(T) && !verdict_check(T, tokens, err)) return false;
    if (ep_window_ && ep_window_->active(T) && !ep_window_->finish_stage(device_, err)) return false;
    if (!ep_helper_.finish(err) || !dense_peers_.finish(err)) return false;
    dense_round.complete=true;
    if (handoff_failed(err)) return false;   // a stale hand-off: nothing of this window is used
    if (ar_on() && h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {   // #871: refresh_ar saw the table whole
        *(volatile uint32_t*) h_plan_err_ = 0;
        err = "verify: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
        return false;
    }
    commit_pending_ = false;
    progress_at("verify window: waiting for the expert copies", (int64_t) T);
    if (copy_used_) {
        cudaStreamSynchronize(copy_);   // no host function of this window may raise flag B in the next one
        copy_used_ = false;
    }
    if (h_bal_ != nullptr && !all_resident_ && !bal_paused_) pcie_balance_window(steps, G);
    if (prof_on_ && G == 1) collect_profile();   // the window's GPU stage stamps
    if (!moe_capture_.finish(T, pos0, tokens, head_sampling_, ar_on(), cs_, err)) return false;
    // ---- a sampled or penalized request: the head's sampling again, host-side so its parameters are this call's
    // own (a captured kernel would replay the same draws forever).  Row t's draw is Philox(seed, pos0 + t): tied to
    // the POSITION it samples, not to how the text was cut into windows, so a seed replays the same text whatever
    // the drafts were. Exact: a rejected row's draw is discarded, and no kept decision depends on a reused draw.
    if (!stage_dflash_taps()) return false;
    if (le_ < g.n_layers) {   // a layer split's earlier stage: the hand-off is written (synced above)
        ++windows;
        const bool ok = next_ == nullptr || next_->run(T, tokens, pos0, pool, next_user_, out, err);
        return ok && ep_round.finish(err);
    }
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    if (sample_active(T)) {
        if (!sample_finish(T, (uint64_t) pos0, err)) return false;
    } else if (head_sampling_ && (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr)) {
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) pos0;
        // STRATA_SPEC_PROB: the drafter's q lists for this window, judged by rejection sampling (spec_prob.hpp)
        bool judged = false;
        if (sampled && spec_q_ != nullptr && spec_nq_ > 0 && T > 1 && T <= kVerifyMaxT) {
            if (d_spec_ == nullptr &&
                cudaMalloc((void**) &d_spec_, (size_t) kVerifyMaxT * (1 + strata::core::kSpecQStride) * sizeof(int32_t)) !=
                    cudaSuccess) {
                (void) cudaGetLastError();
                d_spec_ = nullptr;
            }
            if (d_spec_ != nullptr) {
                const int nq = std::min(spec_nq_, T - 1);
                int32_t* d_q = d_spec_ + kVerifyMaxT;
                if (cudaMemcpyAsync(d_spec_, tokens + 1, (size_t) (T - 1) * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) ==
                        cudaSuccess &&
                    cudaMemcpyAsync(d_q, spec_q_, (size_t) nq * strata::core::kSpecQStride * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, cs_) == cudaSuccess)
                    judged = sample_tokens_spec(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, d_spec_, d_q, nq,
                                                m_out_, cs_);
            }
        }
        spec_q_ = nullptr;
        spec_nq_ = 0;
        if (judged) ++spec_windows;
        else sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {   // m_out_ is the mapped h_out_: synced, it is readable
            err = "verify: the head sampling failed";
            return false;
        }
    }
    if (hs_failed(err)) return false;
    for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    note_nonfinite(T, nullptr);
    if (static const bool dbg = std::getenv("STRATA_DBG_NAN") != nullptr; dbg) {   // debug: the first non-finite head
        static bool reported = false;
        if (!reported) {
            std::vector<float> h((size_t) T * (size_t) n_vocab_);
            cudaMemcpy(h.data(), head_logits_, h.size() * 4, cudaMemcpyDeviceToHost);
            for (int t = 0; t < T && !reported; ++t) {
                int64_t bad = 0;
                for (int64_t v = 0; v < n_vocab_; ++v) bad += !std::isfinite(h[(size_t) t * n_vocab_ + v]);
                if (bad) {
                    reported = true;
                    std::fprintf(stderr, "strata dbg: verify window at position %lld, row %d: %lld of %lld logits non-finite "
                                         "(token out %d)\n", (long long) pos0, t, (long long) bad, (long long) n_vocab_, out[t]);
                }
            }
        }
    }
    VDBG("window done\n");
    ++windows;
    progress_at("decode");
    progress_beat();
    return true;
}

// set_pcie_balance: each stamped step's times into the model's fits (PcieModel::sample), solved once a window.
void Verifier::pcie_balance_window(int64_t steps, int G) {
    const volatile unsigned long long* st = h_bal_;
    PcieModel& M = *bal_;
    for (int64_t k = 0; k < steps; ++k) {
        const size_t i = (size_t) ((k / G) * 2 + k % G);
        if (!bal_ok_[i]) continue;
        const unsigned long long ta = st[4 * i], tb = st[4 * i + 1], tw = st[4 * i + 2];
        if (ta == 0 || tb < ta || tw < tb || tw - ta > 1000000000ull) continue;   // not stamped in this window
        M.sample(bal_nc_[i], bal_np_[i], bal_p_[i], (double) (tw - ta) * 1e-6);
    }
    M.solve();
}

void Verifier::set_plan_slot(int grp) {
    const int64_t cap = sink_.cap;
    int32_t* base = h_plan_ + (size_t) grp * (size_t) plan_i32_;
    const int64_t i32 = 4 + (cap + 1) + cap + cap;
    const int64_t ptr_off = (i32 + 1) & ~1ll;
    sink_.counts = base;
    sink_.start = base + 4;
    sink_.dst = sink_.start + cap + 1;
    sink_.tok = sink_.dst + cap;
    sink_.ptr = (unsigned long long*) (base + ptr_off);
    sink_.ptr2 = sink_.ptr + cap;
    sink_.start2 = base + ptr_off + 4 * cap;
    const int G = last_batch_ ? 1 : (groups_[last_t_] > 0 ? groups_[last_t_] : 1);
    const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
    sink_.staging = (unsigned long long) (omit_pcie_staging_ ? staging_ :
        staging_ + (size_t) (grp * per) * strata::kernels::cpu::expert_layout().max_blob);
    sink_.staging_cap = per;
}

// Flag B only rises: a host function of an earlier layer may run after a later layer already raised it directly.
void Verifier::raise_flag(uint32_t* flag, uint32_t value) {
    volatile long* f = (volatile long*) flag;
    uint32_t cur = __atomic_load_n((uint32_t*) flag, __ATOMIC_SEQ_CST);
    while (cur < value && !__atomic_compare_exchange_n((uint32_t*) flag, &cur, value, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
}

// Plan v0.3 P6: the PCIe share by DMA.  The copy engine moves the blobs while the CPU computes its own share and the
// GPU its VRAM experts; a host function raises flag B when they have landed (the graph waits for it before the PCIe
// groups).  Staging is split between the two token groups of a split window.
void Verifier::fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes) {
    Verifier* v = (Verifier*) ctx;
    const uint32_t want = v->cur_layer_ + 1;
    if (n <= 0) { raise_flag(v->h_flagB_, want); return; }
    // Public plan_sink callbacks must also fail closed if called outside the normal publish-before-fetch path.
    if (v->omit_pcie_staging_) {
        std::fprintf(stderr, "strata verify: omitted PCIe staging cannot accept %d DMA blobs on GPU %d\n", n, v->device_);
        std::fflush(stderr);
        v->release_gpu_waits(5000);
        std::abort();
    }
    v->copy_used_ = true;
    uint8_t* stage = (uint8_t*) v->sink_.staging;                  // this group's half in a split window
    // STRATA_DMA_BATCH (midhatn's #807, F12): the group's independent uploads as one cudaMemcpyBatchAsync.  Mode 0 is
    // the loop the engine always ran, errors unchecked (it never stops the engine).  A batch mode whose uploads
    // cannot be submitted stops the engine: flag B must not release the consumers to expert weights that were never
    // copied.
    const int batch_mode = strata::core::dma_batch_mode();
    if (batch_mode == 0) {
        for (int i = 0; i < n; ++i) cudaMemcpyAsync(stage + (size_t) i * bytes, src[i], bytes, cudaMemcpyHostToDevice, v->copy_);
    } else {
        const auto copied = strata::core::copy_expert_blobs(stage, src, n, bytes, v->copy_, batch_mode);
        if (copied != cudaSuccess) {
            std::fprintf(stderr, "strata DMA: expert upload failed: %s\n", cudaGetErrorString(copied));
            std::fflush(stderr);
            v->release_gpu_waits(5000);
            std::abort();
        }
    }
    FlagSet& fs = v->flag_sets_[v->cur_layer_ % (sizeof v->flag_sets_ / sizeof v->flag_sets_[0])];
    fs.flag = v->h_flagB_;
    fs.value = want;
    cudaLaunchHostFunc(v->copy_, [](void* p) { FlagSet* s = (FlagSet*) p; raise_flag(s->flag, s->value); }, &fs);
}

void Verifier::publish_plan(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    // #2223 follow-on: run(), service(), run_batch() and batch_service() share this callback.
    // Reject before publishing flag A; checking only run() misses pipelined and batch windows.
    if (v->no_pcie_group_ && (v->sink_.counts == nullptr || v->sink_.counts[2] != 0)) {
        std::fprintf(stderr, "strata verify: STRATA_NO_PCIE_GROUP=1 needs --pcie-frac 0 "
                            "(GPU %d, plan step %u, PCIe groups %d)\n",
                     v->device_, v->cur_layer_ + 1, v->sink_.counts ? v->sink_.counts[2] : -1);
        std::fflush(stderr);
        v->release_gpu_waits(5000);
        std::abort();
    }
    _mm_sfence();
    *(volatile uint32_t*) v->h_flagA_ = v->cur_layer_ + 1;
}

bool Verifier::window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out,
                               std::string& err) {
    if (next_ != nullptr) return next_->window_logprobs(targets, T, pos0, extra_id, out, err);
    const OnDevice on_device(device_);
    if (head_logits_ == nullptr || n_vocab_ <= 0 || T <= 0 || targets == nullptr || out == nullptr) {
        err = "window_logprobs: no head logits for this window";
        return false;
    }
    // run() synchronized cs_ before returning, so the head of this window is complete
    std::vector<float> h((size_t) T * (size_t) n_vocab_);
    if (cudaMemcpy(h.data(), head_logits_, h.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "window_logprobs: the head logits copy failed";
        return false;
    }
    for (int t = 0; t < T; ++t) {
        const float* row = h.data() + (size_t) t * (size_t) n_vocab_;
        const int32_t tgt = targets[t];
        if (tgt < 0 || (int64_t) tgt >= n_vocab_) continue;
        int64_t top = 0;
        for (int64_t v = 1; v < n_vocab_; ++v)
            if (row[v] > row[top]) top = v;
        const double maxv = row[top];
        const bool has_extra = extra_id >= 0 && (int64_t) extra_id < n_vocab_;
        double sum = 0.0, sum_without = 0.0;   // the second skips extra_id: no cancellation when it holds ~all mass
        for (int64_t v = 0; v < n_vocab_; ++v) {
            const double e = std::exp((double) row[v] - maxv);
            sum += e;
            if (v != (int64_t) extra_id) sum_without += e;
        }
        const double lse = maxv + std::log(sum);
        const double extra = has_extra ? (double) row[extra_id] - lse : NAN;
        const double without = has_extra && tgt != extra_id && sum_without > 0.0
                                   ? (double) row[tgt] - (maxv + std::log(sum_without)) : NAN;
        std::fprintf(out, "%lld\t%d\t%.9f\t%lld\t%.9f\t%d\t%.9f\t%.9f", (long long) (pos0 + t), (int) tgt,
                     (double) row[tgt] - lse, (long long) top, maxv - lse, (int) (top == (int64_t) tgt), extra,
                     without);
        // STRATA_LOGPOS_TOPK=K: the K most likely tokens and their log-probabilities too (`id:logprob`), for a
        // top-k comparison with another engine on the same tokens (docs/UNSLOTH_Q4.md)
        static const int topk = [] {
            const char* v = std::getenv("STRATA_LOGPOS_TOPK");
            return v != nullptr ? std::max(0, std::min(256, std::atoi(v))) : 0;
        }();
        if (topk > 0) {
            std::vector<int32_t> order((size_t) n_vocab_);
            for (int64_t v = 0; v < n_vocab_; ++v) order[(size_t) v] = (int32_t) v;
            std::partial_sort(order.begin(), order.begin() + topk, order.end(),
                              [&](int32_t a, int32_t b) { return row[a] > row[b]; });
            for (int j = 0; j < topk; ++j)
                std::fprintf(out, "\t%d:%.6f", order[(size_t) j], (double) row[order[(size_t) j]] - lse);
        }
        std::fprintf(out, "\n");
    }
    std::fflush(out);
    return true;
}

namespace { bool g_commit_async = false; }
void Verifier::set_commit_async(bool on) { g_commit_async = on && std::getenv("STRATA_COMMIT_SYNC") == nullptr; }

bool Verifier::can_defer_primary_commit(const PrimaryCommitContext& context) const {
    // No architecture-wide inference from the binary target: both actual devices must match.
    // Timing uses process-global events; exclude it until those are made stage-local upstream.
    if (!gfx906_opt_in("STRATA_PRIMARY_COMMIT_OVERLAP") ||
        std::getenv("STRATA_COMMIT_SYNC") != nullptr ||
        std::getenv("STRATA_COMMIT_TIMING") != nullptr ||
        std::getenv("STRATA_SPLIT_OVERLAP") != nullptr ||
        !context.mtp || context.batch != 0 || context.pipeline_windows != 0 ||
        context.pipeline_active || context.pipeline_ran || next_ == nullptr || next_->next_ != nullptr ||
        device_ == next_->device_ || context.draft_device != next_->device_ || last_batch_ || next_->last_batch_ || batch_rec_ || next_->batch_rec_ ||
        ext_stream_ != nullptr || next_->ext_stream_ != nullptr || always_publish_ || next_->always_publish_ ||
        released_.load() || next_->released_.load()) return false;
    cudaDeviceProp p0{}, p1{};
    const cudaError_t e0 = cudaGetDeviceProperties(&p0, device_);
    const cudaError_t e1 = cudaGetDeviceProperties(&p1, next_->device_);
    if (e0 != cudaSuccess || e1 != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return p0.warpSize == 64 && p1.warpSize == 64 &&
           strata::kernels::gfx_arch_is(p0.gcnArchName, "gfx906") &&
           strata::kernels::gfx_arch_is(p1.gcnArchName, "gfx906");
}

bool Verifier::commit(int n_keep, std::string& err, const PrimaryCommitContext* context) {
    if (top_poisoned_) { err = "target TP4: cannot commit a failed window"; return false; }
    TargetRound round{lb_ == 0 && top_chain_ ? this : nullptr};
    if (cycle_box_ && (cycle_box_->lost.load() || released_)) {
        err = "cycle: cannot commit a released window"; return false;
    }
    const OnDevice on_device(device_);
    const bool defer_this = context != nullptr && can_defer_primary_commit(*context);
    if (primary_commit_live_ || (defer_this && commit_pending_)) {
        err = "verify: deferred primary commit was not drained before parameter reuse";
        return false;
    }
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    if (strata::kernels::dflash_qwen::taps_dump_enabled() && g_ != nullptr && taps_ != nullptr) {   // measurement: the kept rows' taps
        namespace dq = strata::kernels::dflash_qwen;
        const int64_t le = le_ < 0 ? g_->n_layers : le_;
        for (int k = 0; k < dq::kTaps; ++k)
            if (owns_tap(dq::kTapLayers[k] + 1))
                dq::taps_dump_rows(taps_ + (size_t) k * g_->n_embd, n_keep, (int64_t) dq::kTaps * g_->n_embd,
                                   (int) g_->n_embd, k, last_pos0_, cs_);
    }
    if (strata::kernels::dflash_qwen::sink_enabled() && g_ != nullptr && taps_ != nullptr && sink_ev_ != nullptr) {
        // STRATA_DFLASH2: the window's taps were copied to the ring when its stage finished (run); the kept rows count
        namespace dq = strata::kernels::dflash_qwen;
        const cudaError_t se = cudaEventSynchronize(sink_ev_);
        if (se != cudaSuccess) { err = std::string("verify: DFlash2 taps copy: ") + cudaGetErrorString(se); return false; }
        const int64_t le = le_ < 0 ? g_->n_layers : le_;
        for (int k = 0; k < dq::kTaps; ++k)
            if (owns_tap(dq::kTapLayers[k] + 1)) dq::sink_tag_rows(k, last_pos0_, n_keep);
    }
    if (!next_ && swift_early_ && !swift_early_->stage_context(last_pos0_,n_keep)) {
        err="Swift: early canonical context staging"; return false;
    }
    const Clock::time_point t0 = Clock::now();
    bool sync_after_next = false;
    h_commit_[0] = n_keep;
    h_commit_[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    if (last_t_ == 1 && !always_publish_ && one_token_self_commit()) {
        // a one-token window has advanced the state itself (record_window): no commit graph
    } else {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        // STRATA_COMMIT_TIMING=1 (measurement only): the commit graph's GPU time, from an event pair around it (read at the
        // next commit, when the pair has long completed); printed every 300 commits
        static struct CommitTiming {
            bool on = false, pending = false;
            cudaEvent_t b = nullptr, e = nullptr;
            double ms = 0;
            int64_t n = 0;
            CommitTiming() { const char* v = std::getenv("STRATA_COMMIT_TIMING"); on = v != nullptr && v[0] == '1'; }
        } ct;
        if (ct.on && ct.b == nullptr &&
            (cudaEventCreate(&ct.b) != cudaSuccess || cudaEventCreate(&ct.e) != cudaSuccess)) { ct.on = false; (void) cudaGetLastError(); }
        if (ct.on && ct.pending) {
            float ms = 0;
            if (cudaEventSynchronize(ct.e) == cudaSuccess && cudaEventElapsedTime(&ms, ct.b, ct.e) == cudaSuccess) { ct.ms += ms; ++ct.n; }
            ct.pending = false;
            if (ct.n > 0 && ct.n % 300 == 0)
                std::fprintf(stderr, "strata verify: commit graph %.3f ms GPU on average over %lld commits\n", ct.ms / (double) ct.n,
                             (long long) ct.n);
        }
        if (ct.on) cudaEventRecord(ct.b, cs_);
        const cudaError_t le = cudaGraphLaunch(commit_exec_, cs_);
        if (ct.on) { cudaEventRecord(ct.e, cs_); ct.pending = true; }
        if (le != cudaSuccess) { err = std::string("verify: commit launch: ") + cudaGetErrorString(le); return false; }
        if (defer_this) primary_commit_live_ = true;   // remains live even if recording its event fails
        // set_commit_async: no wait here - the next window runs on the same stream after it, and the drafter (its own
        // stream) reads only this window's final rows and its own K/V. h_commit_ is next written after the next window's
        // results are read, i.e. after this graph has run.  Everything else waits on commit_done_ (wait_commit).
        // STRATA_COMMIT_PARALLEL=1 (opt-in): an earlier stage's commit graph is waited for after the later stages' have been
        // launched (the same graphs and streams; only the host's waiting order changes), so the four cards commit at once
        static const bool commit_parallel = [] { const char* v = std::getenv("STRATA_COMMIT_PARALLEL"); return v != nullptr && v[0] == '1'; }();
        if (!defer_this && (!g_commit_async || next_ != nullptr) && commit_parallel && next_ != nullptr) {
            sync_after_next = true;
        } else if (!defer_this && (!g_commit_async || next_ != nullptr)) {
            const cudaError_t se = cudaStreamSynchronize(cs_);
            if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
        } else {
            const cudaError_t re = cudaEventRecord(commit_done_, cs_);
            if (re != cudaSuccess) {
                err = std::string("verify: commit event: ") + cudaGetErrorString(re);
                // A successful launch already owns the mapped parameters and saved window buffers. If its
                // event could not be recorded, drain the stream directly; retain the original event error.
                if (defer_this && cudaStreamSynchronize(cs_) == cudaSuccess) primary_commit_live_ = false;
                return false;
            }
            (void) cudaStreamQuery(cs_);
            commit_pending_ = true;
            if (defer_this) {
                static const bool trace = gfx906_opt_in("STRATA_PRIMARY_COMMIT_TRACE");
                if (trace) std::fprintf(stderr, "strata primary commit: queued device %d keep %d\n", device_, n_keep);
            }
        }
    }
    if (ple_stage())   // stages that share one session must advance it once
        for (int t = 0; t < n_keep; ++t) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[t];
        }
    ms_commit += ms_since(t0);
    const bool next_ok = next_ == nullptr || next_->commit(n_keep, err);
    if (sync_after_next) {
        // A later-stage failure does not release this stage's queued graph or
        // mapped parameters. Drain every launched ancestor before returning,
        // including a prompt failure that the caller may handle as STOP.
        const OnDevice again(device_);
        const cudaError_t se = cudaStreamSynchronize(cs_);
        if (se != cudaSuccess) {
            if (next_ok) err = std::string("verify: commit: ") + cudaGetErrorString(se);
            return false;
        }
    }
    if (!next_ok) return false;
    // Even if legacy global async mode was enabled elsewhere, the drafter's stage must be complete.
    // No early input, mirrored KV or output mailbox is reused by the
    // canonical commit. Finish before publishing any committed rows or
    // feeding the next draft. All earlier exits take the TargetRound failure path.
    if (lb_ == 0 && swift_early_ && !swift_early_->join_commit()) {
        err="Swift early: commit join failed";
        return false;
    }
    round.complete = !defer_this || next_->wait_commit(err);
    return round.complete;
}

bool Verifier::wait_commit(std::string& err) {
    TargetRound round{lb_ == 0 && top_chain_ ? this : nullptr};
    if (primary_commit_live_) {
        const OnDevice on_device(device_);
        const cudaError_t se = commit_pending_ ? cudaEventSynchronize(commit_done_) : cudaStreamSynchronize(cs_);
        bool ok = se == cudaSuccess;
        if (ok || (commit_pending_ && cudaStreamSynchronize(cs_) == cudaSuccess)) {
            commit_pending_ = false;
            primary_commit_live_ = false;
        }
        if (!ok) err = std::string("verify: primary commit: ") + cudaGetErrorString(se);
        // A primary failure must not skip draining the other stage. Preserve the first failure.
        std::string next_err;
        const bool next_ok = next_ == nullptr || next_->wait_commit(next_err);
        if (ok && !next_ok) err = next_err;
        round.complete = ok && next_ok;
        return round.complete;
    }
    if (commit_pending_) {
        const OnDevice on_device(device_);
        commit_pending_ = false;
        const cudaError_t se = cudaEventSynchronize(commit_done_);
        if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
    }
    round.complete = next_ == nullptr || next_->wait_commit(err);
    return round.complete;
}

// ================================ BATCH WINDOWS (see init_slots) ================================

bool Verifier::init_slots(const std::vector<SessionState*>& slots, std::string& err) {
    const OnDevice on_device(device_);
    if (Qwen4EpHelper::requested() || Qwen4EpWindow::requested()) { err = "verify: Qwen4 EP does not support batch slots"; return false; }
    if (g_ == nullptr || ss_ == nullptr) { err = "verify: init_slots before init"; return false; }
    if (slots.empty()) {
        err = "verify: init_slots needs at least one session";
        return false;
    }
    for (SessionState* x : slots) {
        if (x == nullptr || x->layer_lo != ss_->layer_lo || x->layer_hi != ss_->layer_hi ||
            x->max_cells != ss_->max_cells || x->gdn_ord0 != ss_->gdn_ord0 || x->qsa_ord0 != ss_->qsa_ord0) {
            err = "verify: a slot's session is not carved like the stage's own (layer range, context)";
            return false;
        }
    }
    const strata::kernels::QsaShapes s = shapes_of(*g_);
    const int64_t S = (int64_t) slots.size(), CB = 2 + max_t_;
    const int64_t TS = (s.idx_block - 1) * g_->idx_key_dim, nQ = g_->n_qsa_layers();
    void* d = nullptr;
    if (!mapped((size_t) (S * CB * 4 + 16), (void**) &h_commitb_, (void**) &m_commitb_)) {
        err = "verify: the batch commit staging failed";
        return false;
    }
    const uint64_t a = ((uint64_t) S * CB * 4 + 255) & ~255ull;
    if (cudaMalloc(&d, a + (uint64_t) S * std::max<int64_t>(nQ, 1) * TS * 4) != cudaSuccess) {
        err = "verify: the batch buffers do not fit";
        return false;
    }
    arena_b_ = d;
    commitb_ = (int32_t*) d;
    tail_snap_b_ = (float*) ((uint8_t*) d + a);
    slots_ = slots;
    slot_sp_.assign(slots.size(), sampling_);   // greedy until set_slot_sampling
    std::fprintf(stderr, "strata verify: batch windows of up to %lld sequences (layers [%lld, %lld))%s\n", (long long) S,
                 (long long) lb_, (long long) le_, g_batch_self_commit ? ", one-row windows keep their rows" : "");
    return true;
}

bool Verifier::capture_batch(const int* rows, int S, int hbase, std::string& err) {
    cudaGraphExec_t& ex = exec_bm_[bkey(rows, S, hbase)];
    if (ex != nullptr) return true;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin batch capture failed";
        return false;
    }
    batch_rec_ = true;
    row_base_ = hbase;
    for (int t = 0; t < S; ++t) brow_[t] = rows[t];
    std::string rerr;
    const bool ok = record_window(S, cs_, rerr);
    batch_rec_ = false;
    row_base_ = 0;
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok || ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = !ok ? rerr : std::string("verify: end batch capture: ") + cudaGetErrorString(ce);
        return false;
    }
    const bool made = instantiate_evicting(ex, graph, bkey(rows, S, hbase), "verify: batch instantiate: ", err);
    cudaGraphDestroy(graph);
    if (!made) return false;
    cudaGraphUpload(ex, cs_);
    cudaStreamSynchronize(cs_);
    std::string list;
    for (int t = 0; t < S; ++t) list += (t ? "," : "") + std::to_string(rows[t]);
    std::fprintf(stderr, "strata verify: captured the batch window over slots %s\n", list.c_str());
    return true;
}

bool Verifier::capture_commit_batch(const int* rows, int S, int hbase, std::string& err) {
    if (batch_self_commits(rows, S)) return true;   // the window keeps its rows: no commit graph
    cudaGraphExec_t& cex = commit_bm_[bkey(rows, S, hbase)];
    if (cex != nullptr) return true;
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ZV = g.ssm_value_dim, ID = g.idx_key_dim, MT = max_t_;
    const int64_t CB = 2 + MT, nQ = g.n_qsa_layers();
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin batch commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        for (int t = 0; t < S; ++t)
            if (t == 0 || rows[t] != rows[t - 1])
                copy_i32_from_mapped(commitb_ + (size_t) rows[t] * CB, m_commitb_ + (size_t) rows[t] * CB, CB, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        for (int64_t l = lb_; l < le_ && ok; ++l) {
            const LayerView v(*wt_, l);
            if (!is_qsa_layer(g, l)) {
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                // STRATA_BATCH_GDN_GROUPS=1: one-row groups (no --batch-mtp proposals) commit their recurrence
                // in one launch for all slots; the conv commits stay per slot
                static const bool gdn_groups_on = [] {
                    const char* v = std::getenv("STRATA_BATCH_GDN_GROUPS");
                    return v != nullptr && std::atoi(v) != 0;
                }();
                bool one_row = S <= 8;
                for (int t = 1; one_row && t < S; ++t) one_row = rows[t] != rows[t - 1];
                strata::kernels::GdnGroups gg;
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    SessionState& sx = *slots_[(size_t) rows[first]];
                    const int32_t* keep = commitb_ + (size_t) rows[first] * CB;
                    float* state = sx.gdn_state + (size_t) (gdn_index - sx.gdn_ord0) * gdn_floats;
                    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                    gdn_conv_commit(conv, qkv_L_ + (size_t) (gdn_index - gdn_history_ord0_) * MT * C + (size_t) first * C,
                                    (int) C, keep, cs_);
                    if (gdn_groups_on && one_row) {
                        gg.state[gg.n] = state;
                        gg.keep[gg.n] = keep;
                        gg.first[gg.n] = first;
                        gg.ntok[gg.n] = 1;
                        ++gg.n;
                        continue;
                    }
                    gdn_step_norm_multi(state, h_L_ + (size_t) (gdn_index - gdn_history_ord0_) * MT * C + (size_t) first * C, (int) C,
                                        gate_L_ + (size_t) (gdn_index - gdn_history_ord0_) * MT * HV + (size_t) first * HV,
                                        beta_L_ + (size_t) (gdn_index - gdn_history_ord0_) * MT * HV + (size_t) first * HV,
                                        z_ + (size_t) first * ZV, (const float*) wnm->data, EPS,
                                        y_dummy_ + (size_t) first * ZV, (int) g.ssm_k_heads,
                                        (int) HV, t - first, keep, cs_,
                                        t - first > 1 ? t - first : 0);   // a 1-row group keeps the 0.1.39 kernel
                }
                if (gg.n > 0)
                    gdn_step_norm_groups(gg, h_L_ + (size_t) (gdn_index - gdn_history_ord0_) * MT * C, (int) C,
                                         gate_L_ + (size_t) (gdn_index - gdn_history_ord0_) * MT * HV, beta_L_ + (size_t) (gdn_index - gdn_history_ord0_) * MT * HV,
                                         z_, (const float*) wnm->data, EPS, y_dummy_, (int) g.ssm_k_heads, (int) HV, true,
                                         cs_);
                ++gdn_index;
            } else {
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    const QsaState& st = slots_[(size_t) rows[first]]->qsa_states[qsa_index];
                    copy_from_mapped(st.idx_tail, tail_snap_b_ + ((size_t) rows[first] * nQ + qsa_index) * TS,
                                     TS, cs_);
                    const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                    for (int u = first; u < t; ++u)
                        native_qsa_indexer_append(idx_raw_L_ + (size_t) (qsa_index * MT + u) * ID,
                                                  commitb_ + (size_t) rows[first] * CB + 2 + (u - first),
                                                  0, (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                  rope_scaling(), cs_);
                }
                ++qsa_index;
            }
        }
        if (ok && ss_->ple.ready() && ple_stage())
            for (int t = 0; t < S;) {
                const int first = t;
                while (t < S && rows[t] == rows[first]) ++t;
                copy_indexed(slots_[(size_t) rows[first]]->ple_hist, hist_snap_ + (size_t) first * HS,
                             HS, commitb_ + (size_t) rows[first] * CB + 1, HS, cs_);
            }
    } catch (const std::exception& e) {
        err = std::string("verify batch commit: ") + e.what();
        ok = false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("verify: batch commit capture: ") + cudaGetErrorString(ce);
        return false;
    }
    const bool made = instantiate_evicting(cex, graph, bkey(rows, S, hbase), "verify: batch commit instantiate: ", err);
    cudaGraphDestroy(graph);
    return made;
}

bool Verifier::evict_batch_graph(const std::vector<int>& keep, bool& evicted, std::string& err) {
    evicted = false;
    auto old = exec_bm_.end();
    uint64_t oldest = UINT64_MAX;
    for (auto it = exec_bm_.begin(); it != exec_bm_.end(); ++it) {
        if (it->first == keep) continue;
        const auto u = bm_used_.find(it->first);
        const uint64_t t = u == bm_used_.end() ? 0 : u->second;
        if (t < oldest) { oldest = t; old = it; }
    }
    if (old == exec_bm_.end()) return true;
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = "verify: synchronizing before batch graph eviction failed";
        return false;
    }
    const auto old_key = old->first;
    if (old->second) cudaGraphExecDestroy(old->second);
    exec_bm_.erase(old);
    bm_used_.erase(old_key);
    auto commit_old = commit_bm_.find(old_key);
    if (commit_old != commit_bm_.end()) {
        if (commit_old->second) cudaGraphExecDestroy(commit_old->second);
        commit_bm_.erase(commit_old);
    }
    evicted = true;
    return true;
}

bool Verifier::instantiate_evicting(cudaGraphExec_t& ex, cudaGraph_t graph, const std::vector<int>& key,
                                   const char* what, std::string& err) {
    // #997: every layout of active slots keeps its own graph pair (20-30 MiB each on an L40S), and with an expert cache
    // sized to the reserve the next window graph - a batch layout or a one-request window captured on first use - can
    // find no VRAM left: free the least recently used layouts until it fits (they are captured again when needed)
    cudaError_t ie = cudaGraphInstantiate(&ex, graph, 0);
    int freed = 0;
    for (bool evicted = true; ie == cudaErrorMemoryAllocation && evicted;) {
        (void) cudaGetLastError();
        if (!evict_batch_graph(key, evicted, err)) return false;
        if (evicted) {
            ++freed;
            ie = cudaGraphInstantiate(&ex, graph, 0);
        }
    }
    if (freed > 0)
        std::fprintf(stderr, "strata verify: no VRAM for a new window graph: freed the graphs of %d older batch slot "
                             "layouts, %zu kept (a larger --vram-reserve-mib keeps more)\n", freed, exec_bm_.size());
    if (ie != cudaSuccess) {
        err = std::string(what) + cudaGetErrorString(ie);
        return false;
    }
    return true;
}

bool Verifier::stage_batch(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos,
                           std::string& err) {
    using namespace strata::kernels;
    // the row layout: a slot may own a contiguous group of rows (--batch-mtp), also across the stages of a layer split,
    // whose hand-off buffers hold kVerifyMaxT rows, or set_handoff_rows' (a stage that hands rows on or takes them)
    if (const char* why = batch_rows_error(rows, S, pos, (int) slots_.size(), max_t_, hbase,
                                           next_ != nullptr || lb_ > 0, handoff_rows_ > 0 ? handoff_rows_ : kVerifyMaxT)) {
        err = why;
        return false;
    }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    for (int t = 0; t < S; ++t)
        if (pos[t] < 0 || pos[t] + 1 > slots_[(size_t) rows[t]]->max_cells) {
            err = "verify: slot " + std::to_string(rows[t]) + " runs past its context";
            return false;
        }
    refresh_ar();
    // --batch-mtp only (limit 0 = 0.1.39: no eviction): slot rotation creates new layouts; bound the captured graph
    // pairs, evicting the least recently used layout.  Without a limit the same eviction frees VRAM for a capture.
    const auto key = bkey(rows, S, hbase);
    bool evicted = false;
    if (batch_graph_limit_ > 0 && exec_bm_.find(key) == exec_bm_.end() && exec_bm_.size() >= batch_graph_limit_ &&
        !evict_batch_graph(key, evicted, err))
        return false;
    bm_used_[key] = ++bm_tick_;
    if (!capture_batch(rows, S, hbase, err) || !capture_commit_batch(rows, S, hbase, err)) return false;
    const Clock::time_point t0 = Clock::now();
    const QsaShapes s = shapes_of(g);
    for (int t = 0; t < S; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos[t], s);
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = (int32_t) pos[t];
        int32_t* pk = h_pos_ + (size_t) max_t_ * g.n_head;
        int32_t* pi = pk + (size_t) max_t_ * g.n_head_kv;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = (int32_t) pos[t];
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = (int32_t) pos[t];
    }
    if (ss_->ple.ready() && ple_stage()) {
        uint32_t ple_rows[kVerifyMaxT * PLE_N_HEADS];   // (not `rows`: that is the slots of the window's rows)
        for (int t = 0; t < S; ++t) {
            const SessionState& sx = *slots_[(size_t) rows[t]];
            int32_t prev[2] = {sx.ple_prev[0], sx.ple_prev[1]};
            if (t > 0 && rows[t] == rows[t - 1]) {
                prev[0] = t > 1 && rows[t - 2] == rows[t] ? tokens[t - 2] : sx.ple_prev[1];
                prev[1] = tokens[t - 1];
            }
            ngram_rows(&tokens[t], prev, 1, ss_->ple.consts, ple_rows + t * PLE_N_HEADS);
        }
        if (!ss_->ple.table->gather_batch(ple_rows, (size_t) S, h_ple_, err)) return false;
    }
    // Each slot owns a contiguous group. The default commit keeps all its rows; speculative
    // decoding may change the prefix length after comparing the draft with these picks.
    const int64_t CB = 2 + max_t_;
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && rows[t] == rows[first]) ++t;
        int32_t* c = h_commitb_ + (size_t) rows[first] * CB;
        c[0] = t - first;
        c[1] = t - first - 1;
        for (int64_t j = 0; j < max_t_; ++j)
            c[2 + j] = j < t - first ? (int32_t) pos[first + j] : -1;
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = S;
    for (int t = 0; t < S; ++t) last_rows_[t] = rows[t];
    row_base_ = hbase;   // the graphs' key (and nothing else) reads it until the next stage_batch
    last_batch_ = true;
    for (int t = 0; t < S; ++t) { last_tokens_[t] = tokens[t]; last_pos_b_[t] = pos[t]; }
    ms_host += ms_since(t0);
    return true;
}

bool Verifier::run_slots(int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user, int32_t* out,
                         std::string& err) {
    int rows[8] = {};
    for (int t = 0; t < S && t < 8; ++t) rows[t] = t;
    return run_slot_rows(rows, S, tokens, pos, pool, user, out, err);
}

bool Verifier::run_slot_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool,
                             void* user, int32_t* out, std::string& err) {
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    if (!stage_batch(rows, S, 0, tokens, pos, err)) return false;
    const cudaError_t le = cudaGraphLaunch(exec_bm_[bkey(rows, S, 0)], cs_);
    if (le != cudaSuccess) { err = std::string("verify: batch launch: ") + cudaGetErrorString(le); return false; }
    (void) cudaStreamQuery(cs_);
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int64_t steps = le_ - lb_;
    // #646: a stage whose every expert is resident plans on the device and raises no host doorbells, so the
    // per-layer spin below has nothing to wait for: without the PLE flag the graph finishes with the ring silent
    // ("verify batch: layer K never rang (graph finished)" - K is that stage's first layer), and with it the graph
    // sits on the PLE wait until the 20 s timeout.  As run() does: raise the PLE flag the graph's first wait reads,
    // let the graph run to the end, and skip the host's per-layer service (there is nothing to serve).
    // #646 + #871: the skip is per-window (ar_on), not per-process (all_resident_): a stage that was 100%
    // resident at init takes the doorbell graph while a prompt loan/shrink/swap is in flight (ar_off_), and that
    // graph waits on host doorbells the skipped service never raises (GPU at 100%, host in the sync below).
    if (ar_on()) {
        if (ss_->ple.ready() && ple_stage()) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            _mm_sfence();
            *flag = 1;
        }
        const cudaError_t se = cudaStreamSynchronize(cs_);
        if (se != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(se); return false; }
        cudaStreamSynchronize(copy_);
        if (prof_on_) collect_profile();
        ++windows;
        if (le_ < g.n_layers) return next_ == nullptr || next_->run_slot_rows(rows, S, tokens, pos, pool, next_user_, out, err);
        if (!sample_rows(S, err)) return false;
        for (int t = 0; t < S; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
        note_nonfinite(S, last_pos_b_);
        progress_at("decode");
        progress_beat();
        return true;
    }
    for (int64_t k = 0; k < steps; ++k) {
        const int64_t l = lb_ + k;
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify batch: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            _mm_pause();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
                const cudaError_t q = cudaStreamQuery(cs_);
                if (q != cudaErrorNotReady && *seq < want) {
                    err = "verify batch: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return false;
                }
            }
            if (now - a > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return false;
            }
        }
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot(0);
        progress_at("verify batch: the CPU experts of layer", l);
        // The recorded graph consumes the helper mask and weighted sum just as
        // the solo graph does. Reset both and supply this layer's routing weights.
        if (remote_opt_) remote_opt_->begin(h_w_, 0, S);
        if (pool != nullptr) pool(user, h_x_, h_ids_, S, ss_->k, h_ymiss_, l);
        if (remote_opt_) remote_opt_->end();
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        *flag = want;
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
    }
    const cudaError_t se = cudaStreamSynchronize(cs_);
    if (se != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(se); return false; }
    cudaStreamSynchronize(copy_);
    if (prof_on_) collect_profile();
    ++windows;
    if (le_ < g.n_layers) return next_ == nullptr || next_->run_slot_rows(rows, S, tokens, pos, pool, next_user_, out, err);
    if (!sample_rows(S, err)) return false;
    for (int t = 0; t < S; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    note_nonfinite(S, last_pos_b_);
    progress_at("decode");
    progress_beat();
    return true;
}

bool Verifier::commit_slots(std::string& err) {
    std::vector<int> keep(slots_.size(), 0);
    for (int t = 0; t < last_t_; ++t) ++keep[(size_t) last_rows_[t]];
    return commit_slot_prefixes(keep.data(), err);
}

bool Verifier::commit_slot_prefixes(const int* keep, std::string& err) {
    const OnDevice on_device(device_);
    if (!last_batch_ || last_t_ < 1) { err = "verify: commit_slots without a batch window"; return false; }
    const int S = last_t_;
    const Clock::time_point t0 = Clock::now();
    const int64_t CB = 2 + max_t_;
    // One prefix per slot: rejected draft rows must not enter recurrent state.
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && last_rows_[t] == last_rows_[first]) ++t;
        const int n = keep[last_rows_[first]];
        if (n < 1 || n > t - first) {
            err = "verify: accepted prefix is outside its slot group";
            return false;
        }
        int32_t* c = h_commitb_ + (size_t) last_rows_[first] * CB;
        c[0] = n;
        c[1] = n - 1;
        for (int j = 0; j < max_t_; ++j)
            c[2 + j] = j < n ? (int32_t) last_pos_b_[first + j] : -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!batch_self_commits(last_rows_, S)) {   // (else the window has kept its rows)
        const cudaError_t le = cudaGraphLaunch(commit_bm_[bkey(last_rows_, S, row_base_)], cs_);
        if (le != cudaSuccess) { err = std::string("verify: batch commit launch: ") + cudaGetErrorString(le); return false; }
        const cudaError_t se = cudaStreamSynchronize(cs_);
        if (se != cudaSuccess) { err = std::string("verify: batch commit: ") + cudaGetErrorString(se); return false; }
    }
    if (ple_stage())
        for (int t = 0; t < S;) {
            const int first = t;
            while (t < S && last_rows_[t] == last_rows_[first]) ++t;
            SessionState& sx = *slots_[(size_t) last_rows_[first]];
            for (int u = first; u < first + keep[last_rows_[first]]; ++u) {
                sx.ple_prev[0] = sx.ple_prev[1];
                sx.ple_prev[1] = last_tokens_[u];
            }
        }
    ms_commit += ms_since(t0);
    return next_ == nullptr || next_->commit_slot_prefixes(keep, err);
}

bool Verifier::sample_rows(int S, std::string& err) {
    bool any = false;
    for (int t = 0; t < S; ++t) {
        strata::kernels::SamplerParams sp = slot_sp_[(size_t) last_rows_[t]];
        if (sp.greedy || sp.temperature <= 0.0f) continue;
        sp.counter = (uint64_t) last_pos_b_[t];   // Philox(seed, position): the solo window's draw for this position
        sp.penalty_last_n = 0;
        strata::kernels::sample_tokens(head_logits_ + (size_t) t * (size_t) n_vocab_, 1, (int) n_vocab_, nullptr, 0, sp,
                                       m_out_ + t, cs_);
        any = true;
    }
    if (any && cudaStreamSynchronize(cs_) != cudaSuccess) { err = "verify batch: the row sampling failed"; return false; }
    return true;
}

bool Verifier::batch_launch(int base, int S, const int32_t* tokens, const int64_t* pos, std::string& err) {
    const OnDevice on_device(device_);
    if (b_running_) { err = "verify: batch_launch while this stage is busy"; return false; }
    int rows[8] = {};
    for (int t = 0; t < S && t < 8; ++t) rows[t] = base + t;
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    if (!stage_batch(rows, S, base, tokens, pos, err)) return false;
    cudaError_t le = cudaGraphLaunch(exec_bm_[bkey(rows, S, base)], cs_);
    if (le == cudaSuccess && !batch_self_commits(rows, S))   // (else the window has kept its rows itself)
        le = cudaGraphLaunch(commit_bm_[bkey(rows, S, base)], cs_);   // right behind it: every row is kept
    if (le != cudaSuccess) { err = std::string("verify: batch launch: ") + cudaGetErrorString(le); return false; }
    (void) cudaStreamQuery(cs_);
    if (ple_stage())   // the host's side of the commit (the hash's last two tokens)
        for (int t = 0; t < S; ++t) {
            SessionState& sx = *slots_[(size_t) rows[t]];
            sx.ple_prev[0] = sx.ple_prev[1];
            sx.ple_prev[1] = tokens[t];
        }
    b_k_ = 0;
    b_steps_ = le_ - lb_;
    ring_now();
    b_running_.store(true, std::memory_order_release);   // last: an external server reads the rest after it
    return true;
}

int Verifier::batch_serve(PoolMultiFn pool, void* user) {
    if (!b_running_.load(std::memory_order_acquire)) return 1;
    volatile uint32_t* const seq = h_seq_;
    // #646: an all-resident stage's graph raises no host doorbells (see run_slot_rows): nothing to serve per layer,
    // except the PLE flag, which the graph's first wait reads and only the host can raise (the same raise
    // run_slot_rows makes).  Per-window (ar_on): with a loan in flight the doorbell graph needs the per-layer service.
    if (ar_on() && ss_->ple.ready() && ple_stage()) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        *h_flag_ = 1;
    }
    for (;;) {
        // the window's row count is read after the served-layer count: with external serving the window this call
        // began on can have finished and the next one been launched meanwhile, and batch_launch writes its rows
        // (stage_batch) before it resets b_k_, so a count that is the new window's comes with the new rows
        const int64_t k = b_k_.load(std::memory_order_acquire);
        if (ar_on() || k >= b_steps_) break;
        const uint32_t want = (uint32_t) (k + 1);
        if (*seq < want) return 0;
        const int S = last_t_;
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot(0);
        if (remote_opt_) remote_opt_->begin(h_w_, 0, S);
        if (pool != nullptr) pool(user, h_x_, h_ids_, S, ss_->k, h_ymiss_, lb_ + k);
        if (remote_opt_) remote_opt_->end();
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        *(volatile uint32_t*) h_flag_ = want;
        ms_pool += ms_since(b);
        ring_now();
        b_k_.fetch_add(1, std::memory_order_release);
    }
    return 1;
}

int Verifier::batch_poll(PoolMultiFn pool, void* user, std::string& err) {
    if (!b_running_) return 1;
    // set_external_serve: another thread serves the doorbells (batch_serve) and this one only checks for a window that
    // will not finish, as below: its graph ended (or failed) with a layer still to ring, or no layer rang for 20 s.
    // The stream query can wait for the driver's lock while a read's call holds it; the doorbells go on meanwhile.
    // The served count is read before the query and the ring count after it: a layer served in between rang first.
    if (ext_serve_.load(std::memory_order_acquire) && !ar_on()) {
        const int64_t k = b_k_.load(std::memory_order_acquire);
        if (k < b_steps_) {
            const auto now = Clock::now();
            if (now - last_ring() <= std::chrono::milliseconds(2) || now - ext_checked_ < std::chrono::milliseconds(1))
                return 0;
            ext_checked_ = now;   // (at most one query a millisecond: pump calls this in a loop)
            const OnDevice on_device(device_);
            const cudaError_t q = cudaStreamQuery(cs_);
            if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < (uint32_t) (k + 1)) {
                err = "verify batch: layer " + std::to_string(lb_ + k) + " never rang (" +
                      (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                b_running_ = false;
                return -1;
            }
            if (now - last_ring() > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(lb_ + k) +
                      released_note(release_gpu_waits(5000));
                b_running_ = false;
                return -1;
            }
            return 0;
        }
    }
    const OnDevice on_device(device_);
    const int S = last_t_;
    // the layers that have rung so far (batch_serve); with one still to ring: did the graph finish without it, or
    // has it waited too long?
    if (!batch_serve(pool, user)) {
        const auto now = Clock::now();
        if (now - last_ring() > std::chrono::milliseconds(2)) {
            const cudaError_t q = cudaStreamQuery(cs_);
            if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < (uint32_t) (b_k_ + 1)) {
                err = "verify batch: layer " + std::to_string(lb_ + b_k_) + " never rang (" +
                      (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                b_running_ = false;
                return -1;
            }
            if (now - last_ring() > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(lb_ + b_k_) +
                      released_note(release_gpu_waits(5000));
                b_running_ = false;
                return -1;
            }
        }
        return 0;
    }
    const cudaError_t q = cudaStreamQuery(cs_);
    if (q == cudaErrorNotReady) return 0;
    if (q != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(q); b_running_ = false; return -1; }
    const cudaError_t qc = cudaStreamQuery(copy_);   // no host function of this window may raise flag B in the next
    if (qc == cudaErrorNotReady) return 0;
    if (prof_on_) collect_profile();
    if (last_stage()) {
        if (!sample_rows(S, err)) { b_running_ = false; return -1; }
        for (int t = 0; t < S; ++t) b_out_[t] = ((volatile int32_t*) h_out_)[t];
        note_nonfinite(S, last_pos_b_);
    }
    ++windows;
    b_running_ = false;
    progress_beat();
    return 1;
}

// #879: STRATA_NAN_GUARD=0 turns the guard off (no kernel is recorded; the graphs are captured once, so it is read once)
bool Verifier::nan_guard_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NAN_GUARD");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

namespace {
// STRATA_NAN_INJECT=<n>[,<n>...] (debug): the windows (counted from 1 over the process) the guard reports as non-finite
const std::vector<long long>& nan_inject_list() {
    static const std::vector<long long> list = [] {
        std::vector<long long> v;
        if (const char* e = std::getenv("STRATA_NAN_INJECT"))
            for (const char* q = e; *q != 0;) {
                char* end = nullptr;
                const long long n = std::strtoll(q, &end, 10);
                if (end == q) break;
                if (n > 0) v.push_back(n);
                q = *end == ',' ? end + 1 : end;
            }
        return v;
    }();
    return list;
}
std::atomic<long long> g_nf_windows{0};
}  // namespace

void Verifier::note_nonfinite(int T, const int64_t* pos_b) {
    nf_row_ = -1;
    nf_pos_ = -1;
    nf_mask_ = 0;
    if (!nan_guard_on() || h_nf_ == nullptr || !last_stage()) return;   // (a stage without the head checks nothing)
    const volatile uint32_t* f = h_nf_;
    for (int t = 0; t < T && t < strata::kernels::kVerifyMaxT; ++t)
        for (int b = 0; b < strata::kernels::kNonfiniteBlocks; ++b)
            if (f[t * strata::kernels::kNonfiniteBlocks + b] != 0) { nf_mask_ |= 1u << t; break; }
    const std::vector<long long>& inject = nan_inject_list();
    if (!inject.empty()) {
        const long long k = g_nf_windows.fetch_add(1) + 1;
        if (nf_mask_ == 0 && std::find(inject.begin(), inject.end(), k) != inject.end()) {
            nf_mask_ = 1u;
            std::fprintf(stderr, "strata verify: STRATA_NAN_INJECT: window %lld reported as non-finite\n", k);
        }
    }
    for (int t = 0; t < T && nf_row_ < 0; ++t)
        if ((nf_mask_ >> t) & 1u) nf_row_ = t;
    if (nf_row_ >= 0) nf_pos_ = pos_b != nullptr ? pos_b[nf_row_] : last_pos0_ + nf_row_;
}

bool Verifier::copy_logits(int t, float* host) const {
    if (next_ != nullptr) return next_->copy_logits(t, host);   // a layer split: the head is on the last stage
    if (head_logits_ == nullptr || host == nullptr || t < 0 || n_vocab_ <= 0) return false;
    return cudaMemcpy(host, head_logits_ + (size_t) t * (size_t) n_vocab_, (size_t) n_vocab_ * sizeof(float),
                      cudaMemcpyDeviceToHost) == cudaSuccess;
}

// ================================ PIPELINED WINDOWS (see verify.hpp) ================================
//
// The window is run()'s, step for step: the same graph, the same staging, the same per-layer service (the PLE rows
// gathered while layer 0 is served, the zero-doorbell graph's one flag), the same commit graph.  Only the waits are
// split up: the host polls instead of spinning, so it can serve the other stage's window in between.

namespace {
double now_ms() { return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count(); }
}  // namespace

void Verifier::diag_pipelined(std::FILE* f, const char* name) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    auto ev = [](cudaEvent_t e) {
        if (e == nullptr) return "none";
        const cudaError_t q = cudaEventQuery(e);
        return q == cudaSuccess ? "done" : q == cudaErrorNotReady ? "PENDING" : "error";
    };
    std::fprintf(f, "  %s: %s T=%d pos %lld served %lld/%lld; GPU rang %u, flags served %u A %u B %u; window event %s, "
                    "commit event %s (commit launched %d)\n", name, fl_active_ ? "IN FLIGHT" : "idle", last_t_,
                 (long long) last_pos0_, (long long) fl_k_, (long long) fl_total_, rd(h_seq_), rd(h_flag_), rd(h_flagA_),
                 rd(h_flagB_), ev(ev_done_), ev(ev_commit_), (int) commit_live_);
}

bool Verifier::capture_all(std::string& err) {
    const OnDevice on_device(device_);

    if (g_ == nullptr) { err = "verify: capture_all before init"; return false; }
    if (remote_opt_ != nullptr) { err = "verify: pipelined windows do not serve --remote-expert-opt"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    for (int T = 1; T <= max_t_; ++T)
        if (!capture(T, err)) return false;
    return prepare_pipeline_common(err);
}

bool Verifier::capture_shapes(uint32_t shape_mask, std::string& err) {
    const OnDevice on_device(device_);
    if (g_ == nullptr) { err = "verify: capture_all before init"; return false; }
    if (remote_opt_ != nullptr) { err = "verify: pipelined windows do not serve --remote-expert-opt"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    if (!pipeline_shapes_supported()) {
        err = "verify: shape preparation does not support the all-resident/alternate graph variant"; return false;
    }
    // Validate BEFORE shifting or indexing; bit zero and bits above max_t are invalid.
    if (max_t_ < 1 || max_t_ > strata::kernels::kVerifyMaxT || max_t_ > 8) {
        err = "verify: shape preparation window bound out of range"; return false;
    }
    const uint32_t valid = (uint32_t(1) << (max_t_ + 1)) - 2u;
    if (shape_mask == 0 || (shape_mask & ~valid) != 0) {
        err = "verify: shape preparation mask out of range"; return false;
    }
    if (!pipeline_capture_ready(err)) return false;
    for (int T = 1; T <= max_t_; ++T)
        if ((shape_mask & (uint32_t(1) << T)) != 0 && !capture(T, err)) return false;
    // These resources are created together by the original common tail. No live
    // staging fields are reset on later idle calls, including after serial reuse.
    if (commit_exec_ != nullptr && ev_done_ != nullptr && ev_commit_ != nullptr && !pl_ple_rows_.empty()) return true;
    return prepare_pipeline_common(err);
}

bool Verifier::pipeline_capture_ready(std::string& err) const {
    const OnDevice on_device(device_);
    if (fl_active_) { err = "verify: shape preparation with a window in flight"; return false; }
    // commit_live_ remains set after a drained pipeline commit. Query completion;
    // never clear/reuse its live fields or synchronize outstanding work to hide it.
    if (commit_live_) {
        const cudaError_t q = ev_commit_ == nullptr ? cudaErrorNotReady : cudaEventQuery(ev_commit_);
        if (q != cudaSuccess) { err = "verify: shape preparation before commit completed"; return false; }
    }
    return true;
}

bool Verifier::prepare_pipeline_common(std::string& err) {
    if (!capture_commit(err)) return false;
    if ((ev_done_ == nullptr && cudaEventCreateWithFlags(&ev_done_, cudaEventDisableTiming) != cudaSuccess) ||
        (ev_commit_ == nullptr && cudaEventCreateWithFlags(&ev_commit_, cudaEventDisableTiming) != cudaSuccess)) {
        err = "verify: event create failed";
        return false;
    }
    if (prof_on_ && prof_pin_ == nullptr &&
        cudaHostAlloc((void**) &prof_pin_, prof_h_.size() * 8, cudaHostAllocDefault) != cudaSuccess) {
        prof_pin_ = nullptr;   // the pipelined windows go unprofiled
        cudaGetLastError();
    }
    pl_ple_rows_.assign((size_t) strata::kernels::kVerifyMaxT * strata::kernels::PLE_N_HEADS, 0u);
    return true;
}

// The host staging of a pipelined window: run()'s (stage_inputs), and its PLE rows from `ple_prev` with their pages
// prefetched (they are gathered into the mapped rows when layer 0 is served, as run() does).
void Verifier::pl_stage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2]) {
    using namespace strata::kernels;
    stage_inputs(T, tokens, pos0);
    staged_ = false;   // a later run() stages its own window
    SessionState& ss = *ss_;
    fl_ple_ = ss.ple.ready() && ple_stage();
    if (fl_ple_) {
        int32_t prev[2] = {ple_prev[0], ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, pl_ple_rows_.data() + t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
            ss.ple.table->prefetch_rows(pl_ple_rows_.data() + t * PLE_N_HEADS);
        }
    }
    pl_prev_[0] = ple_prev[0];
    pl_prev_[1] = ple_prev[1];
}

bool Verifier::prestage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2], std::string& err) {
    if (fl_active_) { err = "verify: a window is in flight on this verifier"; return false; }
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    if (pl_ple_rows_.empty()) { err = "verify: pipelined window not prepared (capture_all)"; return false; }
    const Clock::time_point t0 = Clock::now();
    pl_stage(T, tokens, pos0, ple_prev);
    pl_prestaged_ = true;
    ms_host += ms_since(t0);
    return true;
}

bool Verifier::pl_launch(int T, const int32_t* tokens, int64_t pos0, std::string& err) {
    const OnDevice on_device(device_);
    if (direct512_layers_) { err = "verify: direct512 requires pipeline-windows 0"; return false; }
    if (Qwen4EpHelper::requested() || Qwen4EpWindow::requested()) { err = "verify: Qwen4 EP requires pipeline-windows 0"; return false; }
    if (fl_active_) { err = "verify: a window is already in flight on this verifier"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    if (exec_[T] == nullptr || commit_exec_ == nullptr || ev_done_ == nullptr || pl_ple_rows_.empty()) {
        err = "verify: pipelined window not prepared (capture_all)";
        return false;
    }
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    const Clock::time_point t0 = Clock::now();
    last_batch_ = false;
    bool staged = pl_prestaged_ && last_t_ == T && last_pos0_ == pos0;
    for (int t = 0; staged && t < T; ++t) staged = last_tokens_[t] == tokens[t];
    if (staged && ss.ple.ready() && ple_stage())
        staged = pl_prev_[0] == ss.ple_prev[0] && pl_prev_[1] == ss.ple_prev[1];
    pl_prestaged_ = false;
    if (!staged) pl_stage(T, tokens, pos0, ss.ple_prev);
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    fl_T_ = T;
    fl_k_ = 0;
    fl_total_ = (le_ - lb_) * G;
    fl_prof_ = prof_on_ && G == 1 && prof_pin_ != nullptr;
    if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);   // #649: this window's breadcrumbs only
    std::atomic_thread_fence(std::memory_order_seq_cst);
    trace_ev("WINDOW (pipelined)", -1, -1, pos0 * 16 + T);
    ms_host += ms_since(t0);
    const cudaError_t le = cudaGraphLaunch(exec_[T], cs_);
    trace_ev("LAUNCHED", -1, -1, (int64_t) le);
    if (le != cudaSuccess) { err = std::string("verify: launch: ") + cudaGetErrorString(le); return false; }
    hs_note_launch(T);
    if (fl_prof_) cudaMemcpyAsync(prof_pin_, prof_, prof_h_.size() * 8, cudaMemcpyDeviceToHost, cs_);
    if (cudaEventRecord(ev_done_, cs_) != cudaSuccess) { err = "verify: event record failed"; return false; }
    (void) cudaStreamQuery(cs_);   // WDDM: submit now
    fl_active_ = true;
    fl_since_ms_ = fl_flush_ms_ = fl_launch_ms_ = now_ms();
    return true;
}

int Verifier::service(PoolMultiFn pool, void* user, std::string& err) {
    if (hs_triggered_ != hs_launched_ && !hs_poll(err)) return -1;
    if (!fl_active_) return 1;
    if (fl_k_ >= fl_total_) return 1;
    // Nothing rang yet and neither the WDDM flush nor the timeout below is due: return before any CUDA call.  The
    // pipelined loop asks both stages' windows this millions of times a second while they wait on their doorbells,
    // and the device switch (OnDevice: cudaGetDevice and two cudaSetDevice) made that a few driver calls each time:
    // 919 million passes before the host stalled inside one of those cudaSetDevice calls with both stages waiting
    // on it (0.1.41, Windows, an RTX 3060 + RTX 5070 Ti split).  The same answer as the loop below gives.
    if (!ar_on() && *(volatile uint32_t*) h_seq_ < (uint32_t) (fl_k_ + 1)) {
        const double now = now_ms();
        if (now - fl_flush_ms_ <= 2.0 && now - fl_since_ms_ <= 20000.0) return 0;
    }
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int T = fl_T_;
    // the PLE rows into the mapped staging (layer 1's pre() copies them once flag 1 is up), as run() does at k == 0
    auto gather_ple = [&]() -> bool {
        if (!fl_ple_) return true;
        const Clock::time_point tp = Clock::now();
        if (!ss.ple.table->gather_batch(pl_ple_rows_.data(), (size_t) T, h_ple_, err)) return false;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        ms_host += ms_since(tp);
        return true;
    };
    if (ar_on()) {   // the zero-doorbell graph never rings: it waits only for flag 1 (stage 0's PLE rows).
        // Per-window: with a loan in flight (ar_off_) the doorbell graph needs the per-layer service below.
        if (!gather_ple()) return -1;
        *(volatile uint32_t*) h_flag_ = 1;
        fl_k_ = fl_total_;
        progress_tick();
        return 1;
    }
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    while (fl_k_ < fl_total_) {
        const int64_t l = lb_ + fl_k_ / G;
        const uint32_t want = (uint32_t) (fl_k_ + 1);
        if (*(volatile uint32_t*) h_seq_ < want) {
            const double now = now_ms();
            if (now - fl_flush_ms_ > 2.0) {   // flush WDDM and notice a dead graph, as run() does
                fl_flush_ms_ = now;
                const cudaError_t q = cudaEventQuery(ev_done_);
                if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < want) {
                    trace_ev("NEVER-RANG", fl_k_, l, (int64_t) q);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return -1;
                }
                (void) cudaStreamQuery(cs_);
            }
            if (now - fl_since_ms_ > 20000.0) {   // #267: no spin kernel may outlive the engine
                trace_ev("TIMEOUT", fl_k_, l, 0);
                err = "verify: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return -1;
            }
            return 0;
        }
        const Clock::time_point b = Clock::now();
        ms_wait += now_ms() - fl_since_ms_;
        const int grp = (int) (fl_k_ % G);
        cur_layer_ = want - 1;
        set_plan_slot(grp);
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window (pipelined): the CPU experts of layer", l);
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        if (g_trace) trace_ev(*(volatile uint32_t*) h_flagA_ == want ? "SERVED" : "SERVED-NO-PLAN-YET", fl_k_, l,
                              (int64_t) ms_since(b));
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        if (fl_k_ == 0 && !gather_ple()) return -1;
        *(volatile uint32_t*) h_flag_ = want;
        ++fl_k_;
        ms_pool += ms_since(b);
        fl_since_ms_ = fl_flush_ms_ = now_ms();
    }
    return 1;
}

bool Verifier::done(std::string& err) {
    if (hs_triggered_ != hs_launched_ && !hs_poll(err)) return false;
    if (!fl_active_ || fl_k_ < fl_total_) return false;
    const OnDevice on_device(device_);
    const cudaError_t q = cudaEventQuery(ev_done_);
    if (q == cudaErrorNotReady) {
        const double now = now_ms();
        if (now - fl_flush_ms_ > 2.0) { fl_flush_ms_ = now; (void) cudaStreamQuery(cs_); }
        if (now - fl_since_ms_ > 20000.0) {   // every layer served, and the graph still runs: #267 as above
            err = "verify: the window never finished" + released_note(release_gpu_waits(5000));
        }
        return false;
    }
    if (q != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(q); return false; }
    if (copy_used_) {   // no host function of this window may raise flag B in the next one
        if (cudaStreamQuery(copy_) == cudaErrorNotReady) return false;
        copy_used_ = false;
    }
    return true;
}

bool Verifier::pl_finish(int32_t* out, std::string& err) {
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    fl_active_ = false;
    if (fl_prof_) accumulate_profile(prof_pin_);
    if (!moe_capture_.finish(fl_T_, last_pos0_, last_tokens_, head_sampling_, ar_on(), cs_, err)) return false;
    ++windows;
    trace_ev("DONE (pipelined)", -1, -1, (int64_t) (now_ms() - fl_launch_ms_));
    if (le_ < g.n_layers) return true;   // an earlier stage: the hand-off is written
    const int T = fl_T_;
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    if (head_sampling_ && (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr)) {   // run()'s host-side sampling, Philox(seed, pos0 + t)
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) last_pos0_;
        sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = "verify: the head sampling failed";
            return false;
        }
    }
    if (hs_failed(err)) return false;
    if (out != nullptr)
        for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    note_nonfinite(T, nullptr);
    progress_beat();
    return true;
}

bool Verifier::pl_commit_async(int n_keep, std::string& err) {
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    if (commit_exec_ == nullptr || ev_commit_ == nullptr) { err = "verify: pipelined commit not prepared"; return false; }
    const Clock::time_point t0 = Clock::now();
    if (commit_live_) {   // its graph reads the words below when it starts: the previous one has (a window ago)
        cudaError_t q;
        while ((q = cudaEventQuery(ev_commit_)) == cudaErrorNotReady) _mm_pause();
        if (q != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(q); return false; }
    }
    h_commit_[0] = n_keep;
    h_commit_[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const cudaError_t le = cudaGraphLaunch(commit_exec_, cs_);
    if (le != cudaSuccess) { err = std::string("verify: commit launch: ") + cudaGetErrorString(le); return false; }
    if (cudaEventRecord(ev_commit_, cs_) != cudaSuccess) { err = "verify: event record failed"; return false; }
    (void) cudaStreamQuery(cs_);
    commit_live_ = true;
    if (ple_stage())
        for (int t = 0; t < n_keep; ++t) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[t];
        }
    ms_commit += ms_since(t0);
    return true;
}

void Verifier::absorb_stats(Verifier& o) {
    ms_wait += o.ms_wait; ms_pool += o.ms_pool; ms_host += o.ms_host; ms_commit += o.ms_commit;
    windows += o.windows;
    o.ms_wait = o.ms_pool = o.ms_host = o.ms_commit = 0;
    o.windows = 0;
    for (int k = 0; k < 2; ++k)
        for (int i = 0; i < kProfPer; ++i) { prof_sum_[k][i] += o.prof_sum_[k][i]; o.prof_sum_[k][i] = 0; }
    prof_windows_ += o.prof_windows_;
    o.prof_windows_ = 0;
}

}  // namespace strata::core
