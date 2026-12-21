#include "strata/core/qwen4_ep_helper.hpp"
#include "strata/core/verify.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/qwen4_ep_plan.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <utility>
#include <vector>

namespace strata::core {
namespace K = strata::kernels;

bool Qwen4EpHelper::requested() {
    const char* s = std::getenv("STRATA_Q4_EP_HELPER");
    return s && s[0] != '0' && s[0] != '\0';
}

#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906)
namespace {
constexpr int N = 2048, FF = 512, Top = 8, Experts = 256, Layers = 10;
constexpr int FlagStride = 16;
constexpr unsigned long long WaitNs = 5000000000ull;
using Plan = K::Qwen4EpPlan;

bool check(cudaError_t code, const char* op, std::string& err) {
    if (code == cudaSuccess) return true;
    err = std::string("Qwen4 EP helper: ") + op + ": " + cudaGetErrorString(code);
    return false;
}
bool reject(const char* why, std::string& err) { err = std::string("Qwen4 EP helper: ") + why; return false; }
template<class T> bool alloc(T*& p, size_t count, bool uncached, std::string& err) {
    const auto rc = uncached ? hipExtMallocWithFlags((void**)&p, count * sizeof(T), hipDeviceMallocUncached)
                             : cudaMalloc((void**)&p, count * sizeof(T));
    return check(rc, "allocation", err) && check(cudaMemset(p, 0, count * sizeof(T)), "allocation clear", err);
}
__device__ void mark_error(uint32_t* control, uint32_t bit) {
    // Error is sticky and only nonzero values are ever written after setup.
    // Simultaneous failures may replace the code, but cannot clear rejection.
    // No PCIe atomic capability is assumed.
    *(volatile uint32_t*)(control + 2) = bit;
    __threadfence_system();
}
__global__ void wait_kernel(const volatile uint32_t* flag, uint32_t* control) {
    if (threadIdx.x != 0) return;
    const uint32_t expected = *(const volatile uint32_t*)control;
    const unsigned long long start = wall_clock64();
    for (;;) {
        if (*(const volatile uint32_t*)(control + 1)) { mark_error(control, 4); return; }
        if (*(const volatile uint32_t*)(control + 2)) return;
        const uint32_t found = *flag;
        if (found == expected) break;
        if (found > expected) { mark_error(control, 8); return; }
        if ((wall_clock64() - start) * 40ull > WaitNs) { mark_error(control, 1); return; }
        __nanosleep(100);
    }
    __threadfence_system();
}
__global__ void plan_kernel(const int32_t* ids, int cap, int parity, bool compact,
                            const unsigned long long* ptrs, Plan* plan, uint32_t* control) {
    if (threadIdx.x != 0) return;
    K::qwen4_ep_plan_fill(ids, cap, parity, compact, ptrs, *plan);
    if (plan->counts[2]) mark_error(control, 2);
}
__global__ void publish_kernel(const uint32_t* q8, int qwords, const int32_t* ids, int entries,
                              uint32_t* peer_q8, int32_t* peer_ids, uint32_t* peer_ready,
                              const uint32_t* control) {
    for (int i = threadIdx.x; i < qwords; i += blockDim.x)
        reinterpret_cast<volatile uint32_t*>(peer_q8)[i] = q8[i];
    for (int i = threadIdx.x; i < entries; i += blockDim.x)
        reinterpret_cast<volatile int32_t*>(peer_ids)[i] = ids[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *reinterpret_cast<volatile uint32_t*>(peer_ready) = *reinterpret_cast<const volatile uint32_t*>(control);
        __threadfence_system();
    }
}
__global__ void scatter_kernel(const uint32_t* compact, const Plan* plan, uint32_t* parts) {
    const int row = blockIdx.y;
    if (row >= plan->counts[1]) return;
    const int original = plan->row[row];
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < N; c += gridDim.x * blockDim.x)
        reinterpret_cast<volatile uint32_t*>(parts)[size_t(original) * N + c] = compact[size_t(row) * N + c];
    __threadfence_system();
}
__global__ void done_kernel(uint32_t* done, const uint32_t* control) {
    if (threadIdx.x != 0) return;
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(done) = *reinterpret_cast<const volatile uint32_t*>(control);
    __threadfence_system();
}
__global__ void compare_bank_kernel(const uint8_t* copy, const unsigned long long* original,
                                   size_t blob, uint32_t* control) {
    const size_t blob_vectors = blob / sizeof(uint4);
    const size_t total = 128 * blob_vectors;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += size_t(gridDim.x) * blockDim.x) {
        const int e = int(i / blob_vectors) * 2 + 1;
        const auto* src = reinterpret_cast<const uint4*>(original[e]);
        const uint4 a = reinterpret_cast<const uint4*>(copy)[i], b = src[i % blob_vectors];
        if (a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w) { mark_error(control, 16); return; }
    }
}
} // namespace

struct Qwen4EpHelper::Impl {
    int owner = -1, peer = -1, lb = -1, max_t = 0;
    bool ready = false, in_flight = false;
    uint32_t epoch = 0;
    uint32_t *host_control = nullptr, *owner_control = nullptr, *peer_control = nullptr;
    uint32_t *owner_done = nullptr, *peer_ready = nullptr;
    Plan *owner_plan = nullptr, *peer_plan = nullptr;
    unsigned long long *owner_ptrs = nullptr, *peer_ptrs = nullptr, *peer_original_ptrs = nullptr;
    uint8_t *peer_bank = nullptr, *peer_q8 = nullptr, *peer_scratch = nullptr;
    int32_t* peer_ids = nullptr;
    float *owner_parts = nullptr, *peer_parts = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t done = nullptr;
    cudaGraphExec_t graph[9]{};
    std::array<K::NativeExpertLayout, Layers> layouts{};
    std::array<size_t, Layers> bank_offset{};
    std::array<int32_t, Layers * Experts> source_slots{};
    std::array<uint64_t, Layers * Experts> source_offsets{};
    const uint8_t* source_base = nullptr;
    int64_t source_n_slots = 0, source_blob = 0;
    size_t bank_bytes = 0;

    ~Impl() {
        if (host_control) {
            *reinterpret_cast<volatile uint32_t*>(host_control + 1) = 1;
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
        if (peer >= 0) {
            const OnDevice on(peer);
            if (stream) (void)cudaStreamSynchronize(stream);
            for (auto g : graph) if (g) (void)cudaGraphExecDestroy(g);
            if (done) (void)cudaEventDestroy(done);
            if (stream) (void)cudaStreamDestroy(stream);
            for (void* p : {static_cast<void*>(peer_ready), static_cast<void*>(peer_plan),
                 static_cast<void*>(peer_ptrs), static_cast<void*>(peer_original_ptrs), static_cast<void*>(peer_bank),
                 static_cast<void*>(peer_q8), static_cast<void*>(peer_scratch), static_cast<void*>(peer_ids),
                 static_cast<void*>(peer_parts)}) if (p) (void)cudaFree(p);
        }
        if (owner >= 0) {
            const OnDevice on(owner);
            for (void* p : {static_cast<void*>(owner_done), static_cast<void*>(owner_plan),
                 static_cast<void*>(owner_ptrs), static_cast<void*>(owner_parts)}) if (p) (void)cudaFree(p);
            if (host_control) (void)cudaFreeHost(host_control);
        }
    }

    bool unchanged(const VerifyHits& hits, std::string& err) const {
        if (!hits.h_res || hits.cache_base != source_base || hits.n_slots != source_n_slots || hits.blob != source_blob)
            return reject("resident bank identity changed", err);
        for (int l = 0; l < Layers; ++l) for (int e = 0; e < Experts; ++e) {
            const int at = l * Experts + e;
            const int slot = hits.h_res[(lb + l) * Experts + e];
            if (slot != source_slots[at] || slot < 0 || slot >= hits.n_slots)
                return reject("expert residency changed; rebuild the candidate", err);
            const uint64_t off = hits.slot_off ? hits.slot_off[slot] : uint64_t(slot) * uint64_t(hits.blob);
            if (off != source_offsets[at]) return reject("expert slot offset changed", err);
        }
        return true;
    }
};

Qwen4EpHelper::Qwen4EpHelper() = default;
Qwen4EpHelper::~Qwen4EpHelper() {
    signal();
    cancel_.store(nullptr, std::memory_order_release);
}
bool Qwen4EpHelper::enabled() const { return p_ && p_->ready; }
float* Qwen4EpHelper::parts() const { return enabled() ? p_->owner_parts : nullptr; }

bool Qwen4EpHelper::setup(int device, int lb, int le, int max_t, const VerifyHits& hits,
                         bool eligible, std::string& err) {
    if (!requested()) return true;
    if (std::strcmp(std::getenv("STRATA_Q4_EP_HELPER"), "1") != 0)
        return reject("STRATA_Q4_EP_HELPER accepts only 0 or 1", err);
    if (!eligible || device < 0 || device > 3 || lb != device * 10 || le != lb + 10 || max_t < 2 || max_t > 8)
        return reject("requires gfx906 Qwen4 PP4 split10/20/30, PW0, one unsplit all-resident sequence", err);
    if (enabled()) return p_->unchanged(hits, err);
    if (p_) return reject("an earlier setup failed", err);
    p_ = std::make_unique<Impl>();
    auto& p = *p_; p.owner = device; p.peer = device ^ 1; p.lb = lb; p.max_t = max_t;
    int count = 0;
    if (!check(cudaGetDeviceCount(&count), "device count", err) || count != 4)
        return reject("requires exactly four visible gfx906 devices", err);
    for (auto pair : {std::pair<int,int>{p.owner,p.peer}, {p.peer,p.owner}}) {
        const OnDevice on(pair.first);
        cudaDeviceProp prop{}; int access = 0;
        if (!check(cudaGetDeviceProperties(&prop, pair.first), "device properties", err) ||
            std::strncmp(prop.gcnArchName, "gfx906", 6) != 0 ||
            !check(cudaDeviceCanAccessPeer(&access, pair.first, pair.second), "peer query", err) || !access)
            return reject("direct gfx906 peer access is required", err);
        const auto e = cudaDeviceEnablePeerAccess(pair.second, 0);
        if (e == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
        else if (!check(e, "enable peer", err)) return false;
    }
    const auto& layout = K::cpu::expert_layout();
    if (!layout.native || layout.n_layers != 40 || layout.n_expert != Experts ||
        layout.fmt.size() < 40 || layout.bytes.size() < 40 || !hits.h_res || !hits.cache_base || hits.n_slots <= 0)
        return reject("missing complete native expert layout", err);
    p.source_base = hits.cache_base; p.source_n_slots = hits.n_slots; p.source_blob = hits.blob;
    std::array<unsigned long long, Layers * Experts> source_ptrs{}, helper_ptrs{};
    for (int l = 0; l < Layers; ++l) {
        const auto& f = layout.fmt[lb + l];
        auto& L = p.layouts[l];
        L = K::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
        if (f.n_embd != N || f.n_ff != FF || !K::native_expert_supported(f.gu_type, f.d_type, N, FF) ||
            L.tail_off || L.bytes != layout.blob_bytes(lb + l) || !L.bytes || L.bytes % sizeof(uint4))
            return reject("unsupported native expert bytes or geometry", err);
        p.bank_offset[l] = p.bank_bytes; p.bank_bytes += 128 * L.bytes;
        for (int e = 0; e < Experts; ++e) {
            const int at = l * Experts + e;
            const int slot = hits.h_res[(lb + l) * Experts + e];
            if (slot < 0 || slot >= hits.n_slots) return reject("expert outside full resident bank", err);
            const uint64_t off = hits.slot_off ? hits.slot_off[slot] : uint64_t(slot) * uint64_t(hits.blob);
            if (off % sizeof(uint4) || (!hits.slot_off && L.bytes > uint64_t(hits.blob)))
                return reject("unaligned or undersized native expert slot", err);
            if (hits.slot_off && slot + 1 < hits.n_slots &&
                (hits.slot_off[slot + 1] < off || hits.slot_off[slot + 1] - off < L.bytes))
                return reject("native expert exceeds its source slot", err);
            p.source_slots[at] = slot; p.source_offsets[at] = off;
            source_ptrs[at] = reinterpret_cast<unsigned long long>(hits.cache_base + off);
        }
    }
    const size_t cap = size_t(max_t) * Top;
    {
        const OnDevice on(p.owner);
        if (!check(hipHostMalloc((void**)&p.host_control, 64, hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent), "coherent control", err)) return false;
        std::memset(p.host_control, 0, 64);
        if (!check(cudaHostGetDevicePointer((void**)&p.owner_control, p.host_control, 0), "owner control map", err)) return false;
        cancel_.store(p.host_control + 1, std::memory_order_release);
        if (!alloc(p.owner_parts, cap * N, true, err) || !alloc(p.owner_done, Layers * FlagStride, true, err) ||
            !alloc(p.owner_plan, 1, false, err) || !alloc(p.owner_ptrs, source_ptrs.size(), false, err) ||
            !check(cudaMemcpy(p.owner_ptrs, source_ptrs.data(), sizeof(source_ptrs), cudaMemcpyHostToDevice), "owner native pointers", err)) return false;
    }
    {
        const OnDevice on(p.peer);
        size_t free_bytes = 0, total_bytes = 0;
        if (!check(cudaMemGetInfo(&free_bytes, &total_bytes), "helper capacity", err)) return false;
        if (p.bank_bytes + (size_t(768) << 20) + (size_t(16) << 20) > free_bytes)
            return reject("duplicated bank would consume the 768 MiB VRAM reserve", err);
        if (!check(cudaHostGetDevicePointer((void**)&p.peer_control, p.host_control, 0), "peer control map", err) ||
            !check(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking), "helper stream", err) ||
            !check(cudaEventCreateWithFlags(&p.done, cudaEventDisableTiming), "helper completion event", err)) return false;
        if (!alloc(p.peer_bank, p.bank_bytes, false, err) || !alloc(p.peer_q8, size_t(max_t) * N / 32 * 36, true, err) ||
            !alloc(p.peer_ids, cap, true, err) || !alloc(p.peer_ready, Layers * FlagStride, true, err) ||
            !alloc(p.peer_plan, 1, false, err) || !alloc(p.peer_scratch, K::native_expert_scratch_bytes(cap, FF), false, err) ||
            !alloc(p.peer_parts, cap * N, false, err) || !alloc(p.peer_ptrs, helper_ptrs.size(), false, err) ||
            !alloc(p.peer_original_ptrs, source_ptrs.size(), false, err) ||
            !check(cudaMemcpy(p.peer_original_ptrs, source_ptrs.data(), sizeof(source_ptrs), cudaMemcpyHostToDevice), "original pointer proof", err)) return false;
        for (int l = 0; l < Layers; ++l) for (int e = 1; e < Experts; e += 2) {
            auto* dst = p.peer_bank + p.bank_offset[l] + size_t(e / 2) * p.layouts[l].bytes;
            helper_ptrs[l * Experts + e] = reinterpret_cast<unsigned long long>(dst);
            const auto* src = reinterpret_cast<const uint8_t*>(source_ptrs[l * Experts + e]);
            if (!check(cudaMemcpyPeerAsync(dst, p.peer, src, p.owner, p.layouts[l].bytes, p.stream), "duplicate native expert", err)) return false;
        }
        if (!check(cudaMemcpyAsync(p.peer_ptrs, helper_ptrs.data(), sizeof(helper_ptrs), cudaMemcpyHostToDevice, p.stream), "helper native pointers", err)) return false;
        for (int l = 0; l < Layers; ++l)
            compare_bank_kernel<<<512,256,0,p.stream>>>(p.peer_bank + p.bank_offset[l], p.peer_original_ptrs + l * Experts, p.layouts[l].bytes, p.peer_control);
        if (!check(cudaGetLastError(), "expert byte proof", err) || !check(cudaStreamSynchronize(p.stream), "duplicate expert completion", err)) return false;
        if (*reinterpret_cast<const volatile uint32_t*>(p.host_control + 2)) return reject("duplicated native bytes differ", err);
        std::fprintf(stderr, "strata Qwen4 EP helper: GPU%d layers [%d,%d), odd experts on GPU%d, copied/proved %zu bytes, original banks unchanged\n",
                     p.owner, lb, le, p.peer, p.bank_bytes);
    }
    p.ready = true;
    return true;
}

bool Qwen4EpHelper::capture(int T, std::string& err) {
    if (!enabled()) return true;
    auto& p = *p_;
    if (T < 1 || T > p.max_t || p.in_flight) return reject("invalid or in-flight helper capture", err);
    if (p.graph[T]) return true;
    const OnDevice on(p.peer);
    if (!check(cudaStreamBeginCapture(p.stream, cudaStreamCaptureModeThreadLocal), "helper capture begin", err)) return false;
    for (int l = 0; l < Layers; ++l) {
        wait_kernel<<<1,64,0,p.stream>>>(p.peer_ready + l * FlagStride, p.peer_control);
        plan_kernel<<<1,64,0,p.stream>>>(p.peer_ids, T * Top, 1, true, p.peer_ptrs + l * Experts, p.peer_plan, p.peer_control);
        Plan* plan = p.peer_plan;
        K::native_expert_grouped(p.layouts[l], plan->ptr, plan->start, plan->counts, plan->dst, plan->tok,
            T * Top, T * Top, p.peer_q8, p.peer_scratch, p.peer_parts, p.stream, std::max(1, T * Top / 2));
        scatter_kernel<<<dim3(N / 256, T * Top),256,0,p.stream>>>(reinterpret_cast<uint32_t*>(p.peer_parts), plan, reinterpret_cast<uint32_t*>(p.owner_parts));
        done_kernel<<<1,64,0,p.stream>>>(p.owner_done + l * FlagStride, p.peer_control);
    }
    cudaGraph_t graph = nullptr;
    const auto launch_error = cudaGetLastError();
    const auto end_error = cudaStreamEndCapture(p.stream, &graph);
    bool ok = check(launch_error, "helper capture kernels", err) && check(end_error, "helper capture end", err);
    if (ok) ok = check(cudaGraphInstantiate(&p.graph[T], graph, nullptr, nullptr, 0), "helper instantiate", err);
    if (graph) (void)cudaGraphDestroy(graph);
    if (ok) ok = check(cudaGraphUpload(p.graph[T], p.stream), "helper upload", err) &&
                 check(cudaStreamSynchronize(p.stream), "helper upload completion", err);
    return ok;
}

bool Qwen4EpHelper::launch(int T, const VerifyHits& hits, bool eligible, std::string& err) {
    if (!enabled()) return true;
    auto& p = *p_;
    if (!eligible || T < 1 || T > p.max_t || !p.graph[T] || p.in_flight || p.epoch == UINT32_MAX)
        return reject("helper launch admission or lifetime", err);
    if (!p.unchanged(hits, err)) return false;
    if (*reinterpret_cast<const volatile uint32_t*>(p.host_control + 1) ||
        *reinterpret_cast<const volatile uint32_t*>(p.host_control + 2)) return reject("released or failed helper cannot run again", err);
    *reinterpret_cast<volatile uint32_t*>(p.host_control) = ++p.epoch;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const OnDevice on(p.peer);
    if (!check(cudaGraphLaunch(p.graph[T], p.stream), "helper graph launch", err)) return false;
    p.in_flight = true;
    if (!check(cudaEventRecord(p.done, p.stream), "helper completion record", err)) { signal(); return false; }
    const auto state = cudaStreamQuery(p.stream);
    return state == cudaErrorNotReady || check(state, "helper submission", err);
}

bool Qwen4EpHelper::publish(int layer, int T, const void* q8, const int32_t* ids, void* stream, std::string& err) {
    if (!enabled()) return true;
    auto& p = *p_; const int l = layer - p.lb;
    if (l < 0 || l >= Layers || T < 1 || T > p.max_t) return reject("publish shape", err);
    publish_kernel<<<1,256,0,static_cast<cudaStream_t>(stream)>>>(static_cast<const uint32_t*>(q8), T * N / 32 * 9,
        ids, T * Top, reinterpret_cast<uint32_t*>(p.peer_q8), p.peer_ids, p.peer_ready + l * FlagStride, p.owner_control);
    return check(cudaGetLastError(), "publish input", err);
}
bool Qwen4EpHelper::owner(int layer, int T, const void* q8, const int32_t* ids, void* scratch, void* stream, std::string& err) {
    if (!enabled()) return true;
    auto& p = *p_; const int l = layer - p.lb; const auto s = static_cast<cudaStream_t>(stream);
    if (l < 0 || l >= Layers || T < 1 || T > p.max_t) return reject("owner shape", err);
    // The local native kernel writes directly into original top-k slots.
    plan_kernel<<<1,64,0,s>>>(ids, T * Top, 0, false, p.owner_ptrs + l * Experts, p.owner_plan, p.owner_control);
    Plan* plan = p.owner_plan;
    K::native_expert_grouped(p.layouts[l], plan->ptr, plan->start, plan->counts, plan->dst, plan->tok,
        T * Top, T * Top, q8, scratch, p.owner_parts, s, std::max(1, T * Top / 2));
    return check(cudaGetLastError(), "owner native experts", err);
}
bool Qwen4EpHelper::join(int layer, void* stream, std::string& err) {
    if (!enabled()) return true;
    auto& p = *p_; const int l = layer - p.lb;
    if (l < 0 || l >= Layers) return reject("join layer", err);
    wait_kernel<<<1,64,0,static_cast<cudaStream_t>(stream)>>>(p.owner_done + l * FlagStride, p.owner_control);
    return check(cudaGetLastError(), "join contributions", err);
}
bool Qwen4EpHelper::finish(std::string& err) {
    if (!enabled() || !p_->in_flight) return true;
    auto& p = *p_; const OnDevice on(p.peer);
    if (!check(cudaEventSynchronize(p.done), "helper completion", err)) return false;
    p.in_flight = false;
    const uint32_t error = *reinterpret_cast<const volatile uint32_t*>(p.host_control + 2);
    if (error) { err = "Qwen4 EP helper: rejected window, error code " + std::to_string(error); return false; }
    return true;
}
void Qwen4EpHelper::signal() {
    if (auto* p = cancel_.load(std::memory_order_acquire)) {
        *reinterpret_cast<volatile uint32_t*>(p) = 1;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
}
bool Qwen4EpHelper::drain(int timeout_ms) {
    if (!p_ || !p_->stream) return true;
    signal();
    const OnDevice on(p_->peer);
    const auto start = std::chrono::steady_clock::now();
    for (;;) {
        const auto rc = cudaStreamQuery(p_->stream);
        if (rc == cudaSuccess) { p_->in_flight = false; return true; }
        if (rc != cudaErrorNotReady) return false;
        if (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count() >= timeout_ms) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

#else
struct Qwen4EpHelper::Impl {};
Qwen4EpHelper::Qwen4EpHelper() = default;
Qwen4EpHelper::~Qwen4EpHelper() = default;
bool Qwen4EpHelper::enabled() const { return false; }
float* Qwen4EpHelper::parts() const { return nullptr; }
bool Qwen4EpHelper::setup(int,int,int,int,const VerifyHits&,bool,std::string& err) {
    if (!requested()) return true;
    err = "Qwen4 EP helper requires the gfx906 HIP build"; return false;
}
bool Qwen4EpHelper::capture(int,std::string&) { return true; }
bool Qwen4EpHelper::launch(int,const VerifyHits&,bool,std::string&) { return true; }
bool Qwen4EpHelper::publish(int,int,const void*,const int32_t*,void*,std::string&) { return true; }
bool Qwen4EpHelper::owner(int,int,const void*,const int32_t*,void*,void*,std::string&) { return true; }
bool Qwen4EpHelper::join(int,void*,std::string&) { return true; }
bool Qwen4EpHelper::finish(std::string&) { return true; }
void Qwen4EpHelper::signal() {}
bool Qwen4EpHelper::drain(int) { return true; }
#endif
} // namespace strata::core
