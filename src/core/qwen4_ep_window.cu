#include "strata/core/qwen4_ep_window.hpp"
#include "strata/core/qwen4_ep_placement.hpp"
#include "strata/core/verify.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/qwen4_ep_plan.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace strata::core {
namespace K = strata::kernels;

bool Qwen4EpWindow::requested() {
    const char* s = std::getenv("STRATA_Q4_EP_WINDOW");
    return s && s[0] && s[0] != '0';
}

#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
namespace {
constexpr int N = 2048, FF = 512, Top = 8, Experts = 256, Layers = 40, Ranks = 4, FlagStride = 16;
constexpr unsigned long long WaitNs = 5000000000ull;
constexpr int ControlPrefix = 16, FailureWords = 8, ControlWords = ControlPrefix + Ranks * 2 * FailureWords;
constexpr size_t Reserve = size_t(768) << 20, GraphReserve = size_t(16) << 20;
using Plan = K::Qwen4EpPlan;

bool check(cudaError_t code, const char* op, std::string& err) {
    if (code == cudaSuccess) return true;
    err = std::string("Qwen4 EP window: ") + op + ": " + cudaGetErrorString(code);
    return false;
}
bool reject(const char* why, std::string& err) { err = std::string("Qwen4 EP window: ") + why; return false; }
template<class T> bool alloc(T*& p, size_t count, bool uncached, std::string& err) {
    const auto rc = uncached ? hipExtMallocWithFlags((void**)&p, count * sizeof(T), hipDeviceMallocUncached)
                             : cudaMalloc((void**)&p, count * sizeof(T));
    return check(rc, "allocation", err) && check(cudaMemset(p, 0, count * sizeof(T)), "allocation clear", err);
}
size_t qbytes(int T) { return size_t(T) * N / 32 * 36; }
size_t input_bytes(int T) { return qbytes(T) + size_t(T) * Top * sizeof(int32_t); }

__device__ void mark_error(uint32_t* control, uint32_t code) {
    // Sticky nonzero stores; no PCIe atomics are assumed.
    *(volatile uint32_t*)(control + 2) = code;
    __threadfence_system();
}
__device__ void wait_failure(uint32_t* f, uint32_t code, uint32_t epoch, int owner, int layer, int peer, uint32_t seen, uint32_t ticks) {
    // One sequential stream owns each channel; preserve its first failure.
    // There are no normal-path host writes and no remote atomics.
    if (*(volatile uint32_t*)f) return;
    f[1] = epoch; f[2] = uint32_t(owner); f[3] = uint32_t(layer);
    f[4] = uint32_t(peer); f[5] = seen; f[6] = epoch; f[7] = ticks;
    __threadfence_system(); *(volatile uint32_t*)f = code; __threadfence_system();
}
__global__ void wait_kernel(const volatile uint32_t* flag, uint32_t* control, uint32_t* failure, int owner, int layer, int peer) {
    if (threadIdx.x) return;
    const uint32_t epoch = *(const volatile uint32_t*)control;
    const auto start = wall_clock64();
    for (;;) {
        if (*(const volatile uint32_t*)(control + 1)) { mark_error(control, 4); return; }
        if (*(const volatile uint32_t*)(control + 2)) return;
        const uint32_t seen = *flag;
        if (seen == epoch) break;
        if (seen > epoch) {
            wait_failure(failure, 8, epoch, owner, layer, peer, seen, uint32_t(wall_clock64() - start));
            mark_error(control, 8); return;
        }
        if ((wall_clock64() - start) * 40ull > WaitNs) {
            wait_failure(failure, 1, epoch, owner, layer, peer, seen, uint32_t(wall_clock64() - start));
            mark_error(control, 1); return;
        }
        __nanosleep(100);
    }
    __threadfence_system();
}
__global__ void signal_kernel(uint32_t* flag, const uint32_t* control) {
    if (threadIdx.x) return;
    __threadfence_system();
    *(volatile uint32_t*)flag = *(const volatile uint32_t*)control;
    __threadfence_system();
}
__global__ void pack_kernel(const uint32_t* q8, int qwords, const int32_t* ids, int entries, uint32_t* input) {
    for (int i = threadIdx.x; i < qwords; i += blockDim.x) input[i] = q8[i];
    for (int i = threadIdx.x; i < entries; i += blockDim.x) input[qwords + i] = uint32_t(ids[i]);
}
__global__ void plan_kernel(const int32_t* ids, int entries, int ranks, int rank, bool compact,
                            const unsigned long long* ptrs, Plan* plan, uint32_t* control) {
    if (threadIdx.x) return;
    K::qwen4_ep_rank_plan_fill(ids, entries, ranks, rank, compact, ptrs, *plan);
    if (plan->counts[2]) mark_error(control, 2);
}
__global__ void scatter_kernel(const uint32_t* compact, const Plan* plan, uint32_t* parts) {
    const int row = blockIdx.y;
    if (row >= plan->counts[1]) return;
    const int original = plan->row[row];
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < N; c += gridDim.x * blockDim.x)
        ((volatile uint32_t*)parts)[size_t(original) * N + c] = compact[size_t(row) * N + c];
    __threadfence_system();
}
__global__ void compare_bank_kernel(const uint8_t* copy, const unsigned long long* original,
                                   size_t blob, int ranks, int rank, uint32_t* control) {
    const size_t vectors = blob / sizeof(uint4), count = (Experts / ranks) * vectors;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        const int e = int(i / vectors) * ranks + rank;
        const auto* src = reinterpret_cast<const uint4*>(original[e]);
        const uint4 a = reinterpret_cast<const uint4*>(copy)[i], b = src[i % vectors];
        if (a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w) { mark_error(control, 16); return; }
    }
}
} // namespace

struct Qwen4EpWindow::Impl {
    struct Rank {
        uint32_t *control = nullptr, *ready = nullptr, *done = nullptr;
        uint8_t *bank = nullptr, *input = nullptr, *scratch = nullptr;
        float *parts = nullptr, *compact = nullptr;
        Plan *owner_plan = nullptr, *peer_plan = nullptr;
        unsigned long long *ptrs = nullptr, *original = nullptr;
        cudaStream_t stream = nullptr;
        cudaEvent_t finished = nullptr;
        std::array<std::array<cudaGraphExec_t, 9>, Ranks> graphs{};
        std::array<size_t, Layers> bank_offset{};
        size_t bank_bytes = 0;
        bool launched = false;
    };
    bool ready = false, in_flight = false;
    Qwen4EpPlacement placement{};
    int max_t = 0, flight_t = 0, flight_stage = -1, next_stage = 0;
    uint32_t epoch = 0, *host = nullptr;
    std::array<Rank, Ranks> rank{};
    std::array<const VerifyHits*, Ranks> sources{};
    std::array<const uint8_t*, Ranks> source_base{};
    std::array<int64_t, Ranks> source_slots{}, source_blob{};
    std::array<int32_t, Layers * Experts> slots{};
    std::array<uint64_t, Layers * Experts> offsets{};
    std::array<K::NativeExpertLayout, Layers> layouts{};

    ~Impl() {
        if (host) { *(volatile uint32_t*)(host + 1) = 1; std::atomic_thread_fence(std::memory_order_seq_cst); }
        for (int d = 0; d < Ranks; ++d) {
            const OnDevice on(d); auto& r = rank[d];
            if (r.stream) (void)cudaStreamSynchronize(r.stream);
            for (const auto& stage : r.graphs) for (auto graph : stage) if (graph) (void)cudaGraphExecDestroy(graph);
            if (r.finished) (void)cudaEventDestroy(r.finished);
            if (r.stream) (void)cudaStreamDestroy(r.stream);
            for (void* p : {static_cast<void*>(r.ready), static_cast<void*>(r.done), static_cast<void*>(r.bank),
                 static_cast<void*>(r.input), static_cast<void*>(r.scratch), static_cast<void*>(r.parts),
                 static_cast<void*>(r.compact), static_cast<void*>(r.owner_plan), static_cast<void*>(r.peer_plan),
                 static_cast<void*>(r.ptrs), static_cast<void*>(r.original)}) if (p) (void)cudaFree(p);
        }
        if (host) { const OnDevice on(0); (void)cudaFreeHost(host); }
    }
    bool unchanged(std::string& err) const {
        for (int d = 0; d < Ranks; ++d) {
            const auto& h = *sources[d];
            if (!h.h_res || h.cache_base != source_base[d] || h.n_slots != source_slots[d] || h.blob != source_blob[d])
                return reject("resident bank identity changed", err);
            for (int l = d * 10; l < (d + 1) * 10; ++l) for (int e = 0; e < Experts; ++e) {
                const int at = l * Experts + e, slot = h.h_res[at];
                if (slot != slots[at] || slot < 0 || slot >= h.n_slots)
                    return reject("expert residency changed; candidate must be rebuilt", err);
                const uint64_t off = h.slot_off ? h.slot_off[slot] : uint64_t(slot) * uint64_t(h.blob);
                if (off != offsets[at]) return reject("expert slot offset changed", err);
            }
        }
        return true;
    }
    bool reserve(std::string& err) const {
        for (int d = 0; d < Ranks; ++d) {
            const OnDevice on(d); size_t free = 0, total = 0;
            if (!check(cudaMemGetInfo(&free, &total), "capacity query", err)) return false;
            if (free < Reserve) return reject("768 MiB device reserve was consumed", err);
        }
        return true;
    }
};

Qwen4EpWindow::Qwen4EpWindow() = default;
Qwen4EpWindow::~Qwen4EpWindow() { signal(); cancel_.store(nullptr, std::memory_order_release); }
bool Qwen4EpWindow::enabled() const { return p_ && p_->ready; }
bool Qwen4EpWindow::active(int T) const { return enabled() && T >= 2 && T <= p_->max_t; }
bool Qwen4EpWindow::running(int T) const { return active(T) && p_->in_flight && p_->flight_t == T; }
float* Qwen4EpWindow::parts(int owner) const { return enabled() && owner >= 0 && owner < Ranks ? p_->rank[owner].parts : nullptr; }
bool Qwen4EpWindow::check_capacity(std::string& err) const { return !enabled() || p_->reserve(err); }

bool Qwen4EpWindow::setup(const std::array<Stage, 4>& stages, std::string& err) {
    if (!requested()) return true;
    if (std::strcmp(std::getenv("STRATA_Q4_EP_WINDOW"), "1")) return reject("control accepts only 0 or 1", err);
    const Qwen4EpPlacement placement{qwen4_ep_requested_ranks(std::getenv("STRATA_Q4_EP_RANKS"))};
    if (!placement.valid()) return reject("STRATA_Q4_EP_RANKS accepts only 2 or 4", err);
    if (enabled() && placement.ranks != p_->placement.ranks) return reject("rank placement changed after setup", err);
    if (enabled()) return p_->unchanged(err);
    if (p_) return reject("an earlier setup failed", err);
    const int max_t = stages[0].max_t;
    for (int d = 0; d < Ranks; ++d) {
        const auto& s = stages[d];
        if (!s.eligible || s.device != d || s.layer_begin != d * 10 || s.layer_end != (d + 1) * 10 ||
            s.max_t != max_t || max_t < 2 || max_t > 8 || !s.hits || !s.hits->h_res ||
            !s.hits->d_res || !s.hits->cache_base || s.hits->n_slots <= 0)
            return reject("requires Qwen4 PP4 split10/20/30, PW0, four immutable all-resident banks", err);
    }
    int devices = 0;
    if (!check(cudaGetDeviceCount(&devices), "device count", err) || devices != Ranks)
        return reject("exactly four visible gfx906 devices required", err);
    for (int d = 0; d < Ranks; ++d) {
        const OnDevice on(d); cudaDeviceProp prop{};
        if (!check(cudaGetDeviceProperties(&prop, d), "properties", err) ||
            std::strncmp(prop.gcnArchName, "gfx906", 6) || prop.warpSize != 64)
            return reject("wave64 gfx906 required", err);
        for (int peer = 0; peer < Ranks; ++peer) if (peer != d) {
            int access = 0;
            if (!check(cudaDeviceCanAccessPeer(&access, d, peer), "peer query", err) || !access)
                return reject("full direct peer topology required", err);
            const auto rc = cudaDeviceEnablePeerAccess(peer, 0);
            if (rc == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
            else if (!check(rc, "peer enable", err)) return false;
        }
    }
    const auto& layout = K::cpu::expert_layout();
    if (!layout.native || layout.n_layers != Layers || layout.n_expert != Experts ||
        layout.fmt.size() < Layers || layout.bytes.size() < Layers)
        return reject("complete native expert layout required", err);
    p_ = std::make_unique<Impl>(); auto& p = *p_; p.max_t = max_t; p.placement = placement;
    std::array<unsigned long long, Layers * Experts> original{};
    for (int d = 0; d < Ranks; ++d) {
        const auto& h = *stages[d].hits;
        p.sources[d] = stages[d].hits; p.source_base[d] = h.cache_base;
        p.source_slots[d] = h.n_slots; p.source_blob[d] = h.blob;
        for (int l = d * 10; l < (d + 1) * 10; ++l) {
            const auto& f = layout.fmt[l]; auto& L = p.layouts[l];
            L = K::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
            if (f.n_embd != N || f.n_ff != FF || !K::native_expert_supported(f.gu_type, f.d_type, N, FF) ||
                L.tail_off || L.bytes != layout.blob_bytes(l) || !L.bytes || L.bytes % sizeof(uint4))
                return reject("unsupported native format, tail or geometry", err);
            for (int e = 0; e < Experts; ++e) {
                const int at = l * Experts + e, slot = h.h_res[at];
                if (slot < 0 || slot >= h.n_slots) return reject("source expert is not resident", err);
                const uint64_t off = h.slot_off ? h.slot_off[slot] : uint64_t(slot) * uint64_t(h.blob);
                if (off % sizeof(uint4) || (!h.slot_off && L.bytes > uint64_t(h.blob)) ||
                    (h.slot_off && slot + 1 < h.n_slots &&
                     (h.slot_off[slot + 1] < off || h.slot_off[slot + 1] - off < L.bytes)))
                    return reject("source expert exceeds aligned slot", err);
                p.slots[at] = slot; p.offsets[at] = off;
                original[at] = reinterpret_cast<unsigned long long>(h.cache_base + off);
            }
        }
    }
    {
        const OnDevice on(0);
        if (!check(hipHostMalloc((void**)&p.host, ControlWords * sizeof(uint32_t), hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent), "coherent control", err)) return false;
        std::memset(p.host, 0, ControlWords * sizeof(uint32_t)); cancel_.store(p.host + 1, std::memory_order_release);
    }
    const size_t cap = size_t(max_t) * Top, scratch = K::native_expert_scratch_bytes(cap, FF);
    for (int d = 0; d < Ranks; ++d) {
        const OnDevice on(d); auto& r = p.rank[d];
        for (int l = 0; l < Layers; ++l) if (p.placement.peer(l / 10, d)) {
            r.bank_offset[l] = r.bank_bytes; r.bank_bytes += (Experts / p.placement.ranks) * p.layouts[l].bytes;
        }
        const size_t buffers = input_bytes(max_t) + scratch + 2 * cap * N * sizeof(float) + 2 * sizeof(Plan) +
            2 * sizeof(original) + size_t(Layers) * (1 + Ranks) * FlagStride * sizeof(uint32_t);
        size_t free = 0, total = 0;
        if (!check(cudaMemGetInfo(&free, &total), "initial capacity", err)) return false;
        if (r.bank_bytes + buffers + Reserve + GraphReserve > free)
            return reject("foreign shards and buffers do not preserve the 768 MiB reserve", err);
        if (!check(cudaHostGetDevicePointer((void**)&r.control, p.host, 0), "control map", err) ||
            !check(cudaStreamCreateWithFlags(&r.stream, cudaStreamNonBlocking), "peer stream", err) ||
            !check(cudaEventCreateWithFlags(&r.finished, cudaEventDisableTiming), "completion event", err) ||
            !alloc(r.bank, r.bank_bytes, false, err) || !alloc(r.input, input_bytes(max_t), true, err) ||
            !alloc(r.scratch, scratch, false, err) || !alloc(r.parts, cap * N, true, err) ||
            !alloc(r.compact, cap * N, false, err) || !alloc(r.owner_plan, 1, false, err) || !alloc(r.peer_plan, 1, false, err) ||
            !alloc(r.ready, Layers * FlagStride, true, err) || !alloc(r.done, Layers * Ranks * FlagStride, true, err) ||
            !alloc(r.ptrs, original.size(), false, err) || !alloc(r.original, original.size(), false, err)) return false;
        std::array<unsigned long long, Layers * Experts> ptrs{};
        if (!check(cudaMemcpy(r.original, original.data(), sizeof(original), cudaMemcpyHostToDevice), "source pointers", err)) return false;
        for (int l = 0; l < Layers; ++l) if (p.placement.contains(l / 10, d))
          for (int e = p.placement.shard(d); e < Experts; e += p.placement.ranks) {
            const int at = l * Experts + e;
            if (l / 10 == d) ptrs[at] = original[at];
            else {
                uint8_t* dst = r.bank + r.bank_offset[l] + size_t(e / p.placement.ranks) * p.layouts[l].bytes;
                ptrs[at] = reinterpret_cast<unsigned long long>(dst);
                // Startup only, outside capture. Every copied byte is proved below.
                if (!check(cudaMemcpyPeerAsync(dst, d, reinterpret_cast<const void*>(original[at]), l / 10,
                                              p.layouts[l].bytes, r.stream), "copy foreign shard", err)) return false;
            }
        }
        if (!check(cudaMemcpyAsync(r.ptrs, ptrs.data(), sizeof(ptrs), cudaMemcpyHostToDevice, r.stream), "rank pointers", err)) return false;
        for (int l = 0; l < Layers; ++l) if (p.placement.peer(l / 10, d))
            compare_bank_kernel<<<512,256,0,r.stream>>>(r.bank + r.bank_offset[l], r.original + l * Experts,
                p.layouts[l].bytes, p.placement.ranks, p.placement.shard(d), r.control);
        if (!check(cudaGetLastError(), "byte proof kernels", err) || !check(cudaStreamSynchronize(r.stream), "foreign shard completion", err)) return false;
        if (*(const volatile uint32_t*)(p.host + 2)) return reject("foreign expert bytes differ", err);
        if (!check(cudaFree(r.original), "release proof pointers", err)) return false;
        r.original = nullptr;
        if (!check(cudaMemGetInfo(&free, &total), "resident capacity", err)) return false;
        std::fprintf(stderr, "strata Qwen4 EP window: GPU%d copied/proved %zu foreign expert bytes, %zu private buffer bytes, %zu MiB free; local prefill banks retained\n",
                     d, r.bank_bytes, buffers, free >> 20);
    }
    if (!p.reserve(err)) return false;
    p.ready = true;
    if (p.placement.ranks == 2)
        std::fprintf(stderr, "strata Qwen4 EP window: EP2 adjacent pairs (0,1)/(2,3), original top-k slots, T2..%d; four stage-local peer launches plus four PP4 owner launches, no host scheduling per layer\n", max_t);
    else
        std::fprintf(stderr, "strata Qwen4 EP window: EP4 striped, original top-k slots, T2..%d; twelve stage-local peer launches plus four PP4 owner launches, no host scheduling per layer\n", max_t);
    return true;
}

bool Qwen4EpWindow::capture(int T, std::string& err) {
    if (!active(T)) return true;
    auto& p = *p_;
    if (p.in_flight) return reject("capture while peers are in flight", err);
    for (int owner = 0; owner < Ranks; ++owner) for (int d = 0; d < Ranks; ++d) {
        if (!p.placement.peer(owner, d)) continue;
        auto& r = p.rank[d]; if (r.graphs[owner][T]) continue;
        const OnDevice on(d);
        if (!check(cudaStreamBeginCapture(r.stream, cudaStreamCaptureModeThreadLocal), "peer capture begin", err)) return false;
        bool ok = true;
        try {
            for (int l = owner * 10; l < (owner + 1) * 10; ++l) {
                wait_kernel<<<1,64,0,r.stream>>>(r.ready + l * FlagStride, r.control,
                    r.control + ControlPrefix + (d * 2) * FailureWords, owner, l, d);
                plan_kernel<<<1,64,0,r.stream>>>(reinterpret_cast<const int32_t*>(r.input + qbytes(T)), T * Top,
                                                 p.placement.ranks, p.placement.shard(d), true,
                                                 r.ptrs + l * Experts, r.peer_plan, r.control);
                const auto* plan = r.peer_plan;
                K::native_expert_grouped(p.layouts[l], plan->ptr, plan->start, plan->counts, plan->dst, plan->tok,
                    T * Top, T * Top, r.input, r.scratch, r.compact, r.stream, std::max(1, T * Top / p.placement.ranks));
                scatter_kernel<<<dim3(N / 256, T * Top),256,0,r.stream>>>(reinterpret_cast<const uint32_t*>(r.compact), plan,
                    reinterpret_cast<uint32_t*>(p.rank[l / 10].parts));
                signal_kernel<<<1,64,0,r.stream>>>(p.rank[l / 10].done + (l * Ranks + d) * FlagStride, r.control);
            }
        } catch (const std::exception& e) { err = std::string("Qwen4 EP peer capture: ") + e.what(); ok = false; }
        cudaGraph_t graph = nullptr;
        const auto kernel_error = cudaGetLastError(), end_error = cudaStreamEndCapture(r.stream, &graph);
        ok = check(kernel_error, "peer capture kernels", err) && check(end_error, "peer capture end", err) && ok;
        if (ok) ok = check(cudaGraphInstantiate(&r.graphs[owner][T], graph, nullptr, nullptr, 0), "peer instantiate", err);
        if (graph) (void)cudaGraphDestroy(graph);
        if (ok) ok = check(cudaGraphUpload(r.graphs[owner][T], r.stream), "peer upload", err) &&
                     check(cudaStreamSynchronize(r.stream), "peer upload completion", err);
        if (!ok) return false;
    }
    return p.reserve(err);
}

bool Qwen4EpWindow::validate_owner_graph(int owner, int T, void* opaque, std::string& err) const {
    if (!active(T)) return true;
    if (owner < 0 || owner >= Ranks || !opaque) return reject("owner graph identity", err);
    auto graph = static_cast<cudaGraph_t>(opaque); size_t count = 0;
    if (!check(hipGraphGetNodes(graph, nullptr, &count), "owner graph node count", err)) return false;
    std::vector<hipGraphNode_t> nodes(count);
    if (!check(hipGraphGetNodes(graph, nodes.data(), &count), "owner graph nodes", err)) return false;
    std::array<int, Ranks> copies{};
    for (auto node : nodes) {
        hipGraphNodeType type;
        if (!check(hipGraphNodeGetType(node, &type), "owner graph node type", err)) return false;
        if (type != hipGraphNodeTypeMemcpy) continue;
        hipMemcpy3DParms args{};
        if (!check(hipGraphMemcpyNodeGetParams(node, &args), "owner memcpy parameters", err)) return false;
        if (args.srcPtr.ptr != p_->rank[owner].input) continue;
        for (int peer = 0; peer < Ranks; ++peer) if (peer != owner && args.dstPtr.ptr == p_->rank[peer].input) {
            if (args.extent.width != input_bytes(T) || args.extent.height != 1 || args.extent.depth != 1)
                return reject("owner graph input DMA extent differs", err);
            ++copies[peer];
        }
    }
    for (int peer = 0; peer < Ranks; ++peer)
        if (copies[peer] != (p_->placement.peer(owner, peer) ? 10 : 0))
            return reject("owner graph input DMA count differs from admitted rank placement", err);
    return true;
}

bool Qwen4EpWindow::launch(int T, std::string& err) {
    if (!active(T)) return true;
    auto& p = *p_;
    if (p.in_flight || p.epoch == UINT32_MAX || std::atomic_ref<uint32_t>(p.host[1]).load(std::memory_order_acquire) ||
        *(const volatile uint32_t*)(p.host + 2))
        return reject("released, failed or in-flight window cannot launch", err);
    for (int owner = 0; owner < Ranks; ++owner) for (int d = 0; d < Ranks; ++d)
        if (p.placement.peer(owner, d) && !p.rank[d].graphs[owner][T])
            return reject("all admitted stage peer graphs must exist before launch", err);
    for (const auto& r : p.rank) if (r.launched) return reject("an earlier stage did not drain", err);
    if (!p.unchanged(err)) return false;
    *(volatile uint32_t*)p.host = ++p.epoch;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    p.in_flight = true;
    p.flight_t = T;
    p.flight_stage = -1;
    p.next_stage = 0;
    return true;
}

bool Qwen4EpWindow::launch_stage(int owner, int T, std::string& err) {
    if (!active(T)) return true;
    auto& p = *p_;
    if (!running(T) || owner != p.next_stage || owner < 0 || owner >= Ranks || p.flight_stage != -1 ||
        std::atomic_ref<uint32_t>(p.host[1]).load(std::memory_order_acquire) || *(const volatile uint32_t*)(p.host + 2))
        return reject("stage entered without a matching drained predecessor", err);
    for (const auto& r : p.rank) if (r.launched) return reject("overlapping peer stage", err);
    p.flight_stage = owner;
    for (int d : {3, 2, 1, 0}) {
        if (!p.placement.peer(owner, d)) continue; // no waiting peer graph on the owner's GPU
        const OnDevice on(d); auto& r = p.rank[d];
        if (!check(cudaGraphLaunch(r.graphs[owner][T], r.stream), "stage peer launch", err)) { signal(); return false; }
        r.launched = true;
        if (!check(cudaEventRecord(r.finished, r.stream), "stage peer completion record", err)) { signal(); return false; }
    }
    return true;
}

bool Qwen4EpWindow::publish(int layer, int T, const void* q8, const int32_t* ids, void* stream, std::string& err) {
    if (!active(T)) return true;
    if (layer < 0 || layer >= Layers || !q8 || !ids || !stream) return reject("publish arguments", err);
    auto& p = *p_; const int owner = layer / 10; auto& r = p.rank[owner];
    const auto s = static_cast<cudaStream_t>(stream);
    pack_kernel<<<1,256,0,s>>>(static_cast<const uint32_t*>(q8), int(qbytes(T) / 4), ids, T * Top,
                              reinterpret_cast<uint32_t*>(r.input));
    if (!check(cudaGetLastError(), "pack owner input", err)) return false;
    for (int peer = 0; peer < Ranks; ++peer) if (p.placement.peer(owner, peer)) {
        // Captured ordinary D2D on the source stream: PeerAsync is forbidden here.
        if (!check(cudaMemcpyAsync(p.rank[peer].input, r.input, input_bytes(T), cudaMemcpyDeviceToDevice, s), "captured input DMA", err)) return false;
        signal_kernel<<<1,64,0,s>>>(p.rank[peer].ready + layer * FlagStride, r.control);
    }
    return check(cudaGetLastError(), "publish input flags", err);
}

bool Qwen4EpWindow::owner(int layer, int T, const void* q8, const int32_t* ids, void* scratch, void* stream, std::string& err) {
    if (!active(T)) return true;
    if (layer < 0 || layer >= Layers || !q8 || !ids || !scratch || !stream) return reject("owner arguments", err);
    auto& p = *p_; const int owner = layer / 10; auto& r = p.rank[owner];
    const auto s = static_cast<cudaStream_t>(stream);
    plan_kernel<<<1,64,0,s>>>(ids, T * Top, p.placement.ranks, p.placement.shard(owner), false,
                             r.ptrs + layer * Experts, r.owner_plan, r.control);
    const auto* plan = r.owner_plan;
    K::native_expert_grouped(p.layouts[layer], plan->ptr, plan->start, plan->counts, plan->dst, plan->tok,
        T * Top, T * Top, q8, scratch, r.parts, s, std::max(1, T * Top / p.placement.ranks));
    return check(cudaGetLastError(), "owner local shard", err);
}

bool Qwen4EpWindow::join(int layer, void* stream, std::string& err) {
    if (!enabled()) return true;
    if (layer < 0 || layer >= Layers || !stream) return reject("join arguments", err);
    auto& r = p_->rank[layer / 10];
    for (int peer = 0; peer < Ranks; ++peer) if (p_->placement.peer(layer / 10, peer))
        wait_kernel<<<1,64,0,static_cast<cudaStream_t>(stream)>>>(r.done + (layer * Ranks + peer) * FlagStride, r.control,
            r.control + ControlPrefix + ((layer / 10) * 2 + 1) * FailureWords, layer / 10, layer, peer);
    return check(cudaGetLastError(), "join original contribution slots", err);
}

bool Qwen4EpWindow::finish_stage(int owner, std::string& err) {
    if (!enabled() || !p_->in_flight) return reject("stage finish without an active window", err);
    auto& p = *p_;
    if (owner != p.flight_stage || owner != p.next_stage || owner < 0 || owner >= Ranks)
        return reject("stage completion order differs", err);
    for (int d = 0; d < Ranks; ++d) {
        auto& r = p.rank[d];
        if (!p.placement.peer(owner, d)) {
            if (r.launched) return reject("inactive rank launched a peer graph", err);
            continue;
        }
        const OnDevice on(d);
        if (!r.launched || !check(cudaEventSynchronize(r.finished), "stage peer completion", err)) return false;
        r.launched = false;
    }
    const uint32_t error = *(const volatile uint32_t*)(p.host + 2);
    if (error) {
        for (int d = 0; d < Ranks; ++d) for (int kind = 0; kind < 2; ++kind) {
            const volatile uint32_t* f = p.host + ControlPrefix + (d * 2 + kind) * FailureWords;
            if (!f[0]) continue;
            std::fprintf(stderr, "strata Qwen4 EP failure: epoch=%u owner_stage=%u rank=%d wait=%s layer=%u peer=%u observed=%u expected=%u code=%u elapsed_ticks=%u\n",
                         f[1], f[2], d, kind ? "done" : "ready", f[3], f[4], f[5], f[6], f[0], f[7]);
        }
        err = "Qwen4 EP window: rejected epoch, error code " + std::to_string(error) + ", stage " + std::to_string(owner);
        return false;
    }
    p.flight_stage = -1;
    ++p.next_stage;
    return true;
}

bool Qwen4EpWindow::finish(std::string& err) {
    if (!enabled() || !p_->in_flight) return true;
    auto& p = *p_;
    if (p.flight_stage != -1 || p.next_stage != Ranks)
        return reject("window ended before all four stages drained", err);
    for (const auto& r : p.rank) if (r.launched) return reject("window has an undrained peer", err);
    if (*(const volatile uint32_t*)(p.host + 2)) return reject("window ended with a failed epoch", err);
    p.in_flight = false;
    return true;
}
void Qwen4EpWindow::signal() {
    if (auto* p = cancel_.load(std::memory_order_acquire)) {
        // Serving error guards and the watchdog may signal concurrently.
        // A host atomic store still publishes the aligned coherent word read
        // by device volatile loads; no remote PCIe atomic is needed.
        std::atomic_ref<uint32_t>(*p).store(1, std::memory_order_release);
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
}
bool Qwen4EpWindow::drain(int timeout_ms) {
    if (!p_) return true;
    signal();
    const auto start = std::chrono::steady_clock::now();
    for (int d = 0; d < Ranks; ++d) {
        const OnDevice on(d); auto& r = p_->rank[d]; if (!r.stream) continue;
        for (;;) {
            const auto rc = cudaStreamQuery(r.stream);
            if (rc == cudaSuccess) break;
            if (rc != cudaErrorNotReady) return false;
            if (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count() >= timeout_ms) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    // This may run on the watchdog thread. Its only mutation is signal();
    // launch/finish exclusively own in_flight and Rank::launched. Cancellation
    // is terminal, so a drained failed window is never made reusable here.
    return true;
}

#else
struct Qwen4EpWindow::Impl {};
Qwen4EpWindow::Qwen4EpWindow() = default;
Qwen4EpWindow::~Qwen4EpWindow() = default;
bool Qwen4EpWindow::enabled() const { return false; }
bool Qwen4EpWindow::active(int) const { return false; }
bool Qwen4EpWindow::running(int) const { return false; }
float* Qwen4EpWindow::parts(int) const { return nullptr; }
bool Qwen4EpWindow::setup(const std::array<Stage,4>&,std::string& err) {
    if (!requested()) return true;
    err = "Qwen4 EP window requires the Qwen4 gfx906 HIP build"; return false;
}
bool Qwen4EpWindow::capture(int,std::string&) { return true; }
bool Qwen4EpWindow::validate_owner_graph(int,int,void*,std::string&) const { return true; }
bool Qwen4EpWindow::check_capacity(std::string&) const { return true; }
bool Qwen4EpWindow::launch(int,std::string&) { return true; }
bool Qwen4EpWindow::launch_stage(int,int,std::string&) { return true; }
bool Qwen4EpWindow::finish_stage(int,std::string&) { return true; }
bool Qwen4EpWindow::publish(int,int,const void*,const int32_t*,void*,std::string&) { return true; }
bool Qwen4EpWindow::owner(int,int,const void*,const int32_t*,void*,void*,std::string&) { return true; }
bool Qwen4EpWindow::join(int,void*,std::string&) { return true; }
bool Qwen4EpWindow::finish(std::string&) { return true; }
void Qwen4EpWindow::signal() {}
bool Qwen4EpWindow::drain(int) { return true; }
#endif
} // namespace strata::core
