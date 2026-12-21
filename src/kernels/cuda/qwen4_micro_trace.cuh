#pragma once
#include "strata/kernels/qwen4_micro_trace.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

// Included by native_mmvq.cu exactly once. Existing Q8 wave kernels keep their
// signatures, launch shapes, arithmetic and dispatch selection. One lane in
// every sixteenth CTA timestamps the actual dot/reduce/write body.
namespace strata::kernels::micro_trace_detail {
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_Q4_MICRO_TRACE_BUILD) && STRATA_Q4_MICRO_TRACE_BUILD
constexpr unsigned Capacity = 65536, Stride = 16, FocusWindow = 3;
constexpr unsigned CalibrationSamples = 32;
struct Record {
    unsigned long long begin, end;
    int position, group, kind, variant;
    int block, n_in, n_out, columns, rows, window;
};
struct Control {
    Record* records;
    unsigned count, dropped, armed, window;
    int position, group;
};
__device__ Control* device_control = nullptr;
__device__ __forceinline__ void append(Control* c, const Record& r) {
    const unsigned i = atomicAdd(&c->count, 1u);
    if (i < Capacity) c->records[i] = r;
    else atomicAdd(&c->dropped, 1u);
}
__device__ __forceinline__ unsigned long long begin() {
    if (threadIdx.x != 0 || blockIdx.x % Stride != 0) return 0;
    const Control* c = device_control;
    const auto t = c && c->armed ? wall_clock64() : 0;
    asm volatile("" ::: "memory");
    return t;
}
__device__ __forceinline__ void end(unsigned long long first, int variant,
                                   int n_in, int n_out, int cols, int rows) {
    if (!first) return;
    asm volatile("" ::: "memory");
    const unsigned long long last = wall_clock64();
    // Reserve/write AFTER the body: atomic log contention is outside its
    // interval. This is not a continuous-occupancy or instruction-issue claim.
    Control* c = device_control;
    append(c, {first, last, c->position, c->group, 1, variant,
               int(blockIdx.x), n_in, n_out, cols, rows, int(c->window)});
}
__global__ void phase_kernel(int phase, int group, const int32_t* pos) {
    if (threadIdx.x || blockIdx.x) return;
    Control* c = device_control;
    if (!c) return;
    if (phase == int(MicroTracePhase::StageEntry)) {
        ++c->window; c->armed = 0; c->position = *pos;
    }
    if (c->window != FocusWindow) return;
    c->group = group;
    const unsigned long long tick = wall_clock64();
    append(c, {tick, tick, c->position, group, 0, phase, 0, 0, 0, 8, 0, int(c->window)});
    if (phase == int(MicroTracePhase::PayloadDone)) c->armed = 1;
    if (phase == int(MicroTracePhase::ComputeDone) || phase == int(MicroTracePhase::StageDone)) c->armed = 0;
}

// Fine-grained mapped host memory: release request / device system-fence ack.
// CPU timestamps bracket the GPU clock read, not a launch/event estimate.
struct alignas(64) Mailbox {
    unsigned request, ack, stop, failed;
    unsigned long long tick;
};
struct Bracket { unsigned long long before, tick, after; int side, ordinal; };
__global__ void calibrate_kernel(volatile Mailbox* box, unsigned long long budget) {
    if (threadIdx.x || blockIdx.x) return;
    const auto first = wall_clock64();
    unsigned seen = 0;
    while (!box->stop && wall_clock64() - first < budget) {
        const unsigned request = box->request;
        if (request != seen) {
            box->tick = wall_clock64();
            __threadfence_system();
            box->ack = request;
            seen = request;
        }
    }
    if (!box->stop) { box->failed = 1; __threadfence_system(); }
}
inline unsigned long long host_ns() {
    timespec ts{};
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &ts)) throw std::runtime_error("clock_gettime failed");
    return static_cast<unsigned long long>(ts.tv_sec) * 1000000000ull + ts.tv_nsec;
}
inline void check(cudaError_t code, const char* operation) {
    if (code != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(code));
}
struct Owner {
    Control* control = nullptr;
    Record* records = nullptr;
    Mailbox* host = nullptr;
    Mailbox* mapped = nullptr;
    cudaStream_t stream = nullptr;
    int nominal_khz = 0;
    unsigned long long resolution_ns = 0;
    std::vector<Bracket> brackets;
    ~Owner() {
        if (stream) cudaStreamDestroy(stream);
        if (control) cudaFree(control);
        if (records) cudaFree(records);
        if (host) cudaFreeHost(host);
    }
};
std::mutex registry_mutex;
std::array<std::unique_ptr<Owner>, 4> owners;
inline void calibrate(Owner& o, int side) {
    int khz = 0, device = -1;
    check(cudaGetDevice(&device), "get calibration device");
    check(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device), "wall clock rate");
    if (khz <= 0 || (o.nominal_khz && khz != o.nominal_khz)) throw std::runtime_error("unstable wall clock rate");
    o.nominal_khz = khz;
    std::memset(o.host, 0, sizeof(Mailbox));
    calibrate_kernel<<<1, 1, 0, o.stream>>>(o.mapped, static_cast<unsigned long long>(khz) * 500ull);
    check(cudaGetLastError(), "clock calibration launch");
    bool timeout = false;
    for (unsigned i = 1; i <= CalibrationSamples; ++i) {
        const auto first = host_ns();
        __atomic_store_n(&o.host->request, i, __ATOMIC_RELEASE);
        while (__atomic_load_n(&o.host->ack, __ATOMIC_ACQUIRE) != i) {
            if (host_ns() - first > 200000000ull) { timeout = true; break; }
        }
        const auto last = host_ns();
        if (timeout) break;
        const auto tick = __atomic_load_n(&o.host->tick, __ATOMIC_ACQUIRE);
        o.brackets.push_back({first, tick, last, side, int(i)});
        std::this_thread::sleep_for(std::chrono::microseconds(250));
    }
    __atomic_store_n(&o.host->stop, 1u, __ATOMIC_RELEASE);
    check(cudaStreamSynchronize(o.stream), "clock calibration drain");
    if (timeout || o.host->failed) throw std::runtime_error("bounded clock calibration failed");
}
#else
__device__ __forceinline__ unsigned long long begin() { return 0; }
__device__ __forceinline__ void end(unsigned long long, int, int, int, int, int) {}
#endif
}

namespace strata::kernels {
bool qwen4_micro_trace_requested() noexcept {
    const char* v = std::getenv("STRATA_Q4_MICRO_TRACE");
    return v && std::strcmp(v, "1") == 0;
}
bool qwen4_micro_trace_prepare(int device, std::string& error) {
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_Q4_MICRO_TRACE_BUILD) && STRATA_Q4_MICRO_TRACE_BUILD
    using namespace micro_trace_detail;
    int previous = -1;
    try {
        std::lock_guard<std::mutex> lock(registry_mutex);
        if (device < 0 || device > 3 || owners[device]) throw std::runtime_error("expected one owner per GPU");
        check(cudaGetDevice(&previous), "get previous device");
        check(cudaSetDevice(device), "set trace device");
        auto o = std::make_unique<Owner>();
        check(cudaMalloc(reinterpret_cast<void**>(&o->records), Capacity * sizeof(Record)), "trace records");
        check(cudaMalloc(reinterpret_cast<void**>(&o->control), sizeof(Control)), "trace control");
        Control control{}; control.records = o->records;
        check(cudaMemcpy(o->control, &control, sizeof(control), cudaMemcpyHostToDevice), "trace control init");
        check(cudaHostAlloc(reinterpret_cast<void**>(&o->host), sizeof(Mailbox), cudaHostAllocMapped), "clock mailbox");
        check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&o->mapped), o->host, 0), "clock mailbox map");
        check(cudaStreamCreateWithFlags(&o->stream, cudaStreamNonBlocking), "clock stream");
        timespec res{};
        if (clock_getres(CLOCK_MONOTONIC_RAW, &res)) throw std::runtime_error("clock_getres failed");
        o->resolution_ns = static_cast<unsigned long long>(res.tv_sec) * 1000000000ull + res.tv_nsec;
        calibrate(*o, 0);
        check(cudaMemcpyToSymbol(device_control, &o->control, sizeof(o->control), 0, cudaMemcpyHostToDevice), "trace bind");
        owners[device] = std::move(o);
        check(cudaSetDevice(previous), "restore trace device");
        return true;
    } catch (const std::exception& e) {
        if (previous >= 0) cudaSetDevice(previous);
        error = std::string("micro trace prepare: ") + e.what(); return false;
    }
#else
    (void)device; error = "micro trace is not compiled; configure STRATA_QWEN4_MICRO_TRACE=ON for a diagnostic build"; return false;
#endif
}
void qwen4_micro_trace_phase(MicroTracePhase phase, int group, const int32_t* position, void* stream) {
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_Q4_MICRO_TRACE_BUILD) && STRATA_Q4_MICRO_TRACE_BUILD
    micro_trace_detail::phase_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(int(phase), group, position);
#else
    (void)phase; (void)group; (void)position; (void)stream;
#endif
}
void qwen4_micro_trace_finish(int device) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_Q4_MICRO_TRACE_BUILD) && STRATA_Q4_MICRO_TRACE_BUILD
    using namespace micro_trace_detail;
    int previous = -1;
    try {
        std::lock_guard<std::mutex> lock(registry_mutex);
        if (device < 0 || device > 3 || !owners[device]) return;
        check(cudaGetDevice(&previous), "get finish device");
        check(cudaSetDevice(device), "set finish device");
        Owner& o = *owners[device];
        calibrate(o, 1);
        Control c{};
        check(cudaMemcpy(&c, o.control, sizeof(c), cudaMemcpyDeviceToHost), "read trace control");
        std::vector<Record> records(std::min(c.count, Capacity));
        if (!records.empty()) check(cudaMemcpy(records.data(), o.records, records.size() * sizeof(Record), cudaMemcpyDeviceToHost), "read trace records");
        std::fprintf(stderr, "Q4TRACE meta gpu=%d version=1 nominal_khz=%d resolution_ns=%llu capacity=%u stride=%u focus=%u windows=%u count=%u dropped=%u\n",
                     device, o.nominal_khz, o.resolution_ns, Capacity, Stride, FocusWindow, c.window, c.count, c.dropped);
        for (const auto& b : o.brackets)
            std::fprintf(stderr, "Q4TRACE cal gpu=%d side=%d ordinal=%d before=%llu tick=%llu after=%llu\n",
                         device, b.side, b.ordinal, b.before, b.tick, b.after);
        for (const auto& r : records)
            std::fprintf(stderr, "Q4TRACE sample gpu=%d begin=%llu end=%llu pos=%d group=%d kind=%d variant=%d block=%d n_in=%d n_out=%d cols=%d rows=%d window=%d\n",
                         device, r.begin, r.end, r.position, r.group, r.kind, r.variant, r.block, r.n_in, r.n_out, r.columns, r.rows, r.window);
        Control* empty = nullptr;
        check(cudaMemcpyToSymbol(device_control, &empty, sizeof(empty), 0, cudaMemcpyHostToDevice), "trace unbind");
        owners[device].reset();
        check(cudaSetDevice(previous), "restore finish device");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Q4TRACE error gpu=%d message=%s\n", device, e.what());
        if (device >= 0 && device < 4 && cudaSetDevice(device) == cudaSuccess) {
            Control* empty = nullptr;
            cudaMemcpyToSymbol(device_control, &empty, sizeof(empty), 0, cudaMemcpyHostToDevice);
            owners[device].reset();
        }
        if (previous >= 0) cudaSetDevice(previous);
    }
#else
    (void)device;
#endif
}
}
