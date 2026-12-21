#pragma once
// Opt-in diagnostic fixtures only; no arithmetic or dispatch changes.
// Copies synchronize the owner stream: capture runs are never clean timings.
#include <cuda_runtime.h>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace strata::prefill::q4_dense_diag {
enum Role { mixed_f16 = 0, mixed_bf16 = 1, out_f16 = 2 };
inline bool capture(const uint16_t* x, Role role, int64_t layer, int device,
                    int64_t t, int64_t k, int64_t ld, int64_t pos,
                    bool ordinary_layout, cudaStream_t stream, std::string& err) {
    static const char* dir = std::getenv("STRATA_Q4_DENSE_CAPTURE_DIR");
    if (!dir || !dir[0] || (layer != 0 && layer != 3) || pos != 0) return true;
    static const int64_t wanted_t = [] {
        const char* v = std::getenv("STRATA_Q4_DENSE_CAPTURE_T");
        return v ? std::strtoll(v, nullptr, 10) : int64_t(0);
    }();
    if (wanted_t && wanted_t != t) return true;
    if (!ordinary_layout || !x || (t != 2560 && t != 4096) ||
        (role == out_f16 ? k != 4096 : k != 2048) || (ld && ld != k)) {
        err = "dense capture requires packed Qwen4 T2560/4096 FP16 or ordinary BF16 inputs";
        return false;
    }
    static std::mutex lock;
    static bool done[2][3] = {};
    std::lock_guard<std::mutex> guard(lock);
    const unsigned li = layer == 3;
    if (done[li][role]) return true;
    std::vector<uint16_t> host(size_t(t) * k);
    const size_t bytes = host.size() * sizeof(uint16_t);
    if (cudaMemcpyAsync(host.data(), x, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "dense capture copy/synchronize failed";
        return false;
    }
    const char* kind = role == mixed_bf16 ? "bf16" : "f16";
    const char* name = role == out_f16 ? "out" : "mixed";
    const std::string path = std::string(dir) + "/dense_l" + std::to_string(layer) +
        "_" + name + "_t" + std::to_string(t) + "_k" + std::to_string(k) + "." + kind;
    std::FILE* file = std::fopen(path.c_str(), "wbx");
    if (!file) { err = "dense capture create " + path + ": " + std::strerror(errno); return false; }
    const bool written = std::fwrite(host.data(), 1, bytes, file) == bytes;
    const int closed = std::fclose(file);
    if (!written || closed != 0) { err = "dense capture write/close failed: " + path; return false; }
    done[li][role] = true;
    std::fprintf(stderr, "DENSE_CAPTURE device=%d layer=%lld role=%s type=%s pos=0 T=%lld K=%lld bytes=%zu file=%s\n",
        device, (long long)layer, name, kind, (long long)t, (long long)k, bytes, path.c_str());
    return true;
}
}
