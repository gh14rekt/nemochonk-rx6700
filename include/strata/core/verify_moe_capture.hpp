#pragma once
#include "strata/core/verify_hc_capture.hpp"
// Bounded, opt-in Qwen4 verifier fixtures. The graph copies a selected layer's
// inputs before its scratch is reused; the host exports only after the existing
// window completion. Diagnostic runs include copy/file overhead, never clean TG.
#include <cuda_runtime.h>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>
#include <unistd.h>

namespace strata::core {
class VerifyMoeCapture {
public:
    VerifyMoeCapture() = default;
    ~VerifyMoeCapture() {
        if (data_) {
            int previous = device_;
            cudaGetDevice(&previous);
            if (previous != device_) cudaSetDevice(device_);
            cudaFree(data_);
            if (previous != device_) cudaSetDevice(previous);
        }
    }
    VerifyMoeCapture(const VerifyMoeCapture&) = delete;
    VerifyMoeCapture& operator=(const VerifyMoeCapture&) = delete;

    bool init(int device, int lb, int le, int n, int ff, int k, int ne,
              int max_t, bool ordinary, std::string& err) {
        if (!hc_.init(device,lb,le,n,max_t,ordinary&&ff==512&&k==8&&ne==256,err)) return false;
        const char* dir = std::getenv("STRATA_Q4_VERIFY_CAPTURE_DIR");
        if (!dir || !*dir) return true;
        if (!ordinary || n != 2048 || ff != 512 || k != 8 || ne != 256 || max_t > 8) {
            err = "verify MoE capture requires ordinary Qwen4 N2048/FF512/K8/NE256, max T<=8";
            return false;
        }
        auto integer = [&](const char* key, int fallback, int low, int high, int& out) {
            const char* v = std::getenv(key);
            if (!v) { out = fallback; return true; }
            char* end = nullptr; errno = 0;
            const long x = std::strtol(v, &end, 10);
            if (!*v || !end || *end || errno || x < low || x > high) {
                err = std::string("verify MoE capture invalid ") + key;
                return false;
            }
            out = int(x); return true;
        };
        if (!integer("STRATA_Q4_VERIFY_CAPTURE_T", 0, 0, 8, wanted_t_) ||
            !integer("STRATA_Q4_VERIFY_CAPTURE_WINDOWS", 16, 1, 256, limit_) ||
            !integer("STRATA_Q4_VERIFY_CAPTURE_SKIP", 8, 0, 1000000, skip_) ||
            !integer("STRATA_Q4_VERIFY_CAPTURE_EVERY", 1, 1, 1000000, every_)) return false;
        const char* list = std::getenv("STRATA_Q4_VERIFY_CAPTURE_LAYERS");
        std::string layers = list ? list : "0,3,20,23,32,39";
        std::set<int> selected;
        size_t at = 0;
        do {
            const size_t end = layers.find(',', at);
            const std::string item = layers.substr(at, end == std::string::npos ? end : end - at);
            char* tail = nullptr; errno = 0;
            const long l = std::strtol(item.c_str(), &tail, 10);
            if (item.empty() || !tail || *tail || errno || l < 0 || l >= 40 || !selected.insert(int(l)).second) {
                err = "verify MoE capture invalid or duplicate layer"; return false;
            }
            if (end == std::string::npos) break;
            at = end + 1;
        } while (true);
        for (int l : selected) if (l >= lb && l < le) layers_.push_back(l);
        if (layers_.empty()) return true;
        dir_ = dir; device_ = device; lb_ = lb; le_ = le; n_ = n; k_ = k;
        instance_ = ++next_instance_;
        ff_ = ff; ne_ = ne; max_t_ = max_t;
        stride_ = size_t(max_t_) * (3 * n_ + 2 * k_ + 1) * sizeof(float);
        if (cudaMalloc((void**)&data_, stride_ * layers_.size()) != cudaSuccess ||
            cudaMemset(data_, 0, stride_ * layers_.size()) != cudaSuccess) {
            err = "verify MoE capture device allocation/initialization failed"; return false;
        }
        configs_.resize(layers_.size());
        std::fprintf(stderr, "VERIFY_MOE_CAPTURE enabled device=%d owners=[%d,%d) layers=%zu maxT=%d bytes=%zu limit_per_T=%d skip_per_T=%d every=%d; DIAGNOSTIC_TIMING_ONLY\n",
            device_, lb_, le_, layers_.size(), max_t_, stride_ * layers_.size(), limit_, skip_, every_);
        return true;
    }

    bool record(int layer, int T, int tb, int count, int groups, bool eligible,
                bool shared_gated, bool resident, const float* x, const int32_t* ids,
                const float* weights, const float* shared, const float* shared_gate,
                const float* output, cudaStream_t stream, std::string& err) {
        if (!data_ || !eligible || (wanted_t_ && wanted_t_ != T)) return true;
        size_t li = 0; while (li < layers_.size() && layers_[li] != layer) ++li;
        if (li == layers_.size()) return true;
        if (T < 1 || T > max_t_ || tb < 0 || count < 1 || tb + count > T) {
            err = "verify MoE capture invalid recorded extent"; return false;
        }
        Config& cfg = configs_[li][T][resident ? 1 : 0];
        if (tb == 0) cfg = {};
        cfg.groups = groups; cfg.resident = resident;
        for (int t = tb; t < tb + count; ++t) if (shared_gated) cfg.gated_mask |= 1u << t;
        uint8_t* d = data_ + li * stride_;
        const size_t xn = size_t(max_t_) * n_ * 4, ik = size_t(max_t_) * k_ * 4;
        auto cp = [&](size_t off, const void* src, size_t bytes) {
            if (cudaMemcpyAsync(d + off, src, bytes, cudaMemcpyDeviceToDevice, stream) == cudaSuccess) return true;
            err = "verify MoE capture graph copy failed"; return false;
        };
        const size_t ro = size_t(tb) * n_ * 4, io = size_t(tb) * k_ * 4;
        if (!cp(ro, x, size_t(count) * n_ * 4) ||
            !cp(xn + io, ids, size_t(count) * k_ * 4) ||
            !cp(xn + ik + io, weights, size_t(count) * k_ * 4) ||
            !cp(xn + 2 * ik + ro, shared, size_t(count) * n_ * 4) ||
            !cp(2 * xn + 2 * ik + size_t(max_t_) * 4 + ro, output, size_t(count) * n_ * 4)) return false;
        if (shared_gated) {
            if (!cp(2 * xn + 2 * ik + size_t(tb) * 4, shared_gate, size_t(count) * 4)) return false;
        } else if (cudaMemsetAsync(d + 2 * xn + 2 * ik + size_t(tb) * 4, 0, size_t(count) * 4, stream) != cudaSuccess) {
            err = "verify MoE capture gate initialization failed"; return false;
        }
        cfg.recorded = true;
        return true;
    }

    // Called after the graph has completed, once per serial/pipelined window.
    // head_sampling=false identifies prompt-tail windows and is excluded.
    bool finish(int T, int64_t pos, const int32_t* tokens, bool head_sampling, bool resident,
                cudaStream_t stream, std::string& err) {
        if (!hc_.finish(T,pos,tokens,head_sampling,stream,err)) return false;
        if (!data_ || !head_sampling || T < 1 || T > max_t_ || (wanted_t_ && wanted_t_ != T)) return true;
        const int64_t window = ++window_;
        const int64_t seen = seen_[T]++;
        if (seen < skip_ || (seen - skip_) % every_ || written_[T] >= limit_) return true;
        std::vector<uint8_t> host(stride_ * layers_.size());
        if (cudaMemcpyAsync(host.data(), data_, host.size(), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            err = "verify MoE capture export copy/synchronize failed"; return false;
        }
        const size_t xn = size_t(max_t_) * n_ * 4, ik = size_t(max_t_) * k_ * 4;
        for (size_t li = 0; li < layers_.size(); ++li) {
            const Config& cfg = configs_[li][T][resident ? 1 : 0];
            if (!cfg.recorded) { err = "verify MoE capture no recorded layer"; return false; }
            const std::string path = dir_ + "/moe-p" + std::to_string(getpid()) + "-d" + std::to_string(device_) +
                "-v" + std::to_string(instance_) + "-l" + std::to_string(layers_[li]) + "-w" + std::to_string(window) + "-t" + std::to_string(T) + ".bin";
            std::FILE* file = std::fopen(path.c_str(), "wbx");
            if (!file) { err = "verify MoE capture create " + path + ": " + std::strerror(errno); return false; }
            const char magic[8] = {'Q','4','M','O','C','A','P','1'};
            const int64_t header[17] = {1, device_, lb_, le_, layers_[li], T, n_, k_, window, pos,
                max_t_, cfg.groups, int64_t(cfg.gated_mask) | (int64_t(cfg.resident) << 16), ne_, ff_, int64_t(getpid()), int64_t(instance_)};
            const uint8_t* p = host.data() + li * stride_;
            auto wr = [&](const void* src, size_t bytes) { return std::fwrite(src, 1, bytes, file) == bytes; };
            const bool ok = wr(magic, sizeof magic) && wr(header, sizeof header) &&
                wr(p, size_t(T) * n_ * 4) && wr(p + xn, size_t(T) * k_ * 4) &&
                wr(p + xn + ik, size_t(T) * k_ * 4) && wr(p + xn + 2 * ik, size_t(T) * n_ * 4) &&
                wr(p + 2 * xn + 2 * ik, size_t(T) * 4) &&
                wr(p + 2 * xn + 2 * ik + size_t(max_t_) * 4, size_t(T) * n_ * 4) &&
                wr(tokens, size_t(T) * 4);
            const int closed = std::fclose(file);
            if (!ok || closed) { err = "verify MoE capture write/close failed: " + path; return false; }
            std::fprintf(stderr, "VERIFY_MOE_CAPTURE device=%d layer=%d window=%lld pos=%lld T=%d groups=%d flags=%lld file=%s\n",
                device_, layers_[li], (long long)window, (long long)pos, T, cfg.groups, (long long)header[12], path.c_str());
        }
        ++written_[T];
        return true;
    }

    VerifyHcCapture& hc() { return hc_; }

private:
    VerifyHcCapture hc_;
    inline static std::atomic<uint64_t> next_instance_{0};
    uint64_t instance_ = 0;
    struct Config { bool recorded = false, resident = false; int groups = 0; uint32_t gated_mask = 0; };
    std::string dir_;
    int device_ = -1, lb_ = 0, le_ = 0, n_ = 0, ff_ = 0, k_ = 0, ne_ = 0, max_t_ = 0;
    int wanted_t_ = 0, limit_ = 0, skip_ = 0, every_ = 1;
    int64_t window_ = 0;
    std::array<int64_t, 9> seen_{}, written_{};
    std::vector<int> layers_;
    std::vector<std::array<std::array<Config, 2>, 9>> configs_;
    size_t stride_ = 0;
    uint8_t* data_ = nullptr;
};
} // namespace strata::core
