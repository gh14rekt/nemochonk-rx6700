#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

namespace strata::core {
struct VerifyHits;

// Experimental STRATA_Q4_EP_HELPER=1. PP4 keeps all original banks and state;
// the paired GPU duplicates odd experts and returns their original FP32 slots.
class Qwen4EpHelper {
public:
    Qwen4EpHelper();
    ~Qwen4EpHelper();
    Qwen4EpHelper(const Qwen4EpHelper&) = delete;
    Qwen4EpHelper& operator=(const Qwen4EpHelper&) = delete;
    static bool requested();
    bool enabled() const;
    bool setup(int device, int layer_begin, int layer_end, int max_t,
               const VerifyHits& hits, bool eligible, std::string& err);
    bool capture(int T, std::string& err);
    bool launch(int T, const VerifyHits& hits, bool eligible, std::string& err);
    bool publish(int layer, int T, const void* q8, const int32_t* ids, void* stream, std::string& err);
    bool owner(int layer, int T, const void* q8, const int32_t* ids, void* scratch, void* stream, std::string& err);
    bool join(int layer, void* stream, std::string& err);
    bool finish(std::string& err);
    void signal();
    bool drain(int timeout_ms);
    float* parts() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
    // The watchdog only touches this published host pointer; it never asks HIP
    // to schedule a release behind a waiting kernel.
    std::atomic<uint32_t*> cancel_{nullptr};
};
} // namespace strata::core
