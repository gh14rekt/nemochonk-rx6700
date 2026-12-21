#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace strata::core {
// Four physical gfx906 devices, one ordered stream per device. Each phase
// publishes an optional [tokens,2048] FP32 partial, but ALL FOUR producers
// release/acquire every phase. Reduction is RN32 ((p0+p1)+(p2+p3)).
//
// Two inbox slots are sufficient: release(p+1) follows consumption(p) on
// each rank's stream. Before publishing(p+2), that stream acquired every
// release(p+1), so every reader of slot(p) has finished. An inactive QSA
// producer still signals; the payload mask never changes the barrier mask.
//
// This object owns transport allocations, not graphs, streams, or operands.
// All graph replay goes through begin()/finish(). begin() advances an epoch
// after the prior four streams drain; RESET does not reset epoch or flags.
// Destroy all dependent graphs before destruction. No product dispatch yet.
// Host operations are serialized, except cancel() may interrupt on another
// host thread while the object remains alive. Stop that caller before destroy.
class Qwen4EP4Exchange {
public:
    Qwen4EP4Exchange();
    ~Qwen4EP4Exchange();
    Qwen4EP4Exchange(const Qwen4EP4Exchange&) = delete;
    Qwen4EP4Exchange& operator=(const Qwen4EP4Exchange&) = delete;
    bool init(const std::array<void*,4>& ordered_streams, int max_tokens,
              int phases_per_replay, std::string& error, bool bulk_dma = false);
    // Explicit transport option only: T>8 uses captured DeviceToDevice copies
    // on each source stream. T<=8 retains the original publish kernel. Callers
    // must census every captured graph before launch: four memcpy nodes per
    // active producer per bulk phase, no children hiding additional copies.
    // Capture ONLY, in strictly increasing phase order 0..phases-1 on each
    // rank. Tokens and masks must match across all four captures. This arena
    // admits one immutable schedule; construct another for another width.
    // Inputs/outputs are disjoint from the arena and each other.
    bool record(int rank, int phase, int tokens, unsigned active_mask,
                const float* partial, float* output, std::string& error);
    // Called after all four captures ended successfully. Enforces complete
    // ordered phase inventories and closes further record calls permanently.
    bool seal(std::string& error);
    bool begin(std::string& error);
    bool finish(std::string& error);
    void cancel();
    uint64_t generation() const;
    size_t resident_bytes_per_rank() const;
    static constexpr size_t inbox_bytes(int tokens) {
        return size_t(2)*4*2048*sizeof(float)*size_t(tokens);
    }
private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};
}
