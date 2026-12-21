#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

namespace strata::core {
struct VerifyHits;

// STRATA_Q4_EP_WINDOW=1: each PP4 owner runs beside foreign peer graphs
// for its ten-layer stage. Peers drain before the next owner starts; no GPU
// hosts an owner graph and a waiting peer graph at the same time.
// PP4 owner graphs keep every other operator/state.
// Original banks remain resident for prefill; each rank duplicates only its
// shard of foreign-layer banks. Initially T1 stays on the local path.
// STRATA_Q4_EP_RANKS=2 selects adjacent pairs and one helper per owner;
// missing or exact4 retains all four ranks and three helpers per owner.
class Qwen4EpWindow {
public:
    struct Stage {
        int device = -1, layer_begin = -1, layer_end = -1, max_t = 0;
        const VerifyHits* hits = nullptr;
        bool eligible = false;
    };
    Qwen4EpWindow();
    ~Qwen4EpWindow();
    Qwen4EpWindow(const Qwen4EpWindow&) = delete;
    Qwen4EpWindow& operator=(const Qwen4EpWindow&) = delete;
    static bool requested();
    bool enabled() const;
    bool active(int T) const;
    bool running(int T) const;
    bool setup(const std::array<Stage, 4>& stages, std::string& err);
    bool capture(int T, std::string& err);
    bool validate_owner_graph(int owner, int T, void* graph, std::string& err) const;
    bool check_capacity(std::string& err) const;
    bool launch(int T, std::string& err);
    bool launch_stage(int owner, int T, std::string& err);
    bool finish_stage(int owner, std::string& err);
    bool publish(int layer, int T, const void* q8, const int32_t* ids, void* stream, std::string& err);
    bool owner(int layer, int T, const void* q8, const int32_t* ids, void* scratch, void* stream, std::string& err);
    bool join(int layer, void* stream, std::string& err);
    float* parts(int owner) const;
    bool finish(std::string& err);
    void signal();
    bool drain(int timeout_ms);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
    std::atomic<uint32_t*> cancel_{nullptr};
};
} // namespace strata::core
