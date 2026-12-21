#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace strata::core {
class WeightTable;
class NativeHead;
struct ModelGeometry;

// STRATA_Q4_DENSE_PEERS=1: four-way output-row partition of the Q8 dense
// projections. Each dot keeps the original full input and wave64 reduction.
// State, norms, attention, recurrence and original PP4 weights remain local.
class Qwen4DensePeers {
public:
    Qwen4DensePeers();
    ~Qwen4DensePeers();
    Qwen4DensePeers(const Qwen4DensePeers&) = delete;
    Qwen4DensePeers& operator=(const Qwen4DensePeers&) = delete;
    static bool requested();
    static bool selective_requested();
    bool enabled() const;
    bool selective() const;
    bool active(int T) const;
    bool out_active(int T) const;
    // Allocate once before owner/commit capture. Full history/max-T strides
    // survive; the helper owns these buffers, the verifier owns its old arena.
    bool prepare_outputs(int device, int max_t, size_t qkv_words, size_t qfull_words,
                         size_t z_words, size_t head_words, float*& qkv, float*& qfull,
                         float*& z, float*& logits, std::string& err);
    bool check_capacity(std::string& err) const;
    bool validate_owner_graph(int T, void* graph, std::string& err) const;
    bool setup(int device, int layer_begin, int layer_end, int max_t,
               const WeightTable& weights, const ModelGeometry& geometry, const NativeHead* head,
               bool eligible, std::string& err);
    bool capture(int T, std::string& err);
    bool launch(int T, bool eligible, std::string& err);
    // front: QKV/Z for GDN, Q/K/V for QSA. The unused third output is null.
    bool front(int layer, int T, const void* q8, float* a, float* b, float* c,
               void* stream, std::string& err);
    bool out(int layer, int T, const void* q8, float* result, void* stream, std::string& err);
    bool head(int T, const void* q8, float* logits, void* stream, std::string& err);
    bool finish(std::string& err);
    void signal();
    bool drain(int timeout_ms);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
    std::atomic<uint32_t*> cancel_{nullptr};
    bool record(int phase, int T, const void* q8, float* a, float* b, float* c,
                void* stream, std::string& err);
};
} // namespace strata::core
