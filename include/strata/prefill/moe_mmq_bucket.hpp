// Exact, whole-layer Qwen4 resident MMQ. No device allocation or ownership change.
#pragma once
#include "strata/prefill/moe_mmq.hpp"

namespace strata::prefill::mmq {
constexpr int kQwen4BucketExperts = 256;
constexpr int kQwen4BucketWidths = 11;

enum Qwen4BucketExclusion : uint32_t {
    kBucketBorrow = 1u << 0, kBucketLoop = 1u << 1,
    kBucketPeer = 1u << 2, kBucketCpu = 1u << 3,
    kBucketHelper = 1u << 4, kBucketStreamed = 1u << 5,
    kBucketHalfIo = 1u << 6,
};

// Host mirrors and existing allocations only. weights/room are indexed by the
// model's expert ID; order and bounds preserve the original groups of <=16.
// local_map_verified means every slot was checked against ExpertCache::slot_of,
// slots(), and slot_room(), including experts not selected by this chunk.
struct Qwen4BucketRequest {
    int64_t tokens = 0, capacity_tokens = 0;
    int n_embd = 0, n_ff = 0, n_expert = 0, n_used = 0, n_layers = 0;
    int gu_type = -1, down_type = -1;
    size_t up_off = 0, down_off = 0, blob_bytes = 0, tail_off = 0;
    bool native = false, local_map_verified = false;
    uint32_t exclusions = 0;
    const int32_t *counts = nullptr, *order = nullptr, *offsets = nullptr, *host_bounds = nullptr;
    size_t counts_count = 0, order_count = 0, offsets_count = 0, bounds_count = 0;
    const uint8_t* weights[kQwen4BucketExperts] = {};
    size_t room[kQwen4BucketExperts] = {};
    const void* cache_begin = nullptr;
    size_t cache_bytes = 0;
    const void* region_begin = nullptr;
    size_t region_bytes = 0;
    const void* xq = nullptr;
    void* hq = nullptr;
    float *gu = nullptr, *h = nullptr, *down = nullptr;
    const int32_t *bounds = nullptr, *ids = nullptr;
    int64_t ids_rows = 0;
};

struct Qwen4BucketLaunch {
    LaunchReceipt tile;
    int type = -1, w_rows = 0, w_cols = 0;
    uint64_t launches = 0, full_groups = 0, tail_groups = 0, experts = 0;
};
struct Qwen4BucketReceipt {
    Qwen4BucketLaunch gu[kQwen4BucketWidths], down[kQwen4BucketWidths];
};
enum class Qwen4BucketPhase { GateUp, Down };
struct Qwen4BucketHooks {
    void* context = nullptr;
    void (*phase)(void*, Qwen4BucketPhase, void* stream) = nullptr;
};

bool qwen4_bucket_requested();
// false means no device operation or diagnostic callback was submitted: the
// original grouped fallback may run. Both products are preflighted first.
// A device launch failure is fatal, as on the existing MMQ path, never fallback.
bool try_qwen4_bucket(const Qwen4BucketRequest&, void* stream,
                      const Qwen4BucketHooks& = {}, Qwen4BucketReceipt* = nullptr);
} // namespace strata::prefill::mmq
