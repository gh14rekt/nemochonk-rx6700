#pragma once
#include "strata/kernels/iq_kernels.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
namespace strata::prefill::mmq { class Context; }
namespace strata::kernels {
enum class Qwen4EP4ExpertMath { Original, PhaseVerifierG16, PhasePromptG32 };
// Whole immutable experts only: local slot=e/4, owner=e%4. No original PP bank
// duplicate and no exchange of GU rows, hidden activations, or expert slots.
struct Qwen4EP4ExpertBank {
    const uint8_t* data=nullptr;
    size_t bytes=0;
    NativeExpertLayout layout{};
    int rank=-1;
    // Phase banks replace original Q4_K/Q5_K blobs; their layout field records
    // the admitted original geometry. No original bank must stay resident.
    Qwen4EP4ExpertMath math=Qwen4EP4ExpertMath::Original;
};
struct Qwen4EP4ExpertPlan {
    unsigned long long pointer[64];
    int32_t start[65],counts[4]; // 64 groups, owned entries, invalid route, reserved
    int32_t dst[4096],token[4096]; // ascending original top8 slots within each expert
};
struct Qwen4EP4ExpertScratch {
    Qwen4EP4ExpertPlan* plan=nullptr;
    void *xq=nullptr,*hq=nullptr,*native=nullptr;
    float *gu=nullptr,*hidden=nullptr,*parts=nullptr;
    int32_t* identity=nullptr;
    int capacity=0;
};
size_t qwen4_ep4_expert_scratch_bytes(int max_tokens);
bool qwen4_ep4_expert_bind(void* arena,size_t bytes,int max_tokens,Qwen4EP4ExpertScratch&);
// Capturable complete routed operator, excluding router/shared and exchange.
// T<=8 native grouped, T>8 original resident MMQ tables in four fixed groups of
// 16 local experts. The latter admits dynamic device routes without host sync;
// rectangular MMQ launch envelopes are explicit and measured, not assumed free.
// Bulk requires STRATA_MMQ_QWEN4_RESIDENT=1 and compact=0 (no host bounds).
// Outputs original route slots locally, then deterministic rank-local top8.
// Caller checks plan.counts[2]==0 after completion and never commits on error.
bool qwen4_ep4_experts(const Qwen4EP4ExpertBank&,const Qwen4EP4ExpertScratch&,
                      const float* input,const int32_t* ids,const float* probabilities,
                      float* partial,int tokens,prefill::mmq::Context* bulk,void* stream,std::string& error);
}
