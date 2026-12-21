#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
namespace strata::prefill { class Gemm; namespace mmq { class Context; } }
namespace strata::kernels {
// Replicated producers/consumers around the two owned-layer exchanges. Every
// rank receives the same R and reduced partials; it retains its own weights
// and scratch. Shared is added ONCE after the routed rank reduction.
struct Qwen4EP4HcWeights {
    const uint16_t *down=nullptr,*up=nullptr,*inject=nullptr;
    const float* norm=nullptr;
};
struct Qwen4EP4BodyWeights {
    Qwen4EP4HcWeights hc[2];
    const uint16_t *router=nullptr,*shared_gate_scalar=nullptr;
    const void *shared_gate=nullptr,*shared_up=nullptr,*shared_down=nullptr; // native Q8_0
};
struct Qwen4EP4BodyScratch {
    float *xn=nullptr,*lo=nullptr,*gated=nullptr,*rs=nullptr,*inject[2]={},*mixed=nullptr;
    uint16_t *xn16=nullptr,*lo16=nullptr,*mixed16=nullptr;
    unsigned* hc_sync=nullptr;
    float *logits=nullptr,*probabilities=nullptr,*shared_g=nullptr,*shared_u=nullptr,*shared_h=nullptr;
    float *shared_scalar=nullptr,*shared=nullptr,*block_output=nullptr;
    int32_t *ids=nullptr,*bounds=nullptr,*identity=nullptr;
    void *xq=nullptr,*hq=nullptr;
    int capacity=0;
};
size_t qwen4_ep4_body_scratch_bytes(int max_tokens);
bool qwen4_ep4_body_bind(void* arena,size_t bytes,int max_tokens,Qwen4EP4BodyScratch&);
// Caller initializes hc_sync[64] to zero once and joins initialization before
// capture. Half0 reads R without a pending write; half1 folds mixer_output into
// R with half0's injection before reading. R[T,8192] is caller-owned.
// Narrow uses the existing BF16/F32 HC; bulk uses original BF16/HPA GEMMs.
bool qwen4_ep4_hc(const Qwen4EP4BodyWeights&,const Qwen4EP4BodyScratch&,int half,
                 float* R,const float* mixer_output,int tokens,prefill::Gemm* bulk,
                 void* stream,std::string& error);
// Original BF16 weights and F32 activations, native top8. All four replicas
// must produce bit-identical ids/probabilities; the harness checks all bytes.
bool qwen4_ep4_router(const Qwen4EP4BodyWeights&,const Qwen4EP4BodyScratch&,
                     int tokens,void* stream,std::string& error);
// Complete native Q8_0 shared operator, including its independent scalar gate.
// T<=8 MMVQ; bulk uses warmed MMQ and its own explicit activation semantics.
bool qwen4_ep4_shared(const Qwen4EP4BodyWeights&,const Qwen4EP4BodyScratch&,
                     int tokens,prefill::mmq::Context* bulk,void* stream,std::string& error);
// Adds shared once to routed_sum, then the final HC write into R. This consumer
// is part of layer timing and executes before any accepted-state commit.
bool qwen4_ep4_finish_body(const Qwen4EP4BodyScratch&,const float* routed_sum,float* R,
                          int tokens,void* stream,std::string& error);
}
