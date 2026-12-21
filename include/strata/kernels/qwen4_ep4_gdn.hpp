#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
namespace strata::prefill::mmq { class Context; }
namespace strata::kernels {
inline constexpr const char* kQwen4EP4GdnMath="qwen4-ep4-gdn4-nativeq8-fixedrec-v1";
struct Qwen4EP4GdnWeights {
    const void *qkv=nullptr,*z=nullptr,*out=nullptr; // Q8_0 [2048,2048], [1024,2048], [2048,1024]
    const uint16_t *alpha=nullptr,*beta=nullptr;     // BF16 [8,2048]
    const float *conv=nullptr,*gamma=nullptr,*dt=nullptr,*a=nullptr; // [2048,4], [128], [8], [8]
};
struct Qwen4EP4GdnState {
    float* recurrent=nullptr; // [128,8,128], i/head/j, 131072 floats
    float* history=nullptr;   // [2048,3], channel/past, 6144 floats
};
struct Qwen4EP4GdnScratch {
    void *xq=nullptr,*yq=nullptr;
    float *qkv=nullptr,*h=nullptr,*z=nullptr,*y=nullptr,*gate=nullptr,*beta=nullptr;
    int32_t *bounds=nullptr,*ids=nullptr;
    uint32_t* status=nullptr;
    int capacity=0;
};
size_t qwen4_ep4_gdn_scratch_bytes(int max_tokens);
bool qwen4_ep4_gdn_bind(void* arena,size_t bytes,int max_tokens,Qwen4EP4GdnScratch& output);
// Additive default-off producer. Caller owns disjoint weights, state, scratch,
// input[T,2048] and output[T,2048], and one ordered nonnull stream. No allocation.
// T<=8 uses native Q8_0 MMVQ; T>8 uses the supplied warmed MMQ context. This
// phase distinction is explicit numerical semantics, not old-target equality.
// Both modes use the SAME fixed GDN convolution/gates/recurrence and never
// mutate canonical state. Ordinary bulk prefill calls commit(T) afterwards.
bool qwen4_ep4_gdn_produce(const Qwen4EP4GdnWeights&,const Qwen4EP4GdnState&,
                         const Qwen4EP4GdnScratch&,const float* input,float* partial,
                         int tokens,prefill::mmq::Context* bulk,void* stream,std::string& error);
// Replays exactly first *keep from the produced inputs into canonical state.
// keep=0 is a no-op; invalid keep writes status=1 and leaves state unchanged.
// A caller must read status after completion and reject that replay on nonzero.
// Rejected suffix rows are never committed. No caller may overwrite scratch
// between produce and commit; next window starts after commit completion.
bool qwen4_ep4_gdn_commit(const Qwen4EP4GdnState&,const Qwen4EP4GdnScratch&,
                        int tokens,const int32_t* keep,void* stream,std::string& error);
// Explicit research entry points; no ordinary dispatch changes. Profiles separate
// the actual 64-thread commit launch bound from local Q8 R2 row reuse.
// Each profile must qualify its own T1/window/accepted-prefix arithmetic.
enum class Qwen4EP4GdnNarrowProfile : unsigned { Baseline=0, CommitBounded=1, Rows2=2, Rows2CommitBounded=3 };
// Optional host-side graph-construction diagnostics only. Produce marks 0..9;
// commit appends 10..11. A null callback emits no event nodes. The caller owns
// callback context lifetime, stream consistency, and external event record flags.
struct Qwen4EP4GdnMarks { void* user=nullptr; void (*mark)(void*,unsigned,void*)=nullptr; };
bool qwen4_ep4_gdn_produce_narrow(const Qwen4EP4GdnWeights&,const Qwen4EP4GdnState&,
                                const Qwen4EP4GdnScratch&,const float* input,float* partial,
                                int tokens,Qwen4EP4GdnNarrowProfile,const Qwen4EP4GdnMarks*,
                                void* stream,std::string& error);
bool qwen4_ep4_gdn_commit_narrow(const Qwen4EP4GdnState&,const Qwen4EP4GdnScratch&,
                               int tokens,const int32_t* keep,Qwen4EP4GdnNarrowProfile,
                               const Qwen4EP4GdnMarks*,void* stream,std::string& error);
}
