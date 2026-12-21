#pragma once
#include "strata/kernels/rope_scaling.hpp"
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace strata::prefill::mmq { class Context; }
namespace strata::kernels {
inline constexpr const char* kQwen4EP4QsaMath = "qwen4-ep4-qsa2-q8kv1-nativeq8-fixedg8-v1";
// One producer owns Q8/KV1, dimension256. Ranks1/2 cover the two disjoint
// global KV heads; the full four-head128 indexer is replicated, not sharded.
struct Qwen4EP4QsaWeights {
    const void *q=nullptr, *k=nullptr, *v=nullptr, *out=nullptr;
    // Original Q8_0 rows [4096,2048], [256,2048], [256,2048], [2048,2048].
    // q rows are per-head [query256 | gate256], not all-query/all-gate halves.
    const uint16_t *index_q=nullptr, *index_k=nullptr; // BF16 [512,2048], [128,2048]
    const float *q_norm=nullptr, *k_norm=nullptr;     // [256]
    const float *index_q_norm=nullptr, *index_k_norm=nullptr; // [128]
};
struct alignas(16) Qwen4EP4QsaFrontier {
    uint64_t generation=0;
    uint64_t serial=0, pending_owner=0; // authoritative across every scratch view of this State
    int32_t position=0;
    uint32_t reserved=0;
};
// Caller-owned device value. Keep immutable between produce and commit;
// retain a copy to test/reject stale transactions after another produce.
struct alignas(16) Qwen4EP4QsaTicket {
    uint64_t generation=0, serial=0;
    int32_t base=0, tokens=0;
    uint64_t state_cookie=0;
};
struct alignas(16) Qwen4EP4QsaControl {
    Qwen4EP4QsaTicket ticket{};
    uint64_t serial=0;
    uint32_t pending=0, status=0;
    int32_t commit_keep=0;
    uint32_t commit_valid=0;
};
struct Qwen4EP4QsaState {
    void* arena=nullptr; size_t bytes=0; int max_cells=0;
    int8_t *k=nullptr, *v=nullptr;
    uint16_t *k_scale=nullptr, *v_scale=nullptr; // four FP16 scales per cell
    int32_t* page_table=nullptr;               // identity pages of four cells
    float *tail=nullptr, *dead=nullptr, *pooled=nullptr;
    int32_t* block_pos=nullptr;
    Qwen4EP4QsaFrontier* frontier=nullptr;
};
struct Qwen4EP4QsaScratch {
    void* arena=nullptr; size_t bytes=0; int max_cells=0, capacity=0;
    void* xq=nullptr;
    float *qfull=nullptr, *qcur=nullptr, *kcur=nullptr, *vcur=nullptr;
    float *index_q=nullptr, *index_raw=nullptr, *attn=nullptr, *gated=nullptr;
    float *scores=nullptr, *attn_scratch=nullptr;
    int32_t *selected=nullptr, *steps=nullptr, *q_positions=nullptr;
    int32_t *k_positions=nullptr, *index_positions=nullptr, *commit_positions=nullptr;
    int32_t *bounds=nullptr, *row_ids=nullptr;
    float *working_tail=nullptr, *working_dead=nullptr;
    int32_t* working_block_pos=nullptr;
    Qwen4EP4QsaControl* control=nullptr;
};
// Pure checked arena layout, also used by the CPU fixture. No allocation or GPU
// operation. All fields start on256-byte boundaries. This API owns identity
// page tables; a captured/permuted cache must be imported into identity layout.
// Every operation touching a State or Scratch is serialized on one ordered
// stream, or by equivalent explicit caller ordering. pending_owner is a state
// protocol check, not an atomic lock for concurrent cross-stream operations.
namespace qwen4_ep4_qsa_layout {
inline bool cells(int n) { return n>=4 && n<=350000 && n%4==0; }
struct Cursor {
    uintptr_t base=0; size_t size=0; bool good=true;
    void* take(size_t n) {
        constexpr size_t limit=std::numeric_limits<size_t>::max();
        if (!good || size>limit-255) { good=false; return nullptr; }
        size=(size+255)&~size_t(255);
        if(n>limit-size || base>std::numeric_limits<uintptr_t>::max()-size ||
           base+size>std::numeric_limits<uintptr_t>::max()-n) { good=false; return nullptr; }
        const uintptr_t p=base+size; size+=n; return reinterpret_cast<void*>(p);
    }
    size_t total() { take(0); return good?size:0; }
};
inline size_t state(void* arena,int n,Qwen4EP4QsaState* dst) {
    if(!cells(n)) return 0;
    Cursor c{reinterpret_cast<uintptr_t>(arena)};Qwen4EP4QsaState v{};
    v.arena=arena;v.max_cells=n;
    v.k=static_cast<int8_t*>(c.take(size_t(n)*256));v.v=static_cast<int8_t*>(c.take(size_t(n)*256));
    v.k_scale=static_cast<uint16_t*>(c.take(size_t(n)*4*2));v.v_scale=static_cast<uint16_t*>(c.take(size_t(n)*4*2));
    v.page_table=static_cast<int32_t*>(c.take(size_t(n/4)*4));
    v.tail=static_cast<float*>(c.take(3*128*4));v.dead=static_cast<float*>(c.take(128*4));
    v.pooled=static_cast<float*>(c.take(size_t(n/4+1)*128*4));
    v.block_pos=static_cast<int32_t*>(c.take(4));v.frontier=static_cast<Qwen4EP4QsaFrontier*>(c.take(sizeof(Qwen4EP4QsaFrontier)));
    v.bytes=c.total();if(v.bytes&&dst)*dst=v;return v.bytes;
}
inline size_t scratch(void* arena,int n,int t,Qwen4EP4QsaScratch* dst) {
    if(!cells(n)||t<1||t>512) return 0;
    Cursor c{reinterpret_cast<uintptr_t>(arena)};Qwen4EP4QsaScratch v{};
    v.arena=arena;v.max_cells=n;v.capacity=t;
    // Native Q8_1 is2304 bytes/row; MMQ Q8 uses144-byte blocks plus128 guard blocks.
    v.xq=c.take((size_t(t)*16+128)*144);
    auto f=[&](size_t count){return static_cast<float*>(c.take(count*4));};
    auto i=[&](size_t count){return static_cast<int32_t*>(c.take(count*4));};
    v.qfull=f(size_t(t)*4096);v.qcur=f(size_t(t)*2048);
    v.kcur=f(size_t(t)*256);v.vcur=f(size_t(t)*256);
    v.index_q=f(size_t(t)*512);v.index_raw=f(size_t(t)*128);
    v.attn=f(size_t(t)*2048);v.gated=f(size_t(t)*2048);
    const size_t cap=n<2051?n:2051,blocks=size_t(n)/4+2;
    v.scores=f(size_t(t)*blocks);v.selected=i(size_t(t)*cap);
    v.attn_scratch=f(size_t(t)*(((cap+63)/64)*8*258+64));
    v.steps=i(size_t(t)*4);v.q_positions=i(size_t(t)*8);v.k_positions=i(t);
    v.index_positions=i(size_t(t)*4);v.commit_positions=i(t);v.bounds=i(2);v.row_ids=i(t);
    v.working_tail=f(3*128);v.working_dead=f(128);v.working_block_pos=i(1);
    v.control=static_cast<Qwen4EP4QsaControl*>(c.take(sizeof(Qwen4EP4QsaControl)));
    v.bytes=c.total();if(v.bytes&&dst)*dst=v;return v.bytes;
}
} // namespace qwen4_ep4_qsa_layout
inline size_t qwen4_ep4_qsa_state_bytes(int n) { return qwen4_ep4_qsa_layout::state(nullptr,n,nullptr); }
inline size_t qwen4_ep4_qsa_scratch_bytes(int n,int t) { return qwen4_ep4_qsa_layout::scratch(nullptr,n,t,nullptr); }
inline bool qwen4_ep4_qsa_bind_state(void* arena,size_t bytes,int n,Qwen4EP4QsaState& out) {
    Qwen4EP4QsaState v;const size_t need=qwen4_ep4_qsa_layout::state(arena,n,&v);
    if(!arena||(reinterpret_cast<uintptr_t>(arena)&255)||!need||bytes<need)return false;
    out=v;return true;
}
inline bool qwen4_ep4_qsa_bind_scratch(void* arena,size_t bytes,int n,int t,Qwen4EP4QsaScratch& out) {
    Qwen4EP4QsaScratch v;const size_t need=qwen4_ep4_qsa_layout::scratch(arena,n,t,&v);
    if(!arena||(reinterpret_cast<uintptr_t>(arena)&255)||!need||bytes<need)return false;
    out=v;return true;
}
// Before the first reset the caller initializes frontier/control to zero and
// joins that initialization onto the supplied nonnull ordered stream. RESET
// increments the device generation on every execution, including graph replay;
// generation overflow fails closed. Invalid KV suffix bytes are never read.
bool qwen4_ep4_qsa_reset(const Qwen4EP4QsaState&,const Qwen4EP4QsaScratch&,void* stream,std::string& error);
// No allocation or synchronization. T<=8 uses original Q8_0 native MMVQ;
// T>8 uses the caller's already-warmed MMQ context. The fixed G8 chunk and
// v2 merge consumer is identical across widths. Output is local partial[T,2048].
// One pending transaction per State and per scratch. A second produce fails closed; all
// device status values must be observed before publishing outputs/state.
// Inputs/weights must be finite and yield representable FP16 indexer/KV scales.
// Weight bases are16-byte aligned; inputs/output/keep4-byte and tickets16-byte.
bool qwen4_ep4_qsa_produce(const Qwen4EP4QsaWeights&,const Qwen4EP4QsaState&,
                          const Qwen4EP4QsaScratch&,const float* input,float* partial,
                          Qwen4EP4QsaTicket* ticket,int tokens,const RopeScaling&,
                          prefill::mmq::Context* bulk,void* stream,std::string& error);
// Applies only the kept prefix, restores canonical indexer tail/spare semantics
// and consumes the ticket even when keep=0. Stale/duplicate/invalid commits
// cannot change committed state. An invalid operation cancels pending work only
// when this scratch owns the State transaction; another scratch's work is intact.
bool qwen4_ep4_qsa_commit(const Qwen4EP4QsaWeights&,const Qwen4EP4QsaState&,
                         const Qwen4EP4QsaScratch&,const Qwen4EP4QsaTicket* ticket,
                         int tokens,const int32_t* keep,const RopeScaling&,
                         void* stream,std::string& error);
} // namespace strata::kernels
