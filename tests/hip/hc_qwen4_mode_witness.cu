// Only qwen4_hc_parity links this translation unit. The measured production
// object has neither the compile-time hooks nor these diagnostic device globals.
#include "hc_qwen4_mode_witness.hpp"
#include <hip/hip_runtime.h>
#include <vector>

namespace strata::test::hc_component::mode_internal {
__device__ ModeRecord* records;
__device__ unsigned requested;
__device__ __forceinline__ uint32_t enter() {
    uint32_t saved;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_MODE, 0, 32)" : "=s"(saved));
    const uint32_t next=__builtin_amdgcn_readfirstlane(requested);
    // This is untimed test instrumentation. Delay conservatively after each
    // write; readback and restoration are checked for every actual wave.
    asm volatile("s_setreg_b32 hwreg(HW_REG_MODE, 0, 2), %0\n\ts_nop 4"
                 :: "s"(next) : "memory");
    return saved;
}
__device__ __forceinline__ void leave(uint32_t saved, uint32_t observed, bool allows) {
    const uint32_t old=saved&3u;
    asm volatile("s_setreg_b32 hwreg(HW_REG_MODE, 0, 2), %0\n\ts_nop 4"
                 :: "s"(old) : "memory");
    uint32_t restored;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_MODE, 0, 32)" : "=s"(restored));
    if ((threadIdx.x&63u)==0) {
        const size_t index=(size_t(blockIdx.y)*gridDim.x+blockIdx.x)*4+threadIdx.x/64;
        records[index]={saved,observed,restored,unsigned(allows),0x48435041u};
    }
}
}

// Keep a separate namespace so the original production object remains the only
// source of hc::down/down_weights_hpa in actual parity and clean timing. The
// source inclusion preserves the kernel signature, metadata ABI, guard and all
// arithmetic bodies; only the two test hooks exist in this compilation.
#define qwen4_hc qwen4_hc_mode_test
#define STRATA_HC_HPA_TEST_ENTER const uint32_t witness_saved=::strata::test::hc_component::mode_internal::enter();
#define STRATA_HC_HPA_TEST_LEAVE ::strata::test::hc_component::mode_internal::leave(witness_saved,mode,qwen4_hpa::admitted(metadata.slabs[blockIdx.x])&&qwen4_hpa::mode_admitted(mode));
#include "../../src/prefill/hc_qwen4.cu"
#undef STRATA_HC_HPA_TEST_ENTER
#undef STRATA_HC_HPA_TEST_LEAVE
#undef qwen4_hc

namespace strata::test::hc_component {
namespace {
void check(hipError_t e) { if (e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
void cleanup_check(hipError_t e) {
    if(e!=hipSuccess) {std::fprintf(stderr,"MODE witness cleanup: %s\n",hipGetErrorString(e));std::abort();}
}
struct Storage {
    ModeRecord* base=nullptr;
    ModeRecord* ptr=nullptr;
    ~Storage() { if(base) cleanup_check(hipFree(base)); }
};
struct Drain {hipStream_t stream;~Drain(){cleanup_check(hipStreamSynchronize(stream));}};
}
ModeReport mode_witness(const uint16_t* x, const uint16_t* w, float* out,
                        unsigned t, int device, void* stream,
                        prefill::qwen4_hpa::Metadata metadata, unsigned rounding) {
    need(baseline_rows(t) && rounding<4, "MODE witness arguments");
    constexpr size_t pad=64;
    const size_t count=size_t(t)/32*4*4;
    std::vector<ModeRecord> host(count+2*pad);
    Storage storage; check(hipMalloc(reinterpret_cast<void**>(&storage.base),host.size()*sizeof(ModeRecord)));
    storage.ptr=storage.base+pad;
    const auto s=static_cast<hipStream_t>(stream);
    // Async symbol copies borrow storage.ptr and the rounding parameter. Drain
    // in this scope before either can die, including decline/throw paths. A
    // failed device drain is fatal; no host-memory or fallback continuation.
    Drain drain{s};
    check(hipMemsetAsync(storage.base,0xff,host.size()*sizeof(ModeRecord),s));
    check(hipMemcpyToSymbolAsync(HIP_SYMBOL(mode_internal::records),&storage.ptr,sizeof(storage.ptr),0,hipMemcpyHostToDevice,s));
    check(hipMemcpyToSymbolAsync(HIP_SYMBOL(mode_internal::requested),&rounding,sizeof(rounding),0,hipMemcpyHostToDevice,s));
    need(prefill::qwen4_hc_mode_test::down_weights_hpa(x,w,out,t,device,stream,metadata),
         "test-only production compilation declined");
    check(hipStreamSynchronize(s));
    check(hipMemcpy(host.data(),storage.base,host.size()*sizeof(ModeRecord),hipMemcpyDeviceToHost));
    ModeRecord* empty=nullptr;
    check(hipMemcpyToSymbol(HIP_SYMBOL(mode_internal::records),&empty,sizeof(empty),0,hipMemcpyHostToDevice));
    const auto* raw=reinterpret_cast<const unsigned char*>(host.data());
    for(size_t i=0;i<pad*sizeof(ModeRecord);++i)
        need(raw[i]==0xff && raw[(pad+count)*sizeof(ModeRecord)+i]==0xff,
             "MODE record boundary guard changed");
    return validate_modes({host.begin()+pad,host.begin()+pad+count},t,rounding,metadata);
}
}
