// CPU proof/ownership checks. No HIP API, device execution or runtime timing.
#include "../../src/prefill/hc_qwen4_hpa_state.hpp"
#include "../../bench/qwen4_frontier/bf16_hpa_exact.hpp"
#include "../../bench/qwen4_frontier/bf16_hpa_meta.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace h = strata::prefill::qwen4_hpa;
namespace oracle = q4_bf16_hpa_exact;
void need(bool value, const char* message) {
    if (!value) { std::fprintf(stderr, "%s\n", message); std::exit(1); }
}
void* stream(unsigned owner = 0) { return reinterpret_cast<void*>(uintptr_t(0x1000 + owner * 16)); }
h::Binding binding(int layer, int half) {
    return {reinterpret_cast<const uint16_t*>(uintptr_t(0x10000000) + (layer * 2 + half) * h::kMatrixBytes),
            h::kMatrixBytes, 256, 8192, layer, half, true, true, false};
}
std::array<h::Binding, h::kMaxMatrices> bindings(int lb, int le) {
    std::array<h::Binding, h::kMaxMatrices> out{};
    for (int l = lb; l < le; ++l) for (int half = 0; half < 2; ++half) out[(l-lb)*2+half] = binding(l,half);
    return out;
}
struct Reader {
    unsigned calls = 0, fail_at = 0;
    bool partial = false;
    bool operator()(const uint16_t*, uint16_t* out, size_t bytes, std::string& err) {
        need(bytes == h::kMatrixBytes, "whole original W must be read");
        ++calls;
        if (fail_at == calls) { err = "simulated device transfer/drain failure"; return false; }
        std::fill(out, out + h::kMatrixWords, uint16_t(0x3e80));
        if (partial) {
            out[h::kSlabWords - 1] = 0x0001; // last word must refuse only its slab
            out[2 * h::kSlabWords - 1] = 0x7f80;
            std::fill(out + 2 * h::kSlabWords, out + 3 * h::kSlabWords, uint16_t(0));
        }
        return true;
    }
};
int main() {
    unsigned checks = 0;
    need(!h::parse(nullptr).requested && !h::parse("0").error && h::parse("1").requested, "literal default/off/on");
    for (const char* v : {"", "01", "true", " 1", "1 ", "-1", "2", "1\n"}) need(h::parse(v).error, "invalid literal admitted");
    ++checks;
    uint64_t exact_values = 0;
    for (unsigned word = 0; word < 65536; ++word) {
        h::Slab s = h::empty_slab(); h::observe(s, uint16_t(word));
        oracle::Range independent; independent.observe(uint16_t(word));
        const uint32_t flags = (independent.normals ? 1 : 0) | (independent.subnormals ? 2 : 0) | (independent.nonfinite ? 4 : 0);
        need(s.minimum == independent.minimum && s.maximum == independent.maximum && s.flags == flags, "independent BF16 classification");
        const bool expected = independent.normals && independent.minimum >= -14 && independent.maximum <= 15;
        need(h::admitted(s) == expected, "normal-half full-slab admission");
        if (expected || !(word & 0x7fff)) {
            const auto converted = h::exact_half(uint16_t(word));
            need(converted == oracle::scaled_half(uint16_t(word), 0), "independent exact conversion");
            need(oracle::word(oracle::normal_half_value(converted)) == word << 16, "effective F32 weight changed");
            ++exact_values;
        }
    }
    need(exact_values == 7682, "all admitted normal halves and signed zeros");
    ++checks;
    for (auto s : {h::Slab{-15,0,1}, {0,16,1}, {1,0,1}, {0,0,3}, {0,0,5}, {0,0,9}, h::empty_slab()})
        need(!h::admitted(s), "range/class/corrupt metadata refusal");
    for (uint32_t mode : {0u, 1008u, 0xffffffffu & ~3u}) need(h::mode_admitted(mode), "RN-even mode bits");
    for (uint32_t mode : {1u,2u,3u,1009u,1010u,1011u}) need(!h::mode_admitted(mode), "non-RN mode refusal");
    ++checks;
    // These X/partial values are not approximated or scaled by weights-only HPA.
    // This is an IEEE CPU operand-identity check, not a GPU denormal-mode claim.
    for (uint16_t w : {uint16_t(0x3880),uint16_t(0xb880),uint16_t(0x3f80),uint16_t(0x477f)}) {
        for (uint16_t x : {uint16_t(0),uint16_t(0x8000),uint16_t(1),uint16_t(0x0080),uint16_t(0x1780),uint16_t(0x3f80)}) {
            for (uint32_t acc : {0u,0x80000000u,1u,0x80000001u,0x00800000u,0x3f800000u}) {
                const float wf = oracle::bf16_value(w), wh = oracle::normal_half_value(h::exact_half(w));
                const float xf = oracle::bf16_value(x), a = oracle::value(acc);
                need(oracle::word(std::fma(wf,xf,a)) == oracle::word(std::fma(wh,xf,a)), "weights-only tiny-X/partial identity");
                need(oracle::word(std::fma(xf,wf,a)) == oracle::word(std::fma(xf,wh,a)), "reversed operand identity");
            }
        }
    }
    // Negative counterexample: exact half scaling alone does not prove scaled
    // FP32 partials. Preserve the original proof's refusal instead of borrowing
    // its conclusions for arbitrary X or changing to a paired half DOT.
    oracle::Range wr,xr; wr.observe(0x0080); xr.observe(0x0080);
    need(!oracle::admit(wr,xr,8192).accepted, "scaled underflow counterexample must refuse");
    h::Slab ws = h::empty_slab(); h::observe(ws,0x0080); need(!h::admitted(ws), "weights-only tiny W must refuse");
    ++checks;
    std::array<unsigned, 2048> visited{};
    for (unsigned tid=0;tid<256;++tid) for(unsigned j=0;j<2;++j) for(unsigned i=0;i<4;++i) {
        const unsigned m=h::local_m(tid,i),n=h::local_n(tid,j);
        need(m==q4_hpa::local_m(tid,i)&&n==q4_hpa::local_n(tid,j)&&h::x_first(i,j)==q4_hpa::x_first(i,j), "original output mapping/reversal");
        need(++visited[n*64+m] == 1, "duplicate output coordinate");
    }
    for(auto n:visited)need(n==1,"missing output coordinate");
    ++checks;
    const auto full = bindings(0,40);
    for (bool requested : {false,true}) {
        h::State s; Reader r; std::string err; unsigned allocations=0;
        auto forbidden=[&](auto&,size_t){++allocations;throw std::runtime_error("must not allocate");};
        need(s.prepare({requested,nullptr},false,0,stream(),0,40,full.data(),80,r,forbidden,err),"disabled/incompatible soft decline");
        need(!s.active&&r.calls==0&&allocations==0&&s.readback_bytes==0,"disabled work occurred");
    }
    ++checks;
    {
        h::State s; Reader r; std::string err;
        need(s.prepare({true,nullptr},true,0,stream(),0,40,full.data(),80,r,
            [](auto&,size_t){throw std::bad_alloc();},err),"host allocation optional decline");
        need(!s.active&&r.calls==0&&err.empty()&&std::string(s.reason)=="host-allocation","allocation refusal after enqueue");
    }
    ++checks;
    for (unsigned fault : {1u,2u}) {
        h::State s; Reader r; r.fail_at=fault; std::string err;
        need(!s.prepare({true,nullptr},true,0,stream(),0,1,full.data(),2,r,err),"device error incorrectly became fallback success");
        need(!s.active&&s.count==0&&r.calls==fault&&!err.empty(),"partial cache published after failure");
    }
    ++checks;
    for(unsigned which=0;which<10;++which) {
        auto bad=full;auto& b=bad[1];
        switch(which) {
        case 0:b.data=nullptr;break;case 1:b.data=reinterpret_cast<const uint16_t*>(uintptr_t(3));break;
        case 2:--b.bytes;break;case 3:--b.n;break;case 4:--b.k;break;
        case 5:b.layer=2;break;case 6:b.half=0;break;case 7:b.bf16=false;break;
        case 8:b.resident=false;break;case 9:b.alternate=true;break;
        }
        h::State s; Reader r;std::string err;
        need(s.prepare({true,nullptr},true,0,stream(),0,1,bad.data(),2,r,err),"layout optional decline");
        need(!s.active&&r.calls==0,"invalid binding readback");
    }
    ++checks;
    {
        h::State s; Reader r;r.partial=true;std::string err;
        need(s.prepare({true,nullptr},true,0,stream(),0,1,full.data(),2,r,err),"partial W prep");
        need(s.active&&s.accepted_slabs==2&&s.count==2&&s.readback_bytes==2*h::kMatrixBytes,"last-word or zero-slab scan missing");
        const auto* m=s.lookup(full[0],2560,0,stream());need(m&&h::admitted_slabs(*m)==1,"mixed-slab descriptor");
        const auto frozen=*m;const auto before=r.calls;
        for(int64_t t:{1,512,1024,1792,2047,2048,2559,2561,4095,4097})need(!s.lookup(full[0],t,0,stream()),"shape expansion leaked to HPA");
        need(s.lookup(full[0],4096,0,stream())&&r.calls==before,"runtime lookup allocated/read back");
        need(!s.lookup(full[0],2560,1,stream())&&!s.lookup(full[0],2560,0,stream(1)),"owner/stream mismatch");
        for(unsigned which=0;which<9;++which) {
            auto b=full[0];
            switch(which){case 0:b.data=full[1].data;break;case 1:++b.bytes;break;case 2:++b.n;break;
            case 3:++b.k;break;case 4:b.layer=1;break;case 5:b.half=1;break;case 6:b.bf16=false;break;
            case 7:b.resident=false;break;case 8:b.alternate=true;break;}
            need(!s.lookup(b,2560,0,stream()),"stale/mismatched binding cache hit");
        }
        need(!s.prepare({true,nullptr},true,0,stream(),0,1,full.data(),2,r,err)&&r.calls==before,"prepare repeated");
        need(std::memcmp(&frozen,m,sizeof(frozen))==0,"immutable metadata changed");
    }
    ++checks;
    uint64_t total_readback=0;unsigned total_slabs=0;
    for(int owner=0;owner<4;++owner) {
        const int lb=owner*10,le=lb+10;const auto w=bindings(lb,le);
        h::State s;Reader r;std::string err;
        need(s.prepare({true,nullptr},true,owner,stream(owner),lb,le,w.data(),20,r,err),"PP4 metadata preparation");
        need(s.active&&s.count==20&&r.calls==20&&s.accepted_slabs==80,"owner tensor closure");
        for(unsigned i=0;i<20;++i)need(s.lookup(w[i],4096,owner,stream(owner)),"global layer/half mapping");
        need(!s.lookup(binding((le)%40,0),4096,owner,stream(owner)),"foreign layer cache hit");
        total_readback+=s.readback_bytes;total_slabs+=s.accepted_slabs;
    }
    need(total_readback==320ull*1024*1024&&total_slabs==320,"complete80 W/320 slab accounting");
    ++checks;
    std::printf("{\"status\":\"PASS\",\"cpu_only\":true,\"groups\":%u,\"bf16_words\":65536,\"exact_half_values\":%llu,\"owner_matrices\":80,\"slabs\":320,\"synthetic_d2h_bytes\":%llu,\"device_allocation_bytes\":0}\n",
                checks,(unsigned long long)exact_values,(unsigned long long)total_readback);
}
