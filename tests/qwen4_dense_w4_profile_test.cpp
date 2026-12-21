#include "strata/core/qwen4_dense_w4_profile.hpp"
#include "strata/core/qwen4_affine_gu_profile.hpp"
#include <cstdio>
#include <stdexcept>
#include <string>
namespace D=strata::core::qwen4_dense_w4;
void need(bool v){if(!v)throw std::runtime_error("dense GDN QKV profile contract");}
int main(){
    for(const char* v:{static_cast<const char*>(nullptr),"","0"})
        need(!D::parse(v).requested && !D::parse(v).error);
    for(const char* v:{"1","qsa-output","01","true","-1","g16","dot8","GDN-qkv","gdn-qkv ","gdn-qkv+qsa-output"})
        need(D::parse(v).requested && D::parse(v).error);
    const auto gdn=D::parse("gdn-qkv"),disabled=D::parse("0");
    need(gdn.requested && gdn.gdn_qkv_only && !gdn.error);
    need(std::string(D::math_identity(gdn))=="qwen4-phase-dense-gdn-qkv-w4a8-w4f16-v1");
    need(D::selective_admitted(gdn,true) && !D::selective_admitted(gdn,false));
    for(const char* expert:{"g16-g32pp","g16-g32pp-coeff16","g16-g32pp-front32","g16-g32pp-front32-coeff16","g16","1"}){
        const auto phase=strata::core::qwen4_affine_gu::parse(nullptr,expert);
        need(D::selective_admitted(gdn,strata::core::qwen4_affine_gu::ordinary_phase(phase))==
             (std::string_view(expert)=="g16-g32pp"));
    }
    uint64_t payload=0;size_t banks=0,owners[4]={};
    for(int layer=0;layer<40;++layer){
        const auto name="blk."+std::to_string(layer)+".attn_qkv.weight";
        const auto s=D::shape(name,gdn);
        need(!D::shape(name,disabled).selected && s.selected && s.layer==layer);
        if(layer%4==3){need(!s.k && !s.m);continue;}
        need(s.k==2048 && s.m==8192);
        const auto layout=strata::kernels::qwen4_dense_w4_layout(s.k,s.m);
        need(layout.bytes==D::kGdnQkvBankBytes);
        payload+=layout.bytes;++banks;++owners[layer/10];
        strata::core::WeightRef w;w.ne0=s.k;w.ne1=s.m;w.native_type=8;
        w.native_data=reinterpret_cast<void*>(0x1000);w.native_q8_1=reinterpret_cast<void*>(0x2000);
        w.dense_w4=reinterpret_cast<void*>(0x3000);w.dense_w4_bytes=layout.bytes;need(D::weight_valid(w,s));
        auto bad=w;bad.dense_w4=nullptr;need(!D::weight_valid(bad,s));
        bad=w;bad.dense_w4=w.native_data;need(!D::weight_valid(bad,s));
        bad=w;bad.dense_w4=reinterpret_cast<void*>(0x3001);need(!D::weight_valid(bad,s));
        bad=w;--bad.dense_w4_bytes;need(!D::weight_valid(bad,s));
        bad=w;bad.native_type=12;need(!D::weight_valid(bad,s));
        bad=w;bad.native_q8_1=nullptr;need(!D::weight_valid(bad,s));
        bad=w;++bad.ne0;need(!D::weight_valid(bad,s));
        for(const char* suffix:{"attn_gate.weight","ssm_out.weight","attn_output.weight","attn_q.weight","attn_k.weight","attn_v.weight"})
            need(!D::shape("blk."+std::to_string(layer)+"."+suffix,gdn).selected);
    }
    need(banks==30 && payload==346030080 && payload==D::kGdnQkvBytes);
    for(int owner=0;owner<4;++owner)
        need(owners[owner]==size_t(8-owner%2) && owners[owner]==D::selective_count(gdn,owner*10,owner*10+10));
    for(int first=0;first<=40;++first)for(int last=first;last<=40;++last){
        uint64_t actual=0;for(int layer=first;layer<last;++layer)actual+=layer%4!=3;
        need(D::gdn_qkv_count(first,last)==actual);
    }
    for(const char* name:{"blk.40.attn_qkv.weight","blk.-1.attn_qkv.weight","blk.00.attn_qkv.weight",
          "blk.3x.attn_qkv.weight","output.weight","blk.1.ffn_gate_shexp.weight","blk.1.hc_attn_down.weight"})
        need(!D::shape(name).selected);
    need(!D::gdn_qkv_count(-1,4) && !D::gdn_qkv_count(5,4) && !D::gdn_qkv_count(0,41));
    need(strata::kernels::qwen4_dense_activation_bytes(2048,8,8)==18432);
    std::printf("PASS_CPU_DENSE_GDN_QKV_PROFILE banks=%zu payload_bytes=%llu owners=4 gpu_execution=0\n",banks,(unsigned long long)payload);
}
