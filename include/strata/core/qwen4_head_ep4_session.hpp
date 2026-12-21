#pragma once
#include "strata/core/conversation_file.hpp"
#include "strata/core/qwen4_head_ep4_layout.hpp"
#include "strata/kernels/kv_stream.hpp"
#include <cmath>
#include <cstring>

namespace strata::core::head_ep4_session {
inline constexpr char kLayout[]="qwen4-head-ep4-rank-major-gdn4-qsa2-session-v1";
// An explicit local layout signature, not a replacement for model identity.
inline constexpr std::array<int64_t,18> geometry={40,2048,8192,248320,4,30,10,8,1,256,128,4,9,4,64,512,8,1};
inline constexpr std::array<uint64_t,5> state_bytes={
    4*30*Qwen4HeadEp4Layout::state_words*4,4*9*8192*4,20*3*128*4,20*128*4,20*4};
inline std::array<uint64_t,5> kv_bytes(int64_t cells){
    return {uint64_t(cells)*256,uint64_t(cells)*256,uint64_t(cells)*8,
            uint64_t(cells)*8,uint64_t(cells/4+1)*128*4};
}
inline SessionReadLimits limits(int max_context){
    SessionReadLimits r;r.max_tokens=max_context;r.max_checkpoints=0;r.max_kv_layers=20;
    r.geometry=geometry;r.layer_range=std::pair<int64_t,int64_t>{0,40};r.max_state_bytes=state_bytes;
    r.max_kv_bytes.assign(20,kv_bytes(max_context));r.max_file_bytes=session_read_max_file_bytes(r);return r;
}
inline bool finite_f32(const uint8_t* p,size_t n){
    if(n%4)return false;
    for(size_t i=0;i<n;i+=4){float f;std::memcpy(&f,p+i,4);if(!std::isfinite(f))return false;}return true;
}
inline bool finite_scales(const ConversationBuffer& b){
    return b.visit(0,b.size(),[](const uint8_t* p,size_t n,size_t){
        if(n%2)return false;
        for(size_t i=0;i<n;i+=2){uint16_t f;std::memcpy(&f,p+i,2);if((f&0x8000u)||(f&0x7c00u)==0x7c00u)return false;}return true;
    });
}
// Run after the generic bounded and checksummed parse, before touching a GPU.
inline bool validate(const SavedConversation& x,int max_context,std::string& error){
    auto reject=[&](const char* why){error=std::string("head EP4 session: ")+why;return false;};
    const auto n=int64_t(x.live.ids.size());
    if(x.geometry!=geometry||x.layer_lo!=0||x.layer_hi!=40||x.cvec||!x.checkpoints.empty()||
       !x.stage_images.empty()||!x.live.stage_parts.empty()||!x.live.imgs.empty()||n<1||n>max_context||x.kv.size()!=20)
        return reject("layout, ownership or token extent");
    for(int id:x.live.ids)if(id<0||id>=248320)return reject("token outside original vocabulary");
    const std::array<const std::vector<uint8_t>*,5> state={&x.live.gdn,&x.live.ple,&x.live.tails,&x.live.dead,&x.live.block_pos};
    for(size_t i=0;i<state.size();++i)if(state[i]->size()!=state_bytes[i])return reject("canonical state extent");
    const auto expected=kv_bytes(n);
    for(const auto& k:x.kv){
        if(k.format!=strata::kernels::kKvInt8||k.cells!=n||k.heads!=1||k.head_dim!=256||k.page_size!=4||k.pooled_rows!=n/4+1||k.idx_dim!=128)
            return reject("local QSA metadata");
        const std::array<const ConversationBuffer*,5> part={&k.k,&k.v,&k.k_scale,&k.v_scale,&k.pooled};
        for(size_t i=0;i<part.size();++i)if(part[i]->size()!=expected[i])return reject("local QSA payload extent");
    }
    for(size_t i=0;i<4;++i)if(!finite_f32(state[i]->data(),state[i]->size()))return reject("nonfinite canonical state");
    const int32_t block=n>=4?int32_t((n/4-1)*4):0;
    for(size_t i=0;i<x.live.block_pos.size();i+=4){int32_t v;std::memcpy(&v,x.live.block_pos.data()+i,4);if(v!=block)return reject("indexer block frontier");}
    for(const auto& k:x.kv)if(!finite_scales(k.k_scale)||!finite_scales(k.v_scale)||
        !k.pooled.visit(0,k.pooled.size(),[](const uint8_t* p,size_t n,size_t){return finite_f32(p,n);}))return reject("nonfinite QSA prefix");
    error.clear();return true;
}
}
