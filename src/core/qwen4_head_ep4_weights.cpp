#include "qwen4_head_ep4_weights.hpp"
#include "strata/core/qwen4_head_ep4_layout.hpp"
#include "strata/kernels/qwen4_w4a4_expert.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace strata::core::head_ep4 {
namespace {
void need(bool v,const std::string& s){if(!v)throw std::runtime_error("head EP4 weights: "+s);}
Blob rename(Blob b,const std::string& s){b.name=s;return b;}
Blob rows(Blob b,size_t row_bytes,Qwen4HeadEp4Rows role,int rank,bool data){
    const size_t bytes=b.bytes/4;
    if(data){std::vector<uint8_t> out;std::string error;need(qwen4_head_ep4_pack_rows(b.data.data(),b.data.size(),row_bytes,role,rank,out,error),error);b.data=std::move(out);}
    b.bytes=bytes;need(!data||b.data.size()==bytes,"owned row extent");return b;
}
Blob columns(Blob b,int k,int m,int rank,bool qsa,bool data){
    const size_t bytes=b.bytes/(qsa?2:4);
    need(k==4096&&m==2048,"owned output projection geometry");
    if(data){std::vector<uint8_t> out;std::string error;need(qwen4_head_ep4_pack_q80_output(b.data.data(),b.data.size(),qsa?Qwen4HeadEp4Columns::QsaOutput:Qwen4HeadEp4Columns::GdnOutput,rank,out,error),error);b.data=std::move(out);}
    b.bytes=bytes;need(!data||b.data.size()==bytes,"owned column extent");return b;
}
Blob half(Blob b,size_t row_bytes,int first,int count,bool data){
    const size_t offset=size_t(first)*row_bytes,bytes=size_t(count)*row_bytes;need(offset<=b.bytes&&bytes<=b.bytes-offset,"QSA half extent");
    if(data)b.data=std::vector<uint8_t>(b.data.begin()+offset,b.data.begin()+offset+bytes);b.bytes=bytes;return b;
}
}
Model::Model(const std::string& pack,const std::vector<std::string>& shards):pack_(pack){
    need(!shards.empty(),"missing GGUF shards");
    for(const auto& path:shards)files_.push_back(std::make_unique<GgufFile>(path));
    for(const auto& f:files_)for(const auto& t:f->tensors()){
        const size_t bytes=tensor_payload_bytes(t);need(t.offset<=f->file_size()-f->data_start()&&bytes<=f->file_size()-f->data_start()-t.offset,"truncated tensor "+t.name);
        need(tensors_.emplace(t.name,Ref{f.get(),&t,bytes}).second,"duplicate tensor "+t.name);
    }
    std::ifstream in(pack_/"index.txt");need(bool(in),"native pack index");std::string line;
    while(std::getline(in,line)){if(line.empty()||line[0]=='#')continue;std::istringstream s(line);std::vector<std::string> v;std::string x;while(s>>x)v.push_back(x);if(v.size()<9)continue;
        Native n{std::stoi(v[1]),std::stoi(v[2]),std::stoull(v[3]),std::stoull(v[4]),std::stoull(v[7]),std::stoull(v[8])};need(native_.emplace(v[0],n).second,"duplicate native tensor");}
    const auto e=tensor("token_embd.weight"),h=tensor("output.weight");
    need(e.tensor->shape==std::vector<uint64_t>{2048,248320}&&h.tensor->shape==e.tensor->shape,"Qwen4 embedding/head geometry");
    need(kernels::embed_type_supported(e.tensor->type)&&kernels::native_mmvq_supported(h.tensor->type),"original embedding/head format");
}
Model::Ref Model::tensor(const std::string& name)const{auto i=tensors_.find(name);need(i!=tensors_.end(),"missing "+name);return i->second;}
size_t Model::embedding_row_bytes()const{return kernels::iq_row_bytes(tensor("token_embd.weight").tensor->type,2048);}
Blob Model::original(const std::string& name,int k,int m,bool data,int type)const{
    const auto r=tensor(name);need(r.tensor->shape==std::vector<uint64_t>{uint64_t(k),uint64_t(m)}&&(type<0||int(r.tensor->type)==type),"matrix shape/type "+name);
    Blob b{name,r.bytes,{}};if(data)b.data={r.file->tensor_data(*r.tensor),r.file->tensor_data(*r.tensor)+r.bytes};return b;
}
Blob Model::packed(const std::string& name,int k,int m,int kind,bool data)const{
    auto i=native_.find(name);need(i!=native_.end(),"missing native "+name);const auto& n=i->second;
    need((n.file==0||n.file==3)&&n.k==uint64_t(k)&&std::max<uint64_t>(n.m,1)==uint64_t(m),"native dimensions "+name);
    need(kind==4?(n.kind==4||n.kind==1):n.kind==kind,"native form "+name);
    const size_t words=size_t(k)*m,source=words*(n.kind==4||n.kind==5?2:4),bytes=words*(kind==4||kind==5?2:4);
    need(n.bytes==source,"native extent "+name);Blob b{name,bytes,{}};
    if(data){std::ifstream f(pack_/(n.file==0?"dense.bin":"extra.bin"),std::ios::binary|std::ios::ate);need(bool(f)&&n.offset+source<=uint64_t(f.tellg()),"native file extent "+name);
        f.seekg(n.offset);std::vector<uint8_t> v(source);need(bool(f.read(reinterpret_cast<char*>(v.data()),source)),"native read "+name);
        if(kind==4&&n.kind==1){b.data.resize(bytes);for(size_t j=0;j<words;++j){uint32_t x;std::memcpy(&x,v.data()+4*j,4);need((x&65535)==0,"primary BF16 lossless promotion");const uint16_t y=x>>16;std::memcpy(b.data.data()+2*j,&y,2);}}else b.data=std::move(v);
    }return b;
}
HostLayer Model::layer(int l,int rank,bool data)const{
    need(l>=0&&l<40&&rank>=0&&rank<4,"layer/rank");const std::string p="blk."+std::to_string(l)+".";HostLayer o;o.qsa=l%4==3;
    auto add=[&](Blob b,const std::string& name){o.blobs.push_back(rename(std::move(b),name));};
    for(int h=0;h<2;++h){const std::string q=p+(h?"hc_ffn_":"hc_attn_"),tag="hc"+std::to_string(h)+"_";
        add(packed(q+"down.weight",8192,256,4,data),tag+"down");add(packed(q+"up.weight",256,8192,4,data),tag+"up");
        add(packed(q+"inject.weight",8192,4,4,data),tag+"inject");add(packed(q+"norm.weight",8192,1,2,data),tag+"norm");}
    add(packed(p+"ffn_gate_inp.weight",2048,256,4,data),"router");add(packed(p+"ffn_gate_inp_shexp.weight",2048,1,4,data),"shared_scalar");
    add(original(p+"ffn_gate_shexp.weight",2048,512,data,8),"shared_gate");add(original(p+"ffn_up_shexp.weight",2048,512,data,8),"shared_up");add(original(p+"ffn_down_shexp.weight",512,2048,data,8),"shared_down");
    if(!o.qsa){
        add(rows(original(p+"attn_qkv.weight",2048,8192,data,8),2048/32*34,Qwen4HeadEp4Rows::GdnQkv,rank,data),"qkv");
        add(rows(original(p+"attn_gate.weight",2048,4096,data,8),2048/32*34,Qwen4HeadEp4Rows::GdnValue,rank,data),"z");
        add(columns(original(p+"ssm_out.weight",4096,2048,data,8),4096,2048,rank,false,data),"mixer_out");
        add(rows(packed(p+"ssm_alpha.weight",2048,32,4,data),2048*2,Qwen4HeadEp4Rows::GdnValueHead,rank,data),"alpha");
        add(rows(packed(p+"ssm_beta.weight",2048,32,4,data),2048*2,Qwen4HeadEp4Rows::GdnValueHead,rank,data),"beta");
        add(rows(packed(p+"ssm_conv1d.weight",4,8192,2,data),4*4,Qwen4HeadEp4Rows::GdnQkv,rank,data),"conv");
        add(packed(p+"ssm_norm.weight",128,1,2,data),"gamma");
        add(rows(packed(p+"ssm_dt.bias",32,1,2,data),4,Qwen4HeadEp4Rows::GdnValueHead,rank,data),"dt");
        add(rows(packed(p+"ssm_a",32,1,2,data),4,Qwen4HeadEp4Rows::GdnValueHead,rank,data),"a");
    }else if(rank==1||rank==2){const int segment=rank-1;
        add(half(original(p+"attn_q.weight",2048,8192,data,8),2048/32*34,segment*4096,4096,data),"q");
        add(half(original(p+"attn_k.weight",2048,512,data,8),2048/32*34,segment*256,256,data),"k");
        add(half(original(p+"attn_v.weight",2048,512,data,8),2048/32*34,segment*256,256,data),"v");
        add(columns(original(p+"attn_output.weight",4096,2048,data,8),4096,2048,rank,true,data),"mixer_out");
        add(packed(p+"indexer.q_proj.weight",2048,512,4,data),"index_q");add(packed(p+"indexer.k_proj.weight",2048,128,4,data),"index_k");
        add(packed(p+"attn_q_norm.weight",256,1,2,data),"q_norm");add(packed(p+"attn_k_norm.weight",256,1,2,data),"k_norm");
        add(packed(p+"indexer.q_norm.weight",128,1,2,data),"index_q_norm");add(packed(p+"indexer.k_norm.weight",128,1,2,data),"index_k_norm");
    }
    const auto gate=tensor(p+"ffn_gate_exps.weight"),up=tensor(p+"ffn_up_exps.weight"),down=tensor(p+"ffn_down_exps.weight");
    need(gate.tensor->shape==std::vector<uint64_t>{2048,512,256}&&up.tensor->shape==gate.tensor->shape&&down.tensor->shape==std::vector<uint64_t>{512,2048,256}&&up.tensor->type==gate.tensor->type,"whole expert geometry");
    o.original=kernels::native_expert_layout(gate.tensor->type,down.tensor->type,2048,512);need(o.original.bytes&&!o.original.tail_off&&kernels::native_expert_supported(gate.tensor->type,down.tensor->type,2048,512),"native expert format");
    o.phase=l>=8&&l<=31;need(!o.phase||(gate.tensor->type==12&&down.tensor->type==13),"phase eligibility exact layer/type census");
    const size_t blob=o.phase?kernels::kQwen4W4A4ExpertBytes:o.original.bytes;Blob bank{"experts",64*blob,{}};
    need(gate.bytes==256*o.original.up_off&&up.bytes==gate.bytes&&down.bytes==256*(o.original.bytes-o.original.down_off),"original expert byte census");
    if(data){bank.data.resize(bank.bytes);std::vector<uint8_t> original(o.original.bytes);for(int slot=0;slot<64;++slot){const int e=4*slot+rank;
        std::memcpy(original.data(),gate.file->tensor_data(*gate.tensor)+size_t(e)*o.original.up_off,o.original.up_off);
        std::memcpy(original.data()+o.original.up_off,up.file->tensor_data(*up.tensor)+size_t(e)*o.original.up_off,o.original.up_off);
        std::memcpy(original.data()+o.original.down_off,down.file->tensor_data(*down.tensor)+size_t(e)*(o.original.bytes-o.original.down_off),o.original.bytes-o.original.down_off);
        if(o.phase){std::string error;need(kernels::qwen4_w4a4_pack_expert_v1(original.data(),original.size(),o.original,bank.data.data()+size_t(slot)*blob,blob,error),error);}
        else std::memcpy(bank.data.data()+size_t(slot)*blob,original.data(),blob);
    }}o.blobs.push_back(std::move(bank));return o;
}
std::vector<Blob> Model::ple(bool data)const{
    std::vector<Blob> out;auto add=[&](const char* n,int k,int m,int kind,const char* tag){out.push_back(rename(packed(std::string("blk.1.")+n,k,m,kind,data),tag));};
    add("ple_key.weight",2048,8192,4,"ple_key");add("ple_value.weight",2048,2048,4,"ple_value");
    add("ple_norm_key.weight",8192,1,2,"ple_norm_key");add("ple_norm_query.weight",8192,1,2,"ple_norm_query");add("ple_norm_conv.weight",8192,1,2,"ple_norm_conv");
    add("ple_conv1d.weight",4,8192,5,"ple_conv");return out;
}
std::vector<Blob> Model::head(bool data)const{
    std::vector<Blob> out;out.push_back(rename(packed("output_hc_norm.weight",8192,1,2,data),"head_norm"));
    out.push_back(rename(packed("output_hc_down.weight",8192,256,4,data),"head_down"));out.push_back(rename(packed("output_hc_up.weight",256,8192,4,data),"head_up"));
    out.push_back(rename(original("output.weight",2048,248320,data),"head"));return out;
}
}
