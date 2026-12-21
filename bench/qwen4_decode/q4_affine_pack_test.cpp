#include "strata/kernels/qwen4_affine_gu.hpp"
#include "strata/artifact/dequant.hpp"
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace K=strata::kernels;
namespace {
size_t experts=0,codes=0,groups=0,half_patterns=0,rejections=0;
double diff_sq=0,norm_sq=0,max_abs=0;
void need(bool b,const char* s){if(!b)throw std::runtime_error(s);}
template<class T>T load(const uint8_t* p){T x;std::memcpy(&x,p,sizeof x);return x;}
float mul(float a,float b){volatile float r=a*b;return r;}
float sub(float a,float b){volatile float r=a-b;return r;}
K::NativeExpertLayout original(){return {12,13,2048,512,1152,352,589824,1179648,1900544,0};}

void check(const std::vector<uint8_t>& src,bool half_sweep=false){
    const auto L=original();std::string error;const auto before=src;
    std::vector<uint8_t> guarded(K::kQwen4AffineGuBytes+512,0xa7),again(K::kQwen4AffineGuBytes,0xcd);
    auto* out=guarded.data()+256;
    need(K::qwen4_affine_pack_gu_v1(src.data(),src.size(),L,out,K::kQwen4AffineGuBytes,error),error.c_str());
    need(K::qwen4_affine_pack_gu_v1(src.data(),src.size(),L,again.data(),again.size(),error),"second pack");
    need(!std::memcmp(out,again.data(),again.size()),"packed bytes contain unwritten holes");
    need(src==before,"source changed");
    for(size_t i=0;i<256;++i)need(guarded[i]==0xa7&&guarded[K::kQwen4AffineGuBytes+256+i]==0xa7,"pack canary");
    for(int row=0;row<1024;++row)for(int block=0;block<8;++block){
        const auto* p=src.data()+size_t(row)*1152+block*144;
        std::array<float,256> native{};strata::dequantize_q4_K(p,native.data());
        for(int j=0;j<8;++j){
            uint8_t sc,m;strata::get_scale_min_k4(j,p+4,sc,m);
            const float a=mul(strata::fp16_to_fp32(strata::read_u16(p)),float(sc));
            const float b=sub(mul(8,a),mul(strata::fp16_to_fp32(strata::read_u16(p+2)),float(m)));
            const size_t g=size_t(row)*64+block*8+j;
            const float got_a=load<float>(out+K::kQwen4AffineAOffset+g*4),got_b=load<float>(out+K::kQwen4AffineBOffset+g*4);
            need(std::bit_cast<uint32_t>(a)==std::bit_cast<uint32_t>(got_a)&&std::bit_cast<uint32_t>(b)==std::bit_cast<uint32_t>(got_b),"affine metadata differs from independent scalar decoder");
            int sum=0;
            for(int i=0;i<32;++i){
                const auto packed=load<uint32_t>(out+g*16+(i/8)*4);
                const int nibble=(packed>>(4*(i%8)))&15;
                const int c=nibble<8?nibble:nibble-16;
                const auto qbyte=p[16+(j/2)*32+i];const int q=(j&1)?qbyte>>4:qbyte&15;
                need(c==q-8,"original Q4 code changed");sum+=c;++codes;
                const float reconstructed=got_a*float(c)+got_b;
                const double delta=double(reconstructed)-native[j*32+i];
                diff_sq+=delta*delta;norm_sq+=double(native[j*32+i])*native[j*32+i];max_abs=std::max(max_abs,std::abs(delta));
            }
            need(sum==load<int16_t>(out+K::kQwen4AffineSumOffset+g*2),"weight sum metadata");++groups;
        }
        if(half_sweep)++half_patterns;
    }
    K::NativeExpertLayout runtime;need(K::qwen4_affine_runtime_layout(L,runtime),"runtime layout admission");
    need(runtime.down_off==1703936&&runtime.bytes==2424832&&runtime.gu_type==12&&runtime.d_type==13&&runtime.d_row==L.d_row,"runtime native down layout");
    ++experts;
}

void synthetic(){
    const auto L=original();std::vector<uint16_t> finite;
    for(unsigned h=0;h<65536;++h)if((h&0x7c00u)!=0x7c00u)finite.push_back(uint16_t(h));
    for(size_t base=0;base<finite.size();base+=8192){
        std::vector<uint8_t> src(L.bytes,0);
        for(size_t b=0;b<8192;++b){
            auto* p=src.data()+b*144;uint16_t h=finite[(base+b)%finite.size()];std::memcpy(p,&h,2);
            for(int j=0;j<4;++j){p[4+j]=1;p[12+j]=1;}
            for(int i=0;i<128;++i)p[16+i]=uint8_t(i*37+b*13);
        }
        check(src,true);
    }
    std::vector<uint8_t> src(L.bytes,0),out(K::kQwen4AffineGuBytes,0xcd);std::string err;
    for(int mutation=0;mutation<8;++mutation){
        auto bad=L;size_t n=src.size(),z=out.size();
        if(mutation==0)bad.gu_type=13;if(mutation==1)bad.d_type=14;if(mutation==2)bad.n_embd=4096;
        if(mutation==3)bad.up_off+=16;if(mutation==4)bad.down_off+=16;if(mutation==5)bad.bytes+=16;
        if(mutation==6)--n;if(mutation==7)--z;
        need(!K::qwen4_affine_pack_gu_v1(src.data(),n,bad,out.data(),z,err)&&!err.empty(),"bad layout accepted");
        for(auto v:out)need(v==0xcd,"static rejection wrote destination");++rejections;
    }
    need(!K::qwen4_affine_pack_gu_v1(src.data(),src.size(),L,src.data(),K::kQwen4AffineGuBytes,err),"overlap accepted");++rejections;
    const uint16_t inf=0x7c00u;std::memcpy(src.data(),&inf,2);
    need(!K::qwen4_affine_pack_gu_v1(src.data(),src.size(),L,out.data(),out.size(),err),"nonfinite scale accepted");++rejections;
}

void actual(const char* path){
    std::ifstream in(path,std::ios::binary);need(bool(in),"bank open");char magic[8];in.read(magic,8);need(!std::memcmp(magic,"Q4W8PK01",8),"bank magic");
    std::array<uint64_t,8> h{};in.read(reinterpret_cast<char*>(h.data()),64);
    need(h[0]==1&&h[1]>=8&&h[1]<=31&&h[2]==12&&h[3]==13&&h[4]==2048&&h[5]==512&&h[6]>=1&&h[6]<=256&&h[7]==original().bytes,"bank typed scope");
    std::vector<int32_t> ids(h[6]);in.read(reinterpret_cast<char*>(ids.data()),ids.size()*4);
    for(size_t e=0;e<ids.size();++e){
        need(ids[e]>=0&&ids[e]<256&&(!e||ids[e]>ids[e-1]),"expert ordering");
        std::vector<uint8_t> src(h[7]);in.read(reinterpret_cast<char*>(src.data()),src.size());need(bool(in),"short expert");check(src);
    }
    char extra;need(!in.read(&extra,1),"trailing bank");
}
} // namespace
int main(int argc,char** argv){
    try{
        if(argc>2)throw std::runtime_error("usage: q4_affine_pack_test [actual_Q4W8PK01_bank]");
        if(argc==1)synthetic();else actual(argv[1]);
        std::printf("{\"status\":\"PASS_CPU_PACK_INTEGRITY\",\"experts\":%zu,\"codes_exact\":%zu,\"groups_exact\":%zu,\"finite_half_blocks_tested\":%zu,\"static_and_nonfinite_rejections\":%zu,\"reconstructed_weight_nrmse\":%.12g,\"reconstructed_weight_max_abs\":%.12g,\"old_tensor_error_is_acceptance_gate\":false,\"gpu_or_quality_qualified\":false}\n",experts,codes,groups,half_patterns,rejections,norm_sq?std::sqrt(diff_sq/norm_sq):0,max_abs);return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"FAIL %s\n",e.what());return 2;}
}
