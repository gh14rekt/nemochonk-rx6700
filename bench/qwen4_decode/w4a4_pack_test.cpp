#include "strata/kernels/qwen4_w4a4_expert.hpp"
#include "strata/artifact/dequant.hpp"
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>
#include <vector>

namespace K=strata::kernels;
namespace {
size_t experts=0,codes=0,groups=0,rejections=0,gu_bytes=0;
double diff_sq=0,norm_sq=0,max_abs=0;
std::set<int> q5_seen;
void need(bool x,const char* s){if(!x)throw std::runtime_error(s);}
template<class T>T load(const uint8_t* p){T x;std::memcpy(&x,p,sizeof x);return x;}
float mul(float a,float b){volatile float r=a*b;return r;}
float sub(float a,float b){volatile float r=a-b;return r;}
K::NativeExpertLayout original(){return {12,13,2048,512,1152,352,589824,1179648,1900544,0};}
void check(const std::vector<uint8_t>& src){
    std::string err;const auto before=src;const auto L=original();
    std::vector<uint8_t> guarded(K::kQwen4W4A4ExpertBytes+512,0xa7),again(K::kQwen4W4A4ExpertBytes,0xcd),old_gu(K::kQwen4AffineGuBytes);
    auto* out=guarded.data()+256;
    need(K::qwen4_w4a4_pack_expert_v1(src.data(),src.size(),L,out,K::kQwen4W4A4ExpertBytes,err),err.c_str());
    need(K::qwen4_w4a4_pack_expert_v1(src.data(),src.size(),L,again.data(),again.size(),err),err.c_str());
    need(!std::memcmp(out,again.data(),again.size()),"unwritten packed bytes");need(src==before,"source mutation");
    for(size_t i=0;i<256;++i)need(guarded[i]==0xa7&&guarded[K::kQwen4W4A4ExpertBytes+256+i]==0xa7,"pack canary");
    need(K::qwen4_affine_pack_gu_v1(src.data(),src.size(),L,old_gu.data(),old_gu.size(),err),err.c_str());
    need(!std::memcmp(out,old_gu.data(),K::kQwen4W4A4GuBytes),"GU changed relative to byte-proved affine pack");
    gu_bytes+=K::kQwen4W4A4GuBytes;
    const uint8_t* down=out+K::kQwen4W4A4GuBytes;
    for(int row=0;row<2048;++row)for(int block=0;block<2;++block){
        const auto* p=src.data()+L.down_off+size_t(row)*352+block*176;
        std::array<float,256> native{};strata::dequantize_q5_K(p,native.data());
        for(int j=0;j<8;++j){
            uint8_t sc,m;strata::get_scale_min_k4(j,p+4,sc,m);
            const float a=mul(strata::fp16_to_fp32(strata::read_u16(p)),float(sc));
            const float minimum=mul(strata::fp16_to_fp32(strata::read_u16(p+2)),float(m));
            const size_t index=size_t(row)*16+block*8+j;
            const float got_a=load<float>(down+K::kQwen4W4A4DownAOffset+index*4);
            const float got_b=load<float>(down+K::kQwen4W4A4DownBOffset+index*4);
            need(std::bit_cast<uint32_t>(got_a)==std::bit_cast<uint32_t>(mul(2,a))&&
                 std::bit_cast<uint32_t>(got_b)==std::bit_cast<uint32_t>(sub(mul(16.5f,a),minimum)),"independent affine metadata");
            for(int i=0;i<32;++i){
                const int lo=(p[48+(j/2)*32+i]>>(4*(j&1)))&15;
                const int q5=lo|(((p[16+i]>>j)&1)<<4);q5_seen.insert(q5);
                const uint32_t word=load<uint32_t>(down+index*16+(i/8)*4);
                const int nibble=(word>>(4*(i%8)))&15,c=nibble<8?nibble:nibble-16;
                need(c==(q5/2)-8,"Q5 midpoint code identity");
                need(std::abs((2.0*(c+8)+.5)-q5)==.5,"midpoint code half-step property");
                const double got=double(got_a)*c+got_b,delta=got-native[j*32+i];
                diff_sq+=delta*delta;norm_sq+=double(native[j*32+i])*native[j*32+i];max_abs=std::max(max_abs,std::abs(delta));++codes;
            }
            ++groups;
        }
    }
    ++experts;
}
void synthetic(){
    const auto L=original();std::vector<uint8_t> src(L.bytes),out(K::kQwen4W4A4ExpertBytes,0xcd);std::string err;
    uint32_t random=0x456789ab;
    for(auto& x:src){random^=random<<13;random^=random>>17;random^=random<<5;x=uint8_t(random);}
    for(int b=0;b<8192;++b){const uint16_t d=0x2800,m=0x1800;std::memcpy(src.data()+b*144,&d,2);std::memcpy(src.data()+b*144+2,&m,2);}
    for(int b=0;b<4096;++b){const uint16_t d=0x2800,m=0x1800;std::memcpy(src.data()+1179648+b*176,&d,2);std::memcpy(src.data()+1179648+b*176+2,&m,2);}
    check(src);need(q5_seen.size()==32,"synthetic Q5 code coverage");
    for(int mutation=0;mutation<10;++mutation){
        auto bad=L;size_t n=src.size(),z=out.size();
        if(mutation==0)bad.gu_type=13;if(mutation==1)bad.d_type=14;if(mutation==2)bad.n_embd=4096;
        if(mutation==3)bad.up_off+=16;if(mutation==4)bad.down_off+=16;if(mutation==5)bad.bytes+=16;
        if(mutation==6)--n;if(mutation==7)--z;if(mutation==8)bad.tail_off=8;if(mutation==9)bad.d_row+=16;
        need(!K::qwen4_w4a4_pack_expert_v1(src.data(),n,bad,out.data(),z,err)&&!err.empty(),"bad geometry admitted");
        for(auto x:out)need(x==0xcd,"static refusal wrote output");++rejections;
    }
    need(!K::qwen4_w4a4_pack_expert_v1(src.data(),src.size(),L,src.data(),out.size(),err),"overlap admitted");++rejections;
    for(size_t offset:{size_t(0),size_t(1179648)}){
        auto bad=src;const uint16_t inf=0x7c00;std::memcpy(bad.data()+offset,&inf,2);
        need(!K::qwen4_w4a4_pack_expert_v1(bad.data(),bad.size(),L,out.data(),out.size(),err),"nonfinite block admitted");++rejections;
    }
    need(K::qwen4_w4a4_activation_bytes(1,2048)==1536&&K::qwen4_w4a4_activation_bytes(1,512)==512,"activation final alignment");
    for(int bad:{-1,0,65536})need(!K::qwen4_w4a4_activation_bytes(bad,2048),"activation capacity admitted");
    need(!K::qwen4_w4a4_activation_bytes(1,1024),"activation columns admitted");
}
void actual(const char* path){
    std::ifstream in(path,std::ios::binary);need(bool(in),"bank open");char magic[8];in.read(magic,8);need(!std::memcmp(magic,"Q4W8PK01",8),"bank magic");
    std::array<uint64_t,8> h{};in.read(reinterpret_cast<char*>(h.data()),64);
    need(h[0]==1&&h[1]>=8&&h[1]<=31&&h[2]==12&&h[3]==13&&h[4]==2048&&h[5]==512&&h[6]>=1&&h[6]<=256&&h[7]==original().bytes,"bank typed scope");
    std::vector<int32_t> ids(h[6]);in.read(reinterpret_cast<char*>(ids.data()),ids.size()*4);
    for(size_t e=0;e<ids.size();++e){need(ids[e]>=0&&ids[e]<256&&(!e||ids[e]>ids[e-1]),"expert ordering");
        std::vector<uint8_t> src(h[7]);in.read(reinterpret_cast<char*>(src.data()),src.size());need(bool(in),"short expert");check(src);}
    char extra;need(!in.read(&extra,1),"trailing bank");
}
}
int main(int argc,char** argv)try{
    need(argc<=2,"usage: w4a4_pack_test [actual_Q4W8PK01_bank]");if(argc==1)synthetic();else actual(argv[1]);
    std::printf("{\"status\":\"PASS_CPU_W4A4_PACK\",\"experts\":%zu,\"GU_bytes_equal_affine\":%zu,\"Q5_midpoint_codes\":%zu,\"groups\":%zu,\"Q5_code_coverage\":%zu,\"rejections\":%zu,\"down_weight_nrmse\":%.12g,\"down_weight_max_abs\":%.12g,\"old_tensor_error_gate\":false,\"gpu_or_quality_qualified\":false}\n",experts,gu_bytes,codes,groups,q5_seen.size(),rejections,norm_sq?std::sqrt(diff_sq/norm_sq):0,max_abs);return 0;
}catch(const std::exception& e){std::fprintf(stderr,"FAIL %s\n",e.what());return 2;}
