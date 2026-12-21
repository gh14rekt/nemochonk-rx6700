// CPU checks for the device-compatible metadata and original HC mapping.
// No HIP dependency and no device/build qualification claim.
#include "bf16_hpa_exact.hpp"
#include "bf16_hpa_meta.hpp"
#define HC_LDS_INDEX_ONLY
#include "../../src/prefill/hc_bf16_clone_kernel.hpp"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
namespace h=q4_bf16_hpa_exact;
void check(bool b,const char* text){if(!b){std::fprintf(stderr,"%s\n",text);std::exit(1);}}
h::Range expand(q4_hpa::Meta m){h::Range r;r.minimum=m.minimum;r.maximum=m.maximum;r.normals=m.flags&1;r.subnormals=(m.flags>>1)&1;r.nonfinite=(m.flags>>2)&1;return r;}
int main(){
 uint64_t conversions=0,admissions=0,coordinates=0,weight_identity_checks=0;
 for(unsigned word=0;word<65536;++word){
  q4_hpa::Meta m=q4_hpa::empty_meta();q4_hpa::observe(m,uint16_t(word));h::Range r;r.observe(uint16_t(word));
  const uint32_t flags=(r.normals?1u:0u)|(r.subnormals?2u:0u)|(r.nonfinite?4u:0u);
  check(m.minimum==r.minimum&&m.maximum==r.maximum&&m.flags==flags,"per-word metadata classification");
  const unsigned e=(word>>7)&255;
  const bool weight_ok=e>=113&&e<=142;
  check(q4_hpa::weights_only_admitted(m)==weight_ok,"unscaled normal-half weight admission");
  if(weight_ok||(word&0x7fff)==0){
   const uint16_t half_word=q4_hpa::scaled_half(uint16_t(word),0);
   _Float16 half;std::memcpy(&half,&half_word,sizeof half);
   check(h::word(static_cast<float>(half))==(word<<16),"unscaled half weight preserves effective FP32 bits");
   ++weight_identity_checks;
  }
  if(e>0&&e<255)for(int target=-14;target<=15;++target){
   const int s=target-(int(e)-127);
   check(q4_hpa::scaled_half(uint16_t(word),s)==h::scaled_half(uint16_t(word),s),"device-compatible half conversion");
   ++conversions;
  }
 }
 std::mt19937 rng(0x906128u);
 for(unsigned i=0;i<1000000;++i){
  q4_hpa::Meta w{int(rng()%254)-126,0,1},x{int(rng()%254)-126,0,1};
  w.maximum=std::min(127,w.minimum+int(rng()%85));x.maximum=std::min(127,x.minimum+int(rng()%85));
  if(i%11==0)w.flags=rng()%8;
  if(i%13==0)x.flags=rng()%8;
  const auto a=h::admit(expand(w),expand(x),8192);
  const auto b=q4_hpa::decide(w,x);
  check(a.accepted==bool(b.enabled),"device-compatible admission");
  if(a.accepted)check(a.weight_shift==b.weight_shift&&a.input_shift==b.input_shift,"device-compatible shifts");
  ++admissions;
 }
 for(unsigned mt=0;mt<4;++mt){
  check(hc_lds::k_start(mt,8192)==mt*128,"HC cyclic origin");
  for(unsigned off=0;off<8192;++off)check(hc_lds::cyclic_k(mt*128,off,8192)==(mt*128+off)%8192,"HC cyclic sequence");
  std::vector<unsigned> seen(64*32);
  for(unsigned tid=0;tid<256;++tid)for(unsigned j=0;j<2;++j)for(unsigned i=0;i<4;++i){
   const auto m=q4_hpa::local_m(tid,i),n=q4_hpa::local_n(tid,j);
   check(m==hc_lds::local_m(tid,i)&&n==hc_lds::local_n(tid,j),"original output coordinates");
   check(q4_hpa::x_first(i,j)==hc_lds::x_first(i,j),"original operand reversal");
   check(m==2*(tid%16)+32*(i/2)+(i%2)&&n==2*(tid/16)+j,"packed half selection coordinates");
   check(++seen[n*64+m]==1,"duplicate output");++coordinates;
  }
  for(auto count:seen)check(count==1,"missing output");
 }
 for(unsigned e=1;e<255;++e)for(uint32_t frac:{0u,1u,0x123456u,0x7fffffu})for(uint32_t sign:{0u,0x80000000u}){
  const uint32_t b=sign|(e<<23)|frac;
  for(int target=1;target<255;++target){const int shift=int(e)-target;
   check(q4_hpa::restore_word(b,shift)==h::word(h::restore(h::value(b),shift)),"device-compatible inverse scale");}
 }
 for(uint32_t z:{0u,0x80000000u})for(int s=-141;s<=141;++s)check(q4_hpa::restore_word(z,s)==z,"zero sign inverse scale");
 check(q4_hpa::restore_word(1,0)==0x7fc12345u&&q4_hpa::restore_word(0x7f800000u,0)==0x7fc12345u,"impossible inverse-scale postcondition is visible");
 check(!q4_hpa::decide({-127,0,1},{0,0,1}).enabled,"invalid metadata lower exponent");
 check(!q4_hpa::decide({0,128,1},{0,0,1}).enabled,"invalid metadata upper exponent");
 check(!q4_hpa::decide({0,0,9},{0,0,1}).enabled,"unknown metadata flags");
 check(q4_hpa::weights_only_admitted({-14,15,1}),"weight interval endpoints");
 for(auto m:{q4_hpa::Meta{-15,0,1},{0,16,1},{0,0,3},{0,0,5},{0,0,9},{1,0,1},q4_hpa::empty_meta()})check(!q4_hpa::weights_only_admitted(m),"weight refusal boundaries and special classes");
 std::printf("{\"status\":\"pass\",\"cpu_only\":true,\"conversions\":%llu,\"admission_pairs\":%llu,\"original_output_coordinates\":%llu,\"unscaled_weight_identity_checks\":%llu}\n",(unsigned long long)conversions,(unsigned long long)admissions,(unsigned long long)coordinates,(unsigned long long)weight_identity_checks);
}
