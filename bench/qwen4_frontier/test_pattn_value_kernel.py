#!/usr/bin/env python3
"""CPU execution of exact value bodies with real lane barriers, not a GPU proof."""
from pathlib import Path
import json
import subprocess
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[2]
BENCH=ROOT/'bench/qwen4_frontier'

def kernel(source,start,end):
    body=source[source.index(start):source.index(end,source.index(start))]
    body=body.replace('__global__ ','').replace('__launch_bounds__(64) ','')
    body=body.replace('__launch_bounds__(256/D) ','')
    body=body.replace('__shared__ __align__(16)','alignas(16) static')
    # Identical mask stores become atomic in the CPU memory model. No numeric
    # expression or lane/control mapping is replaced.
    body=body.replace('__shared__ int s_masked;','static std::atomic<int> s_masked;')
    return body.replace('__shared__ ','static ')

def source():
    before=kernel((ROOT/'src/kernels/cuda/qsa_pattn.cu').read_text(),
        '__global__ void __launch_bounds__(64) ps_value_d4_kernel','\nbool pattn_device_ok()')
    after=kernel((BENCH/'pattn_value_kernels.cu').read_text(),
        'template<int D>\n__global__','\nbool device_ok()')
    return r'''
#include "strata/kernels/qsa_pattn.hpp"
#include "strata/kernels/kv_q8.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>
using namespace strata::kernels;
using std::min;
constexpr int G=8,CHUNK=64,NCM=33,PS_BLK=656,HD=256,NSC=4;
struct Index{int x=0,y=0,z=0;};
thread_local Index threadIdx;
Index blockIdx;
std::barrier<>* barrier=nullptr;
void __syncthreads(){barrier->arrive_and_wait();}
template<class T>T __ldg(const T* p){return *p;}
struct alignas(16) float4{float x,y,z,w;};
struct alignas(8) float2{float x,y;};
float4 make_float4(float a,float b,float c,float d){return {a,b,c,d};}
float2 make_float2(float a,float b){return {a,b};}
_Float16 __ushort_as_half(uint16_t b){_Float16 x;std::memcpy(&x,&b,2);return x;}
float __half2float(_Float16 x){return float(x);}
#define __expf(x) std::exp(x)
namespace reference {
'''+before+r'''
}
namespace candidate {
'''+after+r'''
}
template<class Function>void invoke(int threads,Function function){
    std::barrier<> sync(threads);barrier=&sync;
    std::vector<std::thread> lanes;lanes.reserve(threads);
    for(int t=0;t<threads;++t)lanes.emplace_back([=]{threadIdx.x=t;function();});
    for(auto& lane:lanes)lane.join();
    barrier=nullptr;
}
uint32_t state=0xabcd1234;
uint32_t next(){state^=state<<13;state^=state>>17;state^=state<<5;return state;}
void need(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
int main(){try{
    constexpr uint32_t canary=0x7fab1234;
    std::vector<int8_t> codes(2112*256);
    std::vector<uint16_t> scales(2112*4);
    for(auto& b:codes)b=int8_t(next());
    for(auto& b:scales)b=uint16_t(0x2000+(next()%0x1000));
    const auto codes_before=codes;
    const auto scales_before=scales;
    QsaAttnPools p;p.v_q=codes.data();p.v_scale=scales.data();
    std::vector<float> blocks(2*33*PS_BLK);
    uint64_t words=0;int calls=0;
    const std::array<int,4> widths{0,65,2051,2051};
    for(size_t pattern=0;pattern<widths.size();++pattern){
        const int width=widths[pattern];
        for(int kv=0;kv<2;++kv)for(int c=0;c<33;++c){
            float* b=blocks.data()+(kv*33+c)*PS_BLK;
            for(int h=0;h<8;++h)for(int cell=0;cell<64;++cell)
                b[h*64+cell]=std::ldexp(float(next()%1024),-12);
            for(int cell=0;cell<64;++cell){
                const long long row=(pattern==3 || ((cell+kv+c)%13==0))?-1:c*64+cell;
                std::memcpy(b+G*CHUNK+2*cell,&row,8);
            }
            for(int h=0;h<G;++h){
                b[G*CHUNK+2*CHUNK+h]=(c+h)%7==0?-FLT_MAX:float((c+h+kv)%9)*.25f;
                b[G*CHUNK+2*CHUNK+G+h]=float(1+(c*3+h)%17)*.125f;
            }
        }
        const auto blocks_before=blocks;
        int32_t steps[4]={0,width,width/4,width};
        const std::array<int32_t,4> steps_before{steps[0],steps[1],steps[2],steps[3]};
        std::vector<uint32_t> ref(16+4096+16,canary),got(ref.size(),canary);
        for(int kv=0;kv<2;++kv){
            blockIdx={kv,0,0};
            invoke(64,[&]{reference::ps_value_d4_kernel(p,steps,blocks.data(),2,33,reinterpret_cast<float*>(ref.data()+16));});
            ++calls;
        }
        for(int d:{4,2,1}){
            std::fill(got.begin(),got.end(),canary);
            for(int kv=0;kv<2;++kv){
                blockIdx={kv,0,0};
                invoke(256/d,[&]{
                    if(d==4)candidate::value_dims_kernel<4>(p,steps,blocks.data(),2,33,reinterpret_cast<float*>(got.data()+16));
                    else if(d==2)candidate::value_dims_kernel<2>(p,steps,blocks.data(),2,33,reinterpret_cast<float*>(got.data()+16));
                    else candidate::value_dims_kernel<1>(p,steps,blocks.data(),2,33,reinterpret_cast<float*>(got.data()+16));
                });
                ++calls;
            }
            need(ref==got,"actual value body changed output or output guard");
            for(int i=0;i<4096;++i){
                const auto b=got[16+i];need((b&0x7f800000u)!=0x7f800000u,"nonfinite or unwritten output");
                if(width==0 || pattern==3)need(b==0,"empty/masked output must be positive zero");
                ++words;
            }
            need(codes==codes_before&&scales==scales_before&&
                std::memcmp(blocks.data(),blocks_before.data(),blocks.size()*4)==0,"read-only input changed");
            need(std::memcmp(steps,steps_before.data(),sizeof steps)==0,"steps changed");
        }
        for(int i=0;i<16;++i)need(ref[i]==canary&&ref[ref.size()-1-i]==canary,"reference guard overwritten");
    }
    std::printf("{\"kernel_body_words_equal\":%llu,\"cpu_cta_invocations\":%d,\"gpu_execution\":false}\n",
                (unsigned long long)words,calls);
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}}
'''

class ActualKernelTests(unittest.TestCase):
    def test_actual_kernel_bodies_with_barriers(self):
        with tempfile.TemporaryDirectory(prefix='qsa-value-cta-') as directory:
            p=Path(directory);(p/'kernel.cpp').write_text(source())
            build=subprocess.run(['g++','-std=c++20','-O1','-pthread','-Wall','-Wextra','-Werror',
                '-Wno-unknown-pragmas','-fno-fast-math','-fno-strict-aliasing','-ffp-contract=off','-fsanitize=undefined',
                '-fno-sanitize-recover=all','-DSTRATA_GEOMETRY_Q4_LITE=1','-I'+str(ROOT/'include'),
                str(p/'kernel.cpp'),'-o',str(p/'kernel')],capture_output=True,text=True)
            self.assertEqual(build.returncode,0,build.stderr)
            result=subprocess.run([str(p/'kernel')],capture_output=True,text=True,timeout=120)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(json.loads(result.stdout),{'kernel_body_words_equal':49152,
                'cpu_cta_invocations':32,'gpu_execution':False})

if __name__=='__main__':unittest.main(verbosity=2)
