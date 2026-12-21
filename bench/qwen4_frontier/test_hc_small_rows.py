#!/usr/bin/env python3
"""CPU/UBSan proof of the actual HC host gate; no HIP library or GPU is used."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'src/prefill/hc_qwen4.cu'
SMALL = (512,1024,1792,2047,2048,4095)
BASE = (2560,4096)

PREFIX = r'''
#include "hc_qwen4.hpp"
#include "hc_qwen4_rows.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
using hipStream_t=void*;
using hipError_t=int;
constexpr hipError_t hipSuccess=0;
struct hipDeviceProp_t { char gcnArchName[32]; int warpSize; };
static int down_calls=0,inject_calls=0,fused_calls=0,device_calls=0;
static unsigned observed_t=0;
static hipStream_t observed_stream=nullptr;
inline hipError_t hipGetDevice(int* p){++device_calls;*p=0;return 0;}
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t* p,int){
 std::strcpy(p->gcnArchName,std::getenv("HC_ROWS_BAD_ARCH")?"gfx908":"gfx906");p->warpSize=64;return 0;
}
inline hipError_t hipGetLastError(){return 0;}
namespace strata::prefill::qwen4_hc {
namespace {
template<int KT,class S,bool SWIZZLE>void launch(const uint16_t*,const uint16_t*,float*,unsigned n,unsigned t,unsigned k,hipStream_t s){
 static_assert(KT==16&&!SWIZZLE&&sizeof(S)==2);assert(n==256&&k==8192);++down_calls;observed_t=t;observed_stream=s;
}
template<int KT,class S,bool SWIZZLE>void launch_fused(const uint16_t*,const uint16_t*,const uint16_t*,float*,float*,unsigned t,hipStream_t s){
 static_assert(KT==16&&!SWIZZLE&&sizeof(S)==2);++fused_calls;observed_t=t;observed_stream=s;
}
template<int SPLIT,int KT>hipError_t launch_n4_lds(const uint16_t*,const uint16_t*,float*,float*,unsigned t,unsigned k,hipStream_t s){
 static_assert(SPLIT==3&&KT==16);assert(k==8192);++inject_calls;observed_t=t;observed_stream=s;return 0;
}
'''

MAIN = r'''
int main(int argc,char** argv){
 using namespace strata::prefill::qwen4_hc;
 assert(argc==4);
 const int mode=std::atoi(argv[1]);const bool extension=std::atoi(argv[2])!=0;
 const bool unavailable=std::getenv("HC_ROWS_BAD_ARCH")!=nullptr;
 const auto* x=reinterpret_cast<const uint16_t*>(uintptr_t(0x10000000));
 const auto* wd=reinterpret_cast<const uint16_t*>(uintptr_t(0x20000000));
 const auto* wi=reinterpret_cast<const uint16_t*>(uintptr_t(0x21000000));
 auto* lo=reinterpret_cast<float*>(uintptr_t(0x30000000));
 auto* inj=reinterpret_cast<float*>(uintptr_t(0x32000000));
 void* stream=reinterpret_cast<void*>(uintptr_t(0x40000000));
 auto small=[](int64_t t){switch(t){case 512:case 1024:case 1792:case 2047:case 2048:case 4095:return true;default:return false;}};
 if(!std::strcmp(argv[3],"matrix")){
  std::vector<int64_t> shapes;
  for(int64_t t=-4096;t<=8192;++t)shapes.push_back(t);
  shapes.push_back(std::numeric_limits<int64_t>::min());shapes.push_back(std::numeric_limits<int64_t>::max());
  for(const int64_t t:shapes){
   down_calls=inject_calls=fused_calls=0;const int before=device_calls;
   const bool admitted=!unavailable&&mode!=0&&((t==2560||t==4096)||(mode==1&&extension&&small(t)));
   const int expected=admitted?(mode==2?2:1):0;
   const int got=down(x,wd,wi,lo,inj,t,0,stream);
   assert(got==expected&&down_calls==(expected==1)&&fused_calls==(expected==2));
   const bool injected=inject(x,wi,inj,lo,4096ull*256*4,t,0,stream);
   assert(injected==(admitted&&mode==1)&&inject_calls==int(injected));
   if(admitted){assert(observed_t==t&&observed_stream==stream);}
   if(mode==0||(!(t==2560||t==4096)&&!(mode==1&&extension&&small(t))))assert(device_calls==before);
  }
 }else{
  assert(!std::strcmp(argv[3],"guards")&&mode==1&&extension&&!unavailable);
  for(int64_t t:{512,1024,1792,2047,2048,4095}){
   down_calls=inject_calls=fused_calls=0;
   assert(down(x,wd,wi,lo,inj,t,0,stream)==1);
   const int before=device_calls;
   assert(down(nullptr,wd,wi,lo,inj,t,0,stream)==0);
   assert(down(x,reinterpret_cast<const uint16_t*>(uintptr_t(0x20000002)),wi,lo,inj,t,0,stream)==0);
   assert(down(x,wd,wi,reinterpret_cast<float*>(uintptr_t(0x10000000)),inj,t,0,stream)==0);
   assert(down(x,wd,wi,lo,inj,t,64,stream)==0);
   assert(device_calls==before&&down_calls==1);
   assert(!inject(x,wi,inj,lo,size_t(t)*12*4-1,t,0,stream));
   assert(!inject(x,wi,inj,inj,size_t(t)*12*4,t,0,stream));
   assert(device_calls==before&&inject_calls==0);
   assert(inject(x,wi,inj,lo,size_t(t)*12*4,t,0,stream)&&inject_calls==1);
  }
 }
 std::puts("CPU_ACTUAL_HC_GATE_PASS");
}
'''


def block(source,anchor):
    if source.count(anchor)!=1:raise RuntimeError('actual host-gate source seam changed: '+anchor)
    begin=source.index(anchor);opened=source.index('{',begin);depth=0
    for end in range(opened,len(source)):
        depth+=(source[end]=='{')-(source[end]=='}')
        if depth==0:return source[begin:end+1]
    raise RuntimeError('unterminated host block')


class Gate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(prefix='hc-small-gate-')
        path=Path(cls.temp.name)
        source=SOURCE.read_text()
        private=('[[noreturn]] void fatal(', 'bool measured_rows(', 'bool admitted_rows(',
                 'bool admitted_device(', 'struct Span {', 'bool span(', 'bool separate(',
                 'bool all_disjoint(', 'void launched(')
        public=('Mode requested_mode(', 'bool report_enabled(', 'int down(', 'bool inject(')
        host='\n'.join(block(source,s)+(';' if s.startswith('struct ') else '') for s in private)
        host+='\n}\n'+'\n'.join(block(source,s) for s in public)+'\n}\n'
        (path/'gate.cpp').write_text(PREFIX+host+MAIN)
        cls.binary=path/'gate'
        subprocess.run(['g++','-std=c++17','-O1','-Wall','-Wextra','-Werror','-fsanitize=undefined',
            '-fno-sanitize-recover=all','-I'+str(ROOT/'src/prefill'),str(path/'gate.cpp'),'-o',str(cls.binary)],
            check=True,capture_output=True,text=True)

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def run_gate(self,mode='1',flag=None,scenario='matrix',bad_arch=False):
        env=dict(os.environ)
        for key in ('STRATA_Q4_HC','STRATA_Q4_HC_SMALL_ROWS','HC_ROWS_BAD_ARCH'):env.pop(key,None)
        if mode is not None:env['STRATA_Q4_HC']=mode
        if flag is not None:env['STRATA_Q4_HC_SMALL_ROWS']=flag
        if bad_arch:env['HC_ROWS_BAD_ARCH']='1'
        result=subprocess.run([str(self.binary),mode or '0',str(int(flag=='1')),scenario],
            env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(result.stdout,'CPU_ACTUAL_HC_GATE_PASS\n')

    def test_absent_flag_preserves_old_admission(self):
        for mode in (None,'0','1','2'):
            with self.subTest(mode=mode):self.run_gate(mode)

    def test_only_literal_one_enables_extension(self):
        for flag in ('','0','1','01','true','yes','1x',' 1','1 ','2','-1'):
            with self.subTest(flag=flag):self.run_gate('1',flag)

    def test_off_and_fused_modes_never_admit_new_shapes(self):
        for mode in ('0','2'):
            with self.subTest(mode=mode):self.run_gate(mode,'1')

    def test_actual_pointer_device_and_scratch_gates_stay_in_force(self):
        self.run_gate('1','1','guards')

    def test_wrong_device_architecture_still_declines_without_launch(self):
        self.run_gate('1','1',bad_arch=True)

    def test_old_baseline_predicate_and_callsite_source_remain_explicit(self):
        source=SOURCE.read_text()
        self.assertIn('bool measured_rows(int64_t t) { return t==2560||t==4096; }',source)
        self.assertIn('row_gate::extension_admitted(t,static_cast<int>(mode),small)',source)
        self.assertIn('if(mode==Mode::off||!admitted_rows(t,mode))return 0;',source)
        self.assertIn('!admitted_rows(t,Mode::separate)||dead_lo_bytes<size_t(t)*3*4*4',source)


if __name__=='__main__':unittest.main(verbosity=2)
