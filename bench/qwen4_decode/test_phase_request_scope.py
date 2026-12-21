"""Exercise the actual observer control kernels with CPU launch intrinsics.

This checks bounded sample selection and request scoping, not GPU timing or
memory ordering. The hardware observer still needs its clean/phase/clean run.
"""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class PhaseRequestScope(unittest.TestCase):
    def test_actual_scope_and_marker_control(self):
        source = (ROOT / 'src/kernels/cuda/qwen4_phase_trace.cu').read_text()
        start = source.index('constexpr unsigned Capacity =')
        end = source.index('// Same bounded host-bracketed', start)
        actual = source[start:end]
        program = r'''
#include "strata/kernels/qwen4_phase_trace.hpp"
#include <iostream>
#include <stdexcept>
#include <vector>
using strata::kernels::Q4Phase;
#define __global__
struct { unsigned x=0; } threadIdx, blockIdx;
unsigned long long wall_clock64(){static unsigned long long tick=0;return ++tick;}
unsigned atomicAdd(unsigned* p,unsigned v){const unsigned old=*p;*p+=v;return old;}
''' + actual + r'''
void need(bool x){if(!x)throw std::runtime_error("phase request scope");}
int main(){
 std::vector<Record> records(Capacity);Control c{};c.records=records.data();c.warm_only=1;
 int32_t pos=0;
 auto window=[&](int width){marker_kernel(&c,int(Q4Phase::StageEntry),width,-1,&pos,nullptr);++pos;};
 // Prompt-tail verifier calls must not enter the decode window census.
 request_scope_kernel(&c,false,false);
 for(int i=0;i<200;++i)for(int t:{1,2,3,8})window(t);
 need(c.window==0 && c.count==0);
 // Cold decode is counted even after both old sample limits would be full.
 request_scope_kernel(&c,true,false);
 for(int i=0;i<200;++i)for(int t:{1,2,3,8})window(t);
 need(c.window==800 && c.count==0);
 for(int t:{1,2,3,8})need(c.seen[t]==200 && c.eligible[t]==0 && c.sampled[t]==0);
 // Warm decode retains exactly the bounded T2/T3 samples.
 request_scope_kernel(&c,true,true);
 for(int i=0;i<60;++i)for(int t:{1,2,3,8})window(t);
 need(c.window==1040 && c.count==96 && c.dropped==0);
 for(int t:{1,2,3,8})need(c.seen[t]==260 && c.eligible[t]==60 && c.sampled[t]==((t==2||t==3)?48u:0u));
 need(records.front().window==802 && records.front().width==2);
 // Closing the scope clears a prior active window before another marker.
 c.active=1;request_scope_kernel(&c,false,false);
 marker_kernel(&c,int(Q4Phase::LayerDone),3,0,&pos,nullptr);
 need(c.count==96 && c.active==0);
 // Historical all-request selection still counts/samples cold decode.
 c={};c.records=records.data();request_scope_kernel(&c,true,false);
 for(int i=0;i<3;++i)window(2);
 need(c.window==3 && c.seen[2]==3 && c.eligible[2]==3 && c.sampled[2]==3 && c.count==3);
 std::cout<<"actual phase control: prompt exclusion, cold census, warm cap, close PASS\n";
}
'''
        with tempfile.TemporaryDirectory(prefix='qwen4-phase-scope-') as td:
            root = Path(td)
            (root/'case.cpp').write_text(program)
            subprocess.run([shutil.which('c++') or 'c++','-std=c++17','-O2','-Wall','-Wextra','-Werror',
                            '-I'+str(ROOT/'include'),str(root/'case.cpp'),'-o',str(root/'case')],
                           check=True,capture_output=True,text=True)
            result = subprocess.run([str(root/'case')],check=True,capture_output=True,text=True)
            self.assertIn('cold census, warm cap, close PASS',result.stdout)

    def test_driver_scope_brackets_prompt_and_decode(self):
        source = (ROOT/'src/program/generate.cpp').read_text()
        begin = source.index('if (!phase_request(false, false))')
        prompt = source.index('std::printf("RESUME ',begin)
        done = source.index('tr("prompt done (slots refilled)")',prompt)
        decode = source.index('if (!phase_request(true, resume > 0))',done)
        timer = source.index('const Clock::time_point d0 = Clock::now();',decode)
        self.assertLess(begin,prompt)
        self.assertLess(done,decode)
        self.assertLess(decode,timer)


if __name__ == '__main__': unittest.main()
