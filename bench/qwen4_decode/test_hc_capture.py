#!/usr/bin/env python3
"""Execute the real HC capture writer with CPU memcpy shims; no GPU claim."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from test_capture import SHIM, ROOT
from hc_capture import read_hc_capture

SOURCE = r'''
#include "strata/core/verify_hc_capture.hpp"
#include <iostream>
int main(){
 std::string err;
 for(int replica=0;replica<2;++replica){
  strata::core::VerifyHcCapture c;
  if(!c.init(0,0,10,2048,8,true,err)){std::cerr<<err;return 3;}
  for(int T:{8,1,2,3,4,5,6,7})for(int epoch=0;epoch<3;++epoch){
   std::vector<float> r(T*8192),bo(T*2048),ip(T*4),lo(T*256),rs(T*4),io(T*4),mix(T*2048),norm(8192);
   std::vector<int32_t> tokens(T);uint16_t weight=0;
   for(int half=0;half<2;++half){
    const float base=float(replica*50000+half*10000+epoch*1000);
    for(size_t i=0;i<r.size();++i)r[i]=base+float(i)*0.125f;
    for(size_t i=0;i<bo.size();++i)bo[i]=base+float(i)*0.25f;
    for(size_t i=0;i<ip.size();++i)ip[i]=base+float(i);
    for(size_t i=0;i<norm.size();++i)norm[i]=1.f+float(i)/1024.f;
    strata::kernels::FusedGrArgs a[8];
    for(int t=0;t<T;++t){auto& x=a[t];x.R=x.R_out=r.data()+t*8192;x.apply=t%2;x.bo_prev=bo.data()+t*2048;x.inj_prev=ip.data()+t*4;
     x.w_norm=norm.data();x.w_down=x.w_up=x.w_inject=&weight;x.lo=lo.data()+t*256;x.rs=rs.data()+t*4;x.inject_out=io.data()+t*4;x.mixed=mix.data()+t*2048;tokens[t]=100+t;}
    if(!c.before(0,half,T,0,T,1,true,a,nullptr,err)){std::cerr<<err;return 4;}
    for(int t=0;t<T;++t)if(t%2)for(int i=0;i<8192;++i)r[t*8192+i]+=128.f;
    for(size_t i=0;i<lo.size();++i)lo[i]=base+float(i)*0.5f;
    for(size_t i=0;i<rs.size();++i)rs[i]=base+float(i)+1.f;
    for(size_t i=0;i<io.size();++i)io[i]=base+float(i)+2.f;
    for(size_t i=0;i<mix.size();++i)mix[i]=base+float(i)+3.f;
    if(!c.after(0,half,T,a,nullptr,err)){std::cerr<<err;return 5;}
   }
   if(!c.finish(T,1000+epoch,tokens.data(),true,nullptr,err)){std::cerr<<err;return 6;}
  }
 }
}
'''

class HcCaptureTest(unittest.TestCase):
    def test_writer_offsets_instances_and_bounds(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td);(d/'cuda_runtime.h').write_text(SHIM);(d/'writer.cpp').write_text(SOURCE)
            subprocess.run([shutil.which('g++') or 'c++','-std=c++17','-O2','-I'+str(d),'-I'+str(ROOT/'include'),str(d/'writer.cpp'),'-o',str(d/'writer')],check=True)
            env={**os.environ,'STRATA_Q4_HC_CAPTURE_DIR':str(d),'STRATA_Q4_HC_CAPTURE_LAYERS':'0','STRATA_Q4_HC_CAPTURE_SKIP':'0','STRATA_Q4_HC_CAPTURE_WINDOWS':'2'}
            subprocess.run([str(d/'writer')],env=env,check=True,capture_output=True)
            files=sorted(d.glob('hc-*.bin'));self.assertEqual(len(files),64)
            for path in files:
                f=read_hc_capture(path);m,x=f['meta'],f['arrays'];t=m['T'];epoch=m['pos']-1000;base=(m['instance']-1)*50000+m['half']*10000+epoch*1000
                self.assertIn(epoch,(0,1));self.assertEqual(m['apply_mask'],sum(1<<i for i in range(t) if i%2))
                self.assertEqual(x['R'],tuple(base+i*0.125 for i in range(t*8192)))
                self.assertEqual(x['R_after'],tuple(base+i*0.125+(128 if (i//8192)%2 else 0) for i in range(t*8192)))
                self.assertEqual(x['bo'],tuple(base+i*0.25 if (i//2048)%2 else 0 for i in range(t*2048)))
                self.assertEqual(x['inj_prev'],tuple(base+i if (i//4)%2 else 0 for i in range(t*4)))
                self.assertEqual(x['lo'],tuple(base+i*0.5 for i in range(t*256)))
                self.assertEqual(x['rs'],tuple(base+i+1 for i in range(t*4)))
                self.assertEqual(x['inject_out'],tuple(base+i+2 for i in range(t*4)))
                self.assertEqual(x['mixed'],tuple(base+i+3 for i in range(t*2048)))
                self.assertEqual(x['norm'],tuple(1+i/1024 for i in range(8192)))
            original=files[0].read_bytes();bad=d/'bad.bin'
            for raw in (original[:-1],original+b'\0',b'BADMAGIC'+original[8:]):
                bad.write_bytes(raw)
                with self.assertRaises(ValueError):read_hc_capture(bad)
            env['STRATA_Q4_HC_CAPTURE_LAYERS']='0,0';p=subprocess.run([str(d/'writer')],env=env,capture_output=True)
            self.assertEqual(p.returncode,3);self.assertIn(b'duplicate layer',p.stderr)

if __name__=='__main__':unittest.main()
