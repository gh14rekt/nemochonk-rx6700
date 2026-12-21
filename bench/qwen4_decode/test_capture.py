#!/usr/bin/env python3
"""CPU execution of the actual capture writer with memcpy-only HIP shims."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from capture import read_capture, route_report

ROOT = Path(__file__).resolve().parents[2]
SHIM = r'''
#pragma once
#include <cstdlib>
#include <cstring>
using cudaStream_t = void*;
constexpr int cudaSuccess=0, cudaMemcpyDeviceToDevice=0, cudaMemcpyDeviceToHost=1;
inline int cudaGetDevice(int* d) { *d=0; return 0; }
inline int cudaSetDevice(int) { return 0; }
inline int cudaMalloc(void** p, size_t n) { *p=std::malloc(n); return *p?0:1; }
inline int cudaFree(void* p) { std::free(p); return 0; }
inline int cudaMemset(void* p, int v, size_t n) { std::memset(p,v,n); return 0; }
inline int cudaMemsetAsync(void* p,int v,size_t n,void*) { return cudaMemset(p,v,n); }
inline int cudaMemcpyAsync(void* d,const void* s,size_t n,int,void*) { std::memcpy(d,s,n); return 0; }
inline int cudaStreamSynchronize(void*) { return 0; }
'''
SOURCE = r'''
#include "strata/core/verify_moe_capture.hpp"
#include <iostream>
int main() {
    std::string err;
    for (int replica=0;replica<2;replica++) {
    strata::core::VerifyMoeCapture c;
    if(!c.init(2,20,30,2048,512,8,256,8,true,err)) {std::cerr<<err;return 3;}
    for (int T : {1,2,4,8}) {
        std::vector<float> x(T*2048), w(T*8), sh(T*2048), ga(T), y(T*2048);
        std::vector<int32_t> ids(T*8), tokens(T);
        for(int i=0;i<T*2048;i++) {x[i]=float(i)*0.125f; sh[i]=-float(i);y[i]=float(i)*2;}
        for(int i=0;i<T*8;i++) {ids[i]=(i*37)%256;w[i]=float(i)*0.0625f;}
        for(int i=0;i<T;i++) {ga[i]=float(i)+1;tokens[i]=100+i;}
        const int group=T==1?1:2, split=(T+1)/2;
        for(int g=0;g<group;g++) {
            const int tb=g*split, n=(g==0?split:T-split);
            if(!c.record(23,T,tb,n,group,true,g==1,true,x.data()+tb*2048,ids.data()+tb*8,
                         w.data()+tb*8,sh.data()+tb*2048,ga.data()+tb,y.data()+tb*2048,nullptr,err)) {
                std::cerr<<err;return 4;
            }
        }
        for(int rep=0;rep<8;rep++) {
            if(!c.finish(T,1000+rep,tokens.data(),true,true,nullptr,err)) {std::cerr<<err;return 5;}
        }
    }
    }
}
'''


class CaptureTest(unittest.TestCase):
    def test_writer_and_reader(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d/'cuda_runtime.h').write_text(SHIM)
            (d/'writer.cpp').write_text(SOURCE)
            subprocess.run([shutil.which('g++') or 'c++', '-std=c++17', '-O2', '-I'+str(d),
                            '-I'+str(ROOT/'include'), str(d/'writer.cpp'), '-o', str(d/'writer')], check=True)
            env = {**os.environ, 'STRATA_Q4_VERIFY_CAPTURE_DIR': str(d),
                   'STRATA_Q4_VERIFY_CAPTURE_LAYERS': '23', 'STRATA_Q4_VERIFY_CAPTURE_SKIP': '1',
                   'STRATA_Q4_VERIFY_CAPTURE_WINDOWS': '2', 'STRATA_Q4_VERIFY_CAPTURE_EVERY': '2'}
            subprocess.run([str(d/'writer')], env=env, check=True, capture_output=True)
            frames = [read_capture(x) for x in sorted(d.glob('*.bin'))]
            self.assertEqual(len(frames), 16)
            self.assertEqual({c['meta']['instance'] for c in frames}, {1, 2})
            for c in frames:
                m, a = c['meta'], c['arrays']; t = m['T']
                self.assertIn(m['pos'], (1001,1003))
                self.assertEqual((m['device'],m['layer']), (2,23))
                self.assertEqual(a['x'], tuple(i*0.125 for i in range(t*2048)))
                self.assertEqual(a['ids'], tuple((i*37)%256 for i in range(t*8)))
                self.assertEqual(a['weights'], tuple(i*0.0625 for i in range(t*8)))
                self.assertEqual(a['shared'], tuple(-float(i) for i in range(t*2048)))
                self.assertEqual(a['output'], tuple(float(i)*2 for i in range(t*2048)))
                self.assertEqual(a['tokens'], tuple(100+i for i in range(t)))
                split = (t+1)//2
                self.assertEqual(a['shared_gate'], tuple(0.0 if i<split else float(i)+1 for i in range(t)))
                self.assertEqual(m['flags'], (1<<16)|sum(1<<i for i in range(split,t)))
            self.assertEqual({r['T'] for r in route_report(frames)['routing']}, {1,2,4,8})
            original = Path(frames[0]['path']).read_bytes(); bad = d/'bad.bin'
            for data in (original[:-1], original+b'\0', b'INVALID!'+original[8:]):
                bad.write_bytes(data)
                with self.assertRaises(ValueError): read_capture(bad)
            env['STRATA_Q4_VERIFY_CAPTURE_LAYERS'] = '23,23'
            p = subprocess.run([str(d/'writer')], env=env, capture_output=True)
            self.assertEqual(p.returncode, 3)
            self.assertIn(b'duplicate layer', p.stderr)


if __name__ == '__main__': unittest.main()
