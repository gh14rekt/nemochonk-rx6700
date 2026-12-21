#!/usr/bin/env python3
"""Host/UBSan protocol and source address proofs; no HIP library or GPU loaded."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT/'bench/qwen4_frontier/hc_shape_probe.cu'
SHAPES = (512, 1024, 1792, 2047, 2048, 2560, 4095, 4096)

MOCK = r'''
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
using hipStream_t=void*;using hipblasHandle_t=void*;
using hipEvent_t=void*;using hipError_t=int;using hipblasStatus_t=int;
constexpr int hipSuccess=0,HIPBLAS_STATUS_SUCCESS=0,hipStreamNonBlocking=1;
constexpr int hipMemcpyHostToDevice=1,hipMemcpyDeviceToHost=2,hipMemcpyDeviceToDevice=3;
constexpr int HIPBLAS_OP_T=1,HIPBLAS_OP_N=0,HIP_R_16BF=2,HIP_R_32F=4;
constexpr int HIPBLAS_COMPUTE_32F=1,HIPBLAS_GEMM_DEFAULT=0;
struct hipDeviceProp_t{char gcnArchName[32];int warpSize;int multiProcessorCount;};
inline const char* fault(){const char* p=std::getenv("HC_SHAPE_MOCK_FAULT");return p?p:"";}
inline bool is(const char* name){return (","+std::string(fault())+",").find(","+std::string(name)+",")!=std::string::npos;}
inline unsigned allocation_calls=0;
inline void* observed_buffer=nullptr;
inline hipError_t hipSetDevice(int){if(std::getenv("HC_SHAPE_MOCK_FORBID_DEVICE"))throw std::runtime_error("mock device operation forbidden");return 0;}
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t* p,int){std::strcpy(p->gcnArchName,is("wrong_arch")?"gfx908":"gfx906");p->warpSize=64;p->multiProcessorCount=60;return 0;}
inline const char* hipGetErrorString(int){return "mock HIP error";}
inline hipError_t hipGetLastError(){return 0;}
inline hipError_t hipStreamCreateWithFlags(hipStream_t* p,int){*p=reinterpret_cast<void*>(1);return 0;}
inline hipError_t hipStreamDestroy(hipStream_t){return 0;}
inline hipError_t hipStreamSynchronize(hipStream_t){return 0;}
inline hipError_t hipMalloc(void** p,size_t n){*p=std::malloc(n);if(++allocation_calls==7&&*p)observed_buffer=static_cast<uint8_t*>(*p)+256;return *p?0:1;}
inline hipError_t hipFree(void* p){std::free(p);return 0;}
inline hipError_t hipMemsetAsync(void* p,int v,size_t n,hipStream_t){std::memset(p,v,n);return 0;}
inline hipError_t hipMemcpy(void* p,const void* q,size_t n,int){std::memcpy(p,q,n);return 0;}
inline hipError_t hipMemcpyAsync(void* p,const void* q,size_t n,int,hipStream_t){std::memcpy(p,q,n);return 0;}
inline hipError_t hipEventCreate(hipEvent_t* p){*p=reinterpret_cast<void*>(1);return 0;}
inline hipError_t hipEventDestroy(hipEvent_t){return 0;}
inline hipError_t hipEventRecord(hipEvent_t,hipStream_t){return 0;}
inline hipError_t hipEventSynchronize(hipEvent_t){return 0;}
inline hipError_t hipEventElapsedTime(float* p,hipEvent_t,hipEvent_t){*p=1.0f;return 0;}
inline hipblasStatus_t hipblasCreate(hipblasHandle_t* p){*p=reinterpret_cast<void*>(1);return 0;}
inline hipblasStatus_t hipblasSetStream(hipblasHandle_t,hipStream_t){return 0;}
inline hipblasStatus_t hipblasDestroy(hipblasHandle_t){return 0;}
inline void fill(void* output,unsigned n,unsigned t,const uint16_t* x,bool skip=false){
 auto* y=static_cast<uint32_t*>(output);
 for(unsigned row=0;row<t;++row)for(unsigned m=0;m<n;++m){
  const size_t at=size_t(row)*n+m;if(skip&&at+1==size_t(t)*n)continue;
  y[at]=0x3f000000u|uint32_t((at+x[size_t(row)*8192])&0x7fffff);
 }
}
inline hipblasStatus_t hipblasGemmEx(hipblasHandle_t,int a,int b,int n,int t,int k,const void* alpha,
 const void*,int wt,int lda,const void* x,int xt,int ldx,const void* beta,void* y,int yt,int ldy,int compute,int algo){
 if(a!=HIPBLAS_OP_T||b!=HIPBLAS_OP_N||(n!=256&&n!=4)||k!=8192||wt!=HIP_R_16BF||xt!=HIP_R_16BF||
    yt!=HIP_R_32F||lda!=8192||ldx!=8192||ldy!=n||compute!=HIPBLAS_COMPUTE_32F||algo!=HIPBLAS_GEMM_DEFAULT||
    *static_cast<const float*>(alpha)!=1||*static_cast<const float*>(beta)!=0)throw std::runtime_error("wrong original BLAS arguments");
 fill(y,unsigned(n),unsigned(t),static_cast<const uint16_t*>(x));
 if(is("reference_nan"))static_cast<uint32_t*>(y)[0]=0x7fc00000u;return 0;
}
namespace strata::prefill::qwen4_hc {
inline unsigned down_calls=0;
template<int KT,class S,bool SWIZZLE>void launch(const uint16_t*,const uint16_t* x,float* y,unsigned n,unsigned t,unsigned k,hipStream_t){
 static_assert(KT==16&&!SWIZZLE&&sizeof(S)==2);if(n!=256||k!=8192)throw std::runtime_error("candidate geometry");
 ++down_calls;fill(y,n,t,x,is("skip_down_last"));auto* out=reinterpret_cast<uint32_t*>(y);
 if(is("down_word")||(is("late_down_word")&&down_calls>=5))out[0]^=1;
 if(is("down_nonfinite"))out[0]=0x7fc00000u;
 if(is("unused_observed"))static_cast<uint32_t*>(observed_buffer)[0]=0;
 if(is("input_word"))const_cast<uint16_t*>(x)[1]^=1;
 if(is("input_guard"))const_cast<uint16_t*>(x)[-1]^=1;
}
template<int SPLIT,int KT>hipError_t launch_n4_lds(const uint16_t*,const uint16_t* x,float* y,float* p,unsigned t,unsigned k,hipStream_t){
 static_assert(SPLIT==3&&KT==16);if(k!=8192)throw std::runtime_error("inject geometry");
 fill(p,12,t,x);fill(y,4,t,x,is("skip_inject_last"));
 if(is("inject_word"))reinterpret_cast<uint32_t*>(y)[0]^=1;
 if(is("scratch_guard"))reinterpret_cast<uint32_t*>(p)[size_t(t)*12]=0;
 if(is("partial_nan"))reinterpret_cast<uint32_t*>(p)[0]=0x7fc00000u;
 return 0;
}
}
'''


class HcShapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='hc-shapes-host-')
        cls.path = Path(cls.tmp.name)
        (cls.path/'hipblas').mkdir()
        (cls.path/'mock.hpp').write_text(MOCK)
        (cls.path/'hipblas/hipblas.h').write_text('#include "../mock.hpp"\n')
        source = PROBE.read_text()
        seam = '#include "../../src/prefill/hc_qwen4.cu"'
        if source.count(seam) != 1:
            raise RuntimeError('standalone production-source seam changed')
        (cls.path/'probe.cpp').write_text(source.replace(seam, '#include "mock.hpp"'))
        cls.binary = cls.path/'probe'
        subprocess.run(['g++','-std=c++17','-O1','-Wall','-Wextra','-Werror',
            '-Wno-misleading-indentation','-fsanitize=undefined','-fno-sanitize-recover=all',
            '-I'+str(cls.path),str(cls.path/'probe.cpp'),'-o',str(cls.binary)],
            check=True,capture_output=True,text=True)
        cls.args = ['--t','512','--reps','1','--rounds','2']
        for option, rows in (('--w',256),('--wi',4),('--x4096',4096)):
            n = rows*8192*2
            file = cls.path/(option[2:]+'.bf16')
            with file.open('wb') as f:
                f.truncate(n)
            # The mock fixtures are all zero: XOR is identity, so this is an
            # independent constant-time oracle for the entire FNV byte stream.
            h = (1469598103934665603*pow(1099511628211,n,1<<64)) % (1<<64)
            pin = '--x-fnv' if option=='--x4096' else option+'-fnv'
            cls.args += [option,str(file),pin,f'{h:016x}']

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def run_probe(self,args=None,fault='',forbid_device=False,extra_env=None):
        env = dict(os.environ,HC_SHAPE_MOCK_FAULT=fault)
        for key in ('HC_SHAPE_MOCK_FORBID_DEVICE','TENSILE_DB','TENSILE_DB2','TENSILE_SOLUTION_INDEX',
                    'ROCBLAS_LAYER','HIP_LAUNCH_BLOCKING','AMD_SERIALIZE_KERNEL','AMD_SERIALIZE_COPY'):
            env.pop(key,None)
        env.update(extra_env or {})
        if forbid_device: env['HC_SHAPE_MOCK_FORBID_DEVICE']='1'
        result = subprocess.run([str(self.binary),*(self.args if args is None else args)],
            env=env,capture_output=True,text=True)
        rows = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{')]
        return result,rows

    def test_no_argument_skips_before_device(self):
        result,_ = self.run_probe([],forbid_device=True)
        self.assertEqual(result.returncode,77,result.stderr)

    def test_pinned_prefix_cpu_mode_has_no_device_call(self):
        result,rows = self.run_probe(self.args+['--check-only','1'],forbid_device=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(rows[-1]['status'],'CPU_INPUTS_ONLY')
        self.assertEqual(rows[0]['source_rows'],4096)
        self.assertEqual(rows[0]['prefix_rows'],512)
        expected = 1469598103934665603*pow(1099511628211,512*8192*2,1<<64)%(1<<64)
        self.assertEqual(rows[0]['prefix_x_fnv64'],f'{expected:016x}')
        self.assertFalse(rows[0]['runtime_small_chunk_capture'])

    def test_good_mock_pair_coverage_dead_lo_and_abba(self):
        result,rows = self.run_probe()
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(rows[-1]['status'],'PASS')
        phases = {r['phase'] for r in rows if r['kind']=='parity'}
        self.assertIn('dead_lo_after_same_stream_consumer',phases)
        timing = [r for r in rows if r['kind']=='timing']
        self.assertEqual([r['arm'] for r in timing],['hipblas_down_inject',
            'production_bf16_k16_gsu3','production_bf16_k16_gsu3','hipblas_down_inject'])
        self.assertTrue(all(r['input_payloads_unchanged'] for r in timing))

    def test_dispatch_only_does_not_claim_candidate(self):
        result,rows = self.run_probe(self.args+['--dispatch-only','1'],fault='down_word')
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(rows[-1]['status'],'BLAS_DISPATCH_ONLY')
        self.assertFalse(any(r['kind']=='timing' for r in rows))
        self.assertFalse(rows[-1]['candidate_parity'])

    def test_timing_refuses_observers_but_dispatch_can_log(self):
        for key in ('TENSILE_DB','TENSILE_DB2','ROCBLAS_LAYER','HIP_LAUNCH_BLOCKING'):
            result,rows = self.run_probe(forbid_device=True,extra_env={key:'1'})
            self.assertEqual(result.returncode,1)
            self.assertIn('observer/debug environment',result.stderr)
            self.assertFalse(rows)
        result,rows = self.run_probe(self.args+['--dispatch-only','1'],
            extra_env={'TENSILE_DB':'0x8000','ROCBLAS_LAYER':'2'})
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(rows[-1]['status'],'BLAS_DISPATCH_ONLY')

    def test_shape_parse_and_pin_refusals_before_device(self):
        bad = []
        for value in ('0','31','256','1023','2561','4097','-1','512junk'):
            a = self.args.copy();a[1]=value;bad.append(a)
        bad += [self.args+['--t','512'],self.args+['--unknown','1']]
        a = self.args.copy();a[a.index('--w-fnv')+1]='0000000000000000';bad.append(a)
        for args in bad:
            result,rows = self.run_probe(args,forbid_device=True)
            self.assertNotEqual(result.returncode,0)
            self.assertNotIn('mock device operation forbidden',result.stderr)
            self.assertFalse(any(r.get('status')=='PASS' for r in rows))

    def test_poisoned_oracles_reject_missing_writes_and_both_roles(self):
        for fault in ('skip_down_last','skip_inject_last','reference_nan','down_nonfinite','partial_nan'):
            with self.subTest(fault=fault):
                result,rows = self.run_probe(fault=fault)
                self.assertEqual(result.returncode,1)
                self.assertFalse(any(r['kind']=='timing' for r in rows))
                self.assertFalse(any(r.get('status')=='PASS' for r in rows))

    def test_only_initial_finite_mismatch_has_typed_rejection(self):
        for fault in ('down_word','inject_word'):
            with self.subTest(fault=fault):
                result,rows = self.run_probe(fault=fault)
                self.assertEqual(result.returncode,3,result.stderr)
                self.assertEqual([r['kind'] for r in rows],
                    ['identity','device','reference_integrity','parity','integrity','rejection'])
                self.assertEqual(rows[0]['protocol'],2)
                self.assertEqual(rows[-1],{'kind':'rejection','status':'NUMERICAL_REJECT',
                    'reason':'candidate_library_arithmetic','phase':'initial_poisoned_pair',
                    'timing_records':0,'runtime_qualified':False})
                self.assertEqual(rows[-3]['nonfinite'],0)
                self.assertGreater(rows[-3]['down_differ']+rows[-3]['inject_differ'],0)
                self.assertTrue(rows[-2]['all_input_bytes_equal'])
                self.assertTrue(rows[-2]['private_partial_checked'])
                self.assertTrue(rows[-2]['guards_pass'])
                self.assertEqual(rows[-2]['allocations'],7)
                self.assertEqual(rows[-2]['guard_bytes'],3584)
                self.assertFalse(any(r['kind']=='timing' for r in rows))

    def test_arithmetic_difference_never_masks_an_integrity_failure(self):
        for other in ('input_word','input_guard','scratch_guard','partial_nan','unused_observed','down_nonfinite'):
            with self.subTest(other=other):
                result,rows = self.run_probe(fault='down_word,'+other)
                self.assertEqual(result.returncode,1,result.stderr)
                self.assertFalse(any(r['kind'] in ('timing','rejection') for r in rows))
                self.assertFalse(any(r.get('status')=='PASS' for r in rows))

    def test_control_mismatch_cannot_be_a_continuable_rejection(self):
        for t in ('2560','4096'):
            with self.subTest(t=t):
                args=self.args.copy();args[1]=t
                result,rows=self.run_probe(args,fault='down_word')
                self.assertEqual(result.returncode,1,result.stderr)
                self.assertIn('candidate/library arithmetic mismatch',result.stderr)
                self.assertFalse(any(r['kind'] in ('timing','rejection') for r in rows))

    def test_guards_and_full_input_payload_are_checked(self):
        for fault in ('input_word','input_guard','scratch_guard','unused_observed','wrong_arch'):
            with self.subTest(fault=fault):
                result,rows = self.run_probe(fault=fault)
                self.assertEqual(result.returncode,1)
                self.assertFalse(any(r.get('status')=='PASS' for r in rows))
                if fault=='input_word': self.assertIn('input payload modified',result.stderr)

    def test_late_timing_corruption_cannot_emit_pass(self):
        result,rows = self.run_probe(fault='late_down_word')
        self.assertEqual(result.returncode,1)
        self.assertFalse(any(r['kind']=='rejection' for r in rows))
        self.assertFalse(any(r.get('status')=='PASS' for r in rows))
        self.assertFalse(any(r['kind']=='timing' and r['arm']=='production_bf16_k16_gsu3' for r in rows))

    def test_down_owner_mapping_and_tails(self):
        local = [(2*(tid%16)+i%2+32*(i//2),2*(tid//16)+j)
                 for tid in range(256) for j in range(2) for i in range(4)]
        self.assertEqual(len(set(local)),64*32)
        self.assertEqual(set(local),{(m,n) for m in range(64) for n in range(32)})
        for t in SHAPES:
            last = (t-1)//32
            valid = [(m,last*32+n) for m,n in local if last*32+n<t]
            self.assertEqual(len(valid),64*(t-32*last))
            self.assertLess(max(n for _,n in valid),t)
            # Staging clamps the inactive final rows to T-1 before loading.
            self.assertTrue(all(0<=min(last*32+n,t-1)<t for _,n in local))
        for mt in range(4):
            actual = [((mt*128+off)%8192)+q for off in range(0,8192,16) for q in range(16)]
            self.assertEqual(actual,[(mt*128+q)%8192 for q in range(8192)])
            self.assertEqual(len(set(actual)),8192)

    def test_gsu3_order_full_row_bounds_and_dead_lo_extent(self):
        logical = ((8192+47)//48)*16
        all_positions = []
        for split in range(3):
            actual = [16*split+(j//16)*48+q for j in range(0,logical,16) for q in range(16)]
            live = [k for k in actual if k<8192]
            self.assertEqual(live,[k for k in range(8192) if (k//16)%3==split])
            all_positions += live
        self.assertEqual(sorted(all_positions),list(range(8192)))
        for t in SHAPES:
            last = (t-1)//64
            rows = [last*64+tid//4 for tid in range(256) if last*64+tid//4<t]
            self.assertEqual(len(rows),4*(t-64*last))
            self.assertEqual(max((2*t*4+row*4+3) for row in rows),t*12-1)
            self.assertLess(t*12,t*256)

    def test_baseline_gate_and_standalone_source_seam_are_preserved(self):
        source = (ROOT/'src/prefill/hc_qwen4.cu').read_text()
        self.assertIn('bool measured_rows(int64_t t) { return t==2560||t==4096; }',source)
        bench = PROBE.read_text()
        self.assertIn('#include "../../src/prefill/hc_qwen4.cu"',bench)
        self.assertNotIn('hc::down(',bench)
        self.assertNotIn('hc::inject(',bench)


if __name__=='__main__': unittest.main(verbosity=2)
