#!/usr/bin/env python3
"""CPU contracts/source gates only; no HIP runtime, image or device is loaded."""
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
CUDA = '''#pragma once
#include <stdexcept>
using cudaError_t=int; using cudaStream_t=void*; using cudaEvent_t=void*;
using cudaGraph_t=void*; using cudaGraphExec_t=void*;
constexpr int cudaSuccess=0,cudaStreamNonBlocking=1,cudaStreamCaptureModeThreadLocal=2;
constexpr int cudaMemcpyHostToDevice=1,cudaMemcpyDeviceToHost=2,cudaMemcpyDeviceToDevice=3;
struct cudaDeviceProp {char gcnArchName[64];int warpSize;};
inline const char* cudaGetErrorString(int){return "GPU STUB WAS REACHED";}
'''
BLAS = '''#pragma once
#include <stdexcept>
using cublasStatus_t=int;using cublasHandle_t=void*;
constexpr int CUBLAS_STATUS_SUCCESS=0,CUBLAS_OP_T=1,CUBLAS_OP_N=2;
constexpr int CUDA_R_16BF=3,CUDA_R_32F=4,CUBLAS_COMPUTE_32F=5,CUBLAS_GEMM_DEFAULT=6;
'''
ENTRIES = r'''
#include "hc_qwen4.hpp"
#include "tests/hip/hc_qwen4_mode_witness.hpp"
#include <stdexcept>
namespace strata::prefill::qwen4_hc {
int down(const uint16_t*,const uint16_t*,const uint16_t*,float*,float*,int64_t,int,void*) {throw std::runtime_error("GPU STUB WAS REACHED");}
bool down_weights_hpa(const uint16_t*,const uint16_t*,float*,int64_t,int,void*,qwen4_hpa::Metadata) {throw std::runtime_error("GPU STUB WAS REACHED");}
bool inject(const uint16_t*,const uint16_t*,float*,float*,size_t,int64_t,int,void*) {throw std::runtime_error("GPU STUB WAS REACHED");}
bool short_inject(const uint16_t*,const uint16_t*,float*,float*,size_t,int64_t,int,void*) {throw std::runtime_error("GPU STUB WAS REACHED");}
}
namespace strata::test::hc_component {
ModeReport mode_witness(const uint16_t*,const uint16_t*,float*,unsigned,int,void*,prefill::qwen4_hpa::Metadata,unsigned) {throw std::runtime_error("GPU STUB WAS REACHED");}
}
'''


MODE_STUB = r'''
#include "tests/hip/hc_qwen4_parity_contract.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
using hipError_t=int;using hipStream_t=void*;
constexpr int hipSuccess=0,hipMemcpyHostToDevice=1,hipMemcpyDeviceToHost=2;
static std::string scenario;
static std::vector<std::function<void()>> uploads;
static std::function<void()> launch;
static unsigned copies=0,frees=0,drains=0;
const char* hipGetErrorString(int){return "mock device failure";}
int hipMalloc(void** p,size_t n){*p=std::malloc(n);return *p?0:1;}
int hipFree(void* p){if(!uploads.empty()||launch)std::abort();++frees;std::free(p);return 0;}
int hipMemsetAsync(void* p,int value,size_t n,void*){std::memset(p,value,n);return 0;}
#define HIP_SYMBOL(x) (&(x))
template<class T> int hipMemcpyToSymbolAsync(T* to,const void* from,size_t n,size_t,int,void*) {
 ++copies;if(scenario=="copy-failure"&&copies==2)return 1;
 uploads.emplace_back([=]{std::memcpy(to,from,n);});return 0;
}
template<class T> int hipMemcpyToSymbol(T* to,const void* from,size_t n,size_t,int){std::memcpy(to,from,n);return 0;}
int hipMemcpy(void* to,const void* from,size_t n,int){std::memcpy(to,from,n);return 0;}
int hipStreamSynchronize(void*) {
 ++drains;if(scenario=="sync-failure")return 1;
 for(auto& f:uploads)f();
 uploads.clear();if(launch){launch();launch={};}return 0;
}
namespace strata::test::hc_component::mode_internal {ModeRecord* records=nullptr;unsigned requested=0;}
namespace strata::prefill::qwen4_hc_mode_test {
bool down_weights_hpa(const uint16_t*,const uint16_t*,float*,int64_t t,int,void*,qwen4_hpa::Metadata metadata) {
 if(scenario=="decline")return false;
 if(scenario=="throw")throw std::runtime_error("mock launch refusal");
 launch=[=]{
  using namespace strata::test::hc_component;
  for(size_t i=0;i<size_t(t)/32*16;++i) {
   const unsigned mode=mode_internal::requested;
   mode_internal::records[i]={1008,1008|mode,1008,
    unsigned(mode==0&&qwen4_hpa::admitted(metadata.slabs[(i/4)%4])),0x48435041};
   if(scenario=="bad-record"&&i==1279)mode_internal::records[i].restored^=1;
  }
  if(scenario=="guard-write")mode_internal::records[-1].saved=0;
 };return true;
}
}
'''
MODE_MAIN = r'''
int main(int argc,char** argv) {
 if(argc!=2)return 3;
 scenario=argv[1];
 strata::prefill::qwen4_hpa::Metadata metadata{};
 for(auto& slab:metadata.slabs)slab={-14,15,1};
 bool failed=false;
 try {
  const auto report=strata::test::hc_component::mode_witness(nullptr,nullptr,nullptr,2560,0,
    reinterpret_cast<void*>(uintptr_t(1)),metadata,0);
  if(report.hpa_waves!=1280)std::abort();
 }catch(const std::runtime_error&){failed=true;}
 if(failed!=(scenario!="success")||!uploads.empty()||launch||frees!=1||drains==0)std::abort();
 std::printf("LOCAL_DRAIN_BEFORE_FREE_PASS scenario=%s drains=%u\n",scenario.c_str(),drains);
}
'''


def compile_cpu(paths, output, include=()):
    result = subprocess.run(['g++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
        '-fno-fast-math', '-frounding-math', '-ffp-contract=off', '-fsanitize=undefined',
        '-fno-sanitize-recover=all', '-I'+str(ROOT), '-I'+str(ROOT/'src/prefill'),
        *('-I'+str(p) for p in include), *(str(p) for p in paths), '-o', str(output)],
        capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise RuntimeError(result.stderr)


class Component(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        cls.tmp = tempfile.TemporaryDirectory(prefix='hc-component-cpu-')
        cls.path = Path(cls.tmp.name)
        cls.contract = cls.path/'contract'
        compile_cpu([ROOT/'tests/prefill/qwen4_hc_component_contract_test.cpp'], cls.contract)
        source = (ROOT/'tests/hip/hc_qwen4_parity.cpp').read_text()
        names = set(re.findall(r'\b(cuda\w+)\(', source)) - {'cudaGetErrorString'}
        (cls.path/'cuda_runtime.h').write_text(CUDA + ''.join(
            'inline int '+n+'(...){throw std::runtime_error("GPU STUB WAS REACHED");}\n' for n in sorted(names)))
        names = set(re.findall(r'\b(cublas\w+)\(', source))
        (cls.path/'cublas_v2.h').write_text(BLAS + ''.join(
            'inline int '+n+'(...){throw std::runtime_error("GPU STUB WAS REACHED");}\n' for n in sorted(names)))
        (cls.path/'entries.cpp').write_text(ENTRIES)
        cls.probe = cls.path/'probe-host-only'
        compile_cpu([ROOT/'tests/hip/hc_qwen4_parity.cpp', cls.path/'entries.cpp'], cls.probe, [cls.path])
        witness=(ROOT/'tests/hip/hc_qwen4_mode_witness.cu').read_text()
        host=witness[witness.index('namespace strata::test::hc_component {\nnamespace {'):]
        (cls.path/'mode-host.cpp').write_text(MODE_STUB+host+MODE_MAIN)
        cls.mode_host=cls.path/'mode-host'
        compile_cpu([cls.path/'mode-host.cpp'],cls.mode_host)
        cls.env = {k: v for k, v in os.environ.items() if not k.startswith(('TENSILE_', 'ROCBLAS_')) and k not in
            ('HIP_LAUNCH_BLOCKING', 'AMD_SERIALIZE_KERNEL', 'AMD_SERIALIZE_COPY', 'STRATA_Q4_HC_REPORT')}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def execute(self, *args, env=None):
        return subprocess.run([str(self.probe), *args], text=True, capture_output=True, timeout=20, env=env or self.env)

    def test_independent_fma_oracles_and_negative_contracts(self):
        r = subprocess.run([str(self.contract)], text=True, capture_output=True, timeout=20)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('words=316 cases=9 modes=4', r.stdout)
        self.assertIn('MODE coverage, restoration and missing-wave negatives PASS', r.stdout)

    def test_no_arguments_skips_before_any_gpu_call(self):
        r = self.execute()
        self.assertEqual(r.returncode, 77, r.stderr)
        self.assertNotIn('GPU STUB', r.stdout+r.stderr)

    def test_invalid_shape_rejected_before_file_or_device_access(self):
        r = self.execute('--t', '513', '--mode', '1', '--small', '1', '--down', 'missing', '--inject', 'missing', '--x', 'missing')
        self.assertEqual(r.returncode, 1)
        self.assertIn('outside production admission', r.stderr)
        self.assertNotIn('GPU STUB', r.stderr)

    def test_short_injection_contract(self):
        for t in (95, 96, 97, 511, 512, 513, 768, 769, 1023, 1024, 1025, 1536, 1537):
            args = ['--t', str(t), '--mode', '1', '--short-inject', '1', '--x-source-rows', '4096',
                    '--down', 'missing', '--inject', 'missing', '--x', 'missing']
            r = self.execute(*args)
            self.assertIn('fixture length' if 96 <= t <= 1536 and t not in (512, 1024) else 'short injection requires', r.stderr)
            self.assertNotIn('GPU STUB', r.stderr)

    def test_sweep_requires_full_matrix_and_no_timing(self):
        args = ['--mode','1','--short-inject','1','--sweep','1','--x-source-rows','4096',
                '--down','missing','--inject','missing','--x','missing']
        self.assertIn('fixture length', self.execute(*args).stderr)
        for opt in ('--t','--bench','--rounds','--reps'):
            self.assertIn('sweep requires', self.execute(*args,opt,'1').stderr)
        for i in (3,7):
            bad=args.copy();bad[i]='0'
            self.assertIn('sweep requires', self.execute(*bad).stderr)

    def test_short_injection_strip_order(self):
        strips = []
        for r in range(3):
            got = [k+q for k in range(16*r, 8192, 48) for q in range(16)]
            self.assertEqual(got, [k for k in range(8192) if k//16%3 == r])
            self.assertEqual(len(got) + (16 if r == 2 else 0), 171*16)
            strips.extend(got)
        self.assertEqual(sorted(strips), list(range(8192)))

    def test_clean_environment_rejects_extra_solution_controls(self):
        for key in ('TENSILE_DB2', 'TENSILE_SOLUTION_INDEX', 'ROCBLAS_LAYER', 'HIP_LAUNCH_BLOCKING'):
            with self.subTest(key=key):
                r = self.execute('--t', '2560', '--mode', '1', '--down', 'missing', '--inject', 'missing', '--x', 'missing',
                    env=dict(self.env, **{key:'0'}))
                self.assertEqual(r.returncode, 1)
                self.assertNotIn('fixture length', r.stderr)
                self.assertNotIn('GPU STUB', r.stderr)

    def test_input_only_extent_and_prefix_contract(self):
        paths = [self.path/'mock-w', self.path/'mock-wi', self.path/'mock-x']
        sizes = (256*8192*2, 4*8192*2, 4096*8192*2)
        for p, n in zip(paths, sizes):
            with p.open('wb') as f:
                f.truncate(n)
        args = ['--t','512','--mode','1','--small','1','--x-source-rows','4096','--check-only','1',
            '--down',str(paths[0]),'--inject',str(paths[1]),'--x',str(paths[2])]
        r = self.execute(*args)
        self.assertEqual(r.returncode, 0, r.stderr)
        records = [json.loads(s) for s in r.stdout.splitlines()]
        self.assertEqual(records[-1]['status'], 'CPU_INPUTS_ONLY')
        self.assertTrue(records[0]['actual_prefix_replay'])
        self.assertNotEqual(records[0]['source_activation_fnv64'], records[0]['activation_fnv64'])
        self.assertNotIn('GPU STUB', r.stdout+r.stderr)
        with paths[2].open('r+b') as f:
            f.truncate(sizes[2]-2)
        r = self.execute(*args)
        self.assertEqual(r.returncode, 1)
        self.assertIn('fixture length', r.stderr)

    def test_uninstrumented_production_source_remains_exact(self):
        source = (ROOT/'src/prefill/hc_qwen4.cu').read_text()
        stripped, count = re.subn(r'^#ifdef STRATA_HC_HPA_TEST_(?:ENTER|LEAVE)\n[^\n]+\n#endif\n', '', source, flags=re.M)
        self.assertEqual(count, 2)
        self.assertEqual(hashlib.sha256(stripped.encode()).hexdigest(), 'bad38cd24db6929d2ea3608dd9e34620720ddd7e28e07ae9f3b9685813eadbde')
        witness = (ROOT/'tests/hip/hc_qwen4_mode_witness.cu').read_text()
        self.assertIn('#include "../../src/prefill/hc_qwen4.cu"', witness)
        self.assertIn('#define qwen4_hc qwen4_hc_mode_test', witness)
        self.assertIn('hipStreamSynchronize(s)', witness)
        self.assertLess(witness.index('hipStreamSynchronize(s)'), witness.index('hipMemcpy(host.data()'))

    def test_witness_object_is_not_linked_into_serving(self):
        source = (ROOT/'CMakeLists.txt').read_text()
        ref = '$<TARGET_OBJECTS:strata_qwen4_hc_mode_witness>'
        self.assertEqual(source.count(ref), 1)
        target = source[source.index('add_executable(qwen4_hc_parity'):]
        self.assertIn(ref, target[:target.index('target_include_directories')])
        self.assertIn('OBJECT EXCLUDE_FROM_ALL tests/hip/hc_qwen4_mode_witness.cu', source)
        self.assertNotIn('STRATA_HC_HPA_TEST_ENTER', source)

    def test_actual_mode_wrapper_drains_before_free_on_failures(self):
        for scenario in ('success','decline','copy-failure','throw','bad-record','guard-write'):
            with self.subTest(scenario=scenario):
                r=subprocess.run([str(self.mode_host),scenario],text=True,capture_output=True,timeout=10)
                self.assertEqual(r.returncode,0,r.stderr)
                self.assertIn('LOCAL_DRAIN_BEFORE_FREE_PASS',r.stdout)

    def test_failed_device_drain_is_fatal(self):
        r=subprocess.run([str(self.mode_host),'sync-failure'],text=True,capture_output=True,timeout=10)
        self.assertNotEqual(r.returncode,0)
        self.assertIn('MODE witness cleanup: mock device failure',r.stderr)
        self.assertNotIn('LOCAL_DRAIN_BEFORE_FREE_PASS',r.stdout)


if __name__ == '__main__':
    unittest.main(verbosity=2)
