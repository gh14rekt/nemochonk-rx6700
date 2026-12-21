#!/usr/bin/env python3
"""CPU-only proof, actual host-wrapper and source-closure tests for HC HPA.

The wrapper is extracted from production source and linked to recording HIP
stubs. No HIP library is loaded, and no kernel body is compiled or executed.
"""
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'src/prefill/hc_qwen4.cu'


def function(source, marker):
    start = source.index(marker)
    brace = source.index('{', start)
    depth = 0
    for end in range(brace, len(source)):
        depth += (source[end] == '{') - (source[end] == '}')
        if not depth:
            return source[start:end+1]
    raise AssertionError('truncated production function: ' + marker)


def compile_cpu(source, target):
    subprocess.run(['g++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                    '-fno-fast-math', '-ffp-contract=off', '-fsanitize=undefined',
                    '-fno-sanitize-recover=all', '-I', str(ROOT), str(source), '-o', str(target)],
                   capture_output=True, text=True, timeout=60, check=True)


PREAMBLE = r'''
#include "src/prefill/hc_qwen4.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <string>
using hipStream_t=void*;
constexpr int hipSuccess=0;
struct hipDeviceProp_t {char gcnArchName[64];int warpSize;};
struct dim3 {unsigned x,y,z;dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}};
static std::string scenario;
static unsigned launches=0,queries=0;
static strata::prefill::qwen4_hpa::Metadata seen{};
int hipGetDevice(int* d){++queries;*d=scenario=="owner"?1:0;return scenario=="query-failure"?1:0;}
int hipGetDeviceProperties(hipDeviceProp_t* p,int){++queries;
 std::strcpy(p->gcnArchName,scenario=="arch"?"gfx900":"gfx906:sramecc+:xnack-");
 p->warpSize=scenario=="wave"?32:64;return scenario=="properties-failure"?1:0;}
int hipGetLastError(){return scenario=="launch-failure"?1:0;}
void fake_launch(dim3 grid,dim3 threads,int dynamic,void* stream,const uint16_t* w,
 const uint16_t* x,float* y,unsigned t,strata::prefill::qwen4_hpa::Metadata metadata){
 if(grid.x!=4||grid.y!=t/32||grid.z!=1||threads.x!=256||threads.y!=1||threads.z!=1||
    dynamic||!stream||!w||!x||!y)std::abort();
 ++launches;seen=metadata;
}
#define hipLaunchKernelGGL(K,G,B,S,STREAM,W,X,Y,T,M) fake_launch(G,B,S,STREAM,W,X,Y,T,M)
namespace strata::prefill::qwen4_hc {
'''
POSTAMBLE = r'''
}
int main(int argc,char** argv){
 if(argc!=3)return 3;
 scenario=argv[1];int64_t t=std::strtoll(argv[2],nullptr,10);int device=0;
 const uint16_t* x=reinterpret_cast<const uint16_t*>(uintptr_t(0x20000000));
 const uint16_t* w=reinterpret_cast<const uint16_t*>(uintptr_t(0x10000000));
 float* y=reinterpret_cast<float*>(uintptr_t(0x30000000));
 if(scenario=="null")w=nullptr;
 if(scenario=="align")w=reinterpret_cast<const uint16_t*>(uintptr_t(w)+2);
 if(scenario=="overlap")y=reinterpret_cast<float*>(const_cast<uint16_t*>(x));
 if(scenario=="overflow")w=reinterpret_cast<const uint16_t*>(UINTPTR_MAX-3);
 if(scenario=="negative-device")device=-1;
 if(scenario=="large-device")device=64;
 strata::prefill::qwen4_hpa::Metadata metadata{};
 for(auto& s:metadata.slabs)s={-14,15,1};
 const bool result=strata::prefill::qwen4_hc::down_weights_hpa(x,w,y,t,device,
                      reinterpret_cast<void*>(uintptr_t(0x1000)),metadata);
 metadata.slabs[0].minimum=42;
 if(launches&&seen.slabs[0].minimum!=-14)std::abort();
 std::printf("{\"result\":%s,\"launches\":%u,\"queries\":%u}\n",result?"true":"false",launches,queries);
}
'''


class RuntimeHpa(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='qwen4-hpa-cpu-')
        cls.directory = Path(cls.tmp.name)
        cls.state = cls.directory/'state'
        compile_cpu(ROOT/'tests/prefill/qwen4_hpa_state_test.cpp', cls.state)
        source = SOURCE.read_text()
        markers = ('[[noreturn]] void fatal(', 'bool admitted_device(', 'struct Span ', 'bool span(',
                   'bool separate(', 'bool all_disjoint(', 'void launched()', 'Mode requested_mode()',
                   'bool down_weights_hpa(')
        bodies = [function(source, marker) + (';' if marker == 'struct Span ' else '') for marker in markers]
        wrapper = cls.directory/'wrapper.cpp'
        wrapper.write_text(PREAMBLE + '\n'.join(bodies) + POSTAMBLE)
        cls.wrapper = cls.directory/'wrapper'
        compile_cpu(wrapper, cls.wrapper)
        cls.counterexamples = cls.directory/'counterexamples'
        compile_cpu(ROOT/'bench/qwen4_frontier/bf16_hpa_exact_cpu.cpp', cls.counterexamples)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_wrapper(self, case='valid', t=2560, mode='1', fatal=False):
        env = dict(os.environ, STRATA_Q4_HC=mode)
        result = subprocess.run([str(self.wrapper), case, str(t)], env=env,
                                text=True, capture_output=True, timeout=10,
                                preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0,0)))
        if fatal:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('QWEN4_HC_FATAL', result.stderr)
            self.assertEqual(result.stdout, '')
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_full_weight_proof_and_state_lifecycle(self):
        result = subprocess.run([str(self.state)], capture_output=True, text=True, timeout=45, check=True)
        value = json.loads(result.stdout)
        self.assertEqual(value['status'], 'PASS')
        self.assertEqual(value['groups'], 11)
        self.assertEqual(value['owner_matrices'], 80)
        self.assertEqual(value['synthetic_d2h_bytes'], 320*1024*1024)
        self.assertTrue(value['cpu_only'])

    def test_preserved_scaled_underflow_and_rounding_counterexamples(self):
        result = subprocess.run([str(self.counterexamples)], capture_output=True, text=True, timeout=45, check=True)
        rows=[json.loads(line) for line in result.stdout.splitlines()]
        summary=rows[-1]
        self.assertEqual(summary['kind'],'summary')
        self.assertEqual(summary['status'],'pass')
        self.assertEqual(summary['counterexamples'],7)
        self.assertTrue(summary['cpu_only'])

    def test_actual_wrapper_measured_shapes_copy_metadata_by_value(self):
        for t in (2560,4096):
            with self.subTest(t=t):
                row=self.run_wrapper(t=t)
                self.assertTrue(row['result']);self.assertEqual(row['launches'],1)

    def test_other_shapes_decline_before_device_query(self):
        for t in (-2**63,-1,0,1,512,1024,1792,2047,2048,2559,2561,4095,4097,2**63-1):
            with self.subTest(t=t):
                self.assertEqual(self.run_wrapper(t=t),{'result':False,'launches':0,'queries':0})

    def test_off_and_fused_decline_before_device_query(self):
        for mode in ('0','2'):
            for t in (2560,4096):
                self.assertEqual(self.run_wrapper(t=t,mode=mode),{'result':False,'launches':0,'queries':0})

    def test_pointer_bounds_decline_before_device_query(self):
        for case in ('null','align','overlap','overflow','negative-device','large-device'):
            with self.subTest(case=case):
                self.assertEqual(self.run_wrapper(case),{'result':False,'launches':0,'queries':0})

    def test_architecture_and_wave_decline_without_launch(self):
        for case in ('arch','wave'):
            row=self.run_wrapper(case)
            self.assertFalse(row['result']);self.assertEqual(row['launches'],0)

    def test_device_and_post_enqueue_errors_are_fatal(self):
        for case in ('owner','query-failure','properties-failure','launch-failure'):
            with self.subTest(case=case):self.run_wrapper(case,fatal=True)

    def test_original_kernel_bodies_and_mode_parser_unchanged(self):
        expected = {
            '__global__ __launch_bounds__(256) void tile_fused':'e2b96881599974dc33c229125fe72a5b21245bac577a9c7ed2be06a16de159e4',
            '__global__ __launch_bounds__(256) void tile(':'f4c9a5b931fa74a4d4d0f51757781e28ac8156cb296dd93a99778e6b9255d9a0',
            'template<int SPLIT> __global__ void sum_n4':'960963cf19853a2040bfc4813675187ca8c9d5c5df43a91b387d19e099e411b6',
            '__global__ __launch_bounds__(256) void n4_lds':'5620f516d1edf1e607c8f27c16701340b20a85e36c17005f78b3975119808fca',
            'Mode requested_mode()':'f8b5cc11455ffa4ceb190e57222c0483f003a80b82aae57bf096ece3a3cff1ac',
        }
        source=SOURCE.read_text()
        for marker,digest in expected.items():
            with self.subTest(marker=marker):
                self.assertEqual(hashlib.sha256(function(source,marker).encode()).hexdigest(),digest)

    def test_startup_and_main_prefill_source_closure(self):
        source=(ROOT/'src/prefill/prefill.cpp').read_text()
        prepare=function(source,'bool Prefill::prepare_qwen4_hpa_weights(')
        self.assertLess(prepare.index('if (!cfg.requested) return true'),prepare.index('const HpaOwner owner'))
        self.assertIn('cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToHost, m.cs)',prepare)
        self.assertIn('hpa_cuda_checked(cudaStreamSynchronize(m.cs)',prepare)
        self.assertIn('requested_device_bytes=0 init_wall_ms=',prepare)
        self.assertNotIn('cudaMalloc',prepare)
        self.assertEqual(source.count('qwen4_hc::down_weights_hpa('),1)
        body=function(source,'bool Prefill::run_impl(')
        self.assertIn('wd != &wd_q8 && wd->resident',body)
        self.assertIn('if (!q4_hc_route) q4_hc_route = qwen4_hc::down',body)
        generate=(ROOT/'src/program/generate.cpp').read_text()
        marker='sp.prepare_qwen4_hpa_weights(err)'
        self.assertEqual(generate.count(marker),1)
        position=generate.index(marker)
        self.assertLess(generate.index('sp.prepare_hc_f16_exact(err)'),position)
        # Weight proof must finish before the native service accepts requests;
        # the retired MTP head-borrow reservation is no longer a startup owner.
        self.assertLess(position,generate.index('std::printf("READY %lld stop'))

    def test_new_kernel_has_mode_guard_and_no_input_scan_or_rescale(self):
        source=SOURCE.read_text()
        kernel=function(source,'__global__ __launch_bounds__(256) void tile_weights_hpa')
        self.assertIn('qwen4_hpa::Metadata metadata',kernel)
        self.assertIn('hwreg(HW_REG_MODE, 0, 32)',kernel)
        self.assertIn('qwen4_hpa::mode_admitted(mode)',kernel)
        self.assertIn('weights_hpa_body<false>',kernel)
        fold=function(source,'__device__ __forceinline__ void weights_hpa_body')
        self.assertNotIn('scaled_half',fold)
        self.assertNotIn('restore_word',fold)
        self.assertIn('const float x0=expand(xs[q*32+row]),x1=expand(xs[q*32+row+1]);',fold)
        self.assertEqual(fold.count('=hpa_mix_weight<'),8)


if __name__ == '__main__':
    unittest.main(verbosity=2)
