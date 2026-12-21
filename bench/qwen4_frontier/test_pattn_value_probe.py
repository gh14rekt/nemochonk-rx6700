#!/usr/bin/env python3
"""CPU protocol/fault and actual-lambda mapping tests. No device parity claim."""
from pathlib import Path
import copy
import importlib.util
import json
import os
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT/'bench/qwen4_frontier'


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


OLD = module('pattn_old_tests', BENCH/'test_pattn_probe.py')
RESULTS = module('pattn_value_results', BENCH/'pattn_value_results.py')

MOCK = r'''
#include "pattn_value_probe.hpp"
#include <cuda_runtime.h>
using strata::kernels::QsaAttnPools;
bool produce(const float* q,const QsaAttnPools& p,float* scratch,uint64_t nf,float* out,int64_t n,bool candidate) {
    if(candidate && fault("dispatch"))return false;
    if(candidate && fault("skip"))return true;
    const size_t bytes=size_t(n)*4096*4;
    const bool all_masked=p.page_table[0]<0 && p.page_table[1]<0;
    if(all_masked)std::memset(out,0,bytes);
    else std::memcpy(out,q,bytes-(candidate&&fault("partial")?4:0));
    if(candidate && fault("bit")) {uint32_t b;std::memcpy(&b,out,4);b^=1;std::memcpy(out,&b,4);}
    if(candidate && fault("tail"))out[n*4096]=0;
    if(candidate && fault("prefix"))out[-1]=0;
    if(candidate && fault("scratch"))scratch[nf]=0;
    if(candidate && fault("input"))const_cast<int8_t*>(p.k_q)[0]=127;
    if(candidate && fault("nan")) {uint32_t nan=0x7fc00000;std::memcpy(out,&nan,4);}
    return true;
}
namespace strata::kernels {
bool qsa_pattn_batch(const float* q,const QsaAttnPools& p,const int32_t*,const int32_t*,int64_t,const QsaShapes&,
                    float* scratch,uint64_t nf,float* out,int64_t n,void*,QsaPattnLaunchReceipt* receipt) {
    if(receipt){*receipt={};receipt->queries=n;receipt->batch=n;receipt->score_launches=1;receipt->value_launches=1;
                receipt->score_ctas=66*n;receipt->value_ctas=2*n;}
    return produce(q,p,scratch,nf,out,n,false);
}
bool qsa_pattn_diagnostic_part(const float* q,const QsaAttnPools& p,const int32_t*,const int32_t*,int64_t,
                             const QsaShapes&,float* scratch,uint64_t nf,float* out,int64_t n,int part,void*) {
    if(!part){std::memcpy(scratch,q,size_t(n)*4096*4);return true;}
    return produce(q,p,scratch,nf,out,n,false);
}
}
namespace strata::bench::qsa_value {
bool launch(const QsaAttnPools& p,const int32_t*,const float* blocks,uint64_t nf,float* out,int64_t n,
            int dims,void*,Receipt* receipt) {
    if(receipt)*receipt={dims,256/dims+(fault("receipt")?1:0),uint64_t(n)*2};
    return produce(blocks,p,const_cast<float*>(blocks),nf,out,n,true);
}
}
'''


def lambda_source():
    def fold(source):
        start = source.index('        const auto fold4 = ')
        end = source.index('        const auto vld = ', start)
        return source[start:end]
    reference = fold((ROOT/'src/kernels/cuda/qsa_pattn.cu').read_text())
    candidate = fold((BENCH/'pattn_value_kernels.cu').read_text())
    return r'''
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
constexpr int G=8,CHUNK=64;
struct alignas(16) float4{float x,y,z,w;};
void original(float (&a)[4][G],const float (&spt)[CHUNK][G],int cell,uint32_t code,float scale){
''' + reference + r'''
    fold4(cell,code,scale);
}
template<int D> void changed(float (&a)[D][G],const float (&spt)[CHUNK][G],int cell,uint32_t code,float scale){
''' + candidate + r'''
    fold4(cell,code,scale);
}
uint32_t rng=0x12345678;
uint32_t next(){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
template<int D> bool check(uint64_t& words){
    // Each actual production lambda performs its complete ordered cell fold.
    // D only changes ownership of independent dimensions; no cross-lane sum.
    for(int pattern=0;pattern<8;++pattern){
        alignas(16) float weights[CHUNK][G];
        uint8_t codes[CHUNK][256];float scales[CHUNK][4];
        for(int c=0;c<CHUNK;++c){
            for(int h=0;h<G;++h)weights[c][h]=std::ldexp(float(int(next()%257)-128),-10);
            for(int d=0;d<256;++d)codes[c][d]=uint8_t(next());
            for(int g=0;g<4;++g)scales[c][g]=std::ldexp(float(1+next()%31),-12+int(next()%8));
        }
        float expected[256][G]{};
        for(int t=0;t<64;++t){
            float a[4][G]{};
            for(int c=0;c<CHUNK;++c){
                if(pattern && c%pattern==0)continue;
                uint32_t code;std::memcpy(&code,codes[c]+4*t,4);
                original(a,weights,c,code,scales[c][t/16]);
            }
            for(int d=0;d<4;++d)for(int h=0;h<G;++h)expected[4*t+d][h]=a[d][h];
        }
        bool seen[256]{};
        for(int t=0;t<256/D;++t){
            float a[D][G]{};
            for(int c=0;c<CHUNK;++c){
                if(pattern && c%pattern==0)continue;
                uint32_t code=0;std::memcpy(&code,codes[c]+D*t,D);
                changed<D>(a,weights,c,code,scales[c][D*t/64]);
            }
            for(int d=0;d<D;++d){
                if(seen[D*t+d])return false;
                seen[D*t+d]=true;
                for(int h=0;h<G;++h){
                    if(std::memcmp(&a[d][h],&expected[D*t+d][h],4))return false;
                    ++words;
                }
            }
        }
        for(bool v:seen)if(!v)return false;
    }
    return true;
}
int main(){
    uint64_t words=0;
    if(!check<1>(words)||!check<2>(words)||!check<4>(words))return 1;
    std::printf("{\"lambda_words_equal\":%llu,\"dimension_ownership_complete\":true}\n",(unsigned long long)words);
}
'''


class ValueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='qsa-value-host-')
        cls.path = Path(cls.tmp.name)
        (cls.path/'cuda_runtime.h').write_text(OLD.MOCK_CUDA)
        (cls.path/'mock.cpp').write_text(MOCK)
        (cls.path/'lambda.cpp').write_text(lambda_source())
        cls.exe, cls.fold = cls.path/'probe', cls.path/'fold'
        flags = ['g++', '-std=c++17', '-O1', '-Wall', '-Wextra', '-Werror',
                 '-fsanitize=undefined', '-fno-sanitize-recover=all', '-Wno-unknown-pragmas',
                 '-fno-fast-math', '-ffp-contract=off', '-DSTRATA_GEOMETRY_Q4_LITE=1',
                 '-I'+str(cls.path), '-I'+str(ROOT/'include'), '-I'+str(BENCH)]
        subprocess.run([*flags, str(BENCH/'pattn_value_probe.cpp'), str(cls.path/'mock.cpp'),
                        '-o', str(cls.exe)], check=True, capture_output=True, text=True)
        subprocess.run([*flags, str(cls.path/'lambda.cpp'), '-o', str(cls.fold)],
                       check=True, capture_output=True, text=True)
        cls.fixture = cls.path/'fixture.bin'
        cls.fixture.write_bytes(OLD.fixture()[0])
        cls.good = cls.run_probe(queries=17)
        if cls.good.returncode:
            raise RuntimeError(cls.good.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def run_probe(cls, fault=None, queries=17, **args):
        env = dict(os.environ)
        env.pop('PATTN_MOCK_FAULT', None)
        if fault:
            env['PATTN_MOCK_FAULT'] = fault
        command = [str(cls.exe), '--fixture', str(cls.fixture), '--queries', str(queries), '--reps', '1']
        for key, value in args.items():
            command += ['--'+key.replace('_', '-'), str(value)]
        return subprocess.run(command, capture_output=True, text=True, env=env, timeout=60)

    def test_actual_fold_lambdas_and_complete_dimension_ownership(self):
        result = subprocess.run([str(self.fold)], capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout), {'lambda_words_equal':49152,'dimension_ownership_complete':True})

    def test_complete_host_protocol_has_separate_comparison_baselines(self):
        receipt = RESULTS.validate(self.good.stdout, self.good.returncode)
        self.assertEqual(receipt['records'], 138)
        self.assertEqual(len(receipt['comparisons']), 6)
        self.assertEqual(receipt['fullword_oracles'], {'capture_pre':4,'edge_mixed_masked':4,
            'edge_all_masked':4,'capture_restored':4,'timed':24,'post_timing':24})
        self.assertFalse(receipt['e2e_or_runtime_qualification'])

    def test_full_fixture_and_runtime_width_prefixes(self):
        for q in (1,366,373,400):
            with self.subTest(queries=q):
                result = self.run_probe(queries=q)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(RESULTS.validate(result.stdout, 0)['fixture']['queries'], q)

    def test_check_only_does_not_require_a_device(self):
        result = self.run_probe(fault='no_device', check_only=1)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(result.stdout.splitlines()), 1)

    def test_allocation_guards_input_bytes_and_oracle_faults_fail(self):
        for fault in ('dispatch','receipt','skip','partial','bit','nan','prefix','tail','scratch','input'):
            with self.subTest(fault=fault):
                result = self.run_probe(fault=fault)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(json.loads(result.stdout.splitlines()[-1]), {'kind':'result','pass':False})

    def test_invalid_query_prefix_rejected_before_device(self):
        self.assertNotEqual(self.run_probe(queries=401).returncode, 0)
        self.assertNotEqual(self.run_probe(queries=0).returncode, 0)

    def test_parser_rejects_nonzero_exit_or_summary_only(self):
        with self.assertRaises(RuntimeError):
            RESULTS.validate(self.good.stdout, 1)
        rows = self.good.stdout.splitlines()
        with self.assertRaises(RuntimeError):
            RESULTS.validate('\n'.join(rows[:2]+rows[-1:]), 0)

    def test_parser_rejects_missing_duplicate_and_reordered_records(self):
        rows = self.good.stdout.splitlines()
        for text in ('\n'.join(rows[:-1]), '\n'.join(rows[:3]+rows[4:]),
                     '\n'.join(rows[:4]+[rows[3]]+rows[4:]),
                     '\n'.join(rows[:4]+[rows[5],rows[4]]+rows[6:])):
            with self.assertRaises(RuntimeError):
                RESULTS.validate(text, 0)

    def test_parser_rejects_false_dispatch_or_incomplete_words(self):
        rows = [json.loads(line) for line in self.good.stdout.splitlines()]
        for kind, key, value in [('dispatch','threads',999),('dispatch','value_ctas',1),
                                 ('oracle','different',1),('oracle','nonfinite',1),('oracle','words',1),
                                 ('integrity','input_bytes',1),('integrity','guard_bytes',1),
                                 ('timing','gpu_stream_ms',0),('timing','comparison','value_d8')]:
            bad = copy.deepcopy(rows)
            next(row for row in bad if row['kind']==kind)[key]=value
            with self.subTest(kind=kind,key=key), self.assertRaises(RuntimeError):
                RESULTS.validate('\n'.join(json.dumps(row) for row in bad), 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
