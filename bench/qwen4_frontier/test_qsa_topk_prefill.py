#!/usr/bin/env python3
"""CPU admission/source tests; no device numerical or performance claim.

The host oracle compiles the actual new entry body. Only its single CUDA launch
expression is replaced by a recording stub. Original kernel source is checked
against its pinned pre-existing version by removing the new entry exactly.
"""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL_SELECT_SHA = '4f573f0046852e39b1db4d432c73057fc335c75a700c32077e1f3b50e1923c8d'
SIGNATURE = 'bool qsa_block_topk_prefill_cooperative('
LAUNCH = '''block_topk_wide_scan_kernel<false, false><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(
        scores, steps, max_blocks, cap, ids);'''


def entry(source):
    start = source.index(SIGNATURE)
    end = source.index('\n}\n', start)+3
    return source[start:end]


class PrefillCooperative(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT/'src/kernels/cuda/qsa_select.cu').read_text()
        cls.body = entry(cls.source)
        if cls.body.count(LAUNCH) != 1:
            raise ValueError('Reviewed launch changed')
        transformed = cls.body.replace(LAUNCH, '''host_launch((unsigned)nq, TK_T, 0, (cudaStream_t)stream,
        scores, steps, max_blocks, cap, ids);''')
        oracle = r'''
#include "strata/kernels/qsa_select.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
namespace strata::kernels {
using cudaStream_t=void*; using cudaError_t=int;
constexpr int cudaSuccess=0, TK_T=1024;
static int device_queries=0, launches=0, error_queries=0, gfx=1, fail=0;
static unsigned grid=0, threads=0, shared=0;
static bool topk_current_device_is_gfx906(){++device_queries;return gfx;}
static int cudaGetLastError(){++error_queries;return fail;}
static const char* cudaGetErrorString(int){return "injected launch error";}
static void host_launch(unsigned g,unsigned t,unsigned d,void*,const float*,const int32_t*,int64_t,int64_t,int32_t*){
    ++launches;grid=g;threads=t;shared=d;
}
''' + transformed + r'''
}
int main(int argc,char**argv){
    using namespace strata::kernels;
    if(argc==3 && std::strcmp(argv[1],"parse")==0){
        const auto c=qsa_topk_prefill::parse(std::strcmp(argv[2],"UNSET")==0?nullptr:argv[2]);
        std::printf("requested=%d error=%d\n",int(c.requested),int(c.error!=nullptr));return 0;
    }
    if(argc!=14)return 90;
    int64_t a[13];for(int i=0;i<13;++i)a[i]=std::strtoll(argv[i+1],nullptr,10);
    QsaShapes s{};s.idx_n_head=a[4];s.idx_dim=a[5];s.idx_block=a[6];s.idx_top_k=a[7];
    gfx=a[10];fail=a[12];float scores=0;int32_t steps=0,ids=0;
    const bool result=qsa_block_topk_prefill_cooperative(a[11]==1?nullptr:&scores,
        a[11]==2?nullptr:&steps,a[0],a[2],a[3],s,a[11]==3?nullptr:&ids,nullptr,a[1],a[8],a[9]);
    std::printf("result=%d devices=%d launches=%d errors=%d grid=%u threads=%u shared=%u\n",
        int(result),device_queries,launches,error_queries,grid,threads,shared);
}
'''
        cls.temp = tempfile.TemporaryDirectory(prefix='qsa-topk-prefill-host-')
        path = Path(cls.temp.name)
        (path/'oracle.cpp').write_text(oracle)
        cls.binary = path/'oracle'
        subprocess.run(['c++','-std=c++17','-O2','-Wall','-Wextra','-Werror',
            '-I',str(ROOT/'include'),str(path/'oracle.cpp'),'-o',str(cls.binary)],check=True,
            stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def run_case(self, **changes):
        params=dict(q=256,active=14401,max=87502,cap=2051,heads=4,dim=128,block=4,k=2048,
                    requested=1,ordinary=1,gfx=1,null=0,fail=0)
        env=os.environ.copy()
        for key in ('STRATA_TOPK_OLD','STRATA_TOPK_REG_MIN_BLOCKS'):env.pop(key,None)
        for key in list(changes):
            if key.startswith('STRATA_'):env[key]=changes.pop(key)
        params.update(changes)
        result=subprocess.run([str(self.binary),*[str(v) for v in params.values()]],env=env,
            stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=5)
        return result

    def test_original_source_and_only_prefill_caller(self):
        original=self.source.replace(self.body+'\n','',1)
        self.assertEqual(hashlib.sha256(original.encode()).hexdigest(),ORIGINAL_SELECT_SHA)
        self.assertEqual(self.source.count(SIGNATURE),1)
        prefill=(ROOT/'src/prefill/prefill.cpp').read_text()
        self.assertEqual(prefill.count('qsa_block_topk_prefill_cooperative('),1)
        self.assertIn('const bool cooperative = cooperative_scope &&',prefill)
        self.assertIn('if (!cooperative)\n                            strata::kernels::qsa_block_topk(',prefill)
        self.assertIn('!serial_stage_ && visit < 0',prefill)

    def test_config_exact(self):
        for value,expected in [('UNSET','requested=0 error=0'),('0','requested=0 error=0'),
                               ('1','requested=1 error=0'),('','requested=0 error=1'),
                               ('01','requested=0 error=1'),('true','requested=0 error=1'),
                               ('2','requested=0 error=1'),('-1','requested=0 error=1')]:
            with self.subTest(value=value):
                p=subprocess.run([str(self.binary),'parse',value],capture_output=True,text=True,check=True)
                self.assertEqual(p.stdout.strip(),expected)

    def test_host_rejections_do_not_query_device_or_enqueue(self):
        mutations=[dict(requested=0),dict(ordinary=0),dict(q=0),dict(q=257),dict(active=-1),
                   dict(active=7041),dict(active=7049),dict(active=7105),dict(active=7167),dict(active=16386),
                   dict(max=87501),dict(max=87503),dict(cap=2050),dict(cap=2052),
                   dict(heads=2),dict(dim=64),dict(block=8),dict(k=1024),
                   dict(STRATA_TOPK_OLD='0'),dict(STRATA_TOPK_OLD='1'),
                   dict(STRATA_TOPK_REG_MIN_BLOCKS='0'),dict(STRATA_TOPK_REG_MIN_BLOCKS='8192')]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                p=self.run_case(**mutation)
                self.assertEqual(p.returncode,0)
                self.assertEqual(p.stdout.strip(),'result=0 devices=0 launches=0 errors=0 grid=0 threads=0 shared=0')
                self.assertEqual(p.stderr,'')

    def test_admitted_launch_and_hardware_guard(self):
        for q,active in [(1,14337),(33,14345),(256,14401),(256,7168),(256,16385)]:
            with self.subTest(q=q,active=active):
                p=self.run_case(q=q,active=active)
                self.assertEqual(p.returncode,0)
                self.assertEqual(p.stdout.strip(),f'result=1 devices=1 launches=1 errors=1 grid={q} threads=1024 shared=0')
        p=self.run_case(gfx=0)
        self.assertEqual(p.returncode,0)
        self.assertEqual(p.stdout.strip(),'result=0 devices=1 launches=0 errors=0 grid=0 threads=0 shared=0')
        p=self.run_case(STRATA_TOPK_REG_MIN_BLOCKS='7168')
        self.assertEqual(p.returncode,0);self.assertIn('result=1 devices=1 launches=1',p.stdout)

    def test_null_and_launch_failure_never_fall_back(self):
        for null in (1,2,3):
            p=self.run_case(null=null)
            self.assertEqual(p.returncode,1);self.assertEqual(p.stdout,'')
            self.assertIn('qsa_block_topk_prefill_cooperative: null input',p.stderr)
        p=self.run_case(fail=7)
        self.assertEqual(p.returncode,1);self.assertEqual(p.stdout,'')
        self.assertIn('qsa_block_topk_prefill_cooperative: injected launch error',p.stderr)


if __name__ == '__main__':
    unittest.main()
