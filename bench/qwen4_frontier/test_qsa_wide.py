#!/usr/bin/env python3
"""Host admission and exact host-launch-loop tests; no device runtime is loaded."""
from pathlib import Path
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


WIDE_TRACE = module('wide_trace', ROOT/'bench/qwen4_frontier/qsa_wide_trace.py')
LEGACY_TRACE = module('legacy_trace', ROOT/'bench/prefill_pipe_trace.py')


def trace_fixture(enabled, layer_split='10,20,30'):
    cuts = {'10,20,30': (0, 10, 20, 30, 40), '10,20,31': (0, 10, 20, 31, 40)}[layer_split]
    # Independent expected full-chunk dispatch, including an unmeasured tail.
    cases = ((2560, 366, 7, 364, 396), (4096, 373, 11, 366, 400),
             (4095, 100, 41, 95, 0)) if enabled else (
             (2560, 99, 26, 85, 0), (4096, 100, 41, 96, 0),
             (4095, 100, 41, 95, 0))
    result = []
    for request, (rows, batch, launches, tail, target) in enumerate(cases):
        for layer in range(40):
            device = next(d for d in range(4) if cuts[d] <= layer < cuts[d+1])
            identity = (f'request={request} device={device} lb={cuts[device]} le={cuts[device+1]} '
                        f'pos=0 rows={rows} layer={layer}')
            result.append('PFTRACE route '+identity)
            if layer % 4 != 3:
                continue
            budget = target*43296 if target else 4361216
            reason = 'wide4' if target else 'tokens' if enabled else 'disabled'
            result.append('PFTRACE span '+identity+
                ' name=qsa_pattn_dispatch start_us=100 end_us=200 backend=qsa_pattn '+
                f'wide_requested={int(enabled)} wide_admitted={int(bool(target))} reason={reason} '+
                f'budget_floats={budget} used_floats={batch*43296} max_batch={budget//43296} '+
                f'batch={batch} tail={tail} queries={rows} score_launches={launches} value_launches={launches} '+
                f'score_ctas={66*rows} value_ctas={2*rows} scratch_offset={452461056 if target else 0} '+
                f'available_bytes={171368704 if target else 0} target_queries={target}')
    return '\n'.join(result)+'\n'

PREAMBLE = r'''
#include "strata/kernels/qsa_pattn.hpp"
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
using cudaStream_t=void*;
using cudaError_t=int;
constexpr int cudaSuccess=0;
int fake_error=0;
bool fake_device=true;
cudaError_t cudaGetLastError(){const int e=fake_error;fake_error=0;return e;}
const char* cudaGetErrorString(cudaError_t){return "host-injected-error";}
struct dim3 { unsigned x,y,z; dim3(unsigned a,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };
namespace strata::kernels {
constexpr int HD=256,G=8,CHUNK=64,PS_BLK=656,NCM=33,THREADS=256;
bool pattn_device_ok(){return fake_device;}
struct Launch {char kind;dim3 grid;const float* q;const int32_t* ids;const int32_t* steps;float* out;};
std::vector<Launch> launches;
void fake_score(dim3 grid,const float* q,QsaAttnPools,const int32_t* ids,const int32_t* steps,
                int nk,int page,float scale,float*,int chunks,int cap){
    if(nk!=2||page!=4||scale!=0.0625f||chunks!=33||cap!=2051)throw std::runtime_error("score arguments");
    launches.push_back({'s',grid,q,ids,steps,nullptr});
}
void fake_value(dim3 grid,QsaAttnPools,const int32_t* steps,float*,int nk,int chunks,float* out){
    if(nk!=2||chunks!=33)throw std::runtime_error("value arguments");
    launches.push_back({'v',grid,nullptr,nullptr,steps,out});
}
'''

MAIN = r'''
} // namespace strata::kernels
void need(bool value,const char* why){if(!value)throw std::runtime_error(why);}
int main(int argc,char** argv){
    try{
        namespace k=strata::kernels;
        need(argc==2,"case required");const std::string name=argv[1];
        std::unique_ptr<float[]> q(new float[4096ull*4096]),out(new float[4096ull*4096]);
        std::unique_ptr<int32_t[]> ids(new int32_t[4096ull*2051]),steps(new int32_t[4096ull*4]);
        float scratch=0;int32_t page=0;int8_t code=0;uint16_t scale=0;
        k::QsaAttnPools p;p.page_table=&page;p.k_q=p.v_q=&code;p.k_scale=p.v_scale=&scale;
        k::QsaShapes s;s.n_head=16;s.n_head_kv=2;s.head_dim=256;s.page_size=4;
        auto run=[&](int64_t rows,uint64_t budget,int64_t batch,int64_t pairs,int64_t tail){
            k::launches.clear();k::QsaPattnLaunchReceipt r;r.queries=-7;
            need(k::qsa_pattn_batch(q.get(),p,ids.get(),steps.get(),2051,s,&scratch,budget,out.get(),rows,nullptr,&r),"dispatch failed");
            need(r.queries==rows&&r.scratch_floats==budget&&r.max_batch==int64_t(budget/43296)&&
                 r.batch==batch&&r.tail==tail,"actual batch receipt");
            need(r.score_launches==uint64_t(pairs)&&r.value_launches==uint64_t(pairs)&&
                 r.score_ctas==uint64_t(66*rows)&&r.value_ctas==uint64_t(2*rows),"actual launch counts");
            need(r.used_scratch_floats==uint64_t(batch)*43296&&r.used_scratch_floats<=budget,"scratch bound");
            need(k::launches.size()==size_t(2*pairs),"missing enqueue");
            for(int64_t i=0;i<pairs;++i){
                const auto& a=k::launches[2*i];const auto& b=k::launches[2*i+1];
                const auto n=i+1==pairs?tail:batch;const auto off=i*batch;
                need(a.kind=='s'&&b.kind=='v'&&a.grid.x==33&&a.grid.y==2&&a.grid.z==unsigned(n)&&
                     b.grid.x==2&&b.grid.y==unsigned(n)&&b.grid.z==1,"kernel order/grid changed");
                need(a.q==q.get()+off*4096&&a.ids==ids.get()+off*2051&&
                     a.steps==steps.get()+off*4&&b.steps==a.steps&&b.out==out.get()+off*4096,"query ownership changed");
            }
        };
        if(name=="full"){
            run(2560,4361216,99,26,85);run(2560,396ull*43296,366,7,364);
            run(4096,4361216,100,41,96);run(4096,400ull*43296,373,11,366);
            run(4095,4361216,100,41,95);
        }else if(name=="micro"){
            run(396,4361216,99,4,99);run(396,396ull*43296,396,1,396);
            run(400,4361216,100,4,100);run(400,400ull*43296,400,1,400);
        }else if(name=="failure"){
            k::QsaPattnLaunchReceipt r;r.queries=9;r.score_launches=9;r.value_ctas=9;
            fake_device=false;
            need(!k::qsa_pattn_batch(q.get(),p,ids.get(),steps.get(),2051,s,&scratch,4361216,out.get(),4096,nullptr,&r),"unsupported device accepted");
            need(k::launches.empty()&&r.queries==0&&r.score_launches==0&&r.value_ctas==0,"device rejection receipt");
            fake_device=true;s.head_dim=128;r.queries=9;
            need(!k::qsa_pattn_batch(q.get(),p,ids.get(),steps.get(),2051,s,&scratch,4361216,out.get(),4096,nullptr,&r),"bad geometry accepted");
            need(k::launches.empty()&&r.queries==0,"geometry rejection enqueued work");
            s.head_dim=256;fake_error=1;r.queries=9;
            need(!k::qsa_pattn_batch(q.get(),p,ids.get(),steps.get(),2051,s,&scratch,4361216,out.get(),4096,nullptr,&r),"injected error accepted");
            need(k::launches.size()==82&&r.queries==0&&r.score_launches==0&&r.value_ctas==0,"failed enqueue published receipt");
        }else if(name=="default_receipt"){
            need(k::qsa_pattn_batch(q.get(),p,ids.get(),steps.get(),2051,s,&scratch,4361216,out.get(),400,nullptr),"default API failed");
            need(k::launches.size()==8,"default API launch count");
        }else throw std::runtime_error("unknown case");
        std::printf("PASS %s\n",argv[1]);return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
'''


def host_launch_source():
    source = (ROOT/'src/kernels/cuda/qsa_pattn.cu').read_text()
    start = source.index('bool qsa_pattn_batch(')
    wrapper = source[start:source.index('bool qsa_pattn_diagnostic_part(', start)]
    start = source.index('bool qsa_pattn_batch_any_arch(')
    body = source[start:source.index('\n#else  // not the experimental sm_60 CUDA build', start)]
    # Compile the actual production host control flow, replacing only the two
    # GPU enqueue expressions with recorders that preserve every argument.
    body, score = re.subn(r'ps_score_x_kernel<1><<<g1, THREADS, 0, st>>>\((.*?)\);', r'fake_score(g1,\1);', body, flags=re.S)
    body, value = re.subn(r'ps_value_d4_kernel<<<g2, 64, 0, st>>>\((.*?)\);', r'fake_value(g2,\1);', body, flags=re.S)
    if (score, value) != (1, 1):
        raise RuntimeError('host launch seam changed; review before testing')
    return PREAMBLE + wrapper + body + MAIN


def host_scope_source():
    source = (ROOT/'src/prefill/prefill.cpp').read_text()
    start = source.index('request.ordinary_scope = ') + len('request.ordinary_scope = ')
    expression = source[start:source.index(';', start)]
    # Compile the actual callsite predicate. The old host tests supplied its
    # result as true and could not catch an attached but idle decode pool.
    return r'''
#include <cstdint>
#include <cstdio>
namespace core { constexpr bool kQ4Lite=true; }
struct { int n_layers=40,n_embd=2048,hc=4,hc_lr=256,n_ff=512,n_expert=256; } g;
struct { int k=8; } ss;
struct { int n_head=16,n_head_kv=2,head_dim=256,page_size=4,idx_n_head=4,
    idx_dim=128,idx_block=4,idx_top_k=2048; } s;
int storage;
struct { int max_cells=350000,n_slots=87500,n_pages=87500,idx_pooled_rows=87502,kv_mode=0;
    bool kv_int8=true,kv_rot=false,kv_hybrid=false,kv_q4=false;
    const void *page_table=&storage,*k_q=&storage,*v_q=&storage,*k_scale=&storage,*v_scale=&storage; } st;
struct { int max_blocks=87502,cap=2051,sel_batch=256,attn_batch=32,T_max=4096;
    const void* cs=&storage;
    bool loop_plan=false,borrowed=false,borrow_spill=false,pp=false,help_pp=false,cpu_pend=false,
    f16_io=false,xn16_lo=false,lo16_lo=false,mixed_bf_lo=false; } m;
struct { const void *page_table=&storage,*k_q=&storage,*v_q=&storage,*k_scale=&storage,*v_scale=&storage,
    *k_pool=nullptr,*v_pool=nullptr,*k_q4=nullptr,*v_q4=nullptr; } pools;
struct { bool any=true,fallback=false; } mp;
struct { bool held=false; } pool_hold;
int64_t p0=28160,T=2560,visit=-1;
bool staged=false,resolve_row=false,serial_stage_=false,loop=false,helper_=false,helped=false;
const void* cpu_pool_=nullptr;
bool share=false;
bool cpu_share_on(){return share;}
bool split_help_env(){return false;}
bool hc_upmix(){return false;}
bool gr_unfused(){return false;}
bool hcd_exact(){return false;}
bool pf_pad(){return false;}
bool admitted(){return
''' + expression + r''';}
int main(){
    if(!admitted())return 1;
    cpu_pool_=&storage; // Production serve attaches this idle pool by default.
    if(!admitted())return 2;
    share=true;if(admitted())return 3;share=false;
    pool_hold.held=true;if(admitted())return 4;pool_hold.held=false;
    m.cpu_pend=true;if(admitted())return 5;m.cpu_pend=false;
    m.borrowed=true;if(admitted())return 6;m.borrowed=false;
    st.kv_mode=1;if(admitted())return 7;st.kv_mode=0;
    mp.fallback=true;if(admitted())return 8;mp.fallback=false;
    g.hc_lr=128;if(admitted())return 9;g.hc_lr=256;
    p0=57344;T=4096;if(!admitted())return 10;
    std::puts("PASS actual_scope");return 0;
}
'''


class QsaWideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='qsa-wide-host-')
        cls.path = Path(cls.tmp.name)
        cls.admit, cls.launch, cls.scope = cls.path/'admit', cls.path/'launch', cls.path/'scope'
        generated = cls.path/'launch.cpp'; generated.write_text(host_launch_source())
        scope = cls.path/'scope.cpp'; scope.write_text(host_scope_source())
        flags = ['g++', '-std=c++17', '-O1', '-Wall', '-Wextra', '-Werror', '-Wno-unused-variable',
                 '-fsanitize=undefined', '-fno-sanitize-recover=all', '-I'+str(ROOT), '-I'+str(ROOT/'include')]
        for src, exe in ((Path(__file__).with_suffix('.cpp'),cls.admit),(generated,cls.launch),(scope,cls.scope)):
            subprocess.run([*flags,str(src),'-o',str(exe)],check=True,capture_output=True,text=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_config_conflict_and_disabled(self): self.run_case(self.admit,'config')
    def test_measured_budgets_fit_actual_suffix(self): self.run_case(self.admit,'positive')
    def test_scope_and_unmeasured_shapes_fall_back(self): self.run_case(self.admit,'scope')
    def test_actual_scope_allows_idle_decode_pool_but_rejects_active_work(self):
        self.run_case(self.scope,'actual_scope')
    def test_every_prefix_and_overflow_bound(self): self.run_case(self.admit,'prefix')
    def test_every_external_consumer_range(self): self.run_case(self.admit,'outside')
    def test_actual_full_chunk_launch_loop(self): self.run_case(self.launch,'full')
    def test_actual_micro_launch_loop(self): self.run_case(self.launch,'micro')
    def test_no_receipt_on_device_or_launch_failure(self): self.run_case(self.launch,'failure')
    def test_default_api_keeps_stock_dispatch(self): self.run_case(self.launch,'default_receipt')

    def test_device_body_remains_qualified_r1(self):
        before = subprocess.run(['git', 'show',
            '20f1deab2a8a4a180417363cc766913a901f1d10:src/kernels/cuda/qsa_pattn.cu'],
            cwd=ROOT, capture_output=True, text=True, check=True).stdout
        after = (ROOT/'src/kernels/cuda/qsa_pattn.cu').read_text()
        def device_body(source):
            begin = source.index('namespace {\n')
            return source[begin:source.index('}  // namespace\n', begin)]
        self.assertEqual(device_body(before), device_body(after))

    def test_trace_accepts_actual_balanced_batches_and_tail(self):
        for enabled in (False, True):
            receipt = WIDE_TRACE.validate(trace_fixture(enabled), enabled)
            self.assertEqual(receipt['qsa_layer_chunks'], 30)
            self.assertFalse(receipt['gpu_busy_or_e2e_claim'])
            wide = {r['rows']: r['actual_batch'] for r in receipt['dispatch'] if r['mode']=='wide4'}
            self.assertEqual(wide, {2560:366,4096:373} if enabled else {})

    def test_trace_rejects_missing_false_or_duplicate_dispatch(self):
        text = trace_fixture(True)
        dispatch = next(line for line in text.splitlines() if 'name=qsa_pattn_dispatch' in line)
        mutations = (text.replace(dispatch+'\n', '', 1), text+dispatch+'\n',
            text.replace('batch=366 ', 'batch=396 ', 1),
            text.replace('score_ctas=168960 ', 'score_ctas=168959 ', 1),
            text.replace('available_bytes=171368704 ', 'available_bytes=171368705 ', 1),
            text.replace('backend=qsa_pattn ', 'backend=fallback ', 1),
            text.replace('wide_admitted=1 ', 'wide_admitted=0 ', 1),
            text.replace('reason=wide4 ', 'reason=scope ', 1),
            text.replace(dispatch, dispatch+' batch=366', 1),
            text.replace(dispatch, 'interleaved '+dispatch, 1))
        for mutated in mutations:
            with self.subTest(mutation=mutated[-80:]), self.assertRaises(RuntimeError):
                WIDE_TRACE.validate(mutated, True)

    def test_trace_default_and_explicit_old_partition_are_identical(self):
        for enabled in (False, True):
            text = trace_fixture(enabled)
            default = WIDE_TRACE.validate(text, enabled)
            explicit = WIDE_TRACE.validate(text, enabled, layer_split='10,20,30')
            self.assertEqual(default, explicit)
            self.assertEqual(default['layer_split'], '10,20,30')
            self.assertEqual(default['owner_layers'], [[0,10],[10,20],[20,30],[30,40]])

    def test_trace_new_partition_preserves_exact_dispatch_checks(self):
        for enabled in (False, True):
            text = trace_fixture(enabled, '10,20,31')
            receipt = WIDE_TRACE.validate(text, enabled, layer_split='10,20,31')
            self.assertEqual(receipt['owner_layers'], [[0,10],[10,20],[20,31],[31,40]])
            self.assertEqual(receipt['layer_split'], '10,20,31')
            self.assertEqual(receipt['qsa_layer_chunks'], 30)
            self.assertEqual(receipt['dispatch'], WIDE_TRACE.validate(trace_fixture(enabled), enabled)['dispatch'])
            dispatch = next(line for line in text.splitlines() if 'name=qsa_pattn_dispatch' in line)
            for bad in (text.replace(dispatch+'\n', '', 1), text+dispatch+'\n',
                        text.replace('batch=366 ', 'batch=396 ', 1) if enabled else
                        text.replace('batch=99 ', 'batch=100 ', 1),
                        text.replace('available_bytes=171368704 ', 'available_bytes=171368705 ', 1) if enabled else
                        text.replace('available_bytes=0 ', 'available_bytes=1 ', 1),
                        text.replace('backend=qsa_pattn ', 'backend=fallback ', 1)):
                with self.assertRaises(RuntimeError):
                    WIDE_TRACE.validate(bad, enabled, layer_split='10,20,31')

    def test_trace_rejects_undeclared_unknown_and_mixed_partitions(self):
        old, new = trace_fixture(True), trace_fixture(True, '10,20,31')
        with self.assertRaises(RuntimeError):
            WIDE_TRACE.validate(new, True)
        with self.assertRaises(RuntimeError):
            WIDE_TRACE.validate(old, True, layer_split='10,20,31')
        for split in ('10,21,31', '10,20,32', '10,20,31 ', '0,10,20,31,40', '', None, (10,20,31)):
            with self.subTest(split=split), self.assertRaises(RuntimeError):
                WIDE_TRACE.validate(new, True, layer_split=split)
        # Validate non-QSA layer30 as well: moving the GDN layer is the purpose
        # of this cut, although the physical QSA layer sets are unchanged.
        layer30 = next(line for line in new.splitlines() if line.endswith('layer=30'))
        layer31 = next(line for line in new.splitlines() if line.startswith('PFTRACE route ') and line.endswith('layer=31'))
        for bad in (new.replace('device=2 lb=20 le=31 ', 'device=2 lb=20 le=30 ', 1),
                    new.replace('device=3 lb=31 le=40 ', 'device=3 lb=30 le=40 ', 1),
                    new.replace(layer30, layer30.replace('device=2 lb=20 le=31 ', 'device=3 lb=31 le=40 '), 1),
                    new.replace(layer31, layer31.replace('device=3 lb=31 le=40 ', 'device=2 lb=20 le=31 '), 1)):
            with self.assertRaises(RuntimeError):
                WIDE_TRACE.validate(bad, True, layer_split='10,20,31')

    def test_trace_cli_requires_explicit_new_partition(self):
        with tempfile.TemporaryDirectory(prefix='qsa-split-map-') as folder:
            log = Path(folder)/'new.log'
            log.write_text(trace_fixture(True, '10,20,31'))
            command = [sys.executable, '-B', str(ROOT/'bench/qwen4_frontier/qsa_wide_trace.py'), str(log), '--enabled', '1']
            accepted = subprocess.run(command+['--layer-split', '10,20,31'], capture_output=True, text=True)
            self.assertEqual(accepted.returncode, 0, accepted.stderr)
            self.assertEqual(json.loads(accepted.stdout)['layer_split'], '10,20,31')
            for extra in ([], ['--layer-split', '10,20,30'], ['--layer-split', '10,20,32']):
                rejected = subprocess.run(command+extra, capture_output=True, text=True)
                self.assertNotEqual(rejected.returncode, 0)
                self.assertEqual(rejected.stdout, '')

    def test_legacy_trace_parser_preserves_host_span_and_counts(self):
        rows = LEGACY_TRACE.parse(trace_fixture(True).splitlines())
        spans = [r for r in rows if r['kind']=='span']
        self.assertEqual(len(spans), 30)
        self.assertEqual({r['name'] for r in spans}, {'qsa_pattn_dispatch'})
        events = LEGACY_TRACE.perfetto(spans)['traceEvents']
        self.assertEqual(len(events), 30)
        self.assertEqual(events[0]['args']['score_launches'], 7)
        self.assertEqual(events[0]['args']['batch'], 366)
        self.assertEqual(events[0]['dur'], 100)

    def run_case(self, executable, case):
        result = subprocess.run([str(executable),case],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(result.stdout.strip(),'PASS '+case)


if __name__ == '__main__':
    unittest.main(verbosity=2)
