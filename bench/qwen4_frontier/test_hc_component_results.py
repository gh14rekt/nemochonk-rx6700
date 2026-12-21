#!/usr/bin/env python3
"""Mock protocol evidence only. No fixture, HIP/runtime or hardware execution."""
import copy
import json
import unittest
import hc_component_results as p


def sample(t=2560, hpa=1, witnesses=1):
    small=1-hpa
    e={'T':t,'hpa':hpa,'small':small,'source_rows':t if hpa else 4096,'device':0,
       'reps':8,'rounds':2,'witnesses':witnesses,'down_weight_fnv64':'1'*16,
       'inject_weight_fnv64':'2'*16,'source_activation_fnv64':'3'*16,
       'activation_fnv64':('3' if hpa else '4')*16}
    rows=[dict(kind='identity',protocol=3,mode=1,N=256,K=8192,actual_weight=True,
        actual_activation=True,actual_prefix_replay=e['source_rows']!=t,runtime_small_chunk_capture=False,
        bench=1,**e),dict(kind='device',device=0,arch='gfx906:sramecc+:xnack-',wave_size=64)]
    if hpa:
        rows.append(dict(kind='weights_hpa_metadata',descriptor='by_value',descriptor_bytes=48,slabs=4,
            admitted_slabs=4,requested_device_bytes=0,startup_scan_timed=False))
    def parity(phase,dead,private):
        return dict(kind='production_hc_parity',phase=phase,mode=1,device=0,T=t,down_words=t*256,
            inject_words=t*4,differ=0,nonfinite=0,scratch_words=t*12 if dead else 0,canaries=True,
            immutable_inputs=True,private_partial_checked=private,unused_payloads_poisoned=True,
            down_fnv64=('c' if phase=='graph_changed_input' else 'a')*16,inject_fnv64='b'*16)
    for phase in ('stream_actual_capture','graph_actual_capture','graph_changed_input','restored_actual_capture'):
        rows.append(parity(phase,True,False))
    if witnesses:
        for name in p.ADVERSE:
            nf=t*256 if name=='overflow_partial' else 0
            rows.append(dict(kind='adverse',case=name,scope='synthetic_untimed_production_object',words=t*256,
                differ=0,expected_nonfinite=nf,actual_nonfinite=nf,W_admitted_slabs=1 if name=='weight_refusal' else 4,
                finite_inputs=True,immutable_inputs=True,guards_pass=True,host_bit_oracle=True))
        for rounding in range(4):
            waves=t//32*16
            rows.append(dict(kind='mode_witness',scope='synthetic_untimed_same_source_test_compilation',
                rounding=rounding,saved_mode=1008,observed_mode=1008|rounding,waves=waves,
                guard_hpa_waves=waves if rounding==0 else 0,guard_fallback_waves=0 if rounding==0 else waves,
                reference_fallback_waves=waves,all_waves_restored=True,words=t*256,differ=0,nonfinite=0,
                immutable_inputs=True,guards_pass=True,host_bit_oracle=True,output_fnv64=f'{rounding+10:016x}'))
    rows.append(dict(kind='admission_negatives',shape_calls=24,hpa_small_calls=6,pointer_calls=3,
        outputs_unchanged=True,immutable_inputs=True,guards_pass=True))
    arms=('production_bf16','production_hpa') if hpa else ('hipblas_pair','production_bf16')
    for round_ in range(2):
        for order in range(2):
            candidate=order==(1 if round_%2==0 else 0)
            for phase in ('last_timed_pair','post_timing_poisoned_pair'):
                rows.append(parity(phase,False,bool(hpa or candidate)))
            rows.append(dict(kind='timing',arm=arms[int(candidate)],round=round_,order=order,reps=8,T=t,
                gpu_ms=2.7 if candidate else 3.0,wall_ms=2.8 if candidate else 3.1,
                scope='complete_down_plus_injection_pair',fullword=True,immutable_inputs=True,guards_pass=True,
                private_partial_storage=True,observer_copy_timed=False,startup_scan_timed=False,runtime_cache_lookup_timed=False))
    rows.append(dict(kind='done',status='PASS',protocol=3,timing_records=4,adverse_records=9 if witnesses else 0,
        mode_records=4 if witnesses else 0,scope='production HC component; not E2E qualification'))
    return e,rows


def short_sample(sweep=False, last=768):
    e, rows = sample(last, 0, 0)
    e['small'] = rows[0]['small'] = 0
    rows.insert(0, dict(kind='short_inject', tile='16x4', split=3, down='library'))
    if sweep:
        rows[1]['bench'] = 0
        rows[-1]['timing_records'] = 0
        header = dict(kind='short_inject_sweep', first=96, last=768, exclude=512, shapes=672, bench=0)
        if last == 1536:
            header.update(first=769, last=1536, exclude=1024, shapes=767)
        checks = [dict(rows[3], T=t, down_words=t*256, inject_words=t*4, scratch_words=t*12)
                  for t in range(header['first'],last+1) if t != header['exclude']]
        return e, [rows[0], header, *rows[1:3], *checks, rows[-1]]
    rows[7]['shape_calls'] = 27
    isolated = copy.deepcopy(rows[8:-1])
    for r in rows:
        if r.get('arm') == 'production_bf16':r['arm'] = 'short_inject_pair'
    for r in isolated:
        if r['kind'] == 'timing':
            r['scope'] = 'injection_only'
            r['arm'] = 'hipblas_inject_only' if r['arm']=='hipblas_pair' else 'short_inject_only'
        else:r['phase'] = r['phase'].replace('pair','injection')
    rows[-1]['timing_records'] = 8
    return e, rows[:-1] + isolated + rows[-1:]


def text(rows):
    return ''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows)


class Parser(unittest.TestCase):
    def rejects(self, rows, expected, stderr='', code=0):
        with self.assertRaises((RuntimeError,ValueError)):
            p.validate(text(rows),stderr,code,expected)

    def test_mock_complete_hpa_and_all_small_shapes(self):
        for t,hpa,witnesses in [(2560,1,1),(4096,1,0),*((t,0,0) for t in p.SMALL)]:
            e,rows=sample(t,hpa,witnesses)
            result=p.validate(text(rows),'',0,e)
            self.assertEqual(result['status'],'PASS')
            self.assertEqual(result['timing_records'],4)
            self.assertFalse(result['runtime_qualified'])
            self.assertAlmostEqual(result['comparisons']['gpu_ms']['latency_reduction_percent'],10.0)

    def test_short_inject_explicit_four_arm_gate(self):
        e, rows = short_sample()
        self.rejects(rows,e)
        result = p.validate(text(rows),'',0,e,short_inject=True)
        self.assertEqual(result['timing_records'],8)
        self.assertEqual(result['comparisons']['gpu_ms']['candidate_arm'],'short_inject_pair')
        self.assertEqual(result['injection_only']['wall_ms']['candidate_arm'],'short_inject_only')
        for i,k,v in [(0,'tile','64x4'),(1,'small',1),(7,'shape_calls',0),(7,'shape_calls',24),(10,'arm','short_inject_pair'),
                      (20,'phase','last_timed_pair'),(22,'scope','complete_down_plus_injection_pair'),
                      (25,'arm','hipblas_inject_only'),(25,'order',0),(-1,'timing_records',4)]:
            bad=copy.deepcopy(rows);bad[i][k]=v
            with self.assertRaises(RuntimeError):p.validate(text(bad),'',0,e,short_inject=True)

    def test_extended_sweep(self):
        e, rows = short_sample(True, 1536)
        def check():return p.validate(text(rows),'',0,e,short_inject=True,sweep=True)
        self.assertEqual(check()['shapes'],767)
        rows[4+255]['T'] = 1024
        with self.assertRaises(RuntimeError):check()

    def test_short_sweep_complete_ordered_stream_only(self):
        e, rows = short_sample(True)
        def check(r):return p.validate(text(r),'',0,e,short_inject=True,sweep=True)
        result = check(rows)
        self.assertEqual((result['shapes'],result['timing_records']),(672,0))
        self.assertEqual(result['inject_words'],4*(sum(range(96,769))-512))
        self.assertFalse(result['runtime_qualified'])
        with self.assertRaises(RuntimeError):p.validate(text(rows),'',0,e,short_inject=True)
        with self.assertRaises(RuntimeError):p.validate(text(rows),'',0,e,sweep=True)
        for bad in [rows[:-2]+rows[-1:],rows[:5]+rows[4:],rows+[rows[-1]],rows[:4]+[rows[5],rows[4]]+rows[6:]]:
            with self.assertRaises(RuntimeError):check(bad)
        for i,k,v in [(1,'exclude',511),(2,'bench',1),(4,'T',512),(5,'differ',1),(-2,'inject_words',1),
                      (-2,'scratch_words',0),(-2,'nonfinite',False),(-1,'timing_records',8)]:
            bad=rows.copy();bad[i]=dict(rows[i],**{k:v})
            with self.assertRaises(RuntimeError):check(bad)

    def test_failure_exit_or_stderr_cannot_admit_timings(self):
        e,rows=sample()
        for code in (1,3,77,-9,True):self.rejects(rows,e,code=code)
        self.rejects(rows,e,stderr='warning\n')

    def test_cpu_only_and_missing_terminal_are_not_device_passes(self):
        e,rows=sample();self.rejects(rows[:-1],e)
        rows[-1]={'kind':'done','status':'CPU_INPUTS_ONLY','device_parity':False}
        self.rejects(rows,e)

    def test_changed_x_and_actual_restoration_must_be_effective(self):
        e,rows=sample()
        for phase,pin in [('graph_changed_input','a'*16),('restored_actual_capture','c'*16)]:
            bad=copy.deepcopy(rows);next(r for r in bad if r.get('phase')==phase)['down_fnv64']=pin
            self.rejects(bad,e)

    def test_capture_and_fullword_coverage_are_not_partial(self):
        e,rows=sample()
        for key,value in [('down_words',1),('canaries',False),('nonfinite',1),('immutable_inputs',False),('differ',1)]:
            bad=copy.deepcopy(rows);next(r for r in bad if r.get('phase')=='stream_actual_capture')[key]=value
            self.rejects(bad,e)

    def test_mode_guard_restore_and_complete_wave_coverage(self):
        e,rows=sample()
        for key,value in [('guard_hpa_waves',1),('guard_fallback_waves',0),('waves',1279),
                          ('observed_mode',1008),('all_waves_restored',False),('saved_mode',0),('nonfinite',1)]:
            bad=copy.deepcopy(rows);next(r for r in bad if r.get('kind')=='mode_witness' and r['rounding']==1)[key]=value
            self.rejects(bad,e)

    def test_directed_modes_need_distinct_outputs(self):
        e,rows=sample();modes=[r for r in rows if r['kind']=='mode_witness']
        modes[3]['output_fnv64']=modes[0]['output_fnv64'];self.rejects(rows,e)

    def test_only_named_overflow_pattern_can_be_nonfinite(self):
        e,rows=sample()
        for case in ('product_subnormal','overflow_partial'):
            bad=copy.deepcopy(rows);r=next(r for r in bad if r.get('case')==case)
            r['expected_nonfinite']=r['actual_nonfinite']=1
            self.rejects(bad,e)

    def test_weight_fallback_and_host_oracle_are_required(self):
        e,rows=sample()
        for key,value in [('W_admitted_slabs',4),('host_bit_oracle',False),('finite_inputs',False)]:
            bad=copy.deepcopy(rows);next(r for r in bad if r.get('case')=='weight_refusal')[key]=value
            self.rejects(bad,e)

    def test_actual_fixtures_and_prefix_extent_are_exact(self):
        e,rows=sample(512,0,0)
        for key,value in [('source_rows',512),('activation_fnv64','f'*16),('hpa',1),('small',0)]:
            bad=copy.deepcopy(rows);bad[0][key]=value;self.rejects(bad,e)
        bad=copy.deepcopy(e);bad['T']=True;self.rejects(rows,bad)

    def test_timing_order_clocks_and_scope_are_strict(self):
        e,rows=sample()
        for key,value in [('arm','hipblas_pair'),('order',9),('gpu_ms',0.0),('wall_ms',float('nan')),
                          ('observer_copy_timed',True),('startup_scan_timed',True),('runtime_cache_lookup_timed',True)]:
            bad=copy.deepcopy(rows);next(r for r in bad if r['kind']=='timing')[key]=value;self.rejects(bad,e)

    def test_extra_records_or_boolean_counter_are_not_accepted(self):
        e,rows=sample();self.rejects(rows+[rows[-1]],e)
        next(r for r in rows if r.get('phase')=='last_timed_pair')['differ']=False;self.rejects(rows,e)

    def test_duplicate_json_key_and_unframed_output_are_rejected(self):
        e,rows=sample()
        for raw in (text(rows).replace('"protocol":3','"protocol":3,"protocol":3',1), 'noise\n'+text(rows)):
            with self.assertRaises(RuntimeError):p.validate(raw,'',0,e)


if __name__=='__main__':unittest.main(verbosity=2)
