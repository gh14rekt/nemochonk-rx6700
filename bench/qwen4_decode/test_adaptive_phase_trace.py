#!/usr/bin/env python3
"""Synthetic protocol/clock/refusal tests; no hardware performance evidence."""
import copy
import unittest
import adaptive_phase_trace as a


def fixture(version=4):
    origin=10**12
    owner_stride=24000 if version >= 6 else 20000
    requests=[{'corpus_index':index,'input_tokens':n,'generated':512,'first_width':1,
               'raw_before_ns':origin+before,'raw_after_ns':origin+after,
               'noninitial_counts':[0,16,16,0,0,0,0,60]}
              for index,n,before,after in [(2,2046,900000,94000000),(18,4919,94500000,190000000)]]
    data={}
    for gpu in range(4):
        d={k:[] for k in a.FIELDS}
        for side in (0,1):
            for i in range(1,33):
                tick=100*i+(20000000 if side else 0)
                d['cal'].append({'side':side,'ordinal':i,'tick':tick,
                                 'before':origin+tick*10-5,'after':origin+tick*10+5})
        for ri,r in enumerate(requests):
            for j in range(32):
                window=ri*93+j+2;T=2 if j<16 else 3;pos=r['input_tokens']+j
                for n,(layer,phase) in enumerate(a.expected_sequence(gpu, version >= 6)):
                    d['sample'].append({'tick':window*100000+gpu*owner_stride+n*100,
                        'window':window,'pos':pos,'T':T,'layer':layer,'phase':phase})
                    if phase==22:
                        for side_phase,delta in ((50,-150),(51,450)):
                            d['sample'].append({'tick':window*100000+gpu*owner_stride+n*100+delta,
                                'window':window,'pos':pos,'T':T,'layer':layer,'phase':side_phase})
                    if phase==21:
                        d['route'].append({'window':window,'pos':pos,'T':T,'layer':layer,
                            **{'c'+str(i):T*2 for i in range(4)},
                            **{'d'+str(i):T*2 for i in range(4)}})
                        d['ids'].append({'window':window,'pos':pos,'T':T,'layer':layer,
                            **{'i'+str(i):i if i<T*8 else -1 for i in range(24)}})
        d['sample'].sort(key=lambda s:s['tick'])
        d['meta']=[{'version':version,'nominal_khz':100000,'resolution_ns':1,'capacity':32768,
                    'limit':48,'windows':186,'count':len(d['sample']),'dropped':0,'shared_fork':1}]
        seen=[2,32,32,0,0,0,0,120]
        d['width']=[{'T':t,'seen':seen[t-1],'sampled':32 if t in (2,3) else 0} for t in range(1,9)]
        if version >= 5:
            d['meta'][0]['warm_only']=0
            for row in d['width']:row['eligible']=row['seen']
        d['complete']=[{'count':len(d['sample']),'dropped':0}]
        data[gpu]=d
    return data,requests


def emit(data):
    return '\n'.join('Q4PHASE '+kind+' gpu='+str(gpu)+' '+
                     ' '.join(k+'='+str(v) for k,v in row.items())
                     for gpu,d in data.items() for kind,rows in d.items() for row in rows)


class Tests(unittest.TestCase):
    def test_exact_protocol_and_independent_budget(self):
        data,requests=fixture();out=a.analyze(a.parse(emit(data)),requests)
        self.assertEqual(len(out['windows']),64)
        self.assertEqual(len(out['layers']),80)
        for t in ('2','3'):
            self.assertEqual(out['widths'][t]['windows'],32)
            lo,hi=out['widths'][t]['routed_E_mean_ms_bounds']
            self.assertLessEqual(lo,.12);self.assertGreaterEqual(hi,.12)
            self.assertEqual(out['widths'][t]['route_count_imbalance_4']['max_max_over_balanced'],1.)
    def test_structural_refusals(self):
        mutations=[
            lambda d,r:d.pop(2),
            lambda d,r:d[0]['complete'].clear(),
            lambda d,r:d[1]['meta'][0].update(dropped=1),
            lambda d,r:d[2]['width'][1].update(seen=31),
            lambda d,r:d[3]['sample'].pop(16),
            lambda d,r:d[0]['sample'][20].update(phase=999),
            lambda d,r:next(s for s in d[0]['sample'] if s['phase']==25).update(
                tick=next(s['tick'] for s in d[0]['sample'] if s['phase']==24)),
            lambda d,r:d[1]['sample'][0].update(pos=999),
            lambda d,r:d[0]['route'].pop(),
            lambda d,r:d[0]['route'][0].update(c0=99),
            lambda d,r:d[1]['route'][0].update(d1=0),
            lambda d,r:d[2]['route'][0].update(layer=1),
            lambda d,r:d[0]['ids'].pop(),
            lambda d,r:d[1]['ids'][0].update(i0=255),
            lambda d,r:d[2]['ids'][0].update(i1=0),
            lambda d,r:d[3]['ids'][0].update(i23=0),
            lambda d,r:d[3]['cal'].pop(),
            lambda d,r:d[3]['cal'][-1].update(tick=d[3]['cal'][-2]['tick']),
            lambda d,r:d[0]['meta'][0].update(nominal_khz=200000),
            lambda d,r:r[0].update(raw_after_ns=r[0]['raw_before_ns']+1),
            lambda d,r:r[1].update(input_tokens=9999),
        ]
        for i,change in enumerate(mutations):
            with self.subTest(mutation=i):
                d,r=fixture();change(d,r)
                with self.assertRaises((ValueError,KeyError)):a.analyze(a.parse(emit(d)),r)
    def test_unknown_error_duplicate_field(self):
        d,_=fixture();text=emit(d)
        for suffix in ('\nQ4PHASE error gpu=0 message=failed',
                       '\nQ4PHASE complete gpu=0 count=0 count=1 dropped=0'):
            with self.assertRaises(ValueError):a.parse(text+suffix)
    def test_nonuniform_route_counts_are_observed(self):
        d,r=fixture()
        for gpu in range(4):
            for row in d[gpu]['route']:
                for i in range(4):row['c'+str(i)]=row['d'+str(i)]=row['T']*8 if i==3 else 0
            for row in d[gpu]['ids']:
                for i in range(24):row['i'+str(i)]=i*4+3 if i<row['T']*8 else -1
        out=a.analyze(a.parse(emit(d)),r)
        self.assertEqual(out['widths']['2']['route_count_imbalance_4']['max_max_over_balanced'],4.)
        self.assertEqual(out['widths']['3']['route_count_imbalance_2']['max_max_over_balanced'],2.)
    def test_shared_stream_is_not_added_to_main_partition(self):
        d,r=fixture();out=a.analyze(a.parse(emit(d)),r)
        phases=out['widths']['2']['phase_mean_ms_bounds']
        self.assertAlmostEqual(sum(phases[k][0] for k in (*a.PARTITION,'layer_other')),
                               phases['layer_total'][0])
        self.assertGreater(phases['shared_expert_elapsed_subset'][0],0)
        self.assertGreater(phases['shared_routed_envelope_intersection_subset'][0],0)
        self.assertTrue(all(c['shared_fork'] for c in out['cards'].values()))
    def test_shared_stream_refusals(self):
        for mutation in ('missing','duplicate','before_input','after_join','mixed_owner_mode'):
            with self.subTest(mutation=mutation):
                d,r=fixture();ss=d[0]['sample'];start=next(s for s in ss if s['phase']==50)
                if mutation=='missing':ss.remove(start)
                elif mutation=='duplicate':ss.append(dict(start))
                elif mutation=='before_input':start['tick']-=1000
                elif mutation=='after_join':start['tick']+=1000
                else:d[0]['meta'][0]['shared_fork']=0
                with self.assertRaises((ValueError,KeyError)):a.analyze(a.parse(emit(d)),r)


if __name__=='__main__':unittest.main()
