#!/usr/bin/env python3
"""Strict reader for current adaptive T2/T3 phase envelopes, never occupancy.

Every timed window has all 40 layers and all four owners. Native width counters
and real request intervals bind the samples to actual adaptive execution. Clock
offset uncertainty is retained; overlapping parent/subphase spans are not added.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import statistics

from phase_clock import Clock, require

FIELDS = {
    'meta': {'version','nominal_khz','resolution_ns','capacity','limit','windows','count','dropped','shared_fork'},
    'width': {'T','seen','sampled'},
    'cal': {'side','ordinal','before','tick','after'},
    'sample': {'tick','window','pos','T','phase','layer'},
    'route': {'window','pos','T','layer','c0','c1','c2','c3','d0','d1','d2','d3'},
    'ids': {'window','pos','T','layer'} | {'i'+str(i) for i in range(24)},
    'complete': {'count','dropped'},
}
SPANS = {
    'hc_attn': (11,12), 'hc_ffn': (19,20), 'mixer_including_state': (13,18),
    'router_and_resident_plan': (20,21), 'shared_dispatch_on_main': (22,23),
    'routed_input_quantize': (23,24), 'routed_gu': (24,25),
    'routed_hidden_quantize': (25,26), 'routed_down': (26,27),
    'shared_join': (27,28), 'combine': (28,29), 'layer_total': (10,30),
}
PARTITION = tuple(k for k in SPANS if k != 'layer_total')
# V6 refines only the existing QSA mixer envelope. These spans form its own
# partition, never additional work beside mixer_including_state/layer_total.
QSA_SPANS = {
    'qsa_input_quantize_subset': (13,60),
    'qsa_key_value_projection_norm_subset': (60,61),
    'qsa_state_append_subset': (61,62),
    'qsa_query_projection_subset': (62,63),
    'qsa_query_norm_rope_subset': (63,64),
    'qsa_index_query_projection_subset': (64,65),
    'qsa_index_query_norm_rope_subset': (65,66),
    'qsa_scores_topk_subset': (66,67),
    'qsa_kv_resolve_subset': (67,16),
    'qsa_attention_subset': (16,17),
    'qsa_output_gate_subset': (17,68),
    'qsa_output_quantize_subset': (68,69),
    'qsa_output_projection_subset': (69,18),
}


def parse(text):
    data = defaultdict(lambda: {k: [] for k in FIELDS})
    for line in text.splitlines():
        if not line.startswith('Q4PHASE '):
            continue
        _, kind, *items = line.split()
        require(kind in FIELDS, 'phase observer error or unknown record')
        values = {}
        for item in items:
            require(item.count('=') == 1, 'malformed phase field')
            key, value = item.split('=')
            require(key not in values, 'duplicate phase field')
            values[key] = int(value)
        require('gpu' in values, 'missing phase owner')
        gpu = values.pop('gpu')
        optional = {'warm_only'} if kind == 'meta' else {'eligible'} if kind == 'width' else set()
        require(gpu in range(4) and set(values) in (FIELDS[kind], FIELDS[kind] | optional),
                'phase owner/field schema')
        data[gpu][kind].append(values)
    require(set(data) == set(range(4)), 'all four phase owners required')
    return data


def expected_sequence(gpu, qsa_detail=False):
    seq = [(-1,p) for p in (0,1,2)]
    for layer in range(gpu*10, gpu*10+10):
        inner = ((60,61,62,63,64,65,66,67,16,17,68,69) if qsa_detail else (16,17)) if layer % 4 == 3 else (14,15)
        seq.extend((layer,p) for p in (10,11,12,13,*inner,18,19,20,21,22,23,24,25,26,27,28,29,30))
    if gpu == 3:
        seq.extend((40,p) for p in (40,41,42,43,44))
        seq.append((-1,5))
    else:
        seq.extend((-1,p) for p in (3,4,5))
    return seq


def mean_bounds(rows):
    require(bool(rows), 'empty interval population')
    return [statistics.fmean(x[i] for x in rows) for i in (0,1)]


def add_bounds(rows):
    rows = list(rows)
    return [sum(x[i] for x in rows) for i in (0,1)]


def analyze(data, requests, minimum_per_width=16, warm=False):
    require(type(minimum_per_width) is int and minimum_per_width > 0, 'positive sample coverage required')
    require(len(requests) >= 2 if warm else len(requests) == 2, 'actual adaptive request sequence required')
    if warm:
        require([x['corpus_index'] for x in requests] == list(range(len(requests))), 'complete ordered warm sequence')
        require(all(type(x.get('reused')) is int and 0 <= x['reused'] < x['input_tokens'] and
                    (x['reused'] == 0) == (i == 0) for i,x in enumerate(requests)), 'cold seed then actual warm reuse required')
    else:
        require([x['corpus_index'] for x in requests] == [2,18], 'frozen actual requests')
    require(all(x['first_width'] == 1 and x['raw_before_ns'] < x['raw_after_ns'] and
                x['input_tokens'] > 0 and (x['generated'] > 0 if warm else x['generated'] == 512) and
                len(x['noninitial_counts']) == 8 and
                all(type(n) is int and n >= 0 for n in x['noninitial_counts']) for x in requests),
            'actual request geometry/native counters')
    require(all(sum(r['noninitial_counts']) <= r['generated']-1 <=
                sum((i+1)*n for i,n in enumerate(r['noninitial_counts'])) for r in requests),
            'native window census cannot cover generated work')
    require(all(a['raw_after_ns'] < b['raw_before_ns'] for a,b in zip(requests,requests[1:])), 'request intervals overlap')
    expected_counts = [sum(x['noninitial_counts'][t] for x in requests) for t in range(8)]
    expected_counts[0] += len(requests)
    clocks, cards, windows, routes = {}, {}, {}, {}
    for gpu in range(4):
        d = data[gpu]
        require(len(d['meta']) == len(d['complete']) == 1, 'unique metadata and completion required')
        m, footer = d['meta'][0], d['complete'][0]
        require(m['version'] in (4,5,6) and m['capacity'] == 32768 and m['limit'] == 48 and
                m['shared_fork'] in (0,1),
                'observer version/capacity/limit')
        require((m['version'] == 4 and 'warm_only' not in m) or
                (m['version'] >= 5 and m.get('warm_only') in (0,1)), 'observer request scope metadata')
        warm_only = bool(m.get('warm_only',0))
        require(not warm_only or warm, 'warm-only observer requires warm corpus')
        require(m['dropped'] == footer['dropped'] == 0 and
                m['count'] == footer['count'] == len(d['sample']) <= m['capacity'],
                'dropped or incomplete observer records')
        require(len(d['width']) == 8 and {r['T'] for r in d['width']} == set(range(1,9)),
                'complete unique width inventory')
        width = {r['T']:r for r in d['width']}
        require([width[t]['seen'] for t in range(1,9)] == expected_counts and
                m['windows'] == sum(expected_counts), 'native counters/actual executions differ')
        eligible_requests = [r for r in requests if r.get('reused',0)>0] if warm_only else requests
        eligible_counts = [sum(r['noninitial_counts'][t] for r in eligible_requests) for t in range(8)]
        eligible_counts[0] += len(eligible_requests)
        for t in range(1,9):
            require(('eligible' not in width[t]) if m['version'] == 4 else
                    width[t].get('eligible') == eligible_counts[t-1], 'eligible request width census differs')
            require(width[t]['sampled'] == (min(48,eligible_counts[t-1]) if t in (2,3) else 0),
                    'sampling census differs')
        clock = Clock(d['cal'],m['nominal_khz'],m['resolution_ns']);clocks[gpu] = clock
        grouped = defaultdict(list)
        for sample in d['sample']:
            require(1 <= sample['window'] <= m['windows'] and sample['T'] in (2,3) and
                    sample['pos'] >= 0, 'sample window/width/position')
            clock.bounds(sample['tick'])
            grouped[sample['window']].append(sample)
        require(list(grouped) == sorted(grouped), 'nonmonotonic sampled window order')
        require({t:sum(ss[0]['T']==t for ss in grouped.values()) for t in (2,3)} ==
                {t:width[t]['sampled'] for t in (2,3)}, 'sampled window count')
        for window, ss in grouped.items():
            main=[s for s in ss if s['phase'] not in (50,51)]
            side=[s for s in ss if s['phase'] in (50,51)]
            require([(s['layer'],s['phase']) for s in main] == expected_sequence(gpu, m['version'] >= 6) and
                    len(side)==20 and {(s['layer'],s['phase']) for s in side}==
                    {(layer,phase) for layer in range(gpu*10,gpu*10+10) for phase in (50,51)},
                    'complete ordered main and unique shared-stream phase coverage required')
            require(len({(s['pos'],s['T']) for s in ss}) == 1 and
                    all(a['tick'] < b['tick'] for a,b in zip(main,main[1:])), 'phase identity/main order')
            phases={(s['layer'],s['phase']):s['tick'] for s in ss}
            for layer in range(gpu*10,gpu*10+10):
                # The shared stream reads the completed HC output, then joins
                # before combine. It may overlap router and routed kernels.
                require(phases[layer,20] < phases[layer,50] < phases[layer,51] < phases[layer,28],
                        'shared-stream fork/join dependency order')
                if not m['shared_fork']:
                    require(phases[layer,22] < phases[layer,50] < phases[layer,51] < phases[layer,23],
                            'inline shared-stream order')
        windows[gpu] = grouped
        route_ids={}
        for r in d['ids']:
            key=r['window'],r['layer']
            require(key not in route_ids and r['window'] in grouped and
                    gpu*10<=r['layer']<gpu*10+10, 'duplicate/foreign route-ID snapshot')
            first=grouped[r['window']][0]
            ids=[r['i'+str(i)] for i in range(24)]
            require((r['pos'],r['T'])==(first['pos'],first['T']) and
                    all(0<=i<256 for i in ids[:r['T']*8]) and
                    all(i==-1 for i in ids[r['T']*8:]) and
                    all(len(set(ids[t*8:t*8+8]))==8 for t in range(r['T'])),
                    'invalid actual route-ID snapshot')
            route_ids[key]=ids[:r['T']*8]
        route_map={}
        for r in d['route']:
            key=r['window'],r['layer']
            require(key not in route_map and r['window'] in grouped and
                    gpu*10<=r['layer']<gpu*10+10, 'duplicate/foreign route record')
            first=grouped[r['window']][0]
            counts=[r['c'+str(i)] for i in range(4)]
            distinct=[r['d'+str(i)] for i in range(4)]
            require(key in route_ids, 'route census without source IDs')
            ids=route_ids[key]
            require(counts==[sum(e%4==i for e in ids) for i in range(4)] and
                    distinct==[len({e for e in ids if e%4==i}) for i in range(4)],
                    'host census differs from captured native route IDs')
            require((r['pos'],r['T'])==(first['pos'],first['T']) and
                    sum(counts)==r['T']*8 and all(c>=0 and 0<=d<=min(c,64) and
                    (c==0)==(d==0) for c,d in zip(counts,distinct)), 'invalid actual route census')
            route_map[key]={'counts4':counts,'distinct4':distinct,
                'counts2':[counts[0]+counts[2],counts[1]+counts[3]],
                'distinct2':[distinct[0]+distinct[2],distinct[1]+distinct[3]]}
        require(set(route_map)=={(w,l) for w in grouped for l in range(gpu*10,gpu*10+10)},
                'complete forty-layer actual route census required')
        require(set(route_ids)==set(route_map), 'route-ID and census coverage differs')
        routes[gpu]=route_map
        cards[str(gpu)] = {'clock':clock.report,'records':m['count'],'widths':d['width'],'shared_fork':bool(m['shared_fork']),
                          'warm_only':warm_only,'observer_version':m['version'],
                          'stage_entry_to_wait_scope':'embedding plus broadcast' if gpu==0 else 'consumer wait',
                          'stage_done_excludes_commit':True}
    require(all(set(windows[g]) == set(windows[0]) for g in range(1,4)), 'cross-owner window inventory')
    require(len({cards[str(g)]['shared_fork'] for g in range(4)})==1, 'cross-owner shared scheduling differs')
    require(len({(cards[str(g)]['observer_version'],cards[str(g)]['warm_only']) for g in range(4)})==1,
            'cross-owner request sampling scope differs')
    by_width = defaultdict(list)
    per_layer = defaultdict(lambda:defaultdict(list))
    all_windows = []
    for window in windows[0]:
        identity = {(windows[g][window][0]['pos'],windows[g][window][0]['T']) for g in range(4)}
        require(len(identity)==1, 'cross-owner position/width differs')
        pos,T = identity.pop()
        start = clocks[0].bounds(windows[0][window][0]['tick'])
        end = clocks[3].bounds(windows[3][window][-1]['tick'])
        matched = [r for r in requests if r['raw_before_ns'] <= start[0] and
                   end[1] <= r['raw_after_ns'] and
                   r['input_tokens'] <= pos < r['input_tokens']+r['generated']]
        require(len(matched)==1, 'sample outside one actual noninitial request')
        require(not cards['0']['warm_only'] or matched[0].get('reused',0)>0,
                'cold sample in warm-only observer')
        totals = defaultdict(lambda:[0.,0.]); stages = []; route_load=[]
        for gpu in range(4):
            ss = windows[gpu][window];clock=clocks[gpu]
            phases = {(s['layer'],s['phase']):s['tick'] for s in ss}
            duration = lambda layer,a,b:clock.duration(phases[layer,a],phases[layer,b])
            stage = {'gpu':gpu,'entry_to_wait_ms_bounds':duration(-1,0,1),
                     'payload_ms_bounds':duration(-1,1,2),'stage_ms_bounds':duration(-1,0,5),
                     'host_entry_ns_bounds':list(map(float,clock.bounds(phases[-1,0]))),
                     'host_done_ns_bounds':list(map(float,clock.bounds(phases[-1,5])))}
            if gpu < 3:stage['handoff_ms_bounds']=duration(-1,3,4)
            for layer in range(gpu*10,gpu*10+10):
                route_load.append({'layer':layer,**routes[gpu][window,layer]})
                row = {name:duration(layer,a,b) for name,(a,b) in SPANS.items()}
                a,b=(16,17) if layer%4==3 else (14,15)
                row['qsa_attention_subset' if layer%4==3 else 'gdn_recurrence_subset']=duration(layer,a,b)
                if layer%4==3 and cards[str(gpu)]['observer_version'] >= 6:
                    row.update({name:duration(layer,a,b) for name,(a,b) in QSA_SPANS.items()})
                    qsa_covered=add_bounds(row[k] for k in QSA_SPANS)
                    require(all(abs(qsa_covered[i]-row['mixer_including_state'][i]) < 1e-8 for i in (0,1)),
                            'QSA detail must partition its parent mixer')
                covered=add_bounds(row[k] for k in PARTITION)
                # All partition spans share this card's affine rate; subtraction
                # pairs the same endpoint, rather than subtracting independent bounds.
                row['layer_other']=[row['layer_total'][i]-covered[i] for i in (0,1)]
                require(min(row['layer_other']) >= -1e-8, 'overlapping layer partition')
                row['shared_expert_elapsed_subset']=duration(layer,50,51)
                # Intersecting stream envelopes do not prove simultaneous
                # compute, and are not added to the main-stream partition.
                first=max(phases[layer,50],phases[layer,24]);last=min(phases[layer,51],phases[layer,27])
                row['shared_routed_envelope_intersection_subset']=clock.duration(first,last) if last>first else [0.,0.]
                for key,value in row.items():
                    if not warm or matched[0]['reused'] > 0:
                        per_layer[layer,T][key].append(value)
                    for i in (0,1):totals[key][i]+=value[i]
            if gpu==3:
                for name,a,b in [('head_hc',40,41),('head_input_quantize',41,42),
                                 ('head_matrix',42,43),('head_pick',43,44)]:
                    totals[name]=duration(40,a,b)
            stages.append(stage)
        route=add_bounds(totals[k] for k in ('routed_gu','routed_hidden_quantize','routed_down'))
        body=totals['layer_total']
        # C is only the observed serial sum minus routed E, not an EP forecast.
        other=[body[i]-route[i] for i in (0,1)]
        result={'window':window,'position':pos,'T':T,'corpus_index':matched[0]['corpus_index'],
                'cache_scope':'warm' if matched[0].get('reused',0)>0 else 'cold',
                'phase_ms_bounds':dict(totals),'routed_E_ms_bounds':route,
                'actual_route_load':route_load,
                'body_C_without_routed_E_ms_bounds':other,'owners':stages,
                'first_entry_to_final_pick_ms_bounds':[float((end[0]-start[1])/1000000),float((end[1]-start[0])/1000000)]}
        require(result['first_entry_to_final_pick_ms_bounds'][0]>0,'cross-owner clock order')
        if not warm or matched[0]['reused'] > 0:
            by_width[T].append(result)
        all_windows.append(result)
    require(set(by_width)=={2,3} and all(len(by_width[t])>=minimum_per_width for t in (2,3)),
            'insufficient actual warm adaptive T2/T3 coverage' if warm else 'insufficient actual adaptive T2/T3 coverage')
    width_report={}
    for t,rows in sorted(by_width.items()):
        width_report[str(t)]={'windows':len(rows),
            'phase_mean_ms_bounds':{k:mean_bounds([r['phase_ms_bounds'][k] for r in rows]) for k in rows[0]['phase_ms_bounds']},
            'routed_E_mean_ms_bounds':mean_bounds([r['routed_E_ms_bounds'] for r in rows]),
            'body_C_without_routed_E_mean_ms_bounds':mean_bounds([r['body_C_without_routed_E_ms_bounds'] for r in rows]),
            'entry_to_final_pick_mean_ms_bounds':mean_bounds([r['first_entry_to_final_pick_ms_bounds'] for r in rows])}
        for ranks in (2,4):
            loads=[max(layer['counts'+str(ranks)])/(t*8/ranks)
                   for r in rows for layer in r['actual_route_load']]
            width_report[str(t)]['route_count_imbalance_'+str(ranks)]={
                'mean_max_over_balanced':statistics.fmean(loads),'max_max_over_balanced':max(loads),
                'scope':'Counts per actual layer/window, not weighted kernel cost or achieved EP speedup'}
    return {'schema':'qwen4.adaptive-phase-timeline.v6' if cards['0']['observer_version'] >= 6 else 'qwen4.adaptive-phase-timeline.v5',
            'status':'VALID_ACTUAL_WARM_ADAPTIVE_T2_T3_DIAGNOSTIC' if warm else 'VALID_ACTUAL_ADAPTIVE_T2_T3_DIAGNOSTIC',
            'cards':cards,'widths':width_report,'windows':all_windows,
            'layers':[{'layer':layer,'T':t,'mean_ms_bounds':{k:mean_bounds(v) for k,v in values.items()}}
                      for (layer,t),values in sorted(per_layer.items())],
            'scope':{'native_operators_unchanged':True,'adaptive_policy_unchanged':True,
                     'cache_semantics':'warm_continuations_only' if warm else 'historical_cold_fixture',
                     'cold_seed_samples_excluded_from_aggregates':warm,
                     'route_census_verified_from_native_ID_snapshots':True,
                     'operator_envelopes_include_marker_overhead':True,'subphases_not_additive_with_parent':True,
                     'qsa_detail_partitions_mixer':cards['0']['observer_version'] >= 6,
                     'body_C_and_routed_E_are_instrumented_sums_not_OFF_cost':True,
                     'shared_elapsed_and_intersection_are_subsets_not_additive':True,
                     'stage_done_excludes_commit':True,'phase_envelopes_are_not_compute_overlap_proof':True,
                     'original_OFF_ON_cost_controls_required':True,'clean_speed_claim':False}}


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--log',type=Path,required=True);ap.add_argument('--requests',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    raw=args.log.read_bytes();result=analyze(parse(raw.decode()),json.loads(args.requests.read_text()))
    result['input_sha256']=hashlib.sha256(raw).hexdigest()
    args.out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'status':result['status'],'widths':result['widths']},sort_keys=True))
