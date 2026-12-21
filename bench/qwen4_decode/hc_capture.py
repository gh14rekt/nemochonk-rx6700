#!/usr/bin/env python3
"""Strict reader and paired-window lists for bounded native HC diagnostics."""
from pathlib import Path
import argparse
import json
import math
import struct

FIELDS = ('version','device','lb','le','layer','half','T','N','HC','LR','window',
          'pos','pid','instance','apply_mask','inject','eps_bits','maxT')
WIDTHS = (('R',8192),('bo',2048),('inj_prev',4),('R_after',8192),('lo',256),
          ('rs',4),('inject_out',4),('mixed',2048),('norm',8192))

def read_hc_capture(path):
    path=Path(path);raw=path.read_bytes()
    if len(raw)<152 or raw[:8]!=b'Q4HCCAP1':raise ValueError('HC capture magic/header')
    h=dict(zip(FIELDS,struct.unpack_from('<18q',raw,8)));t=h['T']
    if h['version']!=1 or (h['N'],h['HC'],h['LR'])!=(2048,4,256) or not 1<=t<=h['maxT']<=8:
        raise ValueError('HC geometry/version')
    if not (0<=h['device']<4 and 0<=h['lb']<=h['layer']<h['le']<=40 and h['half'] in (0,1)
            and h['window']>0 and h['pos']>=0 and h['pid']>0 and h['instance']>0
            and h['inject'] in (0,1) and 0<=h['apply_mask']<(1<<t) and 0<=h['eps_bits']<1<<32):
        raise ValueError('HC metadata')
    eps=struct.unpack('<f',struct.pack('<I',h['eps_bits']))[0]
    if not math.isfinite(eps) or eps<=0:raise ValueError('HC epsilon')
    expected=152+4*(sum(w*(1 if n=='norm' else t) for n,w in WIDTHS)+t)
    if len(raw)!=expected:raise ValueError('HC file extent')
    at=152;arrays={}
    for name,width in WIDTHS:
        count=width*(1 if name=='norm' else t);arrays[name]=struct.unpack_from('<'+str(count)+'f',raw,at);at+=4*count
        if not all(map(math.isfinite,arrays[name])):raise ValueError('HC nonfinite '+name)
    arrays['tokens']=struct.unpack_from('<'+str(t)+'i',raw,at)
    return {'path':str(path.resolve()),'meta':h,'arrays':arrays}

def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--T',type=int,choices=range(1,9),default=8)
    p.add_argument('--layers',default='0,3,20,39');a=p.parse_args()
    layers={int(x) for x in a.layers.split(',')}
    if not layers or not layers<=set(range(40)):raise ValueError('HC layer selection')
    slots={(l,h) for l in layers for h in (0,1)}
    frames=[read_hc_capture(x) for x in sorted(a.directory.glob('hc-*.bin'))]
    groups={}
    for f in frames:
        h=f['meta']
        if h['T']!=a.T or h['layer'] not in layers:continue
        key=(h['pid'],h['T'],h['window'],h['pos'],f['arrays']['tokens'])
        bucket=groups.setdefault(key,{ });slot=(h['layer'],h['half'])
        if slot in bucket:raise ValueError('duplicate HC slot in window; select one verifier instance')
        bucket[slot]=f
    windows=sorted(groups)
    for i,left in enumerate(windows):
        for right in windows[i+1:]:
            la,lb=groups[left],groups[right]
            if left[0:2]!=right[0:2] or set(la)!=slots or set(lb)!=slots:continue
            if any(la[k]['meta'][m]!=lb[k]['meta'][m] for k in slots for m in ('apply_mask','inject','eps_bits')):continue
            if any(la[k]['arrays']['norm']!=lb[k]['arrays']['norm'] for k in slots):continue
            changed=sum(la[k]['arrays'][n]!=lb[k]['arrays'][n] for k in la for n in ('R','bo','inj_prev'))
            changed_prefix_inputs=any(la[k]['arrays'][n][:w]!=lb[k]['arrays'][n][:w] for k in slots for n,w in (('R',8192),('bo',2048),('inj_prev',4)))
            changed_prefix_outputs=any(la[k]['arrays']['mixed'][:2048]!=lb[k]['arrays']['mixed'][:2048] for k in slots)
            if not changed or not changed_prefix_inputs or not changed_prefix_outputs:continue
            a.out.mkdir(parents=True,exist_ok=True)
            for label,group in (('a',la),('b',lb)):
                (a.out/('frames-'+label+'.txt')).write_text(''.join(group[k]['path']+'\n' for k in sorted(group)))
            result={'status':'PAIRED_ACTUAL_WINDOWS','T':left[1],'frames_per_window':len(la),'layers':sorted(layers),'windows':[left[2],right[2]],'positions':[left[3],right[3]],'changed_input_arrays':changed,'first_row_inputs_and_outputs_changed':True,'width_scope':'T8 actual window; T1..7 are first-row prefixes, not actual-width trajectories' if left[1]==8 else 'actual captured width'}
            (a.out/'pairs.private.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));return
    raise ValueError('two matching actual HC windows with changed inputs required')

if __name__=='__main__':main()
