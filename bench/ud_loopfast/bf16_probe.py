#!/usr/bin/env python3
"""Root-operated GPU launcher/collector. Does not stop production or acquire a lease."""
import argparse,hashlib,json,math,os,statistics,subprocess,sys
from pathlib import Path
EXPECTED_PLAN_SHA256='a718b9fef8b882d1a458ddc2c0dde3d04582fef6a529c6aa0c5a71ac86aaf1c0'
if sys.flags.optimize:raise RuntimeError('assertion gates must remain enabled')

def file_sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--elf',required=True,type=Path)
    p.add_argument('--fixture',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--device',type=int,default=0);p.add_argument('--reps',type=int,default=64)
    p.add_argument('--rounds',type=int,default=4);a=p.parse_args()
    assert 0<=a.device and 1<=a.reps<=4096 and 1<=a.rounds<=32
    mpath=a.fixture/'manifest.json';manifest=json.loads(mpath.read_text())
    plan_path=Path(__file__).with_name('bf16_fixture_plan.json')
    assert file_sha(plan_path)==EXPECTED_PLAN_SHA256
    plan=json.loads(plan_path.read_text());expected={x['tag']:x for x in plan['tensors']}
    assert manifest['fixture_plan_sha256']==EXPECTED_PLAN_SHA256
    assert [(t['tag'],t['file'])for t in manifest['tensors']]==[(t['tag'],t['file'])for t in plan['tensors']]
    env=os.environ.copy()
    for key in ('HIP_LAUNCH_BLOCKING','CUDA_LAUNCH_BLOCKING','AMD_SERIALIZE_KERNEL','AMD_SERIALIZE_COPY'):
        if env.get(key)not in (None,'','0'):raise RuntimeError('Disable serialization: '+key)
    performance_env={k:env.get(k)for k in ('HIP_LAUNCH_BLOCKING','AMD_SERIALIZE_KERNEL','HSA_CU_MASK','ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES')}
    paths=[]
    for t in manifest['tensors']:
        assert Path(t['file']).name==t['file']
        e=expected[t['tag']];assert t['file']==e['file'] and t['fixture_sha256']==e['fixture_sha256']
        q=a.fixture/t['file'];assert q.stat().st_size==t['pack_bytes'] and file_sha(q)==t['fixture_sha256']
        paths.append(q)
    assert len(paths)==6 and manifest['fixture_bytes']==6*2560*512*2
    a.out.mkdir(parents=True,exist_ok=False)
    command=[str(a.elf.resolve()),'--device',str(a.device),'--reps',str(a.reps),'--rounds',str(a.rounds),*map(str,paths)]
    receipt={'elf_sha256':file_sha(a.elf),'fixture_manifest_sha256':file_sha(mpath),'command':command,
             'performance_env':performance_env,'scope':'fixed BF16 K2560/N512/W2; existing kernels; not model qualification'}
    (a.out/'manifest.json').write_text(json.dumps(receipt,indent=2)+'\n')
    try:
        with (a.out/'raw.jsonl').open('w') as out,(a.out/'stderr.log').open('w') as err:
            r=subprocess.run(command,stdout=out,stderr=err,env=env,timeout=180)
    except subprocess.TimeoutExpired:
        (a.out/'exit.txt').write_text('TIMEOUT after 180 seconds; NOT_PASS\n')
        raise
    (a.out/'exit.txt').write_text(str(r.returncode)+'\n')
    assert r.returncode==0,'Probe failed; preserve raw output'
    rows=[json.loads(x) for x in (a.out/'raw.jsonl').read_text().splitlines()]
    done=[x for x in rows if x.get('kind')=='done']
    assert len(done)==1 and done[0]['status']=='PASS' and done[0]['weights_unchanged']
    parity=[x for x in rows if x.get('kind')=='parity']
    assert len(parity)==1 and parity[0]['status']=='PASS'
    assert parity[0]['w2_cases']==48 and parity[0]['graph_changed_input_cases']==12
    assert parity[0]['router_cases']==40 and parity[0]['w2_values']==61440
    summaries=[]
    for scope in ('hot_single','rotating'):
        for mode in ('stream','graph'):
            xs=[x for x in rows if x.get('kind')=='sample' and x['scope']==scope and x['mode']==mode]
            assert len(xs)==a.rounds*4
            av=[x['gpu_us_per_projection'] for x in xs if x['arm']==0]
            bv=[x['gpu_us_per_projection'] for x in xs if x['arm']==1]
            paired=[]
            for rnd in range(a.rounds):
                q=sorted((x for x in xs if x['round']==rnd),key=lambda x:x['order'])
                assert [x['arm'] for x in q]==[0,1,1,0]
                v=[x['gpu_us_per_projection'] for x in q]
                assert all(math.isfinite(x) and x>0 for x in v)
                paired.append({'round':rnd,'forward_ratio':v[1]/v[0],'reverse_ratio':v[2]/v[3]})
            summaries.append({'scope':scope,'mode':mode,'stock_median_us':statistics.median(av),
                              'rp4_nt2_median_us':statistics.median(bv),
                              'candidate_over_stock':statistics.median(bv)/statistics.median(av),'paired':paired})
    result={'parity':parity[0],'samples':summaries,'promotion':False,'gpu_run_by':'root only'}
    (a.out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
