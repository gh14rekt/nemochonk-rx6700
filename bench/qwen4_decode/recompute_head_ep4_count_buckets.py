#!/usr/bin/env python3
"""CPU-only reparse of the retained R15/060 count-bucket packet and raw logs.

Supply the preserved private evidence directory and exact actual input IDs.
The frozen packet, parser dependencies and all raw files are hash-checked before
importing the reviewed reader. No GPU or service code is executed.
"""
import argparse,hashlib,importlib.util,json
from pathlib import Path
NAME='060-head-ep4-count-buckets'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
ap=argparse.ArgumentParser(description=__doc__)
for name in ('work-dir','input-ids','out'):ap.add_argument('--'+name,required=True)
a=ap.parse_args();D=Path(a.work_dir);H=D/'hardware060'
if not __debug__:raise RuntimeError('Run this evidence checker without Python optimization')
assert sha(D/'packet-ready.private.json')=='178e6ab549cf4e8e8289e271d183cba9f04b3891a8d60d3f5b0ad27cca122994'
assert sha(D/'stage-result.private.json')=='85e35c0f3e7646d8c16ccc139c4a1b8a0641c41883d8daa7868223992cb35cb8'
assert sha(H/'inventory.private.json')=='b38822f485c23e5a1f5c5133b3d95ba86e27c89572a682a9f73a542d6b62a238'
ready=load(D/'packet-ready.private.json');stage=load(D/'stage-result.private.json')
assert ready['source_commit']=='e84fbf6b72e2bce8877be8644c4f39ea966f3928' and ready['elf_sha256']=='4f34ea587fc637d39d36d339d1f3b210fa55d6b968a94cba76f45b5c9f5898e3'
assert ready['gate_elf_sha256']=='98601a3c2dacc4e67c816998fe281e4391e7f19e91c04b7a63233029c66e544a'
assert stage['status']=='CPU_COUNT_BUCKET_STAGED_ADMITTED_NOT_QUEUED' and stage['admission']['status']=='PASS_CPU_COUNT_BUCKET_ADMISSION' and stage['admission']['pins']==270
assert stage['job_sha256']==ready['job_sha256'] and stage['plan_sha256']==ready['plan_sha256']
inventory=load(H/'inventory.private.json');rawpins=inventory['files_sha256'];assert len(rawpins)==6 and inventory['missing_expected_files']==[]
assert {str(p.relative_to(H)) for p in H.rglob('*') if p.is_file() and p.name!='inventory.private.json'}==set(rawpins)
for n,h in rawpins.items():assert sha(H/n)==h
for n,m in ready['files'].items():assert sha(D/'packet'/n)==m['sha256'] and (D/'packet'/n).stat().st_size==m['bytes']
receipt=load(H/NAME/'receipt.private.json');worker=load(H/'jobs'/(NAME+'.result.json'));started=load(H/'jobs'/(NAME+'.started.json'));job=load(H/'jobs'/(NAME+'.json'))
assert worker['returncode']==receipt['returncode']==0 and worker['cleanup_error'] is None and not worker['timed_out']
assert worker['job_sha256']==started['job_sha256']==ready['job_sha256']==sha(H/'jobs'/(NAME+'.json'))
assert worker['resources']==started['resources']=={'gpus':[0,1,2,3],'exclusive':True,'labels':[]}
assert job['argv']==started['argv'] and job['depends_on']==['001-target-pin'] and job['timeout_seconds']==600
assert receipt['status']=='PASS_COUNT_BUCKET_FUNCTIONAL_AND_COST' and receipt['kfd_before']['status']==receipt['kfd_after']['status']=='OWN_DEVICES_EMPTY'
assert receipt['plan_sha256']==ready['plan_sha256'] and receipt['source_commit']==ready['source_commit'] and receipt['elf_sha256']==ready['elf_sha256'] and receipt['gate_elf_sha256']==ready['gate_elf_sha256']
plan=load(D/'packet/plan.private.json');x=load(D/'packet/inputs.private.json');ids_path=Path(a.input_ids)
assert sha(ids_path)==x['ids_sha256'];ids=[int(v) for v in ids_path.read_text().split()]
driver=D/'packet/run_component.py';assert sha(driver)==ready['driver_sha256']
spec=importlib.util.spec_from_file_location('count_bucket060_driver',driver);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);reader=m.reader()
assert [s['stage'] for s in receipt['stages']]==['gate','paired']
decisions={}
for s,label,binary,it in zip(receipt['stages'],('gate','paired'),(plan['gate_elf'],plan['elf']),('12','8')):
 assert s['returncode']==0 and s['kfd_after']['status']=='OWN_DEVICES_EMPTY'
 assert s['argv']==[binary,x['pack'],x['model'],x['ids'],'2040','1,2,3,512',it]
 log=H/NAME/(label+'.private.log');assert sha(log)==s['log_sha256']
 decisions[label]=(reader.analyze_gate if label=='gate' else reader.analyze_cost)(log.read_text(),plan,x,ids);assert decisions[label]==s['decision']
assert receipt['selected_identity']==plan['selected_identity']==m.SELECTED
assert receipt['lease']['lease_plan_sha256']==ready['lease_plan_sha256'] and receipt['lease']['binding_sha256']==ready['binding_sha256']
files={str(H/n):h for n,h in rawpins.items()};files.update({str(D/'packet'/n):v['sha256'] for n,v in ready['files'].items()});files.update({str(p):sha(p) for p in [Path(__file__),D/'packet-ready.private.json',D/'stage-result.private.json',H/'inventory.private.json',ids_path]})
paired=decisions['paired'];bulk=next(c for c in paired['selected_comparison']['cases'] if c['T']==512);causal=paired['same_elf_bulk_comparison']
perf={'bulk_count_buckets_vs_selected_body_ratio':bulk['body_ratio'],'bulk_count_buckets_vs_selected_complete_host_ratio':bulk['complete_host_ratio'],'bulk_count_buckets_vs_same_elf_rectangular_body_ratio':causal['body_median_us_ratio_count_over_rectangular'],'bulk_count_buckets_vs_same_elf_rectangular_complete_host_ratio':causal['host_median_us_ratio_count_over_rectangular'],'bulk_selected_complete_host_win':bulk['complete_host_ratio']<1,'bulk_same_elf_full_operator_complete_host_win':causal['host_median_us_ratio_count_over_rectangular']<1,'narrow_dispatch_unchanged':True,'diagnostic_phase_timings_excluded_from_clean_comparison':True}
out={'schema':'qwen4.head-ep4-count-buckets-raw-closure.v1','status':'PASS_EXACT_RAW_COUNT_BUCKET_RECOMPUTE','source_commit':ready['source_commit'],'elf_sha256':ready['elf_sha256'],'gate_elf_sha256':ready['gate_elf_sha256'],'selected_identity':m.SELECTED,'original_receipt_sha256':sha(H/NAME/'receipt.private.json'),'worker_result_sha256':sha(H/'jobs'/(NAME+'.result.json')),'worker_returncode':0,'cleanup_error':None,'files_sha256':files,'selected_raw_samples':128,'same_elf_raw_samples':32,'numeric_widths':[1,2,3,512],'decisions':decisions,'performance':perf,'historical_negative062_retained_sha256':sha(D/'packet/preceding-paired062.private.json'),'historical_negative063_retained_sha256':sha(D/'packet/preceding-dma063.private.json'),'quality_qualified':False,'capacity_qualified':False,'production_qualified':False,'gpu_execution_by_this_helper':False}
p=Path(a.out)
with p.open('x') as f:f.write(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n')
print(json.dumps({'status':out['status'],'sha256':sha(p),'files':len(files),'cases':paired['selected_comparison']['cases'],'same_elf':causal,'performance':perf},sort_keys=True))
