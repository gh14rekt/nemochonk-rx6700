#!/usr/bin/env python3
"""Replay natural-DONE mechanism and independent real AgentOps receipts.

This analyzer does not promote a release and does not equate equal API text
with GPU arithmetic/state parity. Inputs are extracted receipt run directories.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import sys

ELF='37d54452a36a4c498fc55c7f78a13f67098c4c277cb88c5f55de2fc64f0c4fc3'
BASE='bf51c1515399951a2ddf0754da3385b6314c1502461778b36165d5b2ce0f85ff'
NEW='e6f87ae43a330dd0077395154b4f2e7d3f64dbe499da2407799d42c14a537d51'
BUNDLE='e6d7634831eab870859feb2e4a61ee8a36744a29faa613228d79bad87531e318'
TASKS=['parser-hold','tokenizer-spans','runconfig-atomic']
FLAG='STRATA_HTTP_BUDGET_NATURAL_DONE'

def read(path):
    return json.loads(Path(path).read_text())

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def positive(value):
    assert isinstance(value,(int,float)) and math.isfinite(value) and value>0
    return value

def canonical(message):
    result={k:v for k,v in message.items()if k!='tool_calls'}
    calls=[]
    for call in message.get('tool_calls',[]):
        fn=dict(call['function'])
        fn['arguments']=json.loads(fn['arguments'])
        assert isinstance(fn['arguments'],dict)
        calls.append(fn)
    if calls:result['tool_calls']=calls
    return result

def native_leg(row):
    # Independent check of the raw wire record, not only copied parsed fields.
    raw=row['raw'].split();stats=row['stats']
    assert raw[0]=='DONE' and len(raw)>=17
    for key,i in [('generated',1),('prompt_tokens',2),('drafts_accepted',6),
                  ('drafts_offered',7),('reused',8),('prompt_read',14)]:
        assert stats[key]==int(raw[i]),(key,raw,stats)
    assert stats['finish']==raw[5]
    assert stats['prompt_ms']==float(raw[3]) and stats['decode_ms']==float(raw[4])
    return stats

def common(arm,server,flag):
    ready=read(arm/'ready.json');manifest=read(arm/'manifest.json')
    assert ready['actual_running_elf_sha256']==ELF==manifest['engine_sha256']
    assert ready['health']['max_context']==393216
    assert manifest['context_capacity']==393216
    flags=dict(x.split('=',1)for x in manifest['flags'])
    assert flags[FLAG]==flag
    for key in ['STRATA_LOOP_EQUAL_PREFIX','STRATA_LOOP_DECODE_MIXER_STACK',
                'STRATA_VERIFY_NO_PCIE_STAGING']:
        assert flags[key]=='1',key
    for key in ['STRATA_LOOP_STATE_HASH','STRATA_VERIFY_NODES','STRATA_VERIFY_ALL_RESIDENT']:
        assert flags[key]=='0',key
    actual=read(arm/'server-source.json')
    assert actual['sha256']==server and actual['flag']==flag
    evidence=read(arm/'runtime-evidence.json')
    assert evidence['slots']==[4271,4004,3992,3620] and len(evidence['banks'])==2
    return flags

def screen(root):
    a,b=root/'00-C0',root/'01-N1'
    fa,fb=common(a,BASE,'0'),common(b,NEW,'1')
    assert {k:v for k,v in fa.items()if k!=FLAG}=={k:v for k,v in fb.items()if k!=FLAG}
    ra,rb=read(a/'summary.json'),read(b/'summary.json')
    assert ra['tools_not_executed'] and rb['tools_not_executed']
    assert canonical(ra['request']['message'])==canonical(rb['request']['message'])
    assert ra['request']['finish_reason']==rb['request']['finish_reason']
    assert ra['request']['usage']==rb['request']['usage']
    assert len(ra['native_legs'])==len(rb['native_legs'])==2
    aa=[native_leg(x)for x in ra['native_legs']];bb=[native_leg(x)for x in rb['native_legs']]
    assert (aa[0]['finish'],aa[0]['generated'])==('cancel',3073)
    assert (bb[0]['finish'],bb[0]['generated'])==('length',3072)
    for rows in [aa,bb]:
        assert rows[0]['prompt_read']==761 and rows[0]['reused']==2806
        assert rows[1]['prompt_tokens']==6657
    assert (aa[1]['prompt_read'],aa[1]['reused'])==(6657,0)
    assert (bb[1]['prompt_read'],bb[1]['reused'])==(19,6638)
    ca,cb=ra['request'],rb['request']
    for response,legs in [(ca,aa),(cb,bb)]:
        for public,key in [('prompt_ms','prompt_ms'),('predicted_ms','decode_ms')]:
            assert abs(response['timings'][public]-sum(x[key]for x in legs))<.21
    wall=[positive(x['http_elapsed_s'])for x in [ca,cb]]
    return dict(same_canonical_API_message=True,real_tools_executed=False,
                native_second_leg_read=[6657,19],native_second_leg_PP_ms=[aa[1]['prompt_ms'],bb[1]['prompt_ms']],
                HTTP_s=wall,HTTP_ratio=wall[1]/wall[0],
                total_PP_ms=[ca['timings']['prompt_ms'],cb['timings']['prompt_ms']],
                decode_ms=[ca['timings']['predicted_ms'],cb['timings']['predicted_ms']],
                offered=[sum(x['drafts_offered']for x in rows)for rows in [aa,bb]],
                accepted=[sum(x['drafts_accepted']for x in rows)for rows in [aa,bb]],
                GPU_state_exactness_claim=False)

def agentops(root):
    a,b=root/'00-C0',root/'01-N1'
    fa,fb=common(a,BASE,'0'),common(b,NEW,'1')
    assert {k:v for k,v in fa.items()if k!=FLAG}=={k:v for k,v in fb.items()if k!=FLAG}
    for arm in [a,b]:
        assert read(arm/'server-source.json')['native_DONE_observer']is False
        evidence=read(arm/'http-budget-evidence.json')
        assert len(evidence['omission_markers'])==9
        assert all(int(x[1])==45874944 for x in evidence['omission_markers'])
    assert not read(a/'http-budget-evidence.json')['markers']
    assert any(x[-1]=='wrap'for x in read(b/'http-budget-evidence.json')['markers'])
    runs=[read(x/'agentops/run.json')for x in [a,b]]
    for run in runs:
        assert run['all_passed'] and run['bundle_sha256']==BUNDLE
        assert run['selected_tasks']==TASKS and run['classification']=='numerical'
        assert run['limits']['max_tokens']==4096 and run['limits']['max_turns']==12
        assert run['sampling']['temperature']==0 and run['sampling']['seed']==1234
        assert run['sampling']['reasoning_effort']=='high'
        assert run['metadata']['engine_sha256']==ELF and run['metadata']['context']==393216
        assert run['metadata']['adapter_sha256']=='43d88b48fac6721978301cb424fdf7fffc5617653df03fd211b2a4fa467aca81'
        assert run['metadata']['backbone']=='UD-Q3_K_XL-original-HC194'
    assert runs[0]['limits']==runs[1]['limits'] and runs[0]['sampling']==runs[1]['sampling']
    results=[]
    for task in TASKS:
        x,y=[next(x for x in r['results']if x['task_id']==task)for r in runs]
        for row in [x,y]:
            assert row['status']=='passed' and row['tool_argument_errors']==0
            assert row['turns']<=12 and row['edits']>0
        times=[positive(row['first_tests_pass_wall_s'])for row in [x,y]]
        results.append(dict(task=task,tests_pass_s=times,ratio=times[1]/times[0],
            turns=[x['turns'],y['turns']],same_final_source=x['final_hashes']==y['final_hashes'],
            same_application_trajectory=x['trajectory_sha256']==y['trajectory_sha256'],
            PP_ms=[sum(t['timings']['prompt_ms']for t in row['turn_timings'])for row in [x,y]],
            TG_ms=[sum(t['timings']['predicted_ms']for t in row['turn_timings'])for row in [x,y]]))
    totals=[sum(x['tests_pass_s'][i]for x in results)for i in range(2)]
    comparison=read(root/'comparison.json')
    assert comparison['all_tasks_passed_both_arms']
    assert abs(comparison['baseline_total_tests_pass_s']-totals[0])<1e-7
    assert abs(comparison['candidate_total_tests_pass_s']-totals[1])<1e-7
    return dict(all_three_passed_both=True,tasks=results,total_tests_pass_s=totals,
                total_ratio=totals[1]/totals[0],paired_runs=1,
                same_trajectories=all(x['same_application_trajectory']for x in results),
                same_final_sources=all(x['same_final_source']for x in results))

def main():
    if sys.flags.optimize:raise RuntimeError('assertion gates must remain enabled')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--screen',type=Path,required=True)
    ap.add_argument('--agentops',type=Path,required=True)
    args=ap.parse_args()
    result=dict(schema='http-budget-natural-done-analysis-v1',screen=screen(args.screen),
                agentops=agentops(args.agentops),source={'base_server_sha256':BASE,'candidate_server_sha256':NEW,'native_ELF_sha256':ELF},
                limitations=['Single real-task pair; screen is independent replay, not a second task run.',
                             'Equal API text/source does not prove native state/FP32 parity.',
                             'API completion counts include injected wrap; not exact native TG counts.',
                             '256K native qualification inherited; HTTP reasoning-budget test uses shorter real tasks.',
                             'No full expert residency, quantization change, or new placement.'],
                input_sha256={str(p):digest(p)for p in [args.screen/'comparison.json',args.agentops/'comparison.json']})
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
