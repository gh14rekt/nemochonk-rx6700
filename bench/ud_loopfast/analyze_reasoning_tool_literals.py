#!/usr/bin/env python3
"""Replay reasoning-literal serialization and independent real AgentOps receipts.

This analyzer does not promote a release and does not equate equal API text
with GPU arithmetic/state parity. Inputs are extracted receipt run directories.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import re
import sys

ELF='37d54452a36a4c498fc55c7f78a13f67098c4c277cb88c5f55de2fc64f0c4fc3'
BASE='e6f87ae43a330dd0077395154b4f2e7d3f64dbe499da2407799d42c14a537d51'
NEW='9a591aa20557e524b3a803e9aca4ab11f0cd43a03eec5081426793d5c8697496'
FRONTEND='f68254d4ec498604dab9ed48c9de5243d8f0ff0d8b24a3747219eca513541853'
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

def common(arm,plain):
    ready=read(arm/'ready.json');manifest=read(arm/'manifest.json')
    assert ready['actual_running_elf_sha256']==ELF==manifest['engine_sha256']
    assert ready['health']['max_context']==393216
    assert manifest['context_capacity']==393216
    flags=dict(x.split('=',1)for x in manifest['flags'])
    assert flags[FLAG]=='1'
    for key in ['STRATA_LOOP_EQUAL_PREFIX','STRATA_LOOP_DECODE_MIXER_STACK',
                'STRATA_VERIFY_NO_PCIE_STAGING']:
        assert flags[key]=='1',key
    for key in ['STRATA_LOOP_STATE_HASH','STRATA_VERIFY_NODES','STRATA_VERIFY_ALL_RESIDENT']:
        assert flags[key]=='0',key
    actual=read(arm/'server-source.json')
    assert actual['sha256']==NEW and actual['frontend_sha256']==FRONTEND and actual['flag']=='1'
    assert actual['reasoning_tool_literals_plain']is plain and actual['cache_min_tokens']==4096
    config=read(arm/'http-config.json');assert config['reasoning_tool_literals_plain']is plain
    args=config['args'];assert args[args.index('--conversation-cache-min-tokens')+1]=='4096'
    engine=(arm/'engine.log').read_text()
    assert [int(x)for x in re.findall(r'expert cache (\d+) slots',engine)]==[4271,4004,3992,3620]
    assert len(re.findall(r'^LOOP_DECODE_MIXER_STACK ',engine,re.M))==2
    assert 'LOOP_STATE_HASH'not in engine
    omitted=re.findall(r'omitted empty PCIe staging on GPU (\d+): (\d+) bytes saved',engine)
    assert len(omitted)==9 and all(int(x[1])==45874944 for x in omitted)
    return flags

def screen(root):
    # Original experiment completed all 14 HTTP requests, then its validator
    # demanded snapshot6657/read187. Actual exact live prefix was longer.
    # Preserve that failed harness receipt; accept only this identified failure.
    failure=root/'failure.json'
    if failure.exists():
        assert digest(failure)=='b1534841a7a748ac85267bd1f3489403e163d4264097433e64ffd0de48dcf688'
        validation_status='original_validator_expectation_error; complete raw replay independently verified'
    else:
        validation_status='complete'
    a,b=root/'00-C0',root/'01-R1'
    assert common(a,False)==common(b,True)
    replays=[read(x/'replay.json')['requests']for x in [a,b]]
    assert all(len(rows)==7 for rows in replays)
    for index in range(7):
        x,y=[rows[index]['response']for rows in replays]
        assert canonical(x['message'])==canonical(y['message'])
        assert x['finish_reason']==y['finish_reason']
        if index<5:
            assert replays[0][index]['native_prompts']==replays[1][index]['native_prompts']
    targets=[]
    for arm,rows,expected in zip([a,b],replays,[(6834,0,6834),(6844,6747,97)]):
        budget=rows[4];target=rows[5]
        assert len(budget['legs'])==2 and len(target['legs'])==1
        legs=[native_leg(x)for x in budget['legs']]
        assert (legs[0]['finish'],legs[0]['generated'])==('length',3072)
        assert (legs[1]['prompt_tokens'],legs[1]['reused'],legs[1]['prompt_read'])==(6657,6638,19)
        prefix=budget['native_prompts'][1]['ids'];assert len(prefix)==6657
        assert prefix[:3567]==budget['native_prompts'][0]['ids']
        committed_live=len(prefix)+legs[1]['generated']-1
        assert committed_live==6747 and legs[1]['finish']=='stop'
        stats=native_leg(target['legs'][0])
        assert tuple(stats[k]for k in('prompt_tokens','reused','prompt_read'))==expected
        ids=target['native_prompts'][0]['ids'];assert len(ids)==expected[0]
        assert (ids[:6657]==prefix)==(arm==b)
        if arm==b:
            assert stats['reused']==committed_live
            assert 'STRATA_LOOP_PREFIX restore tokens=6657 'not in(arm/'engine.log').read_text()
        response=target['response'];assert response['usage']['prompt_tokens']==expected[0]
        assert response['usage']['prompt_tokens_details']['cached_tokens']==expected[1]
        assert response['timings']['cache_n']==expected[1]
        assert abs(response['timings']['prompt_ms']-stats['prompt_ms'])<.11
        assert abs(response['timings']['predicted_ms']-stats['decode_ms'])<.11
        targets.append(dict(prompt_tokens=expected[0],reused=expected[1],read=expected[2],
            PP_ms=stats['prompt_ms'],TG_ms=stats['decode_ms'],HTTP_s=positive(response['http_elapsed_s']),
            generated=stats['generated'],offered=stats['drafts_offered'],accepted=stats['drafts_accepted']))
    totals=[sum(positive(x['response']['http_elapsed_s'])for x in rows)for rows in replays]
    x,y=[rows[5]['response']for rows in replays]
    return dict(mechanism_verified=True,real_tools_executed=False,targets=targets,
                validation_status=validation_status,all_seven_messages_and_finishes_match=True,
                reuse_kind='exact live prefix, 6657 input plus 90 committed generated tokens',
                same_target_message=canonical(x['message'])==canonical(y['message']),
                same_target_finish=x['finish_reason']==y['finish_reason'],
                target_HTTP_ratio=targets[1]['HTTP_s']/targets[0]['HTTP_s'],
                seven_turn_HTTP_s=totals,seven_turn_HTTP_ratio=totals[1]/totals[0],
                GPU_state_exactness_claim=False)

def agentops(root):
    a,b=root/'00-C0',root/'01-R1'
    fa,fb=common(a,False),common(b,True)
    assert fa==fb
    for arm in [a,b]:
        assert read(arm/'server-source.json')['native_DONE_observer']is False
        assert read(arm/'server-source.json')['GEN_input_observer']is False
        evidence=read(arm/'serialization-evidence.json')
        assert len(evidence['omission_markers'])==9
        assert all(int(x[1])==45874944 for x in evidence['omission_markers'])
    for arm in [a,b]:assert any(x[-1]=='wrap'for x in read(arm/'serialization-evidence.json')['markers'])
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
    ap.add_argument('--agentops',type=Path,help='Omit only for an unqualified screen report')
    args=ap.parse_args()
    result=dict(schema='reasoning-tool-literals-analysis-v1',screen=screen(args.screen),
                agentops=agentops(args.agentops)if args.agentops else None,source={'base_server_sha256':BASE,'candidate_server_sha256':NEW,'candidate_frontend_sha256':FRONTEND,'native_ELF_sha256':ELF},
                limitations=['Single real-task pair; screen is independent replay, not a second task run.',
                             'New canonical history token policy is numerical, even when visible text is unchanged.',
                             'API completion counts include injected wrap; not exact native TG counts.',
                             '256K native qualification inherited; serialization qualification uses shorter real tasks.',
                             'No full expert residency, quantization change, or new placement.'],
                input_sha256={str(p):digest(p)for p in [args.screen/'00-C0/replay.json',args.screen/'01-R1/replay.json']+([args.agentops/'comparison.json']if args.agentops else [])})
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
