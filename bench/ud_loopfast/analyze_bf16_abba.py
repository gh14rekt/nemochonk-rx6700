#!/usr/bin/env python3
from pathlib import Path
import argparse,hashlib,json,re,statistics
parser=argparse.ArgumentParser(description="Validate the frozen BF16 W2 ABBA before reporting timings")
parser.add_argument("run",type=Path)
parser.add_argument("--reference",type=Path,required=True,help="I2 requests.jsonl")
parser.add_argument("--state-run",type=Path,required=True,help="Separate H0/H1/H2 diagnostic run; never timed")
parser.add_argument("--out",type=Path,required=True)
args=parser.parse_args();R=args.run
names=["00-F0","01-F1","02-F1","03-F0"]
rows={n:[json.loads(s)for s in (R/n/"requests.jsonl").read_text().splitlines()]for n in names}
fields=("tag","n","tokens","finish","resume","accepted","offered","cap")
sig=lambda rs:[{k:r[k]for k in fields}for r in rs]
assert all(sig(rows[n])==sig(rows[names[0]])for n in names)
old=[json.loads(s)for s in args.reference.read_text().splitlines()]
assert sig(old)==sig(rows[names[0]])
result={"schema":"ud-bf16-model-abba-v1","same_elf":"cf170ae0577f7eb22601b884ae606d1a02c83e5ac7bd9237ff59cea25846a71f","exact_output_protocol_mtp_all_arms":True,"matches_I2_reference":True,"hidden_state_direct_gate":"PASS separate diagnostic; timings excluded","no_agentops_success_claim":True,"arms":{},"metrics":[]}
state_summary=json.loads((args.state_run/"summary.json").read_text())
assert state_summary["committed_state_equal"] and state_summary["diagnostic_did_not_change_outputs"] and state_summary["benchmark_exclude"]
states=[json.loads((args.state_run/n/"committed-state.json").read_text())for n in ("01-H1","02-H2")]
assert states[0]==states[1] and len(states[0])==10
for item in states[0]:
 assert len(item["owners"])==4
 assert sum(int(o["gdn_slots"])for o in item["owners"])==48
 assert sum(int(o["qsa_slots"])for o in item["owners"])==16
for n in ("00-H0","01-H1","02-H2"):
 assert sig([json.loads(x)for x in (args.state_run/n/"requests.jsonl").read_text().splitlines()])==sig(old)
result["state_run_summary_sha256"]=hashlib.sha256((args.state_run/"summary.json").read_bytes()).hexdigest()
result["same_frozen_inputs_and_cpu_miss_work"]=True
for n,rs in rows.items():
 log=(R/n/"engine.log").read_text()
 slots=[int(x)for x in re.findall(r"expert cache (\d+) slots",log)]
 assert slots==[4271,4004,3992,3620],(n,slots)
 block=log.split("UD_REQUEST_START coding-C04\n")[1].split("UD_REQUEST_END coding-C04")[0]
 parsed={}
 for kind in ("STRATA_LOOP_VERIFY","STRATA_LOOP_CPU_VIEW","STRATA_LOOP_MTP"):
  lines=[x for x in block.splitlines()if x.startswith(kind+" ")]
  assert len(lines)==1,(kind,len(lines))
  parsed[kind]={k:v for k,v in re.findall(r"(\w+)=([^\s]+)",lines[0])}
 v=parsed["STRATA_LOOP_VERIFY"]
 windows=int(v["w1"])+int(v["wide"]);ms=float(v["w1_ms"])+float(v["wide_ms"])
 result["arms"][n]={"slots":slots,"coding_c04_windows":windows,"coding_c04_verify_ms_per_window":ms/windows,"counters":parsed}
 samples=[json.loads(x)for x in (R/n/"resources.jsonl").read_text().splitlines()]
 assert samples
 peaks={card:max(x["gpus"][card]["mem_info_vram_used"]for x in samples if card in x["gpus"])for card in samples[-1]["gpus"]}
 result["arms"][n]["sampled_peak_vram_bytes"]=peaks
 result["arms"][n]["input_sha256"]=hashlib.sha256((R/n/"inputs.jsonl").read_bytes()).hexdigest()
 v=parsed["STRATA_LOOP_CPU_VIEW"]
 assert {k:v[k]for k in ("distinct","iq4nl","q50","q20","staged_bytes")}=={"distinct":"26472","iq4nl":"15155","q50":"10934","q20":"383","staged_bytes":"0"}
assert len({v["input_sha256"]for v in result["arms"].values()})==1
for tag in [r["tag"]for r in rows[names[0]]if not r["tag"].startswith("warm")]:
 by={n:next(r for r in rs if r["tag"]==tag)for n,rs in rows.items()}
 item={"tag":tag,"output_tokens":len(by[names[0]]["tokens"]),"measurements":{}}
 for k in ("pp_ms","tg_ms","ttft_ms","wall_ms"):
  av=[by[n][k]for n in (names[0],names[3])];bv=[by[n][k]for n in (names[1],names[2])]
  aa=statistics.median(av);bb=statistics.median(bv)
  item["measurements"][k]={"control":av,"candidate":bv,"median_control":aa,"median_candidate":bb,"delta_percent":(bb/aa-1)*100 if aa else None}
 if item["output_tokens"] and item["measurements"]["tg_ms"]["median_control"]:
  k=item["measurements"]["tg_ms"];item["decode_tps_control"]=item["output_tokens"]*1000/k["median_control"];item["decode_tps_candidate"]=item["output_tokens"]*1000/k["median_candidate"]
 result["metrics"].append(item)
p=args.out;p.write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps({"parity":True,"I2_reference_parity":True,"metrics":[r for r in result["metrics"]if r["tag"]in("coding-C04","cache-live32","cache-restored32")],"verify_ms_per_window":{k:v["coding_c04_verify_ms_per_window"]for k,v in result["arms"].items()}},indent=2))
