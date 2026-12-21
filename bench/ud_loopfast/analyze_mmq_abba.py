#!/usr/bin/env python3
"""Numerical Q5 MMQ ABBA: repeats must match, quality stays a separate gate."""
import argparse,hashlib,json,statistics
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument("run",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
arms=[];references={};records={}
for d in sorted(a.run.glob("0?-Q*")):
    rows=[json.loads(s) for s in (d/"requests.jsonl").read_text().splitlines()]
    kind=d.name[-2:]
    state=[{k:x[k] for k in ("tag","n","tokens","finish","resume","accepted","offered","cap")} for x in rows]
    if kind in references:assert state==references[kind],d.name
    else:references[kind]=state
    for x in rows:
        if x["tag"]=="instruction-I01":assert json.loads(x["text"].removesuffix("<|im_end|>"))=={"id":"R-18","owner":"Юлия"}
        if x["tag"] in ("lookup-I06","cache-live32","cache-restored32"):
            assert json.loads(x["text"].removesuffix("<|im_end|>"))=={"route":"cedar-north","quota":1847}
        records.setdefault(x["tag"],{}).setdefault(kind,[]).append(x)
    peaks={}
    for line in (d/"resources.jsonl").read_text().splitlines():
        for gpu,x in json.loads(line).get("gpus",{}).items():peaks[gpu]=max(peaks.get(gpu,0),x.get("mem_info_vram_used",0))
    arms.append({"arm":d.name,"peak_vram_bytes":peaks,"requests_sha256":hashlib.sha256((d/"requests.jsonl").read_bytes()).hexdigest(),
                 "rows":[{**{k:v for k,v in x.items() if k not in ("tokens","text")},"output_tokens":len(x["tokens"])} for x in rows]})
summary={}
for tag,by in records.items():
    m={k:{f:statistics.mean(x[f] for x in rows) for f in ("pp_ms","tg_ms","ttft_ms","wall_ms")} for k,rows in by.items()}
    same=by["Q0"][0]["tokens"]==by["Q1"][0]["tokens"]
    summary[tag]={"means":m,"output_tokens_equal":same,
      "pp_latency_change_pct":100*(m["Q1"]["pp_ms"]/m["Q0"]["pp_ms"]-1),
      "wall_change_pct":100*(m["Q1"]["wall_ms"]/m["Q0"]["wall_ms"]-1),
      "pure_decode_speed_claim":False}
result={"run":str(a.run),"repeat_exact_per_arm":True,"cross_arm_class":"numerical","semantic_claim":"I01/I06 pass; C04 evaluated separately",
        "promotion":False,"summary":summary,"arms":arms}
a.out.write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps({k:v for k,v in summary.items() if k in ("coding-C04","lookup-I06","cache-live32","cache-restored32")},indent=2))
