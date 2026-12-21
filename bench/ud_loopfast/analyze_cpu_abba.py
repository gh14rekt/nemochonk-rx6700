#!/usr/bin/env python3
"""Summarize a frozen CPU-role-view ABBA run; never infer semantic success."""
import argparse,hashlib,json,re,statistics
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("run",type=Path);p.add_argument("--out",type=Path,required=True)
a=p.parse_args();records={};state=None;arms=[]
assert sorted(d.name for d in a.run.glob("0?-C*") if d.is_dir())==["00-C0","01-C1","02-C1","03-C0"],"complete ABBA required"
for d in sorted(a.run.glob("0?-C*")):
    rows=[json.loads(s) for s in (d/"requests.jsonl").read_text().splitlines()]
    assert rows and len({x["tag"] for x in rows})==len(rows),d.name
    exact=[{k:x[k] for k in ("tag","n","tokens","finish","resume","accepted","offered","cap")} for x in rows]
    if state is None:state=exact
    assert exact==state,d.name
    log=(d/"engine.log").read_text()
    counters={}
    for chunk in log.split("UD_REQUEST_START ")[1:]:
        tag=chunk.splitlines()[0]
        cpu=re.findall(r"STRATA_LOOP_CPU_VIEW ([^\n]+)",chunk)
        if cpu:counters[tag]=dict(re.findall(r"([A-Za-z0-9_]+)=([0-9.]+)",cpu[-1]))
    peaks={}
    for line in (d/"resources.jsonl").read_text().splitlines():
        for gpu,x in json.loads(line).get("gpus",{}).items():
            peaks[gpu]=max(peaks.get(gpu,0),x.get("mem_info_vram_used",0))
    compact=[]
    for x in rows:
        y={k:v for k,v in x.items() if k not in ("tokens","text")}
        y.update(output_tokens=len(x["tokens"]),tokens_sha256=hashlib.sha256(json.dumps(x["tokens"]).encode()).hexdigest(),
          measured_tps=len(x["tokens"])*1000/x["tg_ms"] if x["tg_ms"] else None,
          cpu=counters.get(x["tag"],{}))
        compact.append(y);records.setdefault(x["tag"],{}).setdefault(d.name[-2:],[]).append(y)
    arms.append(dict(name=d.name,peak_vram_bytes=peaks,rows=compact))
aggregate={}
for tag,values in records.items():
    if set(values)!={"C0","C1"}:continue
    m={arm:{k:statistics.mean(x[k] for x in xs) for k in ("pp_ms","tg_ms","ttft_ms","wall_ms")} for arm,xs in values.items()}
    aggregate[tag]={"means":m,"tg_latency_change_pct":100*(m["C1"]["tg_ms"]/m["C0"]["tg_ms"]-1),
       "wall_change_pct":100*(m["C1"]["wall_ms"]/m["C0"]["wall_ms"]-1),
       "throughput_ratio":m["C0"]["tg_ms"]/m["C1"]["tg_ms"]}
result=dict(run=str(a.run),sequence=[x["name"] for x in arms],exact_output_and_protocol=True,
 semantic_success_claim=False,promotion=False,aggregate=aggregate,arms=arms)
a.out.write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps({k:v for k,v in aggregate.items() if k in ("coding-C04","lookup-I06","cache-live32","cache-restored32")},indent=2))
