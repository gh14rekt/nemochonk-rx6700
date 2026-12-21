#!/usr/bin/env python3
"""Strict same-checkpoint W0/W1/W1/W0 analysis for the existing wide dequant path."""
import argparse,hashlib,json,statistics
from pathlib import Path

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

p=argparse.ArgumentParser()
p.add_argument("run",type=Path)
p.add_argument("--out",type=Path,required=True)
a=p.parse_args()
expected=["00-W0","01-W1","02-W1","03-W0"]
assert sorted(x.name for x in a.run.glob("0?-W*") if x.is_dir())==expected
component=json.loads((a.run/"micro/summary.json").read_text())
assert component["component_exact_cases"]==360 and component["viable_for_model_discriminator"]
reference=None;records={};inputs={}
for name in expected:
    path=a.run/name/"requests.jsonl"
    rows=[json.loads(s) for s in path.read_text().splitlines()]
    assert rows and len({x["tag"] for x in rows})==len(rows)
    protocol=json.loads((path.parent/"protocol-pass.json").read_text())
    assert protocol["pass"] and not protocol["diagnostic"],name
    state=[{k:x[k] for k in ("tag","n","tokens","finish","resume","accepted","offered","cap")} for x in rows]
    if reference is None:reference=state
    assert state==reference,name
    for x in rows:
        # The original pinned wire asserts read_n before writing this record,
        # but its historical JSONL schema does not persist that field.
        if "read_n" in x:assert x["read_n"]==x["n"]-x["resume"],(name,x["tag"])
    records[name]={x["tag"]:x for x in rows}
    inputs[name]=digest(path)
timings={}
for tag in records[expected[0]]:
    result={"output_tokens":len(records[expected[0]][tag]["tokens"])}
    for metric in ("pp_ms","tg_ms","ttft_ms","wall_ms"):
        values={arm:[records[n][tag][metric] for n in expected if n.endswith(arm)] for arm in ("W0","W1")}
        means={arm:statistics.mean(v) for arm,v in values.items()}
        result[metric]={"individual":values,"mean":means,
            "candidate_delta_pct":100*(means["W1"]/means["W0"]-1) if means["W0"] else None}
    timings[tag]=result
output=dict(sequence=expected,exact_output_and_protocol=True,semantic_success_claim=False,
            promotion=False,inputs_sha256=inputs,component=component,timings=timings)
a.out.write_text(json.dumps(output,indent=2)+"\n")
print(json.dumps({k:v for k,v in timings.items() if k in ("coding-C04","lookup-I06","cache-live32","cache-restored32")},indent=2))
