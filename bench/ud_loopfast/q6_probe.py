#!/usr/bin/env python3
"""Verify frozen fixtures, execute one device probe, retain raw samples and ELF/input pins."""
import argparse,json,math,os,statistics,struct,subprocess,time
from pathlib import Path
from q6_fixture import verify,file_sha
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--binary",type=Path,required=True);ap.add_argument("--fixture",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True);ap.add_argument("--device",type=int,default=0)
    ap.add_argument("--rounds",type=int,default=3);ap.add_argument("--cycles",type=int,default=32)
    ap.add_argument("--timeout",type=int,default=300)
    group=ap.add_mutually_exclusive_group();group.add_argument("--row-arms",action="store_true");group.add_argument("--signed-arms",action="store_true")
    ap.add_argument("--runtime-dense",type=int,choices=(0,1),default=0)
    ap.add_argument("--captured-q8-dir",type=Path);a=ap.parse_args()
    binary=a.binary.resolve(strict=True);fixture=a.fixture.resolve(strict=True);out=a.out.resolve()
    if out==fixture or fixture in out.parents:raise ValueError("write results outside frozen fixture")
    if a.timeout<1 or a.timeout>1800:raise ValueError("bounded timeout required")
    m=verify(fixture);env=os.environ.copy()
    for key in ("HIP_LAUNCH_BLOCKING","CUDA_LAUNCH_BLOCKING","AMD_SERIALIZE_KERNEL","AMD_SERIALIZE_COPY"):
        if env.get(key) not in (None,"","0"):
            raise RuntimeError("performance probe requires serialization disabled: "+key)
    performance_env={key:env.get(key) for key in (
        "HIP_LAUNCH_BLOCKING","CUDA_LAUNCH_BLOCKING","AMD_SERIALIZE_KERNEL","AMD_SERIALIZE_COPY",
        "HSA_CU_MASK","ROC_GLOBAL_CU_MASK","ROCR_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES","GPU_DEVICE_ORDINAL","HSA_ENABLE_SDMA","HSA_XNACK")}

    for key in ("ROCP_TOOL_ATTACH","ROCP_TOOL_LIBRARIES","ROCPROFILER_LIBRARY"):
        if env.get(key) not in (None,"","0"):raise RuntimeError("run without profiling: "+key)
    knobs={"STRATA_MMVQ_WAVE":"1","STRATA_MMVQ_WAVE_LDS":"0","STRATA_Q6_PACKED":"0",
           "STRATA_INKLING_Q6_K_COLS":"0","STRATA_GFX906_Q6_DENSE":str(a.runtime_dense)}
    env.update(knobs)
    command=[str(binary),"--fixture",str(fixture),"--device",str(a.device),
             "--rounds",str(a.rounds),"--cycles",str(a.cycles)]
    if a.row_arms:command.append("--row-arms")
    if a.signed_arms:command.append("--signed-arms")
    captured={}
    if a.captured_q8_dir:
        directory=a.captured_q8_dir.resolve(strict=True)
        for k in (2560,6144):
            p=directory/f"q8-k{k}-w2.bin";data=p.read_bytes()
            if len(data)!=2*(k//32)*36:raise ValueError("captured Q8 length")
            for off in range(0,len(data),36):
                d,s=struct.unpack_from("<ee",data,off)
                if not math.isfinite(d) or not math.isfinite(s) or d<0:raise ValueError("captured Q8 scales")
            captured[p.name]={"bytes":len(data),"sha256":file_sha(p)}
        command+=["--captured-q8-dir",str(directory)]
    out.mkdir(parents=True,exist_ok=False)
    receipt={"schema":"ud-q6-presigned-probe-run-v1","signed_arms":a.signed_arms,"command":command,"binary_sha256":file_sha(binary),
      "fixture_manifest_sha256":file_sha(fixture/"manifest.json"),"payload_bytes":m["payload_bytes"],
      "controlled_env":knobs,"performance_env":performance_env,"captured_q8":captured,"gpu_test_attempted":True,
      "input_default":"deterministic synthetic FP32 quantized once with native Q8_1, shared unchanged between arms",
      "not_full_model_qualification":True}
    started=time.monotonic();failure=None
    with (out/"raw.jsonl").open("w") as stdout,(out/"stderr.log").open("w") as stderr:
        try:code=subprocess.run(command,env=env,stdout=stdout,stderr=stderr,timeout=a.timeout,check=False).returncode
        except subprocess.TimeoutExpired:code=124;failure="probe_timeout"
    receipt["elapsed_s"]=time.monotonic()-started;receipt["exit_code"]=code
    try:
        rows=[json.loads(s) for s in (out/"raw.jsonl").read_text().splitlines() if s]
        complete=[r for r in rows if r.get("kind")=="complete"]
        samples=[r for r in rows if r.get("kind")=="sample"]
        if any(not math.isfinite(r[k]) or r[k]<=0 for r in samples
               for k in ("gpu_elapsed_ms","host_wall_ms","gpu_us_per_call","wall_us_per_call")):
            raise ValueError("invalid timing sample")
        expected=6*2*a.rounds*2*(4 if (a.row_arms or a.signed_arms) else 2)*2
        if code or len(complete)!=1 or rows[-1]!=complete[0] or not complete[0].get("strict_parity") or len(samples)!=expected:
            raise ValueError("missing complete parity gate, nonzero process exit or incomplete samples")
        grouped={}
        for r in samples:
            key=(r["case"],r["width"],r["mode"],r["arm"]);grouped.setdefault(key,[]).append(r)
        arms=("traits_r1","x_r2","signed_r1","signed_r2") if a.signed_arms else (("traits_r1","x_r1","x_r2","x_r4") if a.row_arms else ("traits_r1","x_r1"))
        starts=[r for r in rows if r.get("kind")=="start"]
        if len(starts)!=1 or starts[0].get("signed_arms")!=a.signed_arms:
            raise ValueError("probe variant/start mismatch")
        expected_keys={(c["tag"],w,mode,arm) for c in m["cases"] for w in (1,2)
                       for mode in ("graph","stream") for arm in arms}
        if set(grouped)!=expected_keys or any(len(v)!=2*a.rounds for v in grouped.values()):
            raise ValueError("sample coverage or per-arm count mismatch")
        if complete[0].get("parity_cases")!=6*2*3*4*3*len(arms):
            raise ValueError("parity coverage mismatch")
        dispatch=[r for r in rows if r.get("kind")=="dispatch"]
        if len(dispatch)!=12 or {(r["case"],r["width"]) for r in dispatch}!={(c["tag"],w)for c in m["cases"]for w in (1,2)} or any(r["selected_dense"]!=(bool(a.runtime_dense) and r["width"]==2) for r in dispatch):
            raise ValueError("runtime dispatch selection mismatch")
        rotations=[r for r in rows if r.get("kind")=="rotation"]
        if len(rotations)!=6 or {r["case"]for r in rotations}!={c["tag"]for c in m["cases"]}:
            raise ValueError("rotation coverage mismatch")
        if complete[0].get("graph_slot_checks")!=sum(r["physical_copies"]for r in rotations)*2*2*len(arms):
            raise ValueError("graph parity coverage mismatch")
        summaries=[]
        for (case,width,mode,arm),values in sorted(grouped.items()):
            base=grouped[case,width,mode,"traits_r1"]
            gpu=statistics.median(r["gpu_us_per_call"] for r in values)
            wall=statistics.median(r["wall_us_per_call"] for r in values)
            summaries.append({"case":case,"width":width,"mode":mode,"arm":arm,"samples":len(values),
               "median_gpu_us":gpu,"median_wall_us":wall,
               "gpu_ratio_vs_traits_r1":gpu/statistics.median(r["gpu_us_per_call"] for r in base),
               "wall_ratio_vs_traits_r1":wall/statistics.median(r["wall_us_per_call"] for r in base)})
        receipt["gate"]="PASS";receipt["parity"]=complete[0]
        (out/"summary.json").write_text(json.dumps(summaries,indent=2)+"\n")
    except Exception as e:
        receipt["gate"]="FAIL";receipt["failure"]=failure or str(e);code=code or 1
    receipt["raw_sha256"]=file_sha(out/"raw.jsonl")
    (out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt,indent=2))
    raise SystemExit(0 if receipt["gate"]=="PASS" else 1)
if __name__=="__main__":main()

