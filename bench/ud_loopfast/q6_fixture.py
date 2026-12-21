#!/usr/bin/env python3
"""Bounded read-only extraction of actual UD Q6 tensors. No weight conversion."""
import argparse, hashlib, json, os
from pathlib import Path
INVENTORY_SHA="4f5f872d5a39a82d9340581f3a8a6c78ab9bb0fbbd40c72a506ef441200128ae"
def sha(data): return hashlib.sha256(data).hexdigest()
def file_sha(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def planned():
    p=Path(__file__).resolve().with_name("q6_fixture_plan.json")
    raw=p.read_bytes()
    if sha(raw)!="f34da4403c5e427c4f13b79af6770d50d9097b11fcd5a7be139404837be22513": raise ValueError("fixture plan pin mismatch")
    return json.loads(raw)
def verify(root):
    root=root.resolve(strict=True);m=json.loads((root/"manifest.json").read_text())
    if m["schema"]!="ud-q6-dense-fixture-v1" or m["inventory_sha256"]!=INVENTORY_SHA:
        raise ValueError("fixture schema/inventory pin mismatch")
    plan=planned()
    if len(m["cases"])!=len(plan["cases"]) or m["payload_bytes"]!=plan["payload_bytes"]:
        raise ValueError("fixture count/length differs from frozen plan")
    for actual,wanted in zip(m["cases"],plan["cases"]):
        if any(actual.get(k)!=wanted[k] for k in ("tag","K","N","type")) or len(actual["members"])!=len(wanted["members"]):
            raise ValueError("fixture case differs from frozen plan")
        for got,ref in zip(actual["members"],wanted["members"]):
            if any(got.get(k)!=v for k,v in ref.items()):
                raise ValueError("fixture source range differs from frozen plan")
    if file_sha(root/"manifest.tsv")!=m["tsv_sha256"]: raise ValueError("TSV hash mismatch")
    expected=[]
    for c in m["cases"]:
        for r in c["members"]:
            if Path(r["file"]).name!=r["file"]: raise ValueError("payload must be basename")
            p=root/r["file"]
            if p.stat().st_size!=r["bytes"] or file_sha(p)!=r["sha256"]: raise ValueError("payload hash/length mismatch")
            expected.append(f'{c["tag"]}\t{c["K"]}\t{c["N"]}\t{r["set"]}\t{r["file"]}\t{r["sha256"]}\t{r["bytes"]}')
    actual=[s for s in (root/"manifest.tsv").read_text().splitlines() if s and not s.startswith("#")]
    if actual!=expected: raise ValueError("TSV differs from manifest")
    return m
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--weights",type=Path);ap.add_argument("--out",type=Path)
    ap.add_argument("--plan",action="store_true");ap.add_argument("--verify",type=Path);a=ap.parse_args()
    if a.verify:
        m=verify(a.verify);print(json.dumps({"verified":str(a.verify),"payload_bytes":m["payload_bytes"],
               "manifest_sha256":file_sha(a.verify/"manifest.json")}));return
    m=planned()
    if a.plan: print(json.dumps(m,indent=2));return
    if not a.weights or not a.out: ap.error("--weights and --out required")
    source=a.weights.resolve(strict=True);out=a.out.resolve()
    if source==out or source in out.parents: raise ValueError("write fixtures outside original weights directory")
    if out.exists(): raise FileExistsError(out)
    checked=set()
    for c in m["cases"]:
        for r in c["members"]:
            if r["source"] in checked: continue
            p=source/r["source"]
            if p.stat().st_size!=r["source_size"]: raise ValueError("source size mismatch")
            with p.open("rb") as f: h=f.read(r["source_header_bytes"])
            if sha(h)!=r["source_header_sha256"]: raise ValueError("source header mismatch")
            checked.add(r["source"])
    out.mkdir(parents=True);lines=["# ud-q6-dense-fixture-v1 tag K N set payload sha256 bytes"]
    for c in m["cases"]:
        for r in c["members"]:
            dst=out/r["file"];part=dst.with_suffix(".partial");total=0;digest=hashlib.sha256()
            with (source/r["source"]).open("rb") as f,part.open("xb") as g:
                f.seek(r["offset"])
                while total<r["bytes"]:
                    chunk=f.read(min(4<<20,r["bytes"]-total))
                    if not chunk: raise EOFError("short tensor payload")
                    g.write(chunk);digest.update(chunk);total+=len(chunk)
                g.flush();os.fsync(g.fileno())
            actual=digest.hexdigest()
            if actual!=r["sha256"]:
                part.unlink()
                raise ValueError("original Q6 payload pin mismatch: "+r["tensor"])
            part.rename(dst)
            lines.append(f'{c["tag"]}\t{c["K"]}\t{c["N"]}\t{r["set"]}\t{r["file"]}\t{r["sha256"]}\t{r["bytes"]}')
    tsv="\n".join(lines)+"\n";(out/"manifest.tsv").write_text(tsv)
    m.update(tsv_sha256=sha(tsv.encode()),source_root=str(source),extractor_sha256=file_sha(Path(__file__)))
    (out/"manifest.json").write_text(json.dumps(m,indent=2)+"\n")
    verify(out);print(json.dumps({"fixture":str(out),"payload_bytes":m["payload_bytes"],
                                "manifest_sha256":file_sha(out/"manifest.json")}))
if __name__=="__main__":main()

