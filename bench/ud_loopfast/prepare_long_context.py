#!/usr/bin/env python3
"""Freeze long-context retrieval fixtures from existing tok26 I06/I08 before inference."""
import argparse,hashlib,json,math,random,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument("--tools",type=Path,required=True);p.add_argument("--tokenizer",type=Path,required=True)
p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
assert not a.out.exists(),"never overwrite a frozen fixture"
assert hashlib.sha256(a.source.read_bytes()).hexdigest()=="4e1d0410f31dafe322131f573bc4b1f82752dec25b06abe5602532ed050bec72"
sys.path.insert(0,str(a.tools))
from strata_tokenizer import Tokenizer
tok=Tokenizer.from_dir(a.tokenizer);original={x["id"]:x["ids"] for x in json.loads(a.source.read_bytes())}
def encode(s):return tok.encode(s,parse_special=True)
def split(text):
    prefix,rest=text.split("<records>\n",1)
    raw,rest=rest.split("\n</records>",1)
    _,suffix=rest.split("</irrelevant-padding>",1)
    return prefix, [json.loads(s) for s in raw.splitlines()], suffix
def render(prefix,records,suffix,count):
    return prefix+"<records>\n"+"\n".join(json.dumps(x,separators=(",",":"),ensure_ascii=False) for x in records)+"\n</records>\n<irrelevant-padding>\n"+(" ignored"*count)+"\n</irrelevant-padding>"+suffix
def exact(prefix,records,suffix,target):
    count=128
    for _ in range(8):
        text=render(prefix,records,suffix,count);ids=encode(text);delta=target-len(ids)
        if delta==0:
            assert encode(tok.decode(ids))==ids
            return ids,text,count
        count+=delta
        assert 0<=count<=target,(target,count,len(ids))
    raise RuntimeError("could not pad to exact length")
def interleave(records,extra):
    out=[];offset=0
    for i,x in enumerate(records):
        out.append(x);end=(i+1)*len(extra)//len(records)
        out.extend(extra[offset:end]);offset=end
    assert offset==len(extra)
    return out
result=[];metadata={"source_sha256":hashlib.sha256(a.source.read_bytes()).hexdigest(),
 "purpose":"semantic retrieval and context/cache stability; not AgentOps or a quality score for coding",
 "tokenizer_files":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(a.tokenizer.iterdir()) if p.is_file()},
 "cases":{}}
for name in ("C04","I01","I06"):
    result.append({"id":name,"ids":original[name]})
text=tok.decode(original["I06"]);prefix,records,suffix=split(text)
hits=[x for x in records if x["id"]=="REQ-0427"];assert len(hits)==1
expected={k:hits[0][k] for k in ("route","quota")}
ids,text,padding=exact(prefix,records,suffix,10240)
result.append({"id":"lookup-10240","ids":ids})
metadata["cases"]["lookup-10240"]={"n":10240,"expected":expected,"text_sha256":hashlib.sha256(text.encode()).hexdigest(),"records":len(records),"padding_words":padding}
base_text=tok.decode(original["I08"]);prefix,base_records,suffix=split(base_text)
hits=[x for x in base_records if x["id"]=="REL-7319"];assert len(hits)==3
best=max(hits,key=lambda x:x["revision"]);expected={k:best[k] for k in ("revision","route","quota")}
assert expected=={"revision":5,"route":"violet-delta","quota":7391}
for target in (65536,131072,262144):
    if target==65536:
        ids=original["I08"];text=base_text;records=base_records;padding=None
    else:
        rng=random.Random(20261203+target)
        n_extra=max(0,(target-65536)//52)
        all_extra=[{"id":f"EXT-{i:06d}-{rng.randrange(65536):04x}","revision":rng.randrange(1,10),
          "route":rng.choice(("cedar-east","pearl-west","granite-north","cobalt-south")),
          "quota":rng.randrange(1,10000),"note":f"additional archive batch={rng.randrange(2**32):08x}"}
          for i in range(n_extra)]
        while True:
            records=interleave(base_records,all_extra[:n_extra])
            n=len(encode(render(prefix,records,suffix,0)))
            if n<=target-64:break
            n_extra-=max(1,math.ceil((n-target+128)/48))
            assert n_extra>=0
        ids,text,padding=exact(prefix,records,suffix,target)
    assert len(ids)==target
    targets=[{"record_index":i,"revision":x["revision"],"route":x["route"],"quota":x["quota"]} for i,x in enumerate(records) if x["id"]=="REL-7319"]
    assert len(targets)==3 and max(targets,key=lambda x:x["revision"])["quota"]==7391
    name=f"revision-{target}";result.append({"id":name,"ids":ids})
    metadata["cases"][name]={"n":target,"expected":expected,"text_sha256":hashlib.sha256(text.encode()).hexdigest(),
       "records":len(records),"target_positions":targets,"padding_words":padding,"all_original_records_preserved":True}
a.out.mkdir(parents=True)
raw=json.dumps(result,separators=(",",":")).encode()+b"\n";(a.out/"prompts.json").write_bytes(raw)
metadata["prompts_sha256"]=hashlib.sha256(raw).hexdigest();metadata["generator_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(a.out/"manifest.json").write_text(json.dumps(metadata,indent=2)+"\n")
print(json.dumps(metadata,indent=2))
