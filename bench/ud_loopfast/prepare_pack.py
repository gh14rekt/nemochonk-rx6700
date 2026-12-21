#!/usr/bin/env python3
"""Prepare a separate UD native pack with hash-verified original BF16 HC.
All GGUF mappings are read-only; this is preparation, not quality qualification.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse,hashlib,json,os,shutil,sys,time
import numpy as np
p=argparse.ArgumentParser()
for n in ('tools','gguf','donor-root','output-hc-root','tokenizer-base-gguf','tokenizer-base-pack','out'):p.add_argument('--'+n,required=True)
a=p.parse_args();sys.path.insert(0,a.tools)
import iq_pack as pack
import gguf_reader as G
out=Path(a.out);tmp=out.with_name(out.name+'.partial')
if out.exists() or tmp.exists():raise SystemExit('Refuse existing output/partial; inspect it first')
tmp.mkdir(parents=True);src=Path(a.gguf).absolute();model=pack.Model(src)
before=pack.expert_layout(model,src)
if isinstance(before,str):raise RuntimeError(before)
lock_path=Path(a.donor_root)/'donor.lock.json';lock_bytes=lock_path.read_bytes()
assert hashlib.sha256(lock_bytes).hexdigest()=='e0810b431497708ebd539b6cc6b8b6cc475659581f8d3a36bbb8b45a9717f49e'
lock=json.loads(lock_bytes)
expected={f'blk.{i}.hc_{kind}_{role}.weight' for i in range(48) for kind in ('attn','ffn') for role in ('down','up')}
assert len(lock['hc'])==192 and {x['name'] for x in lock['hc']}==expected
provenance=[];started=time.monotonic()
for item in lock['hc']:
 name=item['name'];g,t,mm,f=model.where[name];d=item['donor']
 assert t.shape==item['shape'] and d['type']=='BF16'
 q=Path(a.donor_root)/'donors-verified'/(name+'.bin')
 assert q.is_file() and not q.is_symlink() and q.stat().st_size==d['nbytes']==t.elements*2
 digest=hashlib.sha256(q.read_bytes()).hexdigest();assert digest==d['payload_sha256']
 replacement=G.TensorInfo(name,t.shape,30,'BF16',0)
 model.where[name]=(SimpleNamespace(data_start=0),replacement,np.memmap(q,dtype=np.uint8,mode='r'),q)
 provenance.append({'name':name,'shape':t.shape,'ud_type':t.type_name,'donor_type':'BF16','bytes':d['nbytes'],'sha256':digest,'donor_revision':lock['revision'],'donor_source':d['source'],'donor_offset':d['offset']})
om_path=Path(a.output_hc_root)/'manifest.json';om_bytes=om_path.read_bytes()
assert hashlib.sha256(om_bytes).hexdigest()=='cb5b9337c12685020975da47b3bcd08a584f76fa2245382f81dbca904a6dc85f'
om=json.loads(om_bytes)
assert om['repository']=='Qwen/Qwen3.8-Flash-Next' and om['revision']=='812d96e10a0dd82b69d749e68693698cf6c36daa'
assert {x['gguf_name'] for x in om['tensors']}=={'output_hc_down.weight','output_hc_up.weight'}
for item in om['tensors']:
 name=item['gguf_name'];g,t,mm,f=model.where[name]
 assert list(t.shape)==item['gguf_shape'] and item['dtype']=='BF16'
 q=Path(a.output_hc_root)/item['file']
 assert q.is_file() and not q.is_symlink() and q.stat().st_size==item['bytes']==t.elements*2
 digest=hashlib.sha256(q.read_bytes()).hexdigest();assert digest==item['sha256']
 replacement=G.TensorInfo(name,t.shape,30,'BF16',0)
 model.where[name]=(SimpleNamespace(data_start=0),replacement,np.memmap(q,dtype=np.uint8,mode='r'),q)
 provenance.append({'name':name,'shape':t.shape,'ud_type':t.type_name,'donor_type':'BF16','bytes':item['bytes'],'sha256':digest,'donor_revision':om['revision'],'donor_source':om['source_shard'],'donor_offset':item['absolute_offset']})
assert pack.expert_layout(model,src)[1]==before[1]
ug=model.files[0];bg=G.GGUFFile(Path(a.tokenizer_base_gguf))
ut={k:v for k,v in ug.metadata.items() if k.startswith('tokenizer.') and k!='tokenizer.chat_template'}
bt={k:v for k,v in bg.metadata.items() if k.startswith('tokenizer.') and k!='tokenizer.chat_template'}
assert ut==bt,'Tokenizer vocabulary/merges/special ids differ'
shutil.copytree(Path(a.tokenizer_base_pack)/'tokenizer',tmp/'tokenizer')
(tmp/'tokenizer/chat_template.jinja').write_text(ug.metadata['tokenizer.chat_template'],encoding='utf-8')
rc=pack.index_standalone(src,tmp,model,compat_bf16=True);assert rc==0
_,rows=pack.read_index(tmp/'index.txt')
with (tmp/'dense.bin').open('rb') as f:
 for x in provenance:
  row=rows[x['name']];assert row[1:3]==['0','4'] and int(row[4])==x['bytes']
  f.seek(int(row[3]));assert hashlib.sha256(f.read(int(row[4]))).hexdigest()==x['sha256']
receipt={'kind':'UD-native-with-original-BF16-HC','source':str(src),'expert_manifest_sha256':hashlib.sha256(before[1].encode()).hexdigest(),'expert_payload_bytes':before[3],'hc_count':len(provenance),'hc_bytes':sum(x['bytes'] for x in provenance),'donor_lock_sha256':hashlib.sha256(lock_bytes).hexdigest(),'output_hc_manifest_sha256':hashlib.sha256(om_bytes).hexdigest(),'hc':provenance,'tokenizer_non_template_metadata_equal':True,'tokenizer_template':'UD-original','chat_template_sha256':hashlib.sha256(ug.metadata['tokenizer.chat_template'].encode()).hexdigest(),'elapsed_s':time.monotonic()-started}
(tmp/'original-hc-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
(tmp/'native_experts.txt').write_text(before[1])
manifest=[]
for q in sorted(tmp.rglob('*')):
 if q.is_file():
  with q.open('rb') as f:
   digest=hashlib.file_digest(f,'sha256').hexdigest();os.fsync(f.fileno())
  manifest.append(digest+'  '+str(q.relative_to(tmp)))
(tmp/'SHA256SUMS').write_text('\n'.join(manifest)+'\n')
with (tmp/'SHA256SUMS').open('rb') as f:os.fsync(f.fileno())
for d in (tmp/'tokenizer',tmp):
 fd=os.open(d,os.O_RDONLY|os.O_DIRECTORY);os.fsync(fd);os.close(fd)
tmp.rename(out)
fd=os.open(out.parent,os.O_RDONLY|os.O_DIRECTORY);os.fsync(fd);os.close(fd)
print(json.dumps({k:v for k,v in receipt.items() if k!='hc'},indent=2),flush=True)
