#!/usr/bin/env python3
"""Extract exact runtime BF16 HC fixtures from an admitted native pack, no model changes."""
import argparse, array, hashlib, json, pathlib, sys
p=argparse.ArgumentParser();p.add_argument('pack',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);p.add_argument('--layers',default='0,3,20,39');a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=True);layers={int(x) for x in a.layers.split(',')};records=[]
for line in (a.pack/'index.txt').read_text(encoding='utf-8-sig').splitlines():
    if not line or line.startswith('#'):continue
    f=line.split();name=f[0]
    if not name.startswith('blk.') or int(name.split('.')[1]) not in layers:continue
    if not any(name.endswith('hc_'+half+'_'+role+'.weight') for half in ('attn','ffn') for role in ('down','up','inject')):continue
    fid,kind,offset,nbytes=int(f[1]),int(f[2]),int(f[3]),int(f[4]);k,n=int(f[7]),int(f[8]);assert fid in (0,3),(name,fid)
    with (a.pack/('dense.bin' if fid==0 else 'extra.bin')).open('rb') as fi:fi.seek(offset);data=fi.read(nbytes)
    assert len(data)==nbytes
    if kind==1:
        v=array.array('I');v.frombytes(data)
        if sys.byteorder!='little':v.byteswap()
        assert all((x&65535)==0 for x in v)
        out=array.array('H',(x>>16 for x in v))
        if sys.byteorder!='little':out.byteswap()
        data=out.tobytes()
    else:assert kind==4,(name,kind)
    assert len(data)==n*k*2
    target=a.out/(name+'.bf16');target.write_bytes(data);records.append(dict(name=name,file=target.name,n=n,k=k,bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),source_file='dense.bin' if fid==0 else 'extra.bin',source_offset=offset,source_kind=kind))
assert records,'no admitted HC tensors'
(a.out/'manifest.json').write_text(json.dumps(dict(pack=str(a.pack),tensors=records),indent=2)+'\n')
print(json.dumps(dict(tensors=len(records),bytes=sum(r['bytes'] for r in records),manifest=str(a.out/'manifest.json'))))
