#!/usr/bin/env python3
"""Read six bounded dense ranges and verify them against the already downloaded UD GGUF."""
import argparse,array,hashlib,json,os,sys
from pathlib import Path
EXPECTED_PLAN_SHA256='a718b9fef8b882d1a458ddc2c0dde3d04582fef6a529c6aa0c5a71ac86aaf1c0'
if sys.flags.optimize:raise RuntimeError('assertion gates must remain enabled')

def sha(data):return hashlib.sha256(data).hexdigest()
def read_at(p,at,n):
    assert at>=0 and n>=0 and at+n<=p.stat().st_size
    with p.open('rb') as f:f.seek(at);v=f.read(n)
    assert len(v)==n
    return v
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--plan',type=Path,default=Path(__file__).with_name('bf16_fixture_plan.json'))
    p.add_argument('--pack-dense',type=Path,required=True)
    p.add_argument('--gguf-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--verify-whole-pack',action='store_true')
    a=p.parse_args();raw=a.plan.read_bytes();plan=json.loads(raw)
    assert sha(raw)==EXPECTED_PLAN_SHA256
    dense=a.pack_dense
    assert dense.is_file() and dense.stat().st_size==plan['pack_dense_size']
    if a.verify_whole_pack:
        with dense.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==plan['pack_dense_sha256']
    tmp=a.out.with_name(a.out.name+'.partial')
    assert not a.out.exists() and not tmp.exists(),'Refuse existing output; inspect it first'
    tmp.mkdir(parents=True);rows=[];verified_headers=set()
    for t in plan['tensors']:
        assert Path(t['file']).name==t['file'] and Path(t['gguf_file']).name==t['gguf_file']
        original=a.gguf_dir/t['gguf_file']
        assert original.is_file() and original.stat().st_size==t['gguf_size']
        if original not in verified_headers:
            assert sha(read_at(original,0,t['gguf_header_bytes']))==t['gguf_header_sha256']
            verified_headers.add(original)
        payload=read_at(dense,t['pack_src_offset'],t['pack_bytes'])
        source=read_at(original,t['gguf_offset'],t['gguf_bytes'])
        source_sha=sha(source)
        if t['source_payload_sha256']:assert source_sha==t['source_payload_sha256']
        if t['gguf_type']=='F32':
            u=array.array('I');u.frombytes(source)
            if sys.byteorder!='little':u.byteswap()
            assert not any(x&65535 for x in u),'Would round original F32 values'
            b=array.array('H',(x>>16 for x in u))
            if sys.byteorder!='little':b.byteswap()
            exact=b.tobytes()
        else:
            assert t['gguf_type']=='BF16';exact=source
        assert exact==payload,'Current pack differs from original UD values'
        assert sha(payload)==t['fixture_sha256']
        q=tmp/t['file']
        with q.open('xb') as f:f.write(payload);f.flush();os.fsync(f.fileno())
        rows.append({**t,'fixture_sha256':sha(payload),'original_payload_sha256_observed':source_sha,
                     'pack_equals_original_ud_values':True})
    manifest={'schema':1,'fixture_plan_sha256':sha(raw),'pack_dense':str(dense),
              'pack_dense_expected_sha256':plan['pack_dense_sha256'],
              'full_pack_sha256_checked_this_run':a.verify_whole_pack,
              'verification':'bounded original GGUF/pack byte equality, pinned headers, pinned F32 source payload hashes',
              'original_shards_full_sha256':'previous user/root verification, not repeated by this extractor',
              'tensor_count':len(rows),'fixture_bytes':sum(t['pack_bytes'] for t in rows),'tensors':rows}
    (tmp/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    tmp.rename(a.out)
    print(json.dumps({'out':str(a.out),'tensor_count':len(rows),'fixture_bytes':manifest['fixture_bytes'],
                      'manifest_sha256':sha((a.out/'manifest.json').read_bytes())},indent=2))
if __name__=='__main__':main()
