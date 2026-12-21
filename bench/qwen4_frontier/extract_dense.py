#!/usr/bin/env python3
"""Read exact runtime dense fixtures: packed BF16 plus native Q8_0 bytes.

No tensor conversion, GPU operation, model mutation, or whole-model hash.
The probe performs the current Q8_0 -> FP16 conversion separately from timing.
"""
import argparse, hashlib, json, pathlib, sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
import gguf_reader as G
p = argparse.ArgumentParser()
p.add_argument('pack', type=pathlib.Path)
p.add_argument('gguf', type=pathlib.Path)
p.add_argument('out', type=pathlib.Path)
p.add_argument('--layers', default='0,3')
a = p.parse_args()
layers = {int(x) for x in a.layers.split(',')}
bf16 = {'ssm_alpha.weight', 'ssm_beta.weight', 'indexer.k_proj.weight',
        'indexer.q_proj.weight', 'ffn_gate_inp.weight'}
native = {'attn_qkv.weight', 'attn_gate.weight', 'ssm_out.weight',
          'attn_q.weight', 'attn_k.weight', 'attn_v.weight', 'attn_output.weight'}
gg = G.GGUFFile(a.gguf)
tensors = {t.name: t for t in gg.tensors}
index = (a.pack / 'index.txt').read_bytes()
pending = []
for line in index.decode('utf-8-sig').splitlines():
    f = line.split()
    if not f or f[0].startswith('#') or not f[0].startswith('blk.'):
        continue
    name = f[0]
    if int(name.split('.')[1]) not in layers:
        continue
    suffix = name.split('.', 2)[2]
    if suffix not in bf16 | native:
        continue
    k, n = int(f[7]), int(f[8])
    if suffix in bf16:
        fid, kind, offset, nbytes = map(int, f[1:5])
        if fid != 0 or kind != 4 or nbytes != 2 * n * k:
            raise SystemExit('not the admitted packed BF16 runtime tensor: ' + name)
        source, dtype = a.pack / 'dense.bin', 'bf16'
    else:
        tensor = tensors[name]
        if tensor.type_id != 8 or tensor.shape != [k, n] or k % 32:
            raise SystemExit('not the admitted native Q8_0 tensor: ' + name)
        source, dtype = a.gguf, 'q8_0'
        offset, nbytes = gg.data_start + tensor.offset, tensor.expected_bytes()
    if nbytes is None or offset < 0 or offset + nbytes > source.stat().st_size:
        raise SystemExit('fixture outside source extent: ' + name)
    pending.append((name, k, n, source, dtype, offset, nbytes))
if not pending:
    raise SystemExit('no selected runtime dense tensors')
a.out.mkdir(parents=True, exist_ok=False)
records = []
for name, k, n, source, dtype, offset, nbytes in pending:
    with source.open('rb') as src:
        src.seek(offset)
        data = src.read(nbytes)
    if len(data) != nbytes:
        raise SystemExit('short fixture read: ' + name)
    target = a.out / (name + '.' + dtype)
    with target.open('xb') as out:
        out.write(data)
    records.append(dict(name=name, file=target.name, dtype=dtype, n=n, k=k,
                        bytes=nbytes, sha256=hashlib.sha256(data).hexdigest(),
                        source=str(source), source_offset=offset))
manifest = dict(pack=str(a.pack), gguf=str(a.gguf),
                pack_index_sha256=hashlib.sha256(index).hexdigest(),
                tensors=records)
(a.out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print(json.dumps(dict(tensors=len(records), bytes=sum(r['bytes'] for r in records),
                      manifest=str(a.out / 'manifest.json'))))
