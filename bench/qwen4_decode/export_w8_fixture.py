#!/usr/bin/env python3
"""Read bounded actual routed expert slices for the isolated W8A8 discriminator.

This exporter does not convert weights, run a model or hash the full model.
The caller supplies the existing target identity and exact capture digests.
Each range read is independently hashed; the device owner checks the model
identity separately. Raw fixtures and their manifest must stay private.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from gguf_reader import GGUFFile
from capture import read_capture

HEADER = struct.Struct('<8s8Q')
MAGIC = b'Q4W8PK01'
MAX_RAW_BYTES = 100 << 20


def sha(data):
    return hashlib.sha256(data).hexdigest()


def export(model, frames, expected, target_sha256, out):
    model, out = Path(model), Path(out)
    if len(frames) != len(expected) or not 1 <= len(frames) <= 12:
        raise ValueError('Require 1..12 paired capture paths and SHA-256 values')
    if len(target_sha256) != 64 or any(c not in '0123456789abcdef' for c in target_sha256):
        raise ValueError('Target SHA-256 must come from the retained owner binding')
    if out.exists():
        raise ValueError('Output must be new')
    parsed = [read_capture(p) for p in frames]
    for frame, digest in zip(parsed, expected):
        if frame['sha256'] != digest:
            raise ValueError('Capture identity differs')
    if len({c['meta']['layer'] for c in parsed}) != len(parsed):
        raise ValueError('This bounded packet takes one actual frame per layer')
    before = model.stat()
    gg = GGUFFile(model)
    tensors = {t.name: t for t in gg.tensors}
    if len(tensors) != len(gg.tensors):
        raise ValueError('Duplicate tensor name')
    planned, total = [], 0
    all_layer_bytes = []
    for layer in range(40):
        original = 0
        for role in ('gate', 'up', 'down'):
            t = tensors[f'blk.{layer}.ffn_{role}_exps.weight']
            shape = [512, 2048, 256] if role == 'down' else [2048, 512, 256]
            if t.shape != shape or t.expected_bytes() is None:
                raise ValueError('Native expert shape/format differs')
            original += t.expected_bytes()
        all_layer_bytes.append(original)
    for frame in parsed:
        layer = frame['meta']['layer']
        ids = sorted(set(frame['arrays']['ids']))
        roles = [tensors[f'blk.{layer}.ffn_{role}_exps.weight'] for role in ('gate', 'up', 'down')]
        if roles[0].type_id != roles[1].type_id or roles[0].type_id not in (12, 13, 23) or roles[2].type_id not in (13, 14):
            raise ValueError('Discriminator admits only the pinned Q4_K/Q5_K/IQ4_XS to Q5_K/Q6_K pairs')
        extents = [t.expected_bytes() // 256 for t in roles]
        per_expert = sum(extents)
        for t in roles:
            if gg.data_start + t.offset + t.expected_bytes() > before.st_size:
                raise ValueError('Tensor extent outside model')
        total += len(ids) * per_expert
        planned.append((frame, ids, roles, extents, per_expert))
    if total > MAX_RAW_BYTES:
        raise ValueError(f'Raw slices exceed bound: {total} > {MAX_RAW_BYTES}')
    out.mkdir(mode=0o700)
    records = []
    with model.open('rb', buffering=0) as source:
        for frame, ids, roles, extents, per_expert in planned:
            layer = frame['meta']['layer']
            name = f'layer{layer}-original.bin'
            header = HEADER.pack(MAGIC, 1, layer, roles[0].type_id, roles[2].type_id,
                                 2048, 512, len(ids), per_expert)
            raw, spans = bytearray(header + struct.pack(f'<{len(ids)}i', *ids)), []
            for expert in ids:
                for t, size in zip(roles, extents):
                    offset = gg.data_start + t.offset + expert * size
                    source.seek(offset)
                    data = source.read(size)
                    if len(data) != size:
                        raise ValueError('Short native expert range')
                    raw.extend(data)
                    spans.append(dict(tensor=t.name, expert=expert, offset=offset, bytes=size, sha256=sha(data)))
            (out / name).write_bytes(raw)
            capture_name = f'layer{layer}-capture.bin'
            capture_bytes = Path(frame['path']).read_bytes()
            if sha(capture_bytes) != frame['sha256']:
                raise ValueError('Capture changed during export')
            (out / capture_name).write_bytes(capture_bytes)
            records.append(dict(layer=layer, T=frame['meta']['T'], routes=len(frame['arrays']['ids']),
                                distinct_experts=len(ids), original_type_pair=[roles[0].type_id, roles[2].type_id],
                                bank=name, bank_sha256=sha(raw), capture=capture_name,
                                capture_sha256=sha(capture_bytes), ranges=spans,
                                original_raw_bytes=len(ids)*per_expert,
                                q8_raw_bytes=len(ids)*3*2048*512//32*34))
    after = model.stat()
    witness = lambda s: [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns]
    if witness(before) != witness(after):
        raise ValueError('Model identity changed while reading bounded slices')
    owner_bytes = [sum(all_layer_bytes[i:i+10]) for i in range(0,40,10)]
    q8_owner_bytes = 10*256*3*2048*512//32*34
    receipt = dict(schema='qwen4.moe-w8a8.fixture.v1', status='BOUNDED_NATIVE_SLICES_EXPORTED',
                   target_sha256=target_sha256, full_target_hash_recomputed=False,
                   model_stat=witness(after), model_path=str(model), raw_read_bytes=total,
                   original_owner_expert_bytes=owner_bytes, q8_owner_expert_bytes=[q8_owner_bytes]*4,
                   replacement_delta_bytes=[q8_owner_bytes-v for v in owner_bytes],
                   original_bank_retained_in_future_runtime=False, capacity_qualified=False,
                   frames=records, exporter_sha256=sha(Path(__file__).read_bytes()))
    (out / 'manifest.private.json').write_text(json.dumps(receipt, indent=2, sort_keys=True)+'\n')
    for p in out.iterdir(): os.chmod(p, 0o600)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--frame', action='append', required=True)
    p.add_argument('--frame-sha256', action='append', required=True)
    p.add_argument('--target-sha256', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    r = export(a.model, a.frame, a.frame_sha256, a.target_sha256, a.out)
    print(json.dumps({k:r[k] for k in ('status','raw_read_bytes','replacement_delta_bytes')},sort_keys=True))


if __name__ == '__main__':
    main()
