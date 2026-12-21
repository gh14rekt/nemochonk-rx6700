#!/usr/bin/env python3
"""Export exact routed Q4_K/Q5_K expert slices for one selected prefill dump.

This is CPU-only preparation. The GPU campaign owner supplies the previously
verified target identity; no full target hash is computed. Activations and IDs
are actual. The native dump does not contain routing weights, shared output,
or a model output reference. All raw payloads and this manifest stay private.
"""
import argparse
import array
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from gguf_reader import GGUFFile

BANK_HEADER = struct.Struct('<8s8Q')
MAX_EXPERT_BYTES = 256 * 1_900_544


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_sha(value):
    if len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('Expected an exact SHA-256 identity')


def parse_capture(raw):
    if sys.byteorder != 'little' or len(raw) < 24:
        raise ValueError('Native little-endian prefill header required')
    t, n, k = struct.unpack_from('<3q', raw)
    if not (32 <= t <= 4096 and n == 2048 and k == 8):
        raise ValueError('Actual prefill shape outside the bucket contract')
    if len(raw) != 24 + 8224 * t:
        raise ValueError('Truncated or padded native prefill dump')
    x = array.array('f'); x.frombytes(raw[24:24 + t*n*4])
    ids = array.array('i'); ids.frombytes(raw[24 + t*n*4:])
    if x.itemsize != 4 or ids.itemsize != 4 or not all(math.isfinite(v) for v in x):
        raise ValueError('Nonfinite or incompatible native scalar payload')
    for token in range(t):
        row = ids[token*k:(token+1)*k]
        if len(set(row)) != k or any(e < 0 or e >= 256 for e in row):
            raise ValueError('Invalid or duplicate token-slot expert IDs')
    return t, n, k, sorted(set(ids))


def export(model, capture, capture_sha256, target_sha256, layer, out):
    for digest in (capture_sha256, target_sha256): check_sha(digest)
    if not 8 <= layer <= 31:
        raise ValueError('Only the original Q4_K GU layers 8..31 are admitted')
    model, capture, out = Path(model), Path(capture), Path(out)
    if out.exists(): raise ValueError('Output directory must be new')
    raw = capture.read_bytes()
    if sha(raw) != capture_sha256: raise ValueError('Capture identity differs')
    t, n, k, ids = parse_capture(raw)
    before = model.stat()
    gg = GGUFFile(model)
    tensors = {x.name: x for x in gg.tensors}
    if len(tensors) != len(gg.tensors): raise ValueError('Duplicate tensor name')
    roles = [tensors[f'blk.{layer}.ffn_{role}_exps.weight'] for role in ('gate', 'up', 'down')]
    sizes = [589824, 589824, 720896]
    for i, tensor in enumerate(roles):
        shape = [512, 2048, 256] if i == 2 else [2048, 512, 256]
        if tensor.shape != shape or tensor.type_id != (13 if i == 2 else 12):
            raise ValueError('Original Q4_K GU / Q5_K down geometry differs')
        if tensor.expected_bytes() != sizes[i] * 256:
            raise ValueError('Original quantized expert extent differs')
        if gg.data_start + tensor.offset + tensor.expected_bytes() > before.st_size:
            raise ValueError('Tensor extent outside the selected source')
    total = len(ids) * sum(sizes)
    if not 0 < total <= MAX_EXPERT_BYTES: raise ValueError('Bounded layer range exceeds limit')
    out.mkdir(mode=0o700)
    bank = out / 'layer-original.bin'
    spans = []
    digest = hashlib.sha256()
    with model.open('rb', buffering=0) as source, bank.open('xb') as dest:
        head = BANK_HEADER.pack(b'Q4W8PK01', 1, layer, 12, 13, n, 512, len(ids), sum(sizes))
        head += struct.pack(f'<{len(ids)}i', *ids)
        dest.write(head); digest.update(head)
        for expert in ids:
            for tensor, size in zip(roles, sizes):
                offset = gg.data_start + tensor.offset + expert * size
                source.seek(offset); data = source.read(size)
                if len(data) != size: raise ValueError('Short native expert range')
                dest.write(data); digest.update(data)
                spans.append(dict(tensor=tensor.name, expert=expert, offset=offset, bytes=size, sha256=sha(data)))
        dest.flush(); os.fsync(dest.fileno())
    witness = lambda s: [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns]
    if witness(before) != witness(model.stat()): raise ValueError('Source changed during bounded extraction')
    if sha(capture.read_bytes()) != capture_sha256: raise ValueError('Capture changed during extraction')
    (out / 'actual-prefill.bin').write_bytes(raw)
    receipt = dict(schema='qwen4.actual-prefill-expert-fixture.v1', status='BOUNDED_NATIVE_SLICES_EXPORTED',
        target_sha256=target_sha256, full_target_hash_recomputed=False, model_stat=witness(before),
        layer=layer, T=t, N=n, K=k, unique_experts=len(ids), expert_ids=ids,
        actual_activation_and_route_ids=True, routing_weights_shared_output_present=False,
        capture='actual-prefill.bin', capture_sha256=capture_sha256, capture_bytes=len(raw),
        bank=bank.name, bank_sha256=digest.hexdigest(), bank_bytes=bank.stat().st_size,
        original_type_pair=[12,13], original_expert_bytes=sum(sizes), raw_expert_read_bytes=total,
        raw_expert_read_limit=MAX_EXPERT_BYTES, ranges=spans,
        exporter_sha256=sha(Path(__file__).read_bytes()), gpu_executed=False)
    (out / 'manifest.private.json').write_text(json.dumps(receipt, sort_keys=True, indent=2)+'\n')
    for path in out.iterdir(): os.chmod(path, 0o600)
    return receipt


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('model','capture','capture-sha256','target-sha256','out'): p.add_argument('--'+key, required=True)
    p.add_argument('--layer', type=int, required=True)
    a = p.parse_args()
    result = export(a.model,a.capture,a.capture_sha256,a.target_sha256,a.layer,a.out)
    print(json.dumps({key:result[key] for key in ('status','T','unique_experts','capture_sha256','bank_sha256','raw_expert_read_bytes')},sort_keys=True))
