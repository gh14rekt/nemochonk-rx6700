#!/usr/bin/env python3
"""Read bounded Q4MOCAP1 actual verifier fixtures; report route reuse and EP loads."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import struct

HEADER = struct.Struct('<17q')
FIELDS = ('version', 'device', 'layer_begin', 'layer_end', 'layer', 'T', 'N', 'K',
          'window', 'pos', 'max_t', 'groups', 'flags', 'n_expert', 'n_ff', 'pid', 'instance')


def read_capture(path):
    path = Path(path)
    if path.stat().st_size > 1 << 20:
        raise ValueError('capture larger than bounded Qwen4 frame')
    data = path.read_bytes()
    if len(data) < 8 + HEADER.size or data[:8] != b'Q4MOCAP1':
        raise ValueError('bad Q4MOCAP1 header')
    meta = dict(zip(FIELDS, HEADER.unpack_from(data, 8)))
    t, n, k = meta['T'], meta['N'], meta['K']
    if (meta['version'] != 1 or not 1 <= t <= meta['max_t'] <= 8 or n != 2048 or
            k != 8 or meta['n_expert'] != 256 or meta['n_ff'] != 512 or
            not 0 <= meta['layer_begin'] <= meta['layer'] < meta['layer_end'] <= 40 or
            meta['groups'] not in (1, 2) or meta['flags'] & ~0x100ff or
            (meta['flags'] & 0xff) >= 1 << t or meta['window'] < 1 or meta['pos'] < 0 or meta['instance'] < 1):
        raise ValueError('unsupported or invalid Qwen4 capture geometry/metadata')
    size = 8 + HEADER.size + t * (3 * n + 2 * k + 2) * 4
    if len(data) != size:
        raise ValueError(f'frame length {len(data)} != {size}')
    off = 8 + HEADER.size
    arrays = {}
    for name, fmt, count in (('x', 'f', t*n), ('ids', 'i', t*k), ('weights', 'f', t*k),
                             ('shared', 'f', t*n), ('shared_gate', 'f', t),
                             ('output', 'f', t*n), ('tokens', 'i', t)):
        arrays[name] = struct.unpack_from(f'<{count}{fmt}', data, off)
        off += count * 4
    for name in ('x', 'weights', 'shared', 'shared_gate', 'output'):
        if not all(math.isfinite(v) for v in arrays[name]):
            raise ValueError(f'nonfinite {name}')
    if any(v < 0 or v >= 256 for v in arrays['ids']):
        raise ValueError('expert id outside model')
    if any(len(set(arrays['ids'][row*k:(row+1)*k])) != k for row in range(t)):
        raise ValueError('duplicate route within token')
    return {'path': str(path), 'sha256': hashlib.sha256(data).hexdigest(),
            'bytes': len(data), 'meta': meta, 'arrays': arrays}


def route_report(captures):
    buckets = collections.defaultdict(list)
    for c in captures:
        buckets[(c['meta']['layer'], c['meta']['T'])].append(c)
    reports = []
    for (layer, t), frames in sorted(buckets.items()):
        unique = [len(set(c['arrays']['ids'])) for c in frames]
        ep = []
        for ranks in (2, 4):
            for kind in ('striped', 'contiguous'):
                owner = (lambda e: e % ranks) if kind == 'striped' else (lambda e: e // (256 // ranks))
                max_unique, max_calls, remote, activations = [], [], [], []
                for c in frames:
                    ids = c['arrays']['ids']
                    u = set(ids)
                    max_unique.append(max(sum(owner(e) == r for e in u) for r in range(ranks)))
                    max_calls.append(max(sum(owner(e) == r for e in ids) for r in range(ranks)))
                    remote.append(sum(owner(e) != 0 for e in ids))
                    activations.append(sum(len({owner(e) for e in ids[j:j+8]} - {0}) for j in range(0, len(ids), 8)))
                ep.append({'ranks': ranks, 'placement': kind,
                           'ideal_unique_weight_speedup': sum(unique)/sum(max_unique),
                           'mean_max_unique': sum(max_unique)/len(frames), 'max_calls_max': max(max_calls),
                           'mean_remote_rows': sum(remote)/len(frames),
                           'mean_fp32_payload_bytes': 8192*(sum(remote)+sum(activations))/len(frames)})
        reports.append({'layer': layer, 'T': t, 'frames': len(frames), 'mean_unique': sum(unique)/len(frames),
                        'mean_calls_per_unique': t*8*len(frames)/sum(unique), 'ep': ep})
    return {'scope': 'Actual verifier fixture routing; EP numbers are placement models, not measured speedup.',
            'frames': [{'path': c['path'], 'sha256': c['sha256'], **c['meta']} for c in captures], 'routing': reports}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('captures', nargs='+', type=Path)
    args = p.parse_args()
    print(json.dumps(route_report([read_capture(x) for x in args.captures]), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
