#!/usr/bin/env python3
"""Validate actual Qwen4 wide4 dispatch; complements native owner/state gates.

Host launch counts only. No GPU busy, occupancy or E2E speed is inferred here.
The partition is declared by the caller, never inferred from the trace.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

DEFAULT_SPLIT = '10,20,30'
PARTITIONS = {
    DEFAULT_SPLIT: ((0, 10), (10, 20), (20, 30), (30, 40)),
    '10,20,31': ((0, 10), (10, 20), (20, 31), (31, 40)),
}


def need(value, why):
    if not value:
        raise RuntimeError(why)


def validate(text, enabled, require_shapes=(2560, 4096), *, layer_split=DEFAULT_SPLIT):
    need(isinstance(layer_split, str) and layer_split in PARTITIONS, 'Unsupported declared layer split')
    owner_layers = PARTITIONS[layer_split]
    expected, actual = set(), {}
    keys = ('request', 'device', 'lb', 'le', 'pos', 'rows', 'layer')
    counters = Counter()
    admitted_shapes = set()
    for line in text.splitlines():
        is_dispatch = 'name=qsa_pattn_dispatch' in line
        if not is_dispatch and not line.startswith('PFTRACE route '):
            continue
        need(line.startswith('PFTRACE span ' if is_dispatch else 'PFTRACE route '), 'Interleaved trace record')
        fields = re.findall(r'(\w+)=([^\s]+)', line)
        r = dict(fields)
        need(len(r) == len(fields), 'Duplicate trace field')
        key = tuple(int(r[k]) for k in keys)
        request, device, lb, le, pos, rows, layer = key
        need(request >= 0 and 0 <= device < 4 and (lb, le) == owner_layers[device] and
             lb <= layer < le and pos >= 0 and 0 < rows <= 4096, 'Unexpected owner/chunk geometry')
        if not is_dispatch:
            if layer % 4 == 3:
                need(key not in expected, 'Duplicate QSA-layer route')
                expected.add(key)
            continue
        need(layer % 4 == 3 and key not in actual, 'Duplicate or non-QSA dispatch')
        need(int(r['end_us']) >= int(r['start_us']) > 0, 'Invalid host enqueue interval')
        need(r['backend'] == 'qsa_pattn' and int(r['wide_requested']) == int(enabled), 'Requested PATTN backend did not execute')
        wide = bool(enabled and rows in (2560, 4096))
        target = 400 if rows == 4096 else 396
        budget = target*43296 if wide else 4361216
        maximum = budget//43296
        batches = (rows+maximum-1)//maximum
        batch = (rows+batches-1)//batches
        launches = (rows+batch-1)//batch
        wanted = {'wide_admitted': int(wide), 'budget_floats': budget, 'used_floats': batch*43296,
                  'max_batch': maximum, 'batch': batch, 'tail': rows-(launches-1)*batch,
                  'queries': rows, 'score_launches': launches, 'value_launches': launches,
                  'score_ctas': 66*rows, 'value_ctas': 2*rows,
                  'scratch_offset': 452461056 if wide else 0,
                  'available_bytes': 171368704 if wide else 0,
                  'target_queries': target if wide else 0}
        for field, value in wanted.items():
            need(int(r[field]) == value, 'Actual dispatch/bound differs: '+field)
        reason = 'wide4' if wide else 'tokens' if enabled else 'disabled'
        need(r['reason'] == reason, 'Unexpected admission/fallback reason: '+r['reason'])
        actual[key] = r
        counters[('wide4' if wide else 'stock', rows, batch)] += 1
        if wide:
            admitted_shapes.add(rows)
    need(expected and set(actual) == expected, 'Missing QSA dispatch for routed owner/layer/chunk')
    observed_shapes = {key[5] for key in actual}
    need(set(require_shapes) <= (admitted_shapes if enabled else observed_shapes), 'Required runtime shapes did not execute')
    return {'status': 'QSA_WIDE_DISPATCH_PASS', 'enabled': bool(enabled), 'qsa_layer_chunks': len(actual),
            'layer_split': layer_split, 'owner_layers': [list(pair) for pair in owner_layers],
            'scope': 'successful host enqueue counts; completion/parity and clean E2E are separate gates',
            'dispatch': [{'mode': mode, 'rows': rows, 'actual_batch': batch, 'layer_chunks': n}
                         for (mode, rows, batch), n in sorted(counters.items())],
            'gpu_busy_or_e2e_claim': False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('log', type=Path)
    p.add_argument('--enabled', type=int, choices=(0, 1), required=True)
    p.add_argument('--layer-split', choices=tuple(PARTITIONS), default=DEFAULT_SPLIT,
                   help='explicit PP4 owner map; every route/dispatch must match (default: %(default)s)')
    p.add_argument('--require-shapes', type=int, nargs='+', default=[2560, 4096])
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    raw = a.log.read_bytes()
    result = validate(raw.decode(), bool(a.enabled), a.require_shapes, layer_split=a.layer_split)
    result['log_sha256'] = hashlib.sha256(raw).hexdigest()
    encoded = json.dumps(result, indent=2, sort_keys=True)+'\n'
    if a.out:
        with a.out.open('x') as f:
            f.write(encoded)
    print(encoded, end='')


if __name__ == '__main__':
    main()
