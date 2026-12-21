#!/usr/bin/env python3
"""Validate a completed standalone value-lane screen; no GPU or E2E claims."""
from __future__ import annotations
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics

ARMS = ('production_d4', 'clone_d4', 'value_d2', 'value_d1')


def need(value, message):
    if not value:
        raise RuntimeError(message)


def validate(text, exit_code):
    need(exit_code == 0, 'probe must exit successfully')
    rows = []
    for line in text.splitlines():
        need(line.startswith('{') and line.endswith('}'), 'unframed stdout')
        def unique(items):
            obj = {}
            for key, value in items:
                need(key not in obj, 'duplicate JSON key')
                obj[key] = value
            return obj
        rows.append(json.loads(line, object_pairs_hook=unique,
            parse_constant=lambda value: (_ for _ in ()).throw(RuntimeError('nonfinite JSON'))))
    need(len(rows) >= 3 and rows[0].get('kind') == 'fixture' and rows[1].get('kind') == 'device' and
         rows[-1].get('kind') == 'result', 'missing framed start or final result')
    fixture, device, final = rows[0], rows[1], rows[-1]
    need(fixture.get('host_fixture_pass') is True and fixture.get('runtime_changed') is False and
         fixture.get('version') == 1 and 1 <= fixture.get('queries', 0) <= fixture.get('captured_queries', 0) <= 400,
         'fixture scope mismatch')
    queries = fixture['queries']
    need(fixture.get('scratch_bytes') == queries * 43296 * 4, 'scratch budget mismatch')
    need(device.get('arch', '').split(':')[0] == 'gfx906' and device.get('wave') == 64 and
         2 <= device.get('rounds', 0) <= 4 and 1 <= device.get('reps', 0) <= 32,
         'device or timing scope mismatch')
    need(final == {'kind': 'result', 'pass': True, 'fullword_capture_oracle': True,
                   'masked_width_oracles': True, 'poisoned_replays': True, 'input_bytes_unchanged': True,
                   'guards_pass': True, 'runtime_changed': False}, 'incomplete result')
    cursor = 2
    input_bytes = None

    def take(kind, **expected):
        nonlocal cursor
        need(cursor < len(rows)-1, 'missing record')
        row = rows[cursor]
        cursor += 1
        need(row.get('kind') == kind and all(row.get(k) == v for k, v in expected.items()),
             'unexpected record order or identity')
        return row

    def oracle(arm, phase):
        row = take('oracle', arm=arm, phase=phase, words=queries*4096,
                   different=0, nonfinite=0, guards_pass=True)
        need(set(row) == {'kind', 'arm', 'phase', 'words', 'different', 'nonfinite', 'guards_pass'}, 'oracle schema')

    def integrity(phase):
        nonlocal input_bytes
        row = take('integrity', phase=phase, allocations=10, guard_bytes=5120, all_input_bytes_equal=True)
        need(isinstance(row.get('input_bytes'), int) and row['input_bytes'] > 0, 'missing full input extent')
        if input_bytes is None:
            input_bytes = row['input_bytes']
        need(row['input_bytes'] == input_bytes, 'input extent changed')

    for arm, dims in zip(ARMS, (4, 4, 2, 1)):
        take('dispatch', arm=arm, dims=dims, threads=256//dims, value_ctas=queries*2,
             submitted_candidate_receipt=arm != ARMS[0])
        oracle(arm, 'capture_pre')
        integrity('capture_pre')
    for phase in ('edge_mixed_masked', 'edge_all_masked'):
        for arm in ARMS:
            oracle(arm, phase)
            integrity(phase)
        integrity('edge_restored')
    for arm in ARMS:
        oracle(arm, 'capture_restored')
        integrity('capture_restored')
    result = []
    for scope in ('pair', 'value'):
        for candidate in ARMS[1:]:
            samples = {ARMS[0]: [], candidate: []}
            for round_ in range(device['rounds']):
                for order in (0, 1):
                    arm = candidate if ((1-order) if round_ & 1 else order) else ARMS[0]
                    row = take('timing', scope=scope, comparison=candidate, arm=arm,
                               round=round_, order=order, queries=queries, reps=device['reps'])
                    for key in ('gpu_stream_ms', 'host_span_ms'):
                        need(type(row.get(key)) in (int, float) and math.isfinite(row[key]) and row[key] > 0,
                             'invalid timing')
                    samples[arm].append(row)
                    oracle(arm, 'timed')
                    oracle(arm, 'post_timing')
                    integrity('post_timing')
            derived = {'scope': scope, 'candidate': candidate, 'samples': samples}
            for clock in ('gpu_stream_ms', 'host_span_ms'):
                a, b = ([row[clock] for row in samples[arm]] for arm in (ARMS[0], candidate))
                am, bm = statistics.median(a), statistics.median(b)
                derived[clock] = {'production_median': am, 'candidate_median': bm,
                    'latency_reduction_percent': 100*(1-bm/am), 'speedup': am/bm,
                    'production_range': [min(a), max(a)], 'candidate_range': [min(b), max(b)]}
            result.append(derived)
    integrity('final')
    need(cursor == len(rows)-1, 'unexpected extra records')
    return {'status': 'QSA_VALUE_LOG_PASS', 'fixture': fixture, 'device': device,
            'records': len(rows), 'fullword_oracles': dict(Counter(row['phase'] for row in rows if row['kind']=='oracle')),
            'comparisons': result, 'e2e_or_runtime_qualification': False,
            'scope': 'validated stdout only; caller must also bind source, ELF, input SHA, configuration and exit'}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('log', type=Path)
    p.add_argument('--exit-code', type=int, required=True)
    a = p.parse_args()
    print(json.dumps(validate(a.log.read_text(), a.exit_code), indent=2, sort_keys=True))
