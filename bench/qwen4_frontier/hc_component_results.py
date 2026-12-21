#!/usr/bin/env python3
"""Strict protocol3 production HC component validator; never runs a device."""
import argparse
import json
import math
from pathlib import Path
import re
import statistics

EXTENDED = tuple(t for t in range(769, 1537) if t != 1024)
SWEEP = tuple(t for t in range(96, 769) if t != 512)
SMALL = (512, 1024, 1792, 2047, 2048, 4095)
ADVERSE = ('rounding_ties', 'product_subnormal', 'input_subnormal', 'subnormal_to_normal',
           'underflow_cancel', 'finite_large_cancel', 'overflow_partial', 'signed_zero', 'weight_refusal')
PINS = ('down_weight_fnv64', 'inject_weight_fnv64', 'source_activation_fnv64', 'activation_fnv64')


def need(ok, why):
    if not ok:
        raise RuntimeError(why)


def unique(items):
    result = {}
    for key, value in items:
        need(key not in result, 'duplicate JSON key')
        result[key] = value
    return result


def decode(text):
    return json.loads(text, object_pairs_hook=unique,
        parse_constant=lambda value: (_ for _ in ()).throw(RuntimeError('nonfinite JSON')))


def exact(actual, wanted, why):
    need(isinstance(actual, dict) and set(actual) == set(wanted), why + ' schema')
    need(all(type(actual[k]) is type(v) and actual[k] == v for k, v in wanted.items()), why + ' differs')


def positive(value, why):
    need(type(value) in (int, float) and math.isfinite(value) and value > 0, 'invalid ' + why)
    return value


def fnv(value):
    need(isinstance(value, str) and re.fullmatch('[0-9a-f]{16}', value), 'full lowercase FNV required')
    return value


def validate(stdout, stderr, exit_code, expected, *, short_inject=False, sweep=False):
    need(type(short_inject) is bool and type(sweep) is bool and (not sweep or short_inject),
         'sweep requires explicit short injection')
    need(type(exit_code) is int and exit_code == 0, 'component process did not exit zero')
    need(isinstance(stdout, str) and isinstance(stderr, str) and len(stdout)+len(stderr) <= 1024*1024,
         'bounded component output exceeded')
    need(stderr == '', 'unexpected clean component stderr')
    need(set(expected) == {'T', 'hpa', 'small', 'source_rows', 'device', 'reps', 'rounds', 'witnesses', *PINS},
         'expected scope must be explicit and complete')
    for key in ('T', 'hpa', 'small', 'source_rows', 'device', 'reps', 'rounds', 'witnesses'):
        need(type(expected[key]) is int, 'expected integer required: ' + key)
    t, hpa, small, source_rows = (expected[k] for k in ('T', 'hpa', 'small', 'source_rows'))
    reps, rounds, witnesses = (expected[k] for k in ('reps', 'rounds', 'witnesses'))
    need(expected['device'] == 0 and hpa in (0, 1) and small in (0, 1) and witnesses in (0, 1), 'unsupported device/flag')
    need(1 <= reps <= 30 and rounds in (2, 4), 'unbounded/unbalanced repetitions')
    if short_inject:
        need(hpa == small == witnesses == 0 and (t in SWEEP or t in EXTENDED) and source_rows == 4096,
             'unqualified short injection matrix')
        need(not sweep or (t in (768, 1536) and (reps, rounds) == (8, 2)), 'sweep maximum prefix/defaults required')
    else:
        need((hpa == 1 and small == 0 and t in (2560, 4096) and source_rows == t) or
             (hpa == 0 and small == 1 and t in SMALL and source_rows == 4096), 'unqualified component matrix')
    need(not witnesses or (hpa == 1 and t == 2560), 'witness scope differs')
    for key in PINS:
        fnv(expected[key])
    if source_rows == t:
        need(expected['source_activation_fnv64'] == expected['activation_fnv64'], 'full-source/prefix identity differs')
    lines = stdout.splitlines()
    need(lines and all(line.startswith('{') and line.endswith('}') for line in lines), 'unframed/truncated output')
    rows = [decode(line) for line in lines]
    cursor = 0
    def take():
        nonlocal cursor
        need(cursor < len(rows), 'truncated component protocol')
        row = rows[cursor]
        cursor += 1
        need(isinstance(row, dict), 'component record must be an object')
        return row
    if short_inject:
        exact(take(), {'kind':'short_inject', 'tile':'16x4', 'split':3, 'down':'library'}, 'short injection')
    if sweep:
        sizes = EXTENDED if t == 1536 else SWEEP
        exact(take(), {'kind':'short_inject_sweep', 'first':sizes[0], 'last':t,
                       'exclude':1024 if t==1536 else 512, 'shapes':len(sizes), 'bench':0}, 'sweep admission')
    identity = take()
    exact(identity, {'kind':'identity', 'protocol':3, 'mode':1, 'hpa':hpa, 'small':small, 'device':0,
        'T':t, 'N':256, 'K':8192, 'source_rows':source_rows, 'actual_weight':True, 'actual_activation':True,
        'actual_prefix_replay':source_rows != t, 'runtime_small_chunk_capture':False,
        **{k:expected[k] for k in PINS}, 'bench':int(not sweep), 'reps':reps, 'rounds':rounds, 'witnesses':witnesses}, 'identity')
    device = take()
    need(isinstance(device.get('arch'), str) and re.fullmatch(r'gfx906(?::[A-Za-z0-9_+\-]+)*', device['arch']), 'device architecture')
    exact(device, {'kind':'device', 'device':0, 'arch':device['arch'], 'wave_size':64}, 'device')
    if hpa:
        exact(take(), {'kind':'weights_hpa_metadata', 'descriptor':'by_value', 'descriptor_bytes':48,
            'slabs':4, 'admitted_slabs':4, 'requested_device_bytes':0, 'startup_scan_timed':False}, 'actual metadata')
    def parity(phase, dead, private, t=t):
        row = take()
        pins = {k:fnv(row.get(k)) for k in ('down_fnv64','inject_fnv64')}
        exact(row, {'kind':'production_hc_parity', 'phase':phase, 'mode':1, 'device':0, 'T':t,
            'down_words':t*256, 'inject_words':t*4, 'differ':0, 'nonfinite':0,
            'scratch_words':t*12 if dead else 0, 'canaries':True, 'immutable_inputs':True,
            'private_partial_checked':private, 'unused_payloads_poisoned':True, **pins}, 'fullword parity')
        return tuple(pins.values())
    def finish(count):
        exact(take(), {'kind':'done', 'status':'PASS', 'protocol':3, 'timing_records':count,
            'adverse_records':len(ADVERSE) if witnesses else 0, 'mode_records':4 if witnesses else 0,
            'scope':'production HC component; not E2E qualification'}, 'terminal closure')
        need(cursor == len(rows), 'extra records after completion')
    if sweep:
        for size in sizes:
            parity('stream_actual_capture', True, False, size)
        finish(0)
        return {'status':'PASS', 'kind':'SHORT_INJECT_SWEEP_PASS', 'identity':identity, 'device':device,
                'shapes':len(sizes), 'down_words':sum(sizes)*256, 'inject_words':sum(sizes)*4,
                'timing_records':0, 'runtime_qualified':False, 'scope':'stream prefix parity only'}
    actual = parity('stream_actual_capture', True, False)
    need(parity('graph_actual_capture', True, False) == actual, 'graph changed captured outputs')
    need(parity('graph_changed_input', True, False) != actual, 'changed X witness is insensitive')
    need(parity('restored_actual_capture', True, False) == actual, 'original capture not restored before timing')
    modes = []
    if witnesses:
        for name in ADVERSE:
            nf = t*256 if name == 'overflow_partial' else 0
            exact(take(), {'kind':'adverse', 'case':name, 'scope':'synthetic_untimed_production_object',
                'words':t*256, 'differ':0, 'expected_nonfinite':nf, 'actual_nonfinite':nf,
                'W_admitted_slabs':1 if name == 'weight_refusal' else 4, 'finite_inputs':True,
                'immutable_inputs':True, 'guards_pass':True, 'host_bit_oracle':True}, 'adverse oracle')
        for rounding in range(4):
            row = take()
            saved = row.get('saved_mode')
            need(type(saved) is int and 0 <= saved <= 0xffffffff and (saved&3)==0 and ((saved>>4)&3)==3,
                 'MODE witness lacks actual default RN/denormal policy')
            output = fnv(row.get('output_fnv64'))
            waves = t//32*16
            exact(row, {'kind':'mode_witness', 'scope':'synthetic_untimed_same_source_test_compilation',
                'rounding':rounding, 'saved_mode':saved, 'observed_mode':saved|rounding,
                'waves':waves, 'guard_hpa_waves':waves if rounding == 0 else 0,
                'guard_fallback_waves':0 if rounding == 0 else waves, 'reference_fallback_waves':waves,
                'all_waves_restored':True, 'words':t*256, 'differ':0, 'nonfinite':0,
                'immutable_inputs':True, 'guards_pass':True, 'host_bit_oracle':True,
                'output_fnv64':output}, 'MODE oracle')
            modes.append(row)
        need(len({r['saved_mode'] for r in modes}) == 1 and len({r['output_fnv64'] for r in modes}) == 4,
             'inconsistent or insensitive MODE witness')
    exact(take(), {'kind':'admission_negatives', 'shape_calls':27 if short_inject else 24, 'hpa_small_calls':6, 'pointer_calls':3,
        'outputs_unchanged':True, 'immutable_inputs':True, 'guards_pass':True}, 'decline/no-write gate')
    def compare(arms, isolated=False):
        suffix = 'injection' if isolated else 'pair'
        scope = 'injection_only' if isolated else 'complete_down_plus_injection_pair'
        samples = {arm:[] for arm in arms}
        for round_ in range(rounds):
            for order in range(2):
                candidate = order == (1 if round_%2 == 0 else 0)
                private = bool(hpa or candidate)
                for phase in ('last_timed_' + suffix, 'post_timing_poisoned_' + suffix):
                    need(parity(phase, False, private) == actual, 'timed pair differs from actual capture')
                row = take()
                gpu, wall = (positive(row.get(k), k) for k in ('gpu_ms','wall_ms'))
                exact(row, {'kind':'timing', 'arm':arms[int(candidate)], 'round':round_, 'order':order,
                    'reps':reps, 'T':t, 'gpu_ms':gpu, 'wall_ms':wall, 'scope':scope,
                    'fullword':True, 'immutable_inputs':True, 'guards_pass':True, 'private_partial_storage':True,
                    'observer_copy_timed':False, 'startup_scan_timed':False, 'runtime_cache_lookup_timed':False}, 'clean timing')
                samples[arms[int(candidate)]].append(row)
        comparisons = {}
        for clock in ('gpu_ms','wall_ms'):
            a, b = ([r[clock] for r in samples[arm]] for arm in arms)
            am, bm = statistics.median(a), statistics.median(b)
            comparisons[clock] = {'reference_arm':arms[0], 'candidate_arm':arms[1],
                'reference_samples':a, 'candidate_samples':b, 'reference_median':am, 'candidate_median':bm,
                'latency_reduction_percent':100*(1-bm/am), 'speed_ratio':am/bm,
                'reference_drift_percent':100*(max(a)-min(a))/am, 'candidate_drift_percent':100*(max(b)-min(b))/bm}
        return comparisons
    arms = ('production_bf16', 'production_hpa') if hpa else ('hipblas_pair', 'production_bf16')
    comparisons = compare(('hipblas_pair', 'short_inject_pair') if short_inject else arms)
    extra = {}
    if short_inject:
        extra['injection_only'] = compare(('hipblas_inject_only', 'short_inject_only'), isolated=True)
    count = rounds * (4 if short_inject else 2)
    finish(count)
    return {'status':'PASS', 'kind':'PRODUCTION_HC_COMPONENT_PASS', 'identity':identity, 'device':device,
        **extra, 'timing_records':count, 'adverse_records':len(ADVERSE) if witnesses else 0,
        'mode_witnesses':modes, 'comparisons':comparisons, 'runtime_qualified':False,
        'scope':'one-GPU production HC down+inject component; startup/runtime cache lookup and model PP remain separate'}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stdout', type=Path, required=True)
    p.add_argument('--stderr', type=Path, required=True)
    p.add_argument('--exit-code', type=int, required=True)
    p.add_argument('--expected', type=Path, required=True)
    p.add_argument('--short-inject', action='store_true', help='require four-arm short injection protocol')
    p.add_argument('--sweep', action='store_true', help='require ordered stream checks pinned to T768 or T1536')
    a = p.parse_args()
    print(json.dumps(validate(a.stdout.read_text(), a.stderr.read_text(), a.exit_code, decode(a.expected.read_text()),
                              short_inject=a.short_inject, sweep=a.sweep),
                     sort_keys=True, indent=2, allow_nan=False))
