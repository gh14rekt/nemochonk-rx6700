#!/usr/bin/env python3
"""Strict HC shape protocol2 validator; no device or runtime qualification."""
import argparse
import json
import math
from pathlib import Path
import re
import shlex
import statistics

SHAPES = (512, 1024, 1792, 2047, 2048, 2560, 4095, 4096)
CONTROLS = (2560, 4096)
ARMS = ('hipblas_down_inject', 'production_bf16_k16_gsu3')
REJECTION_STDERR = 'hc_shape_probe: numerical rejection after complete integrity\n'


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


def integer(value, why):
    need(type(value) is int and value >= 0, 'invalid integer: ' + why)
    return value


def exact(actual, expected, why):
    need(isinstance(actual, dict) and set(actual) == set(expected), why + ' schema')
    need(all(type(actual[k]) is type(v) and actual[k] == v for k, v in expected.items()), why + ' differs')


def diagnostic(lines, t):
    names, commands = [], []
    for line in lines:
        if line.startswith('Running kernel: '):
            name = line.removeprefix('Running kernel: ')
            need(re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', name), 'invalid selected kernel name')
            names.append(name)
            continue
        words = shlex.split(line)
        need(words and Path(words[0]).name == 'rocblas-bench', 'unexpected diagnostic output')
        need(len(words[1:]) % 2 == 0, 'unpaired rocBLAS arguments')
        fields = unique(zip(words[1::2], words[2::2]))
        required = {'-f': 'gemm_ex', '--transposeA': 'T', '--transposeB': 'N', '-n': str(t), '-k': '8192',
            '--a_type': 'bf16_r', '--b_type': 'bf16_r', '--c_type': 'f32_r', '--d_type': 'f32_r',
            '--compute_type': 'f32_r', '--lda': '8192', '--ldb': '8192'}
        need(set(fields) >= set(required) | {'-m', '--ldc', '--ldd', '--alpha', '--beta'}, 'incomplete BLAS arguments')
        need(set(fields) <= set(required) | {'-m', '--ldc', '--ldd', '--alpha', '--beta', '--algo', '--solution_index', '--flags'},
             'unknown BLAS control')
        need(all(fields[k] == v for k, v in required.items()), 'wrong BF16 GEMM geometry/type')
        need(fields['-m'] in ('256', '4') and fields['--ldc'] == fields['--ldd'] == fields['-m'], 'wrong output leading dimension')
        need(float(fields['--alpha']) == 1 and float(fields['--beta']) == 0, 'wrong GEMM alpha/beta')
        need(all(fields.get(k, '0') == '0' for k in ('--algo', '--solution_index', '--flags')), 'nondefault BLAS solution control')
        commands.append(fields)
    need(len(names) == 2 and len(commands) == 2 and [r['-m'] for r in commands] == ['256', '4'],
         'need exactly two ordered BLAS calls and selected names')
    return {'selected_kernel_names': names, 'blas_arguments': commands,
            'scope': 'observed default library selection; no performance or exactness claim from names'}


def validate(stdout, stderr, exit_code, expected, *, mode='clean', allow_new_shape_rejection=False):
    need(mode in ('clean', 'diagnostic') and type(exit_code) is int, 'invalid validation scope')
    need(len(stdout) + len(stderr) <= 4 * 1024 * 1024, 'bounded output exceeded')
    t = integer(expected['T'], 'T')
    need(t in SHAPES, 'unsupported shape')
    reps, rounds = integer(expected['reps'], 'reps'), integer(expected['rounds'], 'rounds')
    need(1 <= reps <= 30 and rounds in (2, 4), 'unsupported timing repetitions')
    need(expected['device'] == 0 and type(expected['device']) is int and
         expected['compute_units'] == 60 and type(expected['compute_units']) is int, 'physical-owner0 logical geometry required')
    for key in ('w_fnv64', 'wi_fnv64', 'source_x_fnv64', 'prefix_x_fnv64'):
        need(isinstance(expected[key], str) and re.fullmatch('[0-9a-f]{16}', expected[key]), 'full fixture FNV required')
    rows, library = [], []
    for line in stdout.splitlines():
        if line.startswith('{') and line.endswith('}'):
            rows.append(decode(line))
        else:
            need(mode == 'diagnostic' and line, 'unframed stdout')
            library.append(line)
    need(len(rows) >= 3, 'missing start or reference proof')
    exact(rows[0], {'kind': 'identity', 'protocol': 2, 'T': t, 'N': 256, 'K': 8192,
        'source_rows': 4096, 'prefix_rows': t, 'actual_prefix_replay': True, 'runtime_small_chunk_capture': False,
        **{k: expected[k] for k in ('w_fnv64', 'wi_fnv64', 'source_x_fnv64', 'prefix_x_fnv64')}}, 'identity')
    device = rows[1]
    need(isinstance(device, dict) and isinstance(device.get('arch'), str) and
         re.fullmatch(r'gfx906(?::[A-Za-z0-9_+\-]+)*', device['arch']), 'wrong device architecture')
    exact(device, {'kind': 'device', 'device': 0, 'arch': device['arch'], 'wave_size': 64, 'compute_units': 60}, 'device')
    common = {'allocations': 7, 'guard_bytes': 3584, 'input_bytes': (256 + 4 + t) * 8192 * 2,
              'all_input_bytes_equal': True, 'guards_pass': True, 'outputs_finite': True, 'unused_payloads_poisoned': True}
    exact(rows[2], {'kind': 'reference_integrity', 'down_words': t*256, 'inject_words': t*4, **common}, 'reference')
    if mode == 'diagnostic':
        need(exit_code == 0 and not allow_new_shape_rejection and len(rows) == 4, 'diagnostic did not finish exactly')
        exact(rows[3], {'kind': 'summary', 'status': 'BLAS_DISPATCH_ONLY', 'candidate_parity': False, 'library_calls': 2}, 'dispatch summary')
        selection = diagnostic(library + stderr.splitlines(), t)
        return {'status': 'PASS', 'kind': 'BLAS_DISPATCH_ONLY', 'identity': rows[0], 'device': device,
                **selection, 'runtime_qualified': False, 'timing_records': 0}
    need(exit_code in (0, 3), 'fatal probe exit')
    need(stderr == (REJECTION_STDERR if exit_code == 3 else ''), 'unexpected clean stderr')
    cursor = 3
    def take():
        nonlocal cursor
        need(cursor < len(rows), 'truncated protocol')
        r = rows[cursor]
        cursor += 1
        return r
    def parity(phase, mismatch=False):
        r = take()
        need(isinstance(r, dict) and set(r) == {'kind','phase','down_words','inject_words',
            'down_differ','inject_differ','nonfinite','first_down','first_inject'}, 'parity schema')
        need(r['kind'] == 'parity' and r['phase'] == phase, 'parity order')
        for key in ('down_words','inject_words','down_differ','inject_differ','nonfinite','first_down','first_inject'):
            integer(r[key], key)
        need(r['down_words'] == t*256 and r['inject_words'] == t*4 and r['nonfinite'] == 0, 'partial or nonfinite output')
        for role in ('down', 'inject'):
            need(r[role+'_differ'] <= r[role+'_words'] and
                 (r['first_'+role] < r[role+'_words'] if r[role+'_differ'] else r['first_'+role] == 0), 'difference bounds')
        need(bool(r['down_differ'] + r['inject_differ']) == mismatch, 'unexpected arithmetic outcome')
        return r
    def integrity(phase, private, dead):
        r = take()
        exact(r, {'kind': 'integrity', 'phase': phase, **common,
                  'private_partial_checked': private, 'dead_lo_extent_checked': dead}, 'complete integrity')
    first = parity('initial_poisoned_pair', mismatch=exit_code == 3)
    integrity('initial_poisoned_pair', True, False)
    if exit_code == 3:
        need(allow_new_shape_rejection and t not in CONTROLS, 'control or unapproved numerical rejection')
        exact(take(), {'kind': 'rejection', 'status': 'NUMERICAL_REJECT', 'reason': 'candidate_library_arithmetic',
            'phase': 'initial_poisoned_pair', 'timing_records': 0, 'runtime_qualified': False}, 'rejection')
        need(cursor == len(rows), 'records after numerical rejection')
        return {'status': 'NUMERICAL_REJECT', 'kind': 'HC_PAIR_REJECTED', 'identity': rows[0], 'device': device,
                'phase': 'initial_poisoned_pair', 'timing_records': 0, 'nonfinite': 0, 'guards_pass': True,
                'input_bytes_unchanged': True, 'parity': first, 'runtime_qualified': False}
    parity('dead_lo_after_same_stream_consumer')
    integrity('dead_lo_after_same_stream_consumer', False, True)
    samples = {arm: [] for arm in ARMS}
    for round_ in range(rounds):
        for order in range(2):
            candidate = (order == 1) if round_ % 2 == 0 else (order == 0)
            arm = ARMS[int(candidate)]
            for phase in ('last_timed_pair', 'post_timing_poisoned_pair'):
                parity(phase)
                integrity(phase, candidate, False)
            r = take()
            need(isinstance(r, dict), 'timing must be an object')
            wanted = {'kind': 'timing', 'arm': arm, 'round': round_, 'order': order, 'reps': reps, 'T': t,
                      'scope': 'complete_down_plus_injection_pair', 'fullword': True,
                      'input_payloads_unchanged': True, 'private_partial_storage': True}
            for clock in ('gpu_ms', 'wall_ms'):
                need(type(r.get(clock)) in (int,float) and math.isfinite(r[clock]) and r[clock] > 0, 'invalid timing')
                wanted[clock] = r[clock]
            exact(r, wanted, 'timing scope/order')
            samples[arm].append(r)
    exact(take(), {'kind': 'summary', 'status': 'PASS', 'scope': 'captured-prefix HC pair; runtime shape admission unchanged',
                  'runtime_qualified': False}, 'terminal summary')
    need(cursor == len(rows), 'unexpected protocol records')
    comparisons = {}
    for clock in ('gpu_ms', 'wall_ms'):
        a, b = ([r[clock] for r in samples[arm]] for arm in ARMS)
        am, bm = statistics.median(a), statistics.median(b)
        comparisons[clock] = {'library_samples': a, 'candidate_samples': b, 'library_median': am,
            'candidate_median': bm, 'latency_reduction_percent': 100*(1-bm/am), 'speed_ratio': am/bm}
    return {'status': 'PASS', 'kind': 'HC_PAIR_PASS', 'identity': rows[0], 'device': device,
            'timing_records': rounds*2, 'comparisons': comparisons, 'runtime_qualified': False,
            'scope': 'complete HC down+inject component; event and host clocks separate, no PP claim'}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stdout', type=Path, required=True)
    p.add_argument('--stderr', type=Path, required=True)
    p.add_argument('--exit-code', type=int, required=True)
    p.add_argument('--expected', type=Path, required=True)
    p.add_argument('--mode', choices=('clean','diagnostic'), default='clean')
    p.add_argument('--allow-new-shape-rejection', action='store_true')
    a = p.parse_args()
    print(json.dumps(validate(a.stdout.read_text(), a.stderr.read_text(), a.exit_code, decode(a.expected.read_text()),
        mode=a.mode, allow_new_shape_rejection=a.allow_new_shape_rejection), indent=2, sort_keys=True, allow_nan=False))
