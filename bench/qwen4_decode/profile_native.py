#!/usr/bin/env python3
"""Explicit cold or warm native diagnostics; the caller owns exclusive GPU use.

This does not acquire a lease, select a profile, render requests or qualify HTTP/TTCR.
It reuses the established whole-line stdout/stderr reader and DONE accounting.
"""
import argparse
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
QUALIFY = Path(__file__).with_name('native_protocol.py')
spec = importlib.util.spec_from_file_location('decode_native_qualification', QUALIFY)
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)

MODE_ENV = {
    'clean': {},
    'timing': {'STRATA_DECODE_TIMING': '1', 'STRATA_SPLIT_TIMING': '1', 'STRATA_SPEC_DEPTH': '1'},
    'verify': {'STRATA_DECODE_TIMING': '1', 'STRATA_SPLIT_TIMING': '1',
               'STRATA_SPEC_DEPTH': '1', 'STRATA_VERIFY_PROFILE': '1'},
    'phase': {'STRATA_DECODE_TIMING': '1', 'STRATA_SPLIT_TIMING': '1',
              'STRATA_SPEC_DEPTH': '1', 'STRATA_Q4_PHASE_TRACE': '1',
              'STRATA_Q4_PHASE_TRACE_WARM_ONLY': '1'},
    'rocprof': {'STRATA_DECODE_TIMING': '1', 'STRATA_SPLIT_TIMING': '1',
                'STRATA_SPEC_DEPTH': '1'},
    'hc-capture': {'STRATA_Q4_HC_CAPTURE_WINDOWS': '2',
                   'STRATA_Q4_HC_CAPTURE_SKIP': '4', 'STRATA_Q4_HC_CAPTURE_LAYERS': '0,3,20,39'},
}
TIMING_PREFIX = 'strata decode timing: '
DEPTH_PREFIX = 'strata serve: spec depth: accepted/tested '
WIDTH_PREFIX = 'strata dflash2: widths '
WIDTH_RE = re.compile(r'^strata dflash2: widths cost_mode=(affine|width-median|micro4-median) '
                      r'noninitial_counts(.*?) noninitial_mean_ms(.*?) cost_samples(.*?)$')
DFLASH_RE = re.compile(r'^strata dflash2: (\d+) windows, (\d+) tokens, T (\d+), '
                       r'(\d+) asks ([0-9.]+) ms, context (\d+) rows ([0-9.]+) ms '
                       r'\(per window ([0-9.]+) ms\), accepted (\d+)/(\d+), by depth(.*)$')
TIMING_RE = re.compile(
    r'^strata decode timing: (\d+) windows, avg T ([0-9.]+), ([0-9.]+) tokens/window, '
    r'([0-9.]+) ms/window = verify ([0-9.]+) \(GPU-reach wait ([0-9.]+) \+ '
    r'per-layer host ([0-9.]+) \[plan ([0-9.]+) actq ([0-9.]+) jobs ([0-9.]+) '
    r'CPU ([0-9.]+)\] \+ stage ([0-9.]+)\) \+ commit/emit ([0-9.]+) \+ draft ([0-9.]+);')
TIMING_KEYS = ('avg_T', 'tokens_per_window_printed', 'ms_per_window_printed', 'verify_ms',
               'gpu_reach_wait_ms', 'layer_host_ms', 'plan_ms', 'activation_quant_ms',
               'jobs_ms', 'cpu_ms', 'staging_ms', 'commit_emit_ms', 'draft_ms')
SPLIT_RE = re.compile(
    r'^strata serve: stage (\d+): (\d+) windows; per window: wait for the GPU ([0-9.]+) ms, '
    r'pool \+ plan ([0-9.]+) ms, host staging ([0-9.]+) ms, commit ([0-9.]+) ms$')
GPU_RE = re.compile(r'^strata decode GPU stages(?:, stage (\d+))? \(ms/window\):'
                    r' GDN layers:(.*?) \| QSA layers:(.*?) \| total ([0-9.]+) ms/window over (\d+) windows$')
OPERATORS = ('-', 'hc-read0', 'q8+qkv/q-idx gemv', 'conv', 'ab', 'z', 'rec', 'q8+kv-idx',
             'k/v+norm-rope', 'kv+idx append', 'q+q-idx', 'scores+topk', 'kv-resolve',
             'attention', 'gate', 'out-proj', 'router+plan+bell', 'shared+quant', 'waitA',
             'VRAM hits', 'waitB', 'PCIe grp', 'waitCPU', 'copy+combine', '(gap)', 'head',
             'hc0 norm', 'hc0 down', 'hc0 up', 'hc1 norm', 'hc1 down', 'hc1 up')
OP_RE = re.compile(r'\s+(' + '|'.join(re.escape(x) for x in sorted(OPERATORS, key=len, reverse=True))
                   + r') ([0-9.]+)')


def decode_timer_scope(env):
    # The native serve loop drains accepted rows before publishing the live
    # ring owner only when the exact opt-in is enabled. Docker serializes env
    # values with str(), so the metadata follows that same effective setting.
    if str(env.get('STRATA_DFLASH2_TAP_CACHE', '0')) == '1':
        return ('Native loop duration; final accepted-row wait_commit is inside decode_ms '
                'before live tap ownership is published; trailing completion remains in request wall time')
    return 'Native loop duration; final wait_commit is after decode_ms, within request wall time'


def finite(value):
    out = float(value)
    q.need(math.isfinite(out) and out >= 0, 'Non-finite or negative native measurement')
    return out


def operators(text):
    out, end = {}, 0
    for match in OP_RE.finditer(text):
        q.need(not text[end:match.start()].strip(), 'Unparsed GPU profile operator')
        key, value = match.groups()
        q.need(key not in out, 'Repeated GPU profile operator')
        out[key] = finite(value)
        end = match.end()
    q.need(not text[end:].strip(), 'Unparsed GPU profile suffix')
    return out


class Diagnostics:
    def __init__(self):
        self.raw, self.timing, self.depth, self.split, self.gpu = [], None, None, {}, {}
        self.widths, self.dflash = None, None

    def observe(self, line):
        line = line.rstrip('\r\n')
        q.need(not line.startswith(('ERR', 'FATAL', 'SERR')), line)
        if line.startswith(('strata decode ', 'strata dflash2:', DEPTH_PREFIX, 'strata serve: stage ')):
            self.raw.append(line)
        if line.startswith(WIDTH_PREFIX):
            match = WIDTH_RE.fullmatch(line)
            q.need(match is not None and self.widths is None, 'Malformed/repeated DFlash width census')
            counts, means, samples = (match[i].split() for i in (2, 3, 4))
            q.need(len(counts) == len(means) == len(samples) == 8 and
                   all(re.fullmatch(r'\d+', x) for x in counts + samples), 'Invalid eight-width census')
            self.widths = {'cost_mode': match[1], 'noninitial_counts': list(map(int, counts)),
                           'verify_commit_mean_ms': list(map(finite, means)), 'cost_samples': list(map(int, samples))}
        elif DFLASH_RE.fullmatch(line):
            match = DFLASH_RE.fullmatch(line)
            q.need(self.dflash is None, 'Repeated DFlash request census')
            self.dflash = dict(zip(('windows', 'generated', 'capacity', 'asks'), map(int, match.groups()[:4])),
                               ask_mean_ms=finite(match[5]), context_rows=int(match[6]),
                               context_ms=finite(match[7]), context_ms_per_window=finite(match[8]),
                               accepted=int(match[9]), offered=int(match[10]))
        elif line.startswith(TIMING_PREFIX):
            match = TIMING_RE.match(line)
            q.need(match is not None and self.timing is None, 'Malformed/repeated decode timing')
            self.timing = dict(zip(TIMING_KEYS, map(finite, match.groups()[1:])), windows=int(match[1]))
            q.need(self.timing['windows'] > 0, 'Empty decode timing window count')
        elif line.startswith(DEPTH_PREFIX):
            pairs = re.fullmatch(r'\d+/\d+(?: \d+/\d+){4}', line[len(DEPTH_PREFIX):])
            q.need(pairs is not None and self.depth is None, 'Malformed/repeated spec depth barrier')
            self.depth = []
            for value in line[len(DEPTH_PREFIX):].split():
                accepted, tested = map(int, value.split('/'))
                q.need(0 <= accepted <= tested, 'Invalid depth counters')
                self.depth.append({'accepted': accepted, 'tested': tested})
        elif line.startswith('strata serve: stage '):
            match = SPLIT_RE.fullmatch(line)
            q.need(match is not None, 'Malformed split timing')
            stage = int(match[1])
            q.need(stage not in self.split, 'Repeated split timing')
            self.split[stage] = dict(zip(('gpu_wait_ms', 'pool_plan_ms', 'staging_ms', 'commit_ms'),
                                       map(finite, match.groups()[2:])), cumulative_windows=int(match[2]))
        elif line.startswith('strata decode GPU stages'):
            match = GPU_RE.fullmatch(line)
            q.need(match is not None, 'Malformed GPU stage profile')
            stage = int(match[1] or 0)
            q.need(stage not in self.gpu, 'Repeated GPU stage profile')
            self.gpu[stage] = {'GDN': operators(match[2]), 'QSA': operators(match[3]),
                               'reported_total_ms_per_window': finite(match[4]), 'windows': int(match[5])}

    def finish(self, row, mode, stages):
        if self.widths is not None or self.dflash is not None:
            q.need(self.widths is not None and self.dflash is not None, 'Incomplete DFlash census')
            d = self.dflash
            counts = self.widths['noninitial_counts']
            q.need(d['windows'] > 0 and d['generated'] == row['generated'] and
                   (d['accepted'], d['offered']) == (row['accept'], row['offered']) and
                   sum(counts) == d['windows'] - 1 and
                   sum(counts) <= row['generated'] - 1 <= sum(t*n for t, n in enumerate(counts, 1)),
                   'DFlash/DONE/window census differs')
            q.need(self.timing is None or self.timing['windows'] == d['windows'], 'Timing/DFlash windows differ')
        if mode == 'clean':
            q.need(self.timing is None and self.depth is None and not self.split and not self.gpu,
                   'Unexpected observer output in clean arm')
        else:
            q.need(self.depth is not None, 'Missing trailing spec-depth barrier')
            q.need(set(self.split) == set(range(stages)), 'Missing/extra split stage')
            q.need(row['generated'] <= 1 or self.timing is not None, 'Missing actual decode-window count')
            if self.timing is not None:
                self.timing['tokens_per_window_actual'] = row['generated'] / self.timing['windows']
                self.timing['ms_per_window_from_DONE'] = row['tg_ms'] / self.timing['windows']
                windows = self.timing['windows']
                budget = {key: [max(0., self.timing[key] - .005) * windows,
                                (self.timing[key] + .005) * windows]
                          for key in ('verify_ms', 'commit_emit_ms', 'draft_ms')}
                decoded = [max(0., row['tg_ms'] - .05), row['tg_ms'] + .05]
                budget['unattributed_ms'] = [decoded[0] - sum(x[1] for x in budget.values()),
                                             decoded[1] - sum(x[0] for x in budget.values())]
                self.timing['host_component_total_ms_bounds'] = budget
            if mode == 'verify' and self.timing is not None:
                q.need(set(self.gpu) == set(range(stages)), 'Missing/extra verifier GPU stage')
            elif mode != 'verify':
                q.need(not self.gpu, 'Verifier observer appeared outside verify arm')
        return {'raw': self.raw, 'timing': self.timing, 'conditional_depth_first_five': self.depth,
                'split_cumulative': self.split, 'gpu_stages': self.gpu,
                'dflash': self.dflash, 'widths': self.widths}


def receive_profile(take, send, source, cap, mode, stages=4, started=None, warm=False):
    """Drain DONE+summary and then the *later* ordered stderr depth marker.

    That marker can also arrive before DONE because stdout/stderr are independent.
    The inherited reader assembles whole lines before merging the two streams.
    """
    diag = Diagnostics()
    def observed_take():
        at, line = take()
        diag.observe(line)
        return at, line
    row = q.receive(observed_take, send, source['ids'], cap, source['case'], False, started=started)
    if mode != 'clean':
        while diag.depth is None:
            _, line = observed_take()
            q.need(not line.startswith(('T ', 'DONE ', 'INFO ', 'READY ', 'PP ', 'RESUME ')),
                   'Protocol frame after request completion while waiting for depth')
    q.need(0 <= row['generated'] <= cap, 'Actual generated count exceeds request cap')
    if not warm:
        q.need(row['reused'] == 0, 'Cold native diagnostic unexpectedly reused a prompt')
    q.need(row['finish'] != 'length' or row['generated'] == cap, 'Length finish before cap')
    finite(row['pp_ms'])
    finite(row['tg_ms'])
    row.update(diagnostics=diag.finish(row, mode, stages), request_sha256=source['request_sha256'],
               corpus_index=source['corpus_index'], frozen_generated_cap=source['frozen_generated_cap'],
               original_request_cap=source['cap'])
    if warm:
        expected = source['expected_observation']
        q.need('resume' in row, 'Warm request lacks native RESUME checkpoint position')
        for native_key, frozen_key in (('generated', 'engine_generated'), ('reused', 'reused_tokens'),
                                       ('read_n', 'fresh_tokens'), ('finish', 'finish')):
            q.need(row[native_key] == expected[frozen_key], 'Warm own capture mismatch: ' + native_key)
        if 'output_ids_sha256' in expected:
            q.need(row['output_sha256'] == expected['output_ids_sha256'],
                   'Warm own capture mismatch: output_sha256')
        q.need(row['diagnostics']['dflash'] is not None, 'Warm diagnostic requires actual DFlash census')
    return row


def corpus_rows(corpus, screen_cap, indices, warm=False):
    q.need(isinstance(corpus, dict) and isinstance(corpus.get('rows'), list) and corpus['rows'], 'Expected nonempty corpus rows')
    if warm:
        q.need(corpus.get('schema') == 'qwen4-warm-decode-profile-corpus-v1' and
               corpus.get('initial_cache_state') == 'empty' and len(corpus['rows']) >= 2,
               'Warm corpus must record a complete ordered sequence from empty cache')
        q.need(screen_cap is None and not indices, 'Warm history cannot be truncated or skip seed turns')
        q.need(re.fullmatch(r'[0-9a-f]{64}', corpus.get('capture_sha256', '')), 'Warm capture provenance required')
    selected = set(indices) if indices else set(range(len(corpus['rows'])))
    q.need(selected <= set(range(len(corpus['rows']))), 'Corpus index out of range')
    out = []
    for index, value in enumerate(corpus['rows']):
        if index not in selected:
            continue
        q.need(isinstance(value, dict) and isinstance(value.get('ids'), list) and value['ids'], 'Expected rendered token IDs')
        token_sha = q.ids_sha(value['ids'])
        for key in ('input_sha256', 'token_ids_sha256'):
            q.need(key not in value or value[key] == token_sha, 'Input token identity mismatch')
        q.need(isinstance(value.get('cap'), int) and not isinstance(value['cap'], bool) and value['cap'] > 0, 'Invalid frozen output cap')
        q.need(re.fullmatch(r'[0-9a-f]{64}', value.get('request_sha256', '')), 'Expected frozen request SHA-256')
        observed = value.get('expected_observation', {}).get('engine_generated', value['cap'])
        q.need(isinstance(observed, int) and not isinstance(observed, bool) and 0 < observed <= value['cap'],
               'Invalid frozen actual generated count')
        cap = value['cap'] if warm else min(observed, screen_cap) if screen_cap else observed
        q.need(len(value['ids']) + cap <= 350000, 'Request exceeds qualified context')
        if warm:
            expected = value.get('expected_observation', {})
            q.need('engine_generated' in expected, 'Warm actual generated count required')
            q.need(value.get('token_ids_sha256') == token_sha, 'Warm input token hash required')
            q.need(type(expected.get('reused_tokens')) is int and type(expected.get('fresh_tokens')) is int and
                   0 <= expected['reused_tokens'] < len(value['ids']) and
                   expected['fresh_tokens'] + expected['reused_tokens'] == len(value['ids']), 'Invalid warm prefix accounting')
            q.need((expected['reused_tokens'] == 0) == (index == 0), 'Expected cold seed then actual warm continuations')
            q.need(expected.get('finish') in ('length', 'stop') and
                   (expected['finish'] != 'length' or observed == cap), 'Warm finish/cap mismatch')
            if 'output_ids_sha256' in expected:
                q.need(isinstance(expected['output_ids_sha256'], str) and
                       re.fullmatch(r'[0-9a-f]{64}', expected['output_ids_sha256']), 'Invalid captured native output hash')
        out.append(dict(value, corpus_index=index, case='agentops/' + str(index),
                        frozen_generated_cap=observed, effective_cap=cap))
    return out


def clean_profile_environment(env):
    selector = 'STRATA_DFLASH2_QWEN_PROFILE'
    causal = env.get('STRATA_DYMOO', '0')
    q.need(causal in ('0', '1'), 'Invalid STRATA_DYMOO')
    if selector in env or causal == '1':
        # This is an arithmetic selector, not an observer. The exact weights
        # location belongs to the pinned config, not to an old campaign path.
        drafter = env.get('STRATA_DFLASH2')
        profile = 'native' if causal == '1' else 'mixed'
        q.need(env.get(selector) == profile and isinstance(drafter, str) and Path(drafter).is_absolute(),
               f'Selected {profile} DFlash2 requires an absolute configured weights path')
    q.clean_environment({key: value for key, value in env.items() if key != selector})
    q.need('STRATA_SPEC_DEPTH' not in env, 'Base config contains a depth observer')
    q.need(not any(re.search(r'RECORD|REPLAY', key) for key in env if key.startswith('STRATA_')),
           'Profiling cannot replay or record a forced drafter trajectory')


def validate_cache_policy(args, warm):
    expected = {'--adapt-every': '0', '--pipeline-windows': '0', '--prompt-cache': '6' if warm else '0'}
    if warm:
        expected.update({'--prompt-cache-every': '16384', '--conversation-cache-mib': '0'})
        if '--prompt-cache-root' in args:
            expected['--prompt-cache-root'] = '2048'
    for key, value in expected.items():
        q.need(args.count(key) == 1 and args.index(key) + 1 < len(args) and args[args.index(key) + 1] == value,
               'This diagnostic requires explicit ' + key + ' ' + value)


def profile_modes(warm, requested):
    modes = requested or (['clean', 'timing', 'clean'] if warm else ['clean', 'timing', 'verify'])
    if warm:
        q.need(modes in (['clean', 'timing', 'clean'], ['clean', 'phase', 'clean'],
                        ['clean', 'rocprof', 'clean'], ['clean', 'hc-capture', 'clean']),
               'Warm requires clean/(timing, phase, rocprof or hc-capture)/clean; VERIFY_PROFILE excludes MICRO4')
    else:
        q.need('phase' not in modes, 'Phase mode requires the explicit warm corpus contract')
        q.need(len(modes) == len(set(modes)), 'Repeated profiling mode')
    return modes


def split_deltas(previous, current):
    """Difference rounded cumulative totals; scopes include all verifier activity.

    Each printed mean has ±0.0005 ms uncertainty, multiplied by its cumulative
    population before subtraction. These host counters are not GPU timings.
    """
    q.need(not previous or set(previous) == set(current), 'Split owner set changed')
    result = {}
    for stage, now in current.items():
        before = previous.get(stage, {})
        n, old_n = now['cumulative_windows'], before.get('cumulative_windows', 0)
        q.need(n > old_n, 'Nonincreasing cumulative verifier window count')
        intervals = {}
        for key in ('gpu_wait_ms', 'pool_plan_ms', 'staging_ms', 'commit_ms'):
            lo = max(0., now[key] - .0005) * n - (before.get(key, 0.) + .0005) * old_n
            hi = (now[key] + .0005) * n - max(0., before.get(key, 0.) - .0005) * old_n
            q.need(hi >= -1e-9, 'Cumulative verifier timer moved backwards beyond rounding')
            intervals[key] = [max(0., lo), max(0., hi)]
        result[stage] = {'verifier_windows': n - old_n, 'host_total_ms_bounds': intervals,
                         'scope': 'All verifier activity between request boundaries; not exclusive GPU decode cost'}
    return result


def clean_bracket(before, observed, after):
    """Empirical drift/rounding bracket, never a statistical or pure observer bound."""
    result = {}
    for scope, select in (('all', lambda r: True), ('warm', lambda r: r['reused'] > 0)):
        arms = [[r for r in rows if select(r)] for rows in (before, observed, after)]
        q.need(all(len(rows) == len(arms[0]) and rows for rows in arms), 'Empty/unmatched clean bracket')
        intervals = []
        for rows in arms:
            total = sum(r['tg_ms'] for r in rows)
            intervals.append([max(0., total - .05 * len(rows)), total + .05 * len(rows)])
        low_clean, high_clean = min(intervals[0][0], intervals[2][0]), max(intervals[0][1], intervals[2][1])
        q.need(low_clean > 0, 'Clean decode denominator is unresolved by native rounding')
        result[scope] = {'decode_ms_bounds': dict(zip(('clean_before', 'observed', 'clean_after'), intervals)),
                         'observed_ratio_to_clean_range': [intervals[1][0] / high_clean, intervals[1][1] / low_clean]}
    return {'scopes': result, 'confidence_interval': False, 'pure_observer_overhead_claim': False,
            'reason': 'Two clean controls bound observed drift, not all system variability; adaptive work may differ'}


def summarize(rows):
    out = {'requests': len(rows), 'generated': sum(r['generated'] for r in rows),
           'read_n': sum(r['read_n'] for r in rows), 'reused': sum(r['reused'] for r in rows),
           'accepted': sum(r['accept'] for r in rows),
           'offered': sum(r['offered'] for r in rows), 'tg_ms': sum(r['tg_ms'] for r in rows),
           'pp_ms': sum(r['pp_ms'] for r in rows), 'wall_ms': sum(r['wall_ms'] for r in rows)}
    out['pooled_tg_tps'] = 1000 * out['generated'] / out['tg_ms'] if out['tg_ms'] else None
    out['pooled_pp_tps'] = 1000 * out['read_n'] / out['pp_ms'] if out['pp_ms'] else None
    timings = [r['diagnostics']['timing'] for r in rows if r['diagnostics']['timing'] is not None]
    if timings:
        windows = sum(r['windows'] for r in timings)
        out['instrumented_windows'] = windows
        out['timing_requests'] = len(timings)
        out['weighted_ms_per_window'] = {key: sum(r[key] * r['windows'] for r in timings) / windows
                                         for key in TIMING_KEYS if key.endswith('_ms')}
        out['tokens_per_instrumented_window'] = sum(r['generated'] for r in rows if r['diagnostics']['timing']) / windows
    widths = [r['diagnostics']['widths'] for r in rows if r['diagnostics'].get('widths')]
    if widths:
        out['dflash_noninitial_widths'] = {}
        for t in range(1, 9):
            count = sum(r['noninitial_counts'][t-1] for r in widths)
            total = sum(r['noninitial_counts'][t-1] * r['verify_commit_mean_ms'][t-1] for r in widths)
            out['dflash_noninitial_widths'][str(t)] = {'windows': count,
                'verify_commit_total_ms_bounds': [max(0., total - .0005 * count), total + .0005 * count],
                'verify_commit_mean_ms': total / count if count else None,
                'scope': 'Actual tw0 to tw2 verifier/commit/emit interval; excludes drafter and initial window'}
    return out


def compare(reference, candidate, warm=False):
    q.need(len(reference) == len(candidate), 'Unmatched profiling arms')
    keys = ('case', 'input_sha256', 'request_sha256', 'cap', 'tokens', 'finish', 'prompt',
            'reused', 'read_n') + (() if warm else ('accept', 'offered'))
    raw_differences = []
    for a, b in zip(reference, candidate):
        for key in keys:
            q.need(a[key] == b[key], a['case'] + ': profiling trajectory mismatch in ' + key)
        differences = {key: [a[key], b[key]] for key in ('accept', 'offered') if a[key] != b[key]}
        for key, fields in (('widths', ('noninitial_counts',)),
                            ('dflash', ('windows', 'asks', 'context_rows'))):
            values = [{f: r['diagnostics'].get(key, {}).get(f) for f in fields}
                      if r['diagnostics'].get(key) else None for r in (a, b)]
            if values[0] != values[1]:
                differences[key] = values
        if differences:
            raw_differences.append({'case': a['case'], 'differences': differences})
    return {'matched_requests': len(reference), 'output_ids_and_prefix_counters_equal': True,
            'output_ids_and_spec_counters_equal': all((a['accept'], a['offered']) == (b['accept'], b['offered'])
                                                       for a, b in zip(reference, candidate)),
            'raw_adaptive_differences': raw_differences, 'committed_state_compared': False}


def pinned(path, expected, label):
    q.need(re.fullmatch(r'[0-9a-f]{64}', expected) and q.sha(path) == expected, label + ' SHA-256 mismatch')
    return str(Path(path).resolve())


def trace_manifest(directory, arm):
    files = sorted(p for p in directory.rglob('*.csv') if p.is_file())
    kernel_records, agents = 0, set()
    for path in files:
        if 'kernel_trace' in path.name:
            with path.open(newline='') as stream:
                for row in csv.DictReader(stream):
                    q.need(bool(row.get('Kernel_Name')), 'Missing ROCProfiler kernel name')
                    try:
                        start, end = int(row['Start_Timestamp']), int(row['End_Timestamp'])
                        agent_match = re.fullmatch(r'(?:Agent )?(\d+)', row['Agent_Id'])
                        q.need(agent_match is not None, 'Invalid ROCProfiler kernel agent')
                        agent = int(agent_match[1])
                    except (KeyError, ValueError, TypeError) as exc:
                        raise RuntimeError('Invalid ROCProfiler kernel timestamps or agent') from exc
                    q.need(0 <= start <= end and agent >= 0, 'Invalid ROCProfiler kernel interval')
                    kernel_records += 1
                    agents.add(agent)
    q.need(kernel_records,
           'ROCProfiler produced no kernel trace records; do not infer utilization from an empty capture')
    return {'scope': 'Instrumented dispatch and memory timeline; not clean kernel or model throughput',
            'kernel_records': kernel_records, 'agent_ids': sorted(agents),
            'files': [{'path': str(p.relative_to(arm)), 'bytes': p.stat().st_size,
                       'sha256': q.sha(p)} for p in files]}


def run(a):
    warm = a.cache_semantics == 'warm'
    q.clean_environment(os.environ)
    q.need('STRATA_SPEC_DEPTH' not in os.environ, 'Remove inherited STRATA_SPEC_DEPTH')
    name = os.environ.get('QWEN4_LAB_NAME', 'gcnstrata-native-' + uuid.uuid4().hex)
    q.need(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', name),
           'QWEN4_LAB_NAME must be a valid owned-container name')
    q.need(re.fullmatch(r'[0-9a-f]{40}', a.source_commit), 'Full source commit required')
    q.need(re.fullmatch(r'sha256:[0-9a-f]{64}', a.image), 'Pinned GPU runtime image required')
    binary = pinned(a.binary, a.elf_sha256, 'ELF')
    config = pinned(a.config, a.config_sha256, 'Config')
    corpus = pinned(a.corpus, a.corpus_sha256, 'Corpus')
    cfg = json.loads(Path(config).read_text())
    q.need(isinstance(cfg.get('args'), list) and all(isinstance(x, str) for x in cfg['args']), 'Invalid native args')
    validate_cache_policy(cfg['args'], warm)
    q.need(isinstance(cfg.get('env', {}), dict), 'Invalid profile environment')
    env = dict(cfg.get('env', {}))
    clean_profile_environment(env)
    q.need(all(re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', k) and '\x00' not in str(v) for k, v in env.items()), 'Invalid environment entry')
    q.need(env.get('ROCR_VISIBLE_DEVICES', '0,1,2,3') == '0,1,2,3', 'Unexpected GPU visibility')
    env['ROCR_VISIBLE_DEVICES'] = '0,1,2,3'
    if warm:
        q.need(env.get('STRATA_DFLASH2') not in (None, '', '0') and str(env.get('STRATA_DFLASH2_T')) == '0' and
               str(env.get('STRATA_Q4_MICROPIPE')) == '4' and str(env.get('STRATA_QWEN4_TREE', '0')) == '0',
               'Warm profile requires selected adaptive serial DFlash2/MICRO4, no tree')
    mounts = []
    for value in a.mount:
        path = Path(value).absolute()
        q.need(path.is_dir() and ':' not in str(path), 'Expected explicit model directory')
        mounts.append(str(path))
    q.need(':' not in binary, 'Unsafe executable bind path')
    corpus_data = json.loads(Path(corpus).read_text())
    q.need(corpus_data.get('config_sha256', a.config_sha256) == a.config_sha256,
           'Rendered corpus/config binding differs')
    if warm:
        for key in ('source_commit', 'elf_sha256', 'config_sha256'):
            q.need(corpus_data.get(key) == getattr(a, key), 'Warm own baseline binding differs: ' + key)
    sampling = corpus_data.get('sampling', {})
    for key, value in {'temperature': 0, 'top_k': 1, 'top_p': 1, 'seed': 1234,
                       'min_p': 0, 'repetition_penalty': 1, 'frequency_penalty': 0,
                       'presence_penalty': 0}.items():
        q.need(sampling.get(key, value) == value, 'Unsupported corpus sampling: ' + key)
    rows = corpus_rows(corpus_data, a.screen_cap, a.index, warm)
    modes = profile_modes(warm, a.mode)
    q.need(('hc-capture' in modes) == (a.hc_capture_width is not None),
           'HC capture requires an explicit --hc-capture-width 2 or 3; split MICRO windows cannot be captured')
    q.need('verify' not in modes or str(env.get('STRATA_Q4_MICROPIPE', '0')) == '0',
           'VERIFY_PROFILE is incompatible with MICRO; do not change production dispatch to make profiling run')
    out = Path(a.out).absolute()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    identity = {'schema': 'qwen4-native-decode-profile-v1', 'scope': 'NATIVE_DIAGNOSTIC',
                'binary': binary, 'elf_sha256': a.elf_sha256, 'source_commit': a.source_commit,
                'config': config, 'config_sha256': a.config_sha256,
                'corpus': corpus, 'corpus_sha256': a.corpus_sha256, 'image': a.image,
                'driver_sha256': q.sha(__file__), 'qualification_reader_sha256': q.sha(QUALIFY),
                'modes': modes, 'corpus_indices': [r['corpus_index'] for r in rows], 'screen_cap': a.screen_cap,
                'sampling': {'temperature': 0, 'top_k': 1, 'top_p': 1, 'seed': 1234,
                             'min_p': 0, 'penalty_repeat': 1, 'penalty_freq': 0, 'penalty_present': 0},
                'cache_semantics': a.cache_semantics, 'capture_sha256': corpus_data.get('capture_sha256'),
                'ckpt': int(warm), 'per_request_pipe': None, 'state_hashes': False, 'ttcr_measured': False,
                'verify_profile_disables_fast_paths': True, 'split_timing_is_process_cumulative': True,
                'decode_timer_scope': decode_timer_scope(env),
                'width_timer_scope': 'Actual noninitial verify+commit/emit; drafter is separate request aggregate',
                'gpu_phase_costs_requested': 'phase' in modes,
                'gpu_runtime_trace_requested': 'rocprof' in modes,
                'phase_reader_sha256': q.sha(Path(__file__).with_name('adaptive_phase_trace.py')) if 'phase' in modes else None,
                'phase_clock_sha256': q.sha(Path(__file__).with_name('phase_clock.py')) if 'phase' in modes else None,
                'commit_timing_disabled': 'Static cross-device event-pair observer needs repair before use'}
    q.dump(out / 'identity.private.json', identity)
    summary, reference = {'status': 'RUNNING', 'identity': identity, 'arms': []}, None
    all_results = []
    q.dump(out / 'summary.private.json', summary)
    try:
        for ordinal, mode in enumerate(modes):
            arm_name = f'{ordinal:02d}-{mode}' if warm else mode
            arm = out / arm_name
            arm.mkdir(mode=0o700)
            owner = uuid.uuid4().hex
            arm_env = dict(env, **MODE_ENV[mode])
            protocol_mode = 'clean' if mode == 'hc-capture' else mode
            if mode == 'hc-capture':
                capture_dir = arm / 'hc-capture'
                capture_dir.mkdir(mode=0o700)
                arm_env['STRATA_Q4_HC_CAPTURE_DIR'] = '/hc-capture'
                arm_env['STRATA_Q4_HC_CAPTURE_T'] = str(a.hc_capture_width)
            cmd = ['docker', 'run', '--rm', '--init', '-i', '--name', name,
                   '--label', 'qwen4.prefill.frontier=owned', '--label', 'qwen4.qualification.owner=' + owner,
                   '--pull', 'never', '--network', 'none', '--device=/dev/kfd', '--device=/dev/dri',
                   '--group-add=video', '--ipc=host', '--ulimit', 'memlock=-1:-1',
                   '-v', binary + ':/qualified-strata:ro']
            for path in mounts:
                cmd.extend(('-v', path + ':' + path + ':ro'))
            if mode == 'hc-capture':
                cmd.extend(('-v', str(capture_dir) + ':/hc-capture:rw'))
            for key, value in sorted(arm_env.items()):
                cmd.extend(('-e', key + '=' + str(value)))
            if mode == 'rocprof':
                trace_dir = arm / 'rocprof'
                trace_dir.mkdir(mode=0o700)
                cmd.extend(('-v', str(trace_dir) + ':/rocprof-out:rw',
                            '--entrypoint', '/opt/rocm/bin/rocprofv3', a.image,
                            '--kernel-trace', '--memory-copy-trace', '--output-format', 'csv',
                            '--output-directory', '/rocprof-out', '--',
                            '/qualified-strata', '--serve', *cfg['args']))
            else:
                cmd.extend(('--entrypoint', '/qualified-strata', a.image, '--serve', *cfg['args']))
            q.dump(arm / 'resolved.private.json', {'cmd': cmd, 'owner': owner, 'env': arm_env})
            native = q.Native(cmd, name, owner, arm / 'native.private.log', a.arm_timeout)
            results, complete = [], False
            previous_split = {}
            try:
                native.ready(a.startup_timeout)
                q.dump(arm / 'info.private.json', native.info)
                with (arm / 'requests.private.jsonl').open('w', buffering=1) as stream:
                    for source in rows:
                        cap = source['effective_cap']
                        raw_begin = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW) if warm else None
                        begin = time.monotonic_ns()
                        native.send(q.native_request_line(source['ids'], cap, int(warm), None))
                        until = time.monotonic() + a.request_timeout
                        row = receive_profile(lambda: native.take(until), native.send, source, cap,
                                              protocol_mode, int(native.info['prefill_stages']), begin, warm=warm)
                        if warm:
                            row.update(raw_before_ns=raw_begin, raw_after_ns=time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW))
                        if warm and protocol_mode != 'clean':
                            current = row['diagnostics']['split_cumulative']
                            row['diagnostics']['split_request_delta'] = split_deltas(previous_split, current)
                            previous_split = current
                        if warm and results:
                            previous_ids = rows[len(results)-1]['ids'] + results[-1]['tokens'][:-1]
                            row['previous_committed_token_lcp'] = next((i for i, pair in enumerate(zip(previous_ids, source['ids']))
                                                                       if pair[0] != pair[1]), min(len(previous_ids), len(source['ids'])))
                            row['checkpoint_source_classified'] = False
                        results.append(row)
                        stream.write(json.dumps(row, sort_keys=True) + '\n')
                        print(json.dumps({'mode': mode, 'arm': arm_name, 'corpus_index': source['corpus_index'],
                                          'generated': row['generated'], 'tg_ms': row['tg_ms'],
                                          'pp_ms': row['pp_ms'], 'reused': row['reused'],
                                          'read_n': row['read_n'], 'finish': row['finish']}), flush=True)
                complete = True
            finally:
                native.close(complete)
                if native.p.stdin:
                    native.p.stdin.close()
            if mode == 'phase':
                import adaptive_phase_trace as phase
                requests = [{'corpus_index': row['corpus_index'], 'input_tokens': row['n'],
                             'generated': row['generated'], 'reused': row['reused'], 'first_width': 1,
                             'raw_before_ns': row['raw_before_ns'], 'raw_after_ns': row['raw_after_ns'],
                             'noninitial_counts': row['diagnostics']['widths']['noninitial_counts']}
                            for row in results]
                q.dump(arm / 'phase-requests.private.json', requests)
                trace = phase.analyze(phase.parse((arm / 'native.private.log').read_text()), requests, warm=True)
                trace['input_sha256'] = q.sha(arm / 'native.private.log')
                q.dump(arm / 'phase-analysis.private.json', trace)
            arm_summary = dict(summarize(results), mode=mode, arm=arm_name)
            if mode == 'hc-capture':
                from hc_capture import read_hc_capture
                captures = []
                for path in sorted(capture_dir.glob('hc-*.bin')):
                    frame = read_hc_capture(path)
                    captures.append({'path': str(path.relative_to(arm)), 'sha256': q.sha(path),
                                     'meta': frame['meta']})
                q.need({x['meta']['T'] for x in captures} == {a.hc_capture_width},
                       'HC capture lacks actual selected-width verifier frames')
                q.need(sorted((x['meta']['layer'], x['meta']['half']) for x in captures) ==
                       sorted((layer, half) for layer in (0, 3, 20, 39) for half in (0, 1) for _ in range(2)),
                       'HC capture lacks complete requested layer/half/window coverage')
                arm_summary['hc_capture'] = {'scope': 'Actual diagnostic frames; copies/export perturb timing',
                                             'frames': captures}
            if mode == 'rocprof':
                arm_summary['runtime_trace'] = trace_manifest(trace_dir, arm)
            if mode == 'phase':
                arm_summary['warm_phase_analysis'] = {'status': trace['status'], 'widths': trace['widths'],
                                                      'sha256': q.sha(arm / 'phase-analysis.private.json')}
            if warm:
                arm_summary['cold_seed'] = summarize(results[:1])
                arm_summary['warm_continuations'] = summarize(results[1:])
            if reference is not None:
                arm_summary['parity'] = compare(reference, results, warm)
            else:
                reference = results
                if warm:
                    summary['output_id_reference'] = {
                        'arm': arm_name, 'requests_sha256': q.sha(arm / 'requests.private.jsonl'),
                        'provenance': 'Measured native token IDs from the first clean arm; HTTP output text is not retokenized',
                        'provided_capture_hash_rows': [r['corpus_index'] for r in rows
                                                       if 'output_ids_sha256' in r['expected_observation']],
                        'first_clean_only_rows': [r['corpus_index'] for r in rows
                                                  if 'output_ids_sha256' not in r['expected_observation']]}
            q.dump(arm / 'summary.private.json', arm_summary)
            summary['arms'].append(arm_summary)
            all_results.append(results)
            q.dump(out / 'summary.private.json', summary)
        if warm:
            summary['clean_bracket'] = clean_bracket(*all_results)
        summary['status'] = 'PASS_NATIVE_DIAGNOSTIC'
    except Exception as exc:
        summary.update(status='FAIL', error=str(exc))
        raise
    finally:
        q.dump(out / 'summary.private.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('binary', 'elf-sha256', 'source-commit', 'config', 'config-sha256',
                'corpus', 'corpus-sha256', 'out'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--image', default=q.IMAGE)
    parser.add_argument('--mount', action='append', required=True)
    parser.add_argument('--mode', action='append', choices=sorted(MODE_ENV))
    parser.add_argument('--hc-capture-width', type=int, choices=(2, 3))
    parser.add_argument('--cache-semantics', choices=('cold', 'warm'), default='warm')
    parser.add_argument('--screen-cap', type=int)
    parser.add_argument('--index', type=int, action='append')
    parser.add_argument('--startup-timeout', type=int, default=300)
    parser.add_argument('--request-timeout', type=int, default=360)
    parser.add_argument('--arm-timeout', type=int, default=1800)
    args = parser.parse_args()
    q.need(args.screen_cap is None or args.screen_cap > 0, 'Screen cap must be positive')
    q.need(min(args.startup_timeout, args.request_timeout, args.arm_timeout) > 0, 'Timeouts must be positive')
    os.umask(0o077)
    run(args)


if __name__ == '__main__':
    main()
