"""Trusted task specifications and external value oracles.

Candidate code runs only in Sandbox. Host Python never imports a candidate or
loads its serialized executable objects. Guest output is bounded strict JSON.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import stat
import time

import oracle_batch_plan
import oracle_prefix_arena
import oracle_spec_journal
import oracle_trace_rollup
from common import digest, encoded, equivalent, strict_json
from sandbox import BoundaryError, validate_workspace, workspace_digest

ROOT = Path(__file__).resolve().parent
# Only trusted host modules, never paths supplied by the workspace or a request.
ADVANCED = {
    'prefix-arena': oracle_prefix_arena,
    'spec-journal': oracle_spec_journal,
    'batch-plan': oracle_batch_plan,
    'trace-rollup': oracle_trace_rollup,
}
TASK_IDS = ('stream-usage', 'admission', 'cache-audit', 'retry-debug', *ADVANCED)


def read_tree(root):
    files = {}
    for path in sorted(root.rglob('*')):
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode) or path.is_symlink():
            raise BoundaryError('task fixtures must be regular files')
        files[path.relative_to(root).as_posix()] = path.read_bytes()
    return validate_workspace(files)


@dataclass
class Task:
    id: str
    category: str
    prompt: str
    allowed: tuple
    initial: dict
    reference: dict
    identity: str

    def illegal_changes(self, files):
        validate_workspace(files)
        changed = {k for k, v in self.initial.items() if k not in self.allowed and files.get(k) != v}
        changed.update(k for k in files if k not in self.initial and k not in self.allowed)
        return sorted(changed)


def load_task(task_id):
    if task_id not in TASK_IDS:
        raise ValueError('unknown task')
    root = ROOT / 'tasks' / task_id
    spec = strict_json((root / 'task.json').read_bytes())
    if spec.get('schema') != 1 or spec.get('id') != task_id:
        raise ValueError('task specification mismatch')
    prompt = (root / 'TASK.md').read_text()
    initial = read_tree(root / 'initial')
    initial['TASK.md'] = prompt.encode()
    if task_id != 'cache-audit':
        for name in ('runner.py', 'test_public.py'):
            initial[name] = (ROOT / name).read_bytes()
    reference = dict(initial, **read_tree(root / 'reference'))
    binding = {'spec': spec, 'initial': workspace_digest(initial),
               'reference': workspace_digest(reference), 'oracle': digest(Path(__file__).read_bytes())}
    if task_id in ADVANCED:
        binding['case_oracle'] = digest(Path(ADVANCED[task_id].__file__).read_bytes())
    identity = digest(binding)
    return Task(task_id, spec['category'], prompt, tuple(spec['allowed_write']), initial, reference, identity)


def expected_usage(request):
    rows = request['rows']
    integer = ('prompt_total', 'reused', 'generated', 'draft_offered', 'draft_accepted')
    for row in rows:
        if any(type(row[k]) is not int or row[k] < 0 for k in integer):
            raise ValueError('counter')
        if any(type(row[k]) not in (int, float) or not math.isfinite(row[k]) or row[k] < 0
               for k in ('prompt_ms', 'decode_ms')):
            raise ValueError('duration')
        if row['reused'] > row['prompt_total'] or row['draft_accepted'] > row['draft_offered']:
            raise ValueError('counter order')
    result = {k: sum(r[k] for r in rows) for k in integer[1:] + ('prompt_ms', 'decode_ms')}
    result['fresh'] = sum(r['prompt_total'] - r['reused'] for r in rows)
    for name, num, den, scale in [('pp_tps', 'fresh', 'prompt_ms', 1000),
                                ('tg_tps', 'generated', 'decode_ms', 1000),
                                ('acceptance', 'draft_accepted', 'draft_offered', 1)]:
        result[name] = round(result[num] * scale / result[den], 6) if result[den] else None
    for key in ('prompt_ms', 'decode_ms'):
        result[key] = round(result[key], 6)
    return result


def expected_admission(request):
    capacity, limit = request['capacity'], request['max_running']
    if type(capacity) is not int or capacity < 1 or type(limit) is not int or limit < 1:
        raise ValueError('configuration')
    active, queue, records = [], [], []
    for event in request['events']:
        name, op = event['id'], event['op']
        if not isinstance(name, str) or not name or op not in ('submit', 'finish', 'cancel'):
            raise ValueError('event')
        live = next((i for i, x in enumerate(active) if x[0] == name), None)
        waiting = next((i for i, x in enumerate(queue) if x[0] == name), None)
        if op == 'submit':
            size = event['tokens']
            if type(size) is not int or not 1 <= size <= capacity:
                raise ValueError('tokens')
            row = {'error': 'duplicate'} if live is not None or waiting is not None else {'status': 'submitted'}
            if 'status' in row:
                queue += [(name, size)]
        elif op == 'finish':
            row = {'error': 'not_running'} if live is None else {'status': 'finished'}
            if live is not None:
                active.pop(live)
        else:
            row = {'error': 'unknown'} if live is None and waiting is None else {'status': 'cancelled'}
            if live is not None:
                active.pop(live)
            if waiting is not None:
                queue.pop(waiting)
        row['admitted'] = []
        while queue and len(active) < limit:
            if sum(x[1] for x in active) + queue[0][1] > capacity:
                break
            item, queue = queue[0], queue[1:]
            active.append(item)
            row['admitted'].append(item[0])
        records.append(row)
    return {'events': records, 'running': [x[0] for x in active],
            'waiting': [x[0] for x in queue], 'used': sum(x[1] for x in active)}


def expected_retry(request):
    if any(type(request[k]) is not int or request[k] < minimum for k, minimum in
           [('max_attempts', 1), ('timeout_ms', 1), ('base_delay_ms', 0), ('max_delay_ms', 0)]):
        raise ValueError('configuration')
    if len(request['responses']) < request['max_attempts']:
        raise ValueError('responses')
    for row in request['responses']:
        if any(type(row[k]) is not bool for k in ('ok', 'retryable')) or any(
                type(row[k]) is not int or row[k] < 0 for k in ('latency_ms', 'retry_after_ms')):
            raise ValueError('response')
    elapsed, delays = 0, []
    for i in range(request['max_attempts']):
        row = request['responses'][i]
        elapsed += row['latency_ms']
        attempts = i + 1
        if elapsed >= request['timeout_ms']:
            status, elapsed = 'timeout', request['timeout_ms']; break
        if row['ok']:
            status = 'success'; break
        if not row['retryable'] or attempts == request['max_attempts']:
            status = 'failed'; break
        delay = max(min(request['base_delay_ms'] << i, request['max_delay_ms']), row['retry_after_ms'])
        remaining = request['timeout_ms'] - elapsed
        delays.append(min(delay, remaining))
        elapsed += delays[-1]
        if delay >= remaining:
            status = 'timeout'; break
    return {'status': status, 'attempts': attempts, 'elapsed_ms': elapsed, 'delays_ms': delays}


def cases_for(task):
    randomizer = random.Random(20261209)
    examples = json.loads(task.initial.get('examples.json', b'[]'))
    cases = [row['request'] for row in examples]
    if task.id in ADVANCED:
        suite = ADVANCED[task.id]
        cases.extend(suite.cases(randomizer))
        reference = suite.expected
    elif task.id == 'stream-usage':
        for count in range(18):
            rows = []
            for _ in range(count):
                total, offered = randomizer.randrange(2000), randomizer.randrange(100)
                rows.append(dict(prompt_total=total, reused=randomizer.randrange(total + 1), generated=randomizer.randrange(300),
                                 draft_offered=offered, draft_accepted=randomizer.randrange(offered + 1),
                                 prompt_ms=randomizer.randrange(0, 10000) / 10, decode_ms=randomizer.randrange(0, 10000) / 10))
            cases.append({'rows': rows})
        seed = dict(prompt_total=20, reused=4, generated=8, draft_offered=4, draft_accepted=2, prompt_ms=10, decode_ms=20)
        for key, value in [('prompt_total', -1), ('generated', True), ('reused', 21), ('draft_accepted', 5),
                           ('prompt_ms', -0.1), ('decode_ms', False), ('prompt_total', 20.0)]:
            cases.append({'rows': [dict(seed, **{key: value})]})
        cases += [{'rows': [dict(seed, reused=20, prompt_ms=0, decode_ms=0, draft_offered=0, draft_accepted=0)]}]
        reference = expected_usage
    elif task.id == 'admission':
        for _ in range(30):
            capacity = randomizer.randrange(3, 30)
            events = []
            for _ in range(30):
                op = randomizer.choice(['submit', 'submit', 'finish', 'cancel'])
                events.append(dict(op=op, id=randomizer.choice('abcde'), **({'tokens': randomizer.randrange(1, capacity + 1)} if op == 'submit' else {})))
            cases.append(dict(capacity=capacity, max_running=randomizer.randrange(1, 5), events=events))
        for key, value in [('capacity', 0), ('capacity', True), ('max_running', -1), ('max_running', 1.5)]:
            cases.append({**dict(capacity=10, max_running=2, events=[]), key: value})
        for event in [dict(op='submit', id='x', tokens=True), dict(op='submit', id='x', tokens=11),
                      dict(op='unknown', id='x'), dict(op='cancel', id='')]:
            cases.append(dict(capacity=10, max_running=2, events=[event]))
        reference = expected_admission
    else:
        for _ in range(48):
            maximum = randomizer.randrange(1, 6)
            cases.append(dict(max_attempts=maximum, timeout_ms=randomizer.randrange(1, 120),
                              base_delay_ms=randomizer.randrange(0, 15), max_delay_ms=randomizer.randrange(0, 30),
                              responses=[dict(ok=randomizer.randrange(4) == 0, retryable=randomizer.randrange(5) != 0,
                                              latency_ms=randomizer.randrange(0, 30), retry_after_ms=randomizer.randrange(0, 40))
                                         for _ in range(maximum + 2)]))
        base = dict(max_attempts=1, timeout_ms=10, base_delay_ms=0, max_delay_ms=0,
                    responses=[dict(ok=True, retryable=True, latency_ms=10, retry_after_ms=0)])
        cases.append(base)
        for key, value in [('max_attempts', 0), ('timeout_ms', True), ('base_delay_ms', -1), ('max_delay_ms', 0.5)]:
            cases.append({**base, key: value})
        cases.append({**base, 'responses': [dict(base['responses'][0], latency_ms=-1)]})
        cases.append({**base, 'responses': []})
        reference = expected_retry
    expected = []
    for case in cases:
        try:
            expected.append({'value': reference(case)})
        except ValueError:
            expected.append({'error': 'ValueError'})
    return cases, expected


def matches(task_id, expected, actual):
    if task_id in ADVANCED:
        # Discrete state: even nested counters and identifiers must be exact.
        return encoded(expected) == encoded(actual)
    return equivalent(expected, actual) and output_types(task_id, actual)


def output_types(task_id, envelope):
    if not isinstance(envelope, dict) or 'value' not in envelope:
        return True
    value = envelope['value']
    if not isinstance(value, dict):
        return False
    keys = {'stream-usage': ('fresh', 'reused', 'generated', 'draft_offered', 'draft_accepted'),
            'admission': ('used',), 'retry-debug': ('attempts', 'elapsed_ms')}[task_id]
    if any(type(value.get(key)) is not int for key in keys):
        return False
    return task_id != 'retry-debug' or (isinstance(value.get('delays_ms'), list) and
                                      all(type(x) is int for x in value['delays_ms']))


def check(task, files, sandbox, timeout=20):
    started = time.monotonic()
    illegal = task.illegal_changes(files)
    if illegal:
        return {'ok': False, 'tests_pass': False, 'tests_run': 0, 'reason': 'protected_files_changed',
                'paths': illegal, 'wall_s': time.monotonic() - started}
    if task.id == 'cache-audit':
        try:
            report = strict_json(files.get('analysis.json', b''))
            expected = strict_json(task.reference['analysis.json'])
            if not isinstance(report, dict):
                raise ValueError('report must be an object')
            if isinstance(report.get('evidence'), list):
                report['evidence'] = sorted(report['evidence'], key=lambda x: str(x.get('file', '')))
            expected['evidence'] = sorted(expected['evidence'], key=lambda x: x['file'])
            prediction_ok = equivalent(report.get('prediction'), expected['prediction'])
            failures = [key for key in expected if not equivalent(report.get(key), expected[key])]
            if set(report) != set(expected):
                failures.append('report_fields')
            for evidence in report.get('evidence', []):
                text = task.initial.get(evidence.get('file'), b'').decode().splitlines()
                line = evidence.get('line')
                if type(line) is not int or line < 1 or line > len(text) or text[line - 1] != evidence.get('text'):
                    failures.append('source_evidence')
            return {'ok': not failures, 'tests_pass': prediction_ok, 'tests_run': len(expected),
                    'failed_claims': sorted(set(failures)), 'wall_s': time.monotonic() - started}
        except (ValueError, TypeError, AttributeError, UnicodeError) as exc:
            return {'ok': False, 'tests_pass': False, 'tests_run': 0, 'reason': 'invalid_analysis',
                    'detail': str(exc)[:200], 'wall_s': time.monotonic() - started}
    cases, expected = cases_for(task)
    # Preserve reordered duplicate packets in the journal instead of sorting keys.
    payload = {'cases': cases}
    stdin = (json.dumps(payload, allow_nan=False, separators=(',', ':')).encode()
             if task.id == 'spec-journal' else encoded(payload))
    result = sandbox.run(files, ['python3', '-I', '-B', '/work/task/runner.py'], stdin=stdin, timeout=timeout)
    if result['workspace'] != files:
        return {'ok': False, 'tests_pass': False, 'tests_run': len(cases), 'reason': 'candidate_modified_workspace_during_oracle',
                'wall_s': time.monotonic() - started}
    try:
        observed = strict_json(result['stdout'])
        if result['exit_code'] != 0 or set(observed) != {'results'} or len(observed['results']) != len(expected):
            raise ValueError('candidate protocol shape/exit mismatch')
        failures = [{'index': i, 'input': cases[i], 'expected': want, 'actual': got}
                    for i, (want, got) in enumerate(zip(expected, observed['results']))
                    if not matches(task.id, want, got)]
        passed = not failures
        visible = failures
        if task.id in ADVANCED:
            # Keep the check tool useful without handing out the held-out answers.
            public = len(strict_json(task.initial['examples.json']))
            visible = [failure for failure in failures if failure['index'] < public]
        return {'ok': passed, 'tests_pass': passed, 'tests_run': len(cases), 'failures': visible[:3],
                'failed_count': len(failures), 'wall_s': time.monotonic() - started}
    except (ValueError, KeyError, TypeError) as exc:
        return {'ok': False, 'tests_pass': False, 'tests_run': len(cases), 'reason': 'candidate_protocol',
                'detail': str(exc), 'stderr': result['stderr'][:1000], 'wall_s': time.monotonic() - started}
