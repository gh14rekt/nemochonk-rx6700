#!/usr/bin/env python3
"""Live task TTCR and separate exact-request replay through GCNStrata HTTP."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import signal
import sys
import time

from common import digest, encoded, strict_json, write_json
from feedback import shell_feedback
from oracle import ROOT, TASK_IDS, check, load_task
from protocol import Client, INFO_FIELDS, canonical_message, idle_metrics, observe_turn
from sandbox import BoundaryError, Sandbox, workspace_digest

SYSTEM = '''You are a coding agent completing a bounded repository task. Inspect the actual files, choose your own actions, and deliver the requested artifact. The shell tool runs only in a disposable CPU Linux sandbox with a persistent file snapshot, no external network, no secrets, no host access, and no persistent background processes. Only the task's permitted files may change. Use shell to inspect, edit, and run visible tests. The check tool applies an independent oracle outside your code; printed test success is not a substitute. Correct failing cases within the remaining task budget. Do not edit protected tests or task requirements. Do not claim completion without a correct artifact. Tool wall times are measured separately and are never included in tool results shown to you.'''
TOOLS = [
    {'type': 'function', 'function': {'name': 'shell', 'description': 'Run a chosen POSIX shell command inside the isolated task workspace. Files persist; processes do not.',
     'parameters': {'type': 'object', 'properties': {'command': {'type': 'string'}}, 'required': ['command'], 'additionalProperties': False}}},
    {'type': 'function', 'function': {'name': 'check', 'description': 'Independently check the current artifact against the task requirements and regression cases.',
     'parameters': {'type': 'object', 'properties': {}, 'required': [], 'additionalProperties': False}}},
]
MAX_COMPLETION_TOKENS = 32768  # live and frozen replay share one admission limit
DEFAULT_LIMITS = dict(max_turns=12, max_tools=24, max_tokens=4096, max_output_tokens=16384,
                      task_timeout=900.0, request_timeout=240.0, tool_timeout=20.0)
DEFAULT_SAMPLING = dict(temperature=0.0, top_k=1, top_p=1.0, min_p=0.0,
                        repetition_penalty=1.0, frequency_penalty=0.0, presence_penalty=0.0,
                        seed=1234, reasoning_effort='low')


def validate_request(body):
    expected = {'model', 'messages', 'tools', 'tool_choice', 'stream', 'stream_options', 'max_tokens', *DEFAULT_SAMPLING}
    if (not isinstance(body, dict) or set(body) != expected or body['tools'] != TOOLS or
            body['tool_choice'] != 'auto' or body['stream'] is not True or body['stream_options'] != {'include_usage': True} or
            type(body['max_tokens']) is not int or not 1 <= body['max_tokens'] <= MAX_COMPLETION_TOKENS or
            not isinstance(body['model'], str) or not isinstance(body['messages'], list)):
        raise ValueError('replay accepts only ordinary frozen harness requests; no server-side tools or policy overrides')
    for message in body['messages']:
        if (not isinstance(message, dict) or message.get('role') not in ('system', 'user', 'assistant', 'tool') or
                message.get('content') is not None and not isinstance(message['content'], str)):
            raise ValueError('only ordinary text/tool history is supported')


def implementation_identity():
    return digest({p.name: digest(p.read_bytes()) for p in sorted(ROOT.glob('*.py'))})


def identity_file(path):
    value = strict_json(Path(path).read_bytes())
    fields = {'source_commit': 40, 'elf_sha256': 64, 'config_sha256': 64}
    if not isinstance(value, dict) or set(value) != set(fields) or any(
            not isinstance(value[k], str) or not re.fullmatch('[0-9a-f]{' + str(n) + '}', value[k]) for k, n in fields.items()):
        raise ValueError('identity requires only full source_commit, elf_sha256 and config_sha256')
    return value


def public_policy(metrics):
    return {k: metrics['engine'].get(k) for k in INFO_FIELDS}


def tool_arguments(name, raw):
    args = strict_json(raw) if isinstance(raw, str) else raw
    if not isinstance(args, dict):
        raise ValueError('tool arguments must be an object')
    if name == 'check' and args == {}:
        return args
    if name == 'shell' and set(args) == {'command'} and isinstance(args['command'], str):
        value = args['command']
        if value.strip() and '\x00' not in value and len(value.encode()) <= 16384:
            return args
    raise ValueError('unknown tool or invalid arguments')


def aggregate(turns):
    fields = ('fresh_tokens', 'reused_tokens', 'output_tokens', 'engine_generated', 'prefill_ms', 'decode_ms',
              'draft_offered', 'draft_accepted', 'http_s')
    totals = {key: sum(row[key] for row in turns) for key in fields}
    totals['pp_tps'] = 1000 * totals['fresh_tokens'] / totals['prefill_ms'] if totals['prefill_ms'] else None
    totals['tg_tps'] = 1000 * totals['engine_generated'] / totals['decode_ms'] if totals['decode_ms'] else None
    totals['mtp_acceptance'] = totals['draft_accepted'] / totals['draft_offered'] if totals['draft_offered'] else None
    totals['reasoning_recoveries'] = sum(row['history'].get('reasoning_recoveries') or 0 for row in turns)
    return totals


def attempt(task, client, sandbox, model, sampling, limits, directory, replay_rows):
    directory.mkdir(parents=True, exist_ok=False, mode=0o700)
    files = dict(task.initial)
    messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': task.prompt}]
    result = {'task_id': task.id, 'category': task.category, 'task_sha256': task.identity,
              'status': 'running', 'reason': None, 'ttcr_s': None, 'time_to_tests_pass_s': None,
              'turns': [], 'tool_calls': 0, 'tool_argument_errors': 0, 'tool_s': 0.0, 'incomplete_request': False}
    started, verified, verified_at = time.monotonic(), None, None
    deadline = started + limits['task_timeout']
    trajectory = []
    task_policy = None
    turn_dir = None

    def request_failure(exc):
        if turn_dir is not None and result['incomplete_request']:
            detail = {'status': result['status'], 'error': type(exc).__name__, 'detail': str(exc)[:400]}
            if getattr(exc, 'http_error', None) is not None:
                detail['http'] = exc.http_error
            write_json(turn_dir / 'error.json', detail)

    def remaining(cap):
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError('task deadline')
        return min(cap, left)

    def run_oracle():
        nonlocal verified, verified_at
        outcome = check(task, files, sandbox, remaining(limits['tool_timeout']))
        remaining(limits['tool_timeout'])
        if outcome['tests_pass'] and result['time_to_tests_pass_s'] is None:
            result['time_to_tests_pass_s'] = time.monotonic() - started
        if outcome['ok']:
            verified, verified_at = workspace_digest(files), time.monotonic() - started
        return outcome

    try:
        for index in range(limits['max_turns']):
            remaining(limits['request_timeout'])
            before = idle_metrics(client)
            if task_policy is None:
                task_policy = public_policy(before)
            elif task_policy != public_policy(before):
                raise RuntimeError('runtime policy changed between task turns')
            available = limits['max_output_tokens'] - sum(x['output_tokens'] for x in result['turns'])
            if available <= 0:
                result.update(status='failure', reason='output_token_budget')
                break
            body = {'model': model, 'messages': messages, 'tools': TOOLS, 'tool_choice': 'auto',
                    'stream': True, 'stream_options': {'include_usage': True}, 'max_tokens': min(limits['max_tokens'], available), **sampling}
            # Freeze before messages is extended; exact replay consumes these bytes.
            frozen_body = strict_json(encoded(body))
            validate_request(frozen_body)
            turn_dir = directory / ('turn-%02d' % (index + 1))
            # Persist before POST, including requests refused before SSE begins.
            write_json(turn_dir / 'request.json', frozen_body)
            result['incomplete_request'] = True
            response = client.completion(frozen_body, remaining(limits['request_timeout']))
            after = idle_metrics(client)
            observation = observe_turn(response, before, after)
            result['incomplete_request'] = False
            observation.update(index=index + 1, finish_reason=response['finish_reason'],
                               request_sha256=response['request_sha256'], output_sha256=digest(canonical_message(response['message'])))
            result['turns'].append(observation)
            replay_rows.append({'task_id': task.id, 'index': index + 1, 'request': frozen_body,
                                'request_sha256': response['request_sha256'],
                                'expected_message': canonical_message(response['message']),
                                'expected_usage': response['usage'], 'expected_observation': observation})
            write_json(turn_dir / 'response.json', response)
            remaining(limits['tool_timeout'])
            if sum(x['output_tokens'] for x in result['turns']) > limits['max_output_tokens']:
                result.update(status='failure', reason='output_token_budget')
                break
            message = response['message']
            messages.append(message)
            trajectory.append({'assistant': canonical_message(message), 'finish_reason': response['finish_reason']})
            calls = message.get('tool_calls', [])
            if response['finish_reason'] == 'length':
                result.update(status='failure', reason='completion_token_limit')
                break
            if not calls:
                tool_start = time.monotonic()
                outcome = run_oracle()
                result['tool_s'] += time.monotonic() - tool_start
                write_json(turn_dir / 'final-oracle.json', outcome)
                result.update(status='success' if outcome['ok'] else 'failure',
                              reason=None if outcome['ok'] else 'model_stopped_with_incorrect_artifact')
                break
            if response['finish_reason'] != 'tool_calls':
                raise ValueError('tool calls without matching finish reason')
            for tool_index, call in enumerate(calls):
                if result['tool_calls'] >= limits['max_tools']:
                    result.update(status='failure', reason='tool_budget')
                    break
                result['tool_calls'] += 1
                tool_start = time.monotonic()
                name = call['function']['name']
                raw_output = None
                try:
                    args = tool_arguments(name, call['function']['arguments'])
                    if name == 'shell':
                        executed = sandbox.shell(files, args['command'], remaining(limits['tool_timeout']))
                        raw_output = {key: executed[key] for key in ('stdout', 'stderr')}
                        files = executed['workspace']
                        if task.illegal_changes(files):
                            raise BoundaryError('protected task files changed')
                        visible = {'exit_code': executed['exit_code'], 'stdout': executed['stdout'][:12000],
                                   'stderr': executed['stderr'][:4000],
                                   'output_truncated': len(executed['stdout']) > 12000 or len(executed['stderr']) > 4000}
                    else:
                        outcome = run_oracle()
                        visible = {k: v for k, v in outcome.items() if k != 'wall_s'}
                except ValueError as exc:
                    visible = {'tool_error': str(exc)}
                    result['tool_argument_errors'] += 1
                elapsed = time.monotonic() - tool_start
                result['tool_s'] += elapsed
                remaining(limits['tool_timeout'])
                model_visible = visible
                record = {'name': name, 'arguments': call['function']['arguments'], 'result': visible,
                          'wall_s': elapsed, 'workspace_sha256': workspace_digest(files)}
                if name == 'shell':
                    model_visible, record['feedback_normalization'] = shell_feedback(visible)
                    if raw_output is not None:
                        record['raw_output'] = raw_output
                record['model_result'] = model_visible
                write_json(turn_dir / ('tool-%02d.json' % (tool_index + 1)), record)
                messages.append({'role': 'tool', 'tool_call_id': call['id'], 'content': encoded(model_visible).decode().strip()})
                trajectory.append({'tool': name, 'result': model_visible})
            if result['status'] == 'failure':
                break
            if verified == workspace_digest(files):
                result.update(status='success', reason=None)
                break
            write_json(directory / 'summary.json', result)
        if result['status'] == 'running':
            result.update(status='failure', reason='turn_budget')
    except TimeoutError as exc:
        result.update(status='timeout', reason=type(exc).__name__, detail=str(exc)[:400])
        request_failure(exc)
    except Exception as exc:
        result.update(status='failure', reason=type(exc).__name__, detail=str(exc)[:400])
        request_failure(exc)
    result['wall_s'] = time.monotonic() - started
    result['ttcr_s'] = verified_at if result['status'] == 'success' else None
    result['trajectory_sha256'] = digest(trajectory)
    result['final_workspace_sha256'] = workspace_digest(files)
    result['totals'] = aggregate(result['turns'])
    result['totals']['counts_complete'] = not result['incomplete_request']
    write_json(directory / 'trajectory.json', trajectory)
    write_json(directory / 'final-artifacts.json', {p: files[p].decode('utf-8', errors='replace') for p in task.allowed if p in files})
    write_json(directory / 'summary.json', result)
    print(json.dumps({k: result[k] for k in ('task_id', 'status', 'reason', 'ttcr_s', 'wall_s')}, sort_keys=True), flush=True)
    return result


def qualify(args):
    sandbox = Sandbox(args.image)
    record = {'schema': 1, 'kind': 'agentops-cpu-qualification', 'implementation_sha256': implementation_identity(),
              'image_sha256': sandbox.image, 'status': 'RUNNING', 'tasks': []}
    write_json(args.out / 'qualification.json', record)
    for name in args.tasks.split(','):
        task = load_task(name)
        initial, reference = check(task, task.initial, sandbox), check(task, task.reference, sandbox)
        row = {'task_id': name, 'task_sha256': task.identity, 'initial_fails': not initial['ok'],
               'reference_passes': reference['ok'], 'reference_tests': reference['tests_run']}
        record['tasks'].append(row)
        write_json(args.out / 'qualification.json', record)
        if not row['initial_fails'] or not row['reference_passes']:
            raise ValueError('bad/reference qualification failed: ' + name)
    record['status'] = 'PASS'
    write_json(args.out / 'qualification.json', record)
    return record


def live(args):
    qualified = strict_json(args.qualification.read_bytes())
    sandbox = Sandbox(args.image)
    tasks = [load_task(name) for name in args.tasks.split(',')]
    expected = {task.id: task.identity for task in tasks}
    actual = {row['task_id']: row['task_sha256'] for row in qualified.get('tasks', [])
              if row.get('initial_fails') and row.get('reference_passes')}
    if (qualified.get('kind') != 'agentops-cpu-qualification' or qualified.get('status') != 'PASS' or
            qualified.get('image_sha256') != sandbox.image or qualified.get('implementation_sha256') != implementation_identity() or
            any(actual.get(key) != value for key, value in expected.items())):
        raise ValueError('matching CPU bad/reference qualification required for image, implementation and tasks')
    client = Client(args.base_url, os.environ.get(args.key_env, ''))
    key_required(args)
    metrics = idle_metrics(client)
    sampling = dict(DEFAULT_SAMPLING, seed=args.seed, reasoning_effort=args.reasoning_effort)
    limits = {key: getattr(args, key) for key in DEFAULT_LIMITS}
    record = {'schema': 1, 'kind': 'agentops-live', 'identity': identity_file(args.identity),
              'identity_scope': 'operator bindings; verify against the caller\'s live operational receipt',
              'implementation_sha256': implementation_identity(), 'image_sha256': sandbox.image,
              'runtime_policy': public_policy(metrics), 'model': args.model, 'sampling': sampling, 'limits': limits,
              'tasks': expected, 'status': 'RUNNING', 'results': [],
              'clock_scope': 'TTCR from task request construction through independent acceptance; includes HTTP and tools'}
    replay_rows = []
    write_json(args.out / 'run.json', record)
    for task in tasks:
        if public_policy(idle_metrics(client)) != record['runtime_policy']:
            raise RuntimeError('runtime policy changed between tasks')
        record['results'].append(attempt(task, client, sandbox, args.model, sampling, limits,
                                         args.out / 'private' / task.id, replay_rows))
        write_json(args.out / 'run.json', record)
        write_json(args.out / 'private/replay.json', {'schema': 1, 'kind': 'agentops-exact-http-requests',
                   'tasks': expected, 'sampling': sampling, 'limits': limits, 'rows': replay_rows})
    record['status'] = 'PASS' if all(row['status'] == 'success' for row in record['results']) else 'FAIL'
    record['total_ttcr_s'] = sum(row['ttcr_s'] for row in record['results']) if record['status'] == 'PASS' else None
    record['total_wall_s'] = sum(row['wall_s'] for row in record['results'])
    write_json(args.out / 'run.json', record)
    return record


def key_required(args):
    if not os.environ.get(args.key_env, '') and not args.allow_no_key:
        raise ValueError('operator API-key environment variable is empty')


def replay(args):
    if args.record.stat().st_size > 64 << 20:
        raise ValueError('replay package limit')
    package = strict_json(args.record.read_bytes())
    if package.get('schema') != 1 or package.get('kind') != 'agentops-exact-http-requests' or not package.get('rows'):
        raise ValueError('wrong replay package')
    if len(package['rows']) > 256:
        raise ValueError('replay request-count limit')
    key_required(args)
    client = Client(args.base_url, os.environ.get(args.key_env, ''))
    witness = strict_json(args.input_witness.read_bytes()) if args.input_witness else None
    identity = identity_file(args.identity)
    if witness and (witness.get('schema') != 1 or witness.get('kind') != 'agentops-rendered-input-witness' or
                    witness.get('package_sha256') != digest(package) or witness.get('config_sha256') != identity['config_sha256']):
        raise ValueError('input witness does not bind this package and selected configuration')
    witnesses = {row['request_sha256']: row for row in witness['rows']} if witness else {}
    if witness:
        for row in witness['rows']:
            if (not re.fullmatch('[0-9a-f]{64}', row.get('token_ids_sha256', '')) or type(row.get('token_count')) is not int or
                    row['token_count'] < 1 or witnesses[row['request_sha256']] != row):
                raise ValueError('invalid/conflicting input token witness')
    record = {'schema': 1, 'kind': 'agentops-replay', 'identity': identity,
              'identity_scope': 'operator bindings; verify against the caller\'s live operational receipt',
              'implementation_sha256': implementation_identity(), 'package_sha256': digest(package),
              'tasks': package['tasks'], 'sampling': package['sampling'], 'limits': package['limits'],
              'runtime_policy': public_policy(idle_metrics(client)), 'rows': [], 'status': 'RUNNING',
              'input_scope': 'exact HTTP request bytes; no raw token-ID claim' if not witness else 'CPU-rendered token-ID witness plus identical HTTP request bytes',
              'input_witness_sha256': digest(witness) if witness else None,
              'semantic_success': None, 'ttcr_s': None}
    write_json(args.out / 'run.json', record)
    for row in package['rows']:
        body = row['request']
        validate_request(body)
        if digest(encoded(body)) != row['request_sha256']:
            raise ValueError('recorded request identity changed')
        if witness and row['request_sha256'] not in witnesses:
            raise ValueError('request missing from input-ID witness')
        before = idle_metrics(client)
        if public_policy(before) != record['runtime_policy']:
            raise RuntimeError('runtime policy changed between replay requests')
        response = client.completion(body, args.request_timeout)
        observation = observe_turn(response, before, idle_metrics(client))
        if witness and witnesses[row['request_sha256']]['token_count'] != response['usage']['prompt_tokens']:
            raise ValueError('rendered token count differs from actual HTTP input')
        expected = row['expected_observation']
        observation.update(task_id=row['task_id'], index=row['index'], request_sha256=row['request_sha256'],
                           input_ids_sha256=witnesses[row['request_sha256']]['token_ids_sha256'] if witness else None,
                           application_exact=canonical_message(response['message']) == row['expected_message'],
                           usage_exact=response['usage'] == row['expected_usage'],
                           counters_exact=all(observation[k] == expected[k] for k in
                               ('fresh_tokens', 'reused_tokens', 'output_tokens', 'engine_generated', 'draft_offered', 'draft_accepted')))
        record['rows'].append(observation)
        write_json(args.out / 'private' / ('response-%04d.json' % len(record['rows'])), response)
        write_json(args.out / 'run.json', record)
    record['status'] = 'PASS' if all(row['application_exact'] and row['usage_exact'] and row['counters_exact'] for row in record['rows']) else 'MISMATCH'
    record['totals'] = aggregate(record['rows'])
    write_json(args.out / 'run.json', record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='mode', required=True)
    for name in ('qualify', 'live', 'replay'):
        command = commands.add_parser(name)
        command.add_argument('--out', type=Path, required=True)
        if name != 'replay':
            command.add_argument('--image', required=True, help='preinstalled trusted CPU Python image; no automatic pull')
            command.add_argument('--tasks', default=','.join(TASK_IDS))
        if name != 'qualify':
            command.add_argument('--base-url', default='http://127.0.0.1:8080/v1')
            command.add_argument('--key-env', default='STRATA_API_KEY')
            command.add_argument('--allow-no-key', action='store_true', help='explicitly permit an unauthenticated test endpoint')
            command.add_argument('--identity', type=Path, required=True)
    live_parser = commands.choices['live']
    live_parser.add_argument('--qualification', type=Path, required=True)
    live_parser.add_argument('--model', required=True)
    live_parser.add_argument('--seed', type=int, default=1234)
    live_parser.add_argument('--reasoning-effort', choices=('none', 'low', 'medium', 'high', 'xhigh'), default='low')
    for name, value in DEFAULT_LIMITS.items():
        live_parser.add_argument('--' + name.replace('_', '-'), type=type(value), default=value)
    commands.choices['replay'].add_argument('--record', type=Path, required=True)
    commands.choices['replay'].add_argument('--input-witness', type=Path)
    commands.choices['replay'].add_argument('--request-timeout', type=float, default=240.0)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('fresh output directory required')
    if args.mode != 'replay':
        selected = args.tasks.split(',')
        if len(set(selected)) != len(selected) or any(task not in TASK_IDS for task in selected):
            parser.error('unknown/duplicate tasks')
    if args.mode == 'live':
        bounds = {'max_turns': (1, 64), 'max_tools': (1, 128), 'max_tokens': (1, MAX_COMPLETION_TOKENS),
                  'max_output_tokens': (1, 131072), 'task_timeout': (1, 7200),
                  'request_timeout': (1, 1800), 'tool_timeout': (1, 120)}
        if any(not lo <= getattr(args, key) <= hi for key, (lo, hi) in bounds.items()) or not 1 <= args.seed < 2 ** 31:
            parser.error('task/sampling budgets outside supported bounds')
    args.out.mkdir(parents=True, mode=0o700)
    def interrupted(signum, _frame):
        raise KeyboardInterrupt('signal ' + str(signum))
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, interrupted)
    try:
        result = {'qualify': qualify, 'live': live, 'replay': replay}[args.mode](args)
        print(json.dumps({'kind': result['kind'], 'status': result['status']}, sort_keys=True))
        return 0 if result['status'] == 'PASS' else 1
    except BaseException as exc:
        detail = {'status': 'FAIL', 'error': type(exc).__name__, 'detail': str(exc)[:600]}
        if getattr(exc, 'http_error', None) is not None:
            detail['http'] = exc.http_error
        write_json(args.out / 'failed.json', detail)
        if (args.out / 'run.json').exists():
            partial = strict_json((args.out / 'run.json').read_bytes())
            partial.update(status='FAIL', fatal_error=type(exc).__name__)
            write_json(args.out / 'run.json', partial)
        if (args.out / 'qualification.json').exists():
            partial = strict_json((args.out / 'qualification.json').read_bytes())
            partial.update(status='FAIL', fatal_error=type(exc).__name__)
            write_json(args.out / 'qualification.json', partial)
        print(json.dumps({'status': 'FAIL', 'error': type(exc).__name__, 'detail': str(exc)[:200]}))
        return 130 if isinstance(exc, KeyboardInterrupt) else 1


if __name__ == '__main__':
    sys.exit(main())
