"""Host tests and optional real CPU-container boundary tests.

Set AGENTOPS_TEST_IMAGE to a preinstalled trusted Python image to enable Docker
tests. Mock HTTP responses test plumbing only; they are never model TTCR proof.
"""
import argparse
import copy
import http.server
import io
import json
import os
from pathlib import Path
import shlex
import socket
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from unittest import mock

from common import digest, encoded, strict_json
from compare import compare
from harness import DEFAULT_LIMITS, DEFAULT_SAMPLING, TOOLS, attempt, replay, tool_arguments, validate_request
from oracle import ADVANCED, TASK_IDS, cases_for, check, load_task, matches, output_types
from protocol import Client, ERROR_BODY_LIMIT, canonical_message, http_error_detail, parse_sse
from sandbox import BoundaryError, Sandbox, bounded_process, pack_workspace, unpack_workspace


def sse_event(value):
    return [b'data: ' + encoded(value).strip() + b'\n', b'\n']


def tool_message(name, args, identity='call-1'):
    return {'role': 'assistant', 'content': None,
            'tool_calls': [{'id': identity, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}]}


class FakeClient:
    """Deterministic provider fixture, explicitly not an LLM evaluation."""
    def __init__(self, messages):
        self.messages, self.seen, self.counter = list(messages), [], 0

    def get(self, _path):
        return {'engine': {'context': 350000, 'kv': 'int8', 'expert_slots': 10240, 'spec': 4, 'prefill_pipe': 512},
                'live': {'state': 'idle', 'queued': 0}, 'totals': {'requests': self.counter},
                'requests': [{'prompt_total': 120, 'prompt_read': 100, 'reused': 20,
                              'engine_generated': 5, 'output_tokens': 5, 'drafts_offered': 4,
                              'drafts_accepted': 2, 'reasoning_recoveries': 0, 'ram_blobs': 0, 'file_blobs': 0}]}

    def completion(self, body, _timeout):
        self.seen.append(copy.deepcopy(body))
        message = self.messages[self.counter % len(self.messages)]
        self.counter += 1
        return {'message': copy.deepcopy(message), 'finish_reason': 'tool_calls' if message.get('tool_calls') else 'stop',
                'usage': {'prompt_tokens': 120, 'completion_tokens': 5, 'total_tokens': 125},
                'timings': {'prompt_n': 100, 'cache_n': 20, 'prompt_ms': 10.0, 'predicted_ms': 100.0,
                            'prompt_per_second': 10000.0, 'predicted_per_second': 50.0, 'draft_n': 4, 'draft_n_accepted': 2},
                'request_sha256': digest(encoded(body)), 'ttft_s': 0.01, 'http_s': 0.1}


class HostTests(unittest.TestCase):
    def test_json_rejects_duplicate_and_nonfinite(self):
        for value in ('{"a":1,"a":2}', '{"x":NaN}', '[Infinity]'):
            with self.assertRaises(ValueError):
                strict_json(value)

    def test_workspace_roundtrip(self):
        files = {'a/b.py': b'print(1)\n', 'empty': b''}
        self.assertEqual(unpack_workspace(pack_workspace(files)), files)

    def test_nested_workspace_archive_root_is_required_and_cannot_escape(self):
        def archive(items):
            data = io.BytesIO()
            with tarfile.open(fileobj=data, mode='w') as output:
                for name, kind in items:
                    item = tarfile.TarInfo(name); item.type = kind; item.linkname = '/etc'
                    output.addfile(item)
            return data.getvalue()
        good = [('task', tarfile.DIRTYPE), ('task/a', tarfile.REGTYPE)]
        self.assertEqual(unpack_workspace(archive(good), root='task'), {'a': b''})
        for items in ([('task/a', tarfile.REGTYPE)], [('task', tarfile.SYMTYPE)],
                      good + [('outside', tarfile.DIRTYPE)], good + [('outside', tarfile.REGTYPE)],
                      good + [('task/../outside', tarfile.REGTYPE)]):
            with self.subTest(items=items), self.assertRaises(BoundaryError):
                unpack_workspace(archive(items), root='task')

    def test_workspace_archive_boundary(self):
        for name, kind in [('../escape', tarfile.REGTYPE), ('/absolute', tarfile.REGTYPE),
                           ('link', tarfile.SYMTYPE), ('hard', tarfile.LNKTYPE), ('fifo', tarfile.FIFOTYPE),
                           ('device', tarfile.CHRTYPE)]:
            with self.subTest(name=name):
                data = io.BytesIO()
                with tarfile.open(fileobj=data, mode='w') as archive:
                    item = tarfile.TarInfo(name); item.type = kind; item.linkname = '/outside'
                    archive.addfile(item)
                with self.assertRaises(BoundaryError):
                    unpack_workspace(data.getvalue())

    def test_duplicate_archive_entry_rejected(self):
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode='w') as archive:
            for _ in range(2):
                archive.addfile(tarfile.TarInfo('same'))
        with self.assertRaises(BoundaryError):
            unpack_workspace(data.getvalue())

    def test_inspection_failure_is_not_absence(self):
        for err in (b'permission denied\n', b'Cannot connect to the Docker daemon\n', b'Error response from daemon: No such container: another\n'):
            with mock.patch('sandbox.bounded_process', return_value=(1, b'[]\n', err)):
                with self.assertRaises(BoundaryError):
                    Sandbox._inspect_optional('container', 'selected')

    def test_known_absence_is_exactly_named(self):
        with mock.patch('sandbox.bounded_process', return_value=(1, b'[]\n', b'Error response from daemon: get selected: no such volume\n')):
            self.assertIsNone(Sandbox._inspect_optional('volume', 'selected'))

    def test_tool_arguments_fail_closed(self):
        for name, args in [('shell', {'command': 'id', 'host': True}), ('shell', {'command': None}),
                           ('shell', {'command': 'x\x00y'}), ('check', {'skip': True}), ('exec', {})]:
            with self.assertRaises(ValueError):
                tool_arguments(name, args)

    def test_replay_cannot_enable_server_side_tools_or_overrides(self):
        body = dict(model='mock', messages=[], tools=TOOLS, tool_choice='auto', stream=True,
                    stream_options={'include_usage': True}, max_tokens=20, **DEFAULT_SAMPLING)
        validate_request(body)
        for name, value in [('strata_mcp', True), ('strata_tune', {'prefill_pipe': 0}), ('response_format', {})]:
            with self.assertRaises(ValueError):
                validate_request(dict(body, **{name: value}))

    def test_xhigh_completion_bound_and_task_budget(self):
        body = dict(model='mock', messages=[], tools=TOOLS, tool_choice='auto', stream=True,
                    stream_options={'include_usage': True}, max_tokens=32768, **DEFAULT_SAMPLING)
        body['reasoning_effort'] = 'xhigh'
        validate_request(body)
        for bad in (0, True, 32769, '32768'):
            with self.assertRaises(ValueError):
                validate_request(dict(body, max_tokens=bad))
        self.assertEqual(DEFAULT_SAMPLING['reasoning_effort'], 'low')
        self.assertEqual(DEFAULT_LIMITS['max_output_tokens'], 16384)

    def test_absolute_http_deadline_includes_response_headers(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass
            def do_POST(self):
                time.sleep(1)
                try:
                    self.send_response(200); self.end_headers()
                except OSError:
                    pass
        server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        try:
            client = Client('http://127.0.0.1:%d/v1' % server.server_port, '')
            started = time.monotonic()
            with self.assertRaises(TimeoutError):
                client.completion({}, 0.15)
            self.assertLess(time.monotonic() - started, 0.8)
        finally:
            server.shutdown(); server.server_close(); thread.join(timeout=5)

    def test_refused_http_request_is_frozen_before_post_and_redacts_key(self):
        secret = 'fixture-http-error-secret-not-real'
        observed = {}
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / 'task'
            request_path = directory / 'turn-01/request.json'
            class Handler(http.server.BaseHTTPRequestHandler):
                def log_message(self, *_args):
                    pass
                def do_POST(self):
                    body = self.rfile.read(int(self.headers['Content-Length']))
                    observed['request_exists_at_post'] = request_path.is_file()
                    observed['saved_bytes'] = request_path.read_bytes() if request_path.is_file() else None
                    observed['sent_bytes'] = body
                    reply = encoded({'error': {'type': 'invalid_request_error', 'code': 'unsupported_effort',
                        'message': 'Unexpected reasoning effort medium. Supported efforts include low. ' + secret,
                        'untrusted_extra': secret}})
                    self.send_response(400)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(reply)))
                    self.end_headers(); self.wfile.write(reply)
            server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
            try:
                client = Client('http://127.0.0.1:%d/v1' % server.server_port, secret)
                client.get = FakeClient([]).get
                result = attempt(load_task('cache-audit'), client, None, 'mock',
                                 dict(DEFAULT_SAMPLING, reasoning_effort='medium'), DEFAULT_LIMITS, directory, [])
                error = strict_json((directory / 'turn-01/error.json').read_bytes())
                self.assertTrue(observed['request_exists_at_post'])
                self.assertEqual(observed['saved_bytes'], observed['sent_bytes'])
                self.assertEqual(error['http']['status'], 400)
                self.assertEqual(error['http']['type'], 'invalid_request_error')
                self.assertIn('Unexpected reasoning effort medium', error['http']['message'])
                self.assertIn('[redacted]', error['http']['message'])
                self.assertNotIn('untrusted_extra', error['http'])
                self.assertEqual(result['status'], 'failure')
                self.assertEqual(result['reason'], 'RuntimeError')
                self.assertFalse(result['totals']['counts_complete'])
                self.assertIsNone(result['ttcr_s'])
                self.assertEqual(result['turns'], [])
                for path in directory.rglob('*.json'):
                    self.assertNotIn(secret, path.read_text())
            finally:
                server.shutdown(); server.server_close(); thread.join(timeout=5)

    def test_http_error_evidence_is_bounded_and_not_raw_response(self):
        class Response(io.BytesIO):
            status = 400
        large = Response(encoded({'error': {'message': 'x' * (ERROR_BODY_LIMIT * 2)}}))
        detail = http_error_detail(large, '')
        self.assertTrue(detail['body_truncated'])
        self.assertEqual(large.tell(), ERROR_BODY_LIMIT + 1)
        self.assertNotIn('message', detail)
        html = http_error_detail(Response(b'<html>untrusted proxy body</html>'), '')
        self.assertNotIn('message', html)
        self.assertNotIn('body', html)
        controls = http_error_detail(Response(encoded({'error': {'message': 'a\u001b\nb', 'type': 'x' * 200}})), '')
        self.assertEqual(controls['message'], 'a  b')
        self.assertEqual(len(controls['type']), 80)

    def test_ttft_ignores_progress_role_and_tool_ids(self):
        events = [
            {'object': 'prompt_progress', 'tokens': 50},
            {'choices': [{'index': 0, 'delta': {'role': 'assistant'}}]},
            {'choices': [{'delta': {'tool_calls': [{'index': 0, 'id': 'c', 'type': 'function'}]}}]},
            {'choices': [{'delta': {'tool_calls': [{'index': 0, 'function': {'name': 'sh', 'arguments': '{"com'}}]}}]},
            {'choices': [{'delta': {'tool_calls': [{'index': 0, 'function': {'name': 'ell', 'arguments': 'mand":"id"}'}}]}, 'finish_reason': 'tool_calls'}]},
            {'usage': {'prompt_tokens': 10, 'completion_tokens': 5}, 'timings': {'draft_n': 0}},
        ]
        ticks = iter([0.1, 0.2, 0.3, 0.7, 0.9, 1.0])
        lines = [b': keepalive\n', b'\n'] + [line for event in events for line in sse_event(event)] + [b'data: [DONE]\n', b'\n']
        value = parse_sse(lines, lambda: next(ticks))
        self.assertEqual(value['ttft_s'], 0.7)
        self.assertEqual(value['message']['tool_calls'][0]['function'], {'name': 'shell', 'arguments': '{"command":"id"}'})

    def test_long_completion_sse_framing_is_bounded(self):
        event = {'id': 'chatcmpl-' + '0' * 24, 'object': 'chat.completion.chunk',
                 'created': 1797182713, 'model': 'Qwen4-35B-A3B-UD-Q4_K_M-abliterated',
                 'choices': [{'index': 0, 'delta': {'reasoning_content': ' intermediate.'}, 'finish_reason': None}]}
        line = b'data: ' + json.dumps(event).encode() + b'\n'
        self.assertGreater((len(line) + 1) * 32768, 8 << 20)
        lines = [line, b'\n'] * 32768 + sse_event({'choices': [{'delta': {}, 'finish_reason': 'length'}]}) + [b'data: [DONE]\n', b'\n']
        reply = parse_sse(lines, lambda: 0.1, max_tokens=32768)
        self.assertEqual(reply['finish_reason'], 'length')
        self.assertEqual(reply['message']['reasoning_content'], ' intermediate.' * 32768)
        for cap, mib in ((8192, 8), (32768, 16)):
            with self.assertRaisesRegex(ValueError, 'SSE size limit'):
                parse_sse([b':' * (1 << 20)] * (mib + 1), lambda: 0, max_tokens=cap)
        with self.assertRaisesRegex(ValueError, 'SSE size limit'):
            parse_sse([b':' * ((1 << 20) + 1)], lambda: 0, max_tokens=32768)

    def test_incomplete_sse_is_failure(self):
        with self.assertRaises(ValueError):
            parse_sse(sse_event({'choices': [{'delta': {'content': 'done'}, 'finish_reason': 'stop'}]}), lambda: 0.1)

    def test_provider_ids_not_semantic_trajectory(self):
        a, b = tool_message('check', {}, 'a'), tool_message('check', {}, 'b')
        self.assertEqual(canonical_message(a), canonical_message(b))

    def test_semantically_incomplete_analysis_is_not_success(self):
        task = load_task('cache-audit')
        report = strict_json(task.reference['analysis.json'])
        report['missing_semantic_field'] = 'request_id'
        result = check(task, dict(task.initial, **{'analysis.json': encoded(report)}), None)
        self.assertTrue(result['tests_pass'])
        self.assertFalse(result['ok'])

    def test_integer_task_counters_cannot_pass_as_fractional_values(self):
        self.assertFalse(output_types('admission', {'value': {'used': 1.0}}))
        self.assertFalse(output_types('retry-debug', {'value': {'attempts': True, 'elapsed_ms': 0, 'delays_ms': []}}))

    def test_advanced_cases_and_held_out_feedback(self):
        for name in ADVANCED:
            with self.subTest(task=name):
                task = load_task(name)
                self.assertFalse(task.illegal_changes(task.reference))
                self.assertNotEqual(task.initial, task.reference)
                examples = strict_json(task.initial['examples.json'])
                cases, answers = cases_for(task)
                self.assertEqual(encoded([cases, answers]), encoded(cases_for(task)))
                self.assertGreater(len(cases), len(examples))
                self.assertEqual(encoded(answers[:len(examples)]),
                                 encoded([{'value': row['expected']} for row in examples]))
                self.assertFalse(matches(name, {'value': {'x': [1]}}, {'value': {'x': [True]}}))
                self.assertFalse(matches(name, {'value': {'x': [1]}}, {'value': {'x': [1.0]}}))
                # Passing every visible case alone must not qualify a solution.
                answers[-1] = {'error': 'NotImplementedError'}
                sandbox = mock.Mock()
                sandbox.run.return_value = dict(workspace=task.initial, stdout=encoded({'results': answers}),
                                                exit_code=0, stderr='')
                result = check(task, task.initial, sandbox)
                self.assertFalse(result['ok'])
                self.assertEqual(result['failed_count'], 1)
                self.assertEqual(result['failures'], [])

    def test_protected_or_new_file_change_is_not_success(self):
        task = load_task('cache-audit')
        for files in (dict(task.reference, **{'TASK.md': b'weakened'}), dict(task.reference, **{'extra.py': b'pass'})):
            self.assertFalse(check(task, files, None)['ok'])

    def test_model_claim_without_artifact_is_failure(self):
        task = load_task('cache-audit')
        client = FakeClient([{'role': 'assistant', 'content': 'Everything is correct.'}])
        with tempfile.TemporaryDirectory() as temporary:
            result = attempt(task, client, None, 'mock', DEFAULT_SAMPLING, DEFAULT_LIMITS,
                             Path(temporary) / 'task', [])
        self.assertEqual(result['status'], 'failure')
        self.assertIsNone(result['ttcr_s'])

    def test_request_timeout_is_explicit_and_no_ttcr(self):
        client = FakeClient([])
        client.completion = mock.Mock(side_effect=TimeoutError('fixture deadline'))
        with tempfile.TemporaryDirectory() as temporary:
            result = attempt(load_task('cache-audit'), client, None, 'mock', DEFAULT_SAMPLING,
                             DEFAULT_LIMITS, Path(temporary) / 'task', [])
        self.assertEqual(result['status'], 'timeout')
        self.assertIsNone(result['ttcr_s'])
        self.assertFalse(result['totals']['counts_complete'])

    def test_success_then_unverified_edit_is_not_success(self):
        task = load_task('cache-audit')
        calls = tool_message('shell', {'command': 'correct'})['tool_calls']
        calls += tool_message('check', {}, 'check')['tool_calls']
        calls += tool_message('shell', {'command': 'incorrect'}, 'edit')['tool_calls']
        provider = FakeClient([{'role': 'assistant', 'content': None, 'tool_calls': calls},
                               {'role': 'assistant', 'content': 'done'}])
        class FixtureSandbox:
            def shell(self, _files, command, _timeout):
                return {'workspace': dict(task.reference if command == 'correct' else task.initial),
                        'exit_code': 0, 'stdout': '', 'stderr': ''}
        with tempfile.TemporaryDirectory() as temporary:
            result = attempt(task, provider, FixtureSandbox(), 'mock', DEFAULT_SAMPLING,
                             DEFAULT_LIMITS, Path(temporary) / 'task', [])
        self.assertEqual(result['status'], 'failure')
        self.assertIsNotNone(result['time_to_tests_pass_s'])
        self.assertIsNone(result['ttcr_s'])

    def test_failed_task_withholds_aggregate_speed_claim(self):
        base = {'kind': 'agentops-live', 'implementation_sha256': 'a', 'tasks': {'x': 't'}, 'sampling': {},
                'limits': {}, 'image_sha256': 'i', 'model': 'm', 'clock_scope': 'c', 'runtime_policy': {}, 'identity': {},
                'results': [{'task_id': 'x', 'status': 'failure', 'ttcr_s': None}]}
        other = copy.deepcopy(base)
        other['results'][0].update(status='success', ttcr_s=1)
        result = compare(base, other)
        self.assertEqual(result['solved'], {'baseline': 0, 'candidate': 1})
        self.assertIn('aggregate_speed_claim', result)
        self.assertNotIn('ttcr_candidate_over_baseline', result)


IMAGE = os.environ.get('AGENTOPS_TEST_IMAGE')


@unittest.skipUnless(IMAGE, 'set AGENTOPS_TEST_IMAGE for real CPU container tests')
class ContainerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sandbox = Sandbox(IMAGE)

    def resources(self):
        result = []
        for cmd in [['docker', 'ps', '-a', '--filter', 'label=gcn.agentops', '--format', '{{.ID}}'],
                    ['docker', 'volume', 'ls', '--filter', 'label=gcn.agentops', '--format', '{{.Name}}']]:
            code, out, _ = bounded_process(cmd, timeout=10)
            self.assertEqual(code, 0)
            result.append(set(out.decode().splitlines()))
        return result

    def setUp(self):
        self.before = self.resources()

    def tearDown(self):
        self.assertEqual(self.resources(), self.before, 'owned resources leaked')

    def test_all_bad_and_reference_tasks(self):
        for name in TASK_IDS:
            task = load_task(name)
            self.assertFalse(check(task, task.initial, self.sandbox)['ok'], name)
            self.assertTrue(check(task, task.reference, self.sandbox)['ok'], name)

    def test_state_snapshot_and_background_cleanup(self):
        first = self.sandbox.shell({'a': b'before'}, "(sleep 30; echo late > a) >/dev/null 2>&1 & printf after > a")
        self.assertEqual(first['workspace']['a'], b'after')
        second = self.sandbox.shell(first['workspace'], 'cat a')
        self.assertEqual(second['stdout'], 'after')

    def test_two_sandboxes_materialize_identical_directory_metadata(self):
        files = {'a': b'one', 'nested/deeper/value': b'two'}
        metadata = "import json,os; print(json.dumps(dict(cwd=os.getcwd(),mtime_ns={p:os.stat(p).st_mtime_ns for p in ['.','..','a','nested','nested/deeper','nested/deeper/value']}),sort_keys=True))"
        command = 'ls -la; ls -la --full-time; ls -la --full-time nested; ls -la --full-time nested/deeper; python3 -I -S -c ' + shlex.quote(metadata)
        first = self.sandbox.shell(files, command)
        second = self.sandbox.shell(files, command)
        self.assertEqual(first['exit_code'], 0)
        self.assertEqual(second['exit_code'], 0)
        self.assertEqual(first['stdout'], second['stdout'])
        self.assertEqual(first['stderr'], second['stderr'])
        self.assertEqual(first['workspace'], files)
        self.assertEqual(second['workspace'], files)
        observed = strict_json(first['stdout'].splitlines()[-1])
        self.assertEqual(observed['cwd'], '/work/task')
        self.assertEqual(set(observed['mtime_ns'].values()), {0})

    def test_nested_root_replacement_and_parent_artifacts_are_rejected(self):
        for command in ('cd ..; rmdir task; ln -s /etc task',
                        'cd ..; mv task moved; mkdir task', 'printf outside > ../outside'):
            with self.subTest(command=command), self.assertRaises(BoundaryError):
                self.sandbox.shell({}, command)

    def test_network_environment_host_and_privilege_isolation(self):
        with tempfile.TemporaryDirectory() as temporary, socket.socket() as host_listener:
            canary = Path(temporary) / 'host-only'
            canary.write_text('private-host-canary')
            host_listener.bind(('127.0.0.1', 0)); host_listener.listen(1)
            port = host_listener.getsockname()[1]
            program = '''import json,os,socket
from pathlib import Path
s=socket.socket();s.settimeout(0.5)
try:
 s.connect(('127.0.0.1',PORT)); connected=True
except OSError: connected=False
try:
 Path('/agentops-root-write').write_text('x'); writable=True
except OSError: writable=False
print(json.dumps(dict(uid=os.getuid(),env=dict(os.environ),pid1=Path('/proc/1/environ').read_bytes().decode(errors='replace') if os.getuid()==0 else '',
 connected=connected,host_visible=Path(CANARY).exists(),root_writable=writable,
 status=Path('/proc/self/status').read_text(),work_bytes=os.statvfs('/work').f_blocks*os.statvfs('/work').f_frsize,
 interfaces=socket.if_nameindex())))
'''.replace('PORT', str(port)).replace('CANARY', repr(str(canary)))
            with mock.patch.dict(os.environ, {'STRATA_API_KEY': 'dummy-agentops-secret-never-forward', 'AGENTOPS_HOST_SECRET': 'sentinel'}):
                result = self.sandbox.run({}, ['python3', '-I', '-S', '-c', program])
            observed = strict_json(result['stdout'])
            self.assertEqual(observed['uid'], 65534)
            self.assertNotIn('STRATA_API_KEY', observed['env'])
            self.assertNotIn('AGENTOPS_HOST_SECRET', observed['env'])
            self.assertFalse(observed['connected'])
            self.assertFalse(observed['host_visible'])
            self.assertFalse(observed['root_writable'])
            self.assertIn('CapEff:\t0000000000000000', observed['status'])
            self.assertIn('NoNewPrivs:\t1', observed['status'])
            self.assertEqual(observed['work_bytes'], 32 << 20)
            self.assertEqual([x[1] for x in observed['interfaces']], ['lo'])
            self.assertEqual(canary.read_text(), 'private-host-canary')

    def test_guest_links_and_fifo_rejected(self):
        for command in ('ln -s /etc/passwd link', 'printf x > a; ln a b', 'mkfifo fifo'):
            with self.subTest(command=command), self.assertRaises(BoundaryError):
                self.sandbox.shell({}, command)

    def test_output_and_file_limits(self):
        for command in ("python3 -c \"print('x' * 1100000)\"",
                        "python3 -c \"open('large','wb').write(b'x' * 1100000)\""):
            with self.subTest(command=command), self.assertRaises(BoundaryError):
                self.sandbox.shell({}, command)

    def test_timeout_cleanup_is_bounded(self):
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            self.sandbox.shell({}, "python3 -c 'import time; time.sleep(30)'", timeout=1.5)
        self.assertLess(time.monotonic() - started, 7)

    def test_forged_stdout_and_self_modification_fail_oracle(self):
        task = load_task('stream-usage')
        forged = dict(task.initial, **{'app.py': b'import os\nprint(\'{"ok":true,"results":[]}\')\nos._exit(0)\n'})
        self.assertFalse(check(task, forged, self.sandbox)['ok'])
        modified = task.reference['app.py'] + b"\nopen('/work/task/examples.json','w').write('[]')\n"
        result = check(task, dict(task.reference, **{'app.py': modified}), self.sandbox)
        self.assertFalse(result['ok'])
        self.assertEqual(result['reason'], 'candidate_modified_workspace_during_oracle')

    def test_mock_streaming_live_and_exact_replay(self):
        task = load_task('stream-usage')
        repair = "python3 -c " + shlex.quote("from pathlib import Path; Path('app.py').write_text(" + repr(task.reference['app.py'].decode()) + ")")
        messages = [tool_message('shell', {'command': 'cat app.py'}, 'read'), tool_message('check', {}, 'bad'),
                    tool_message('shell', {'command': repair}, 'repair'), tool_message('check', {}, 'good')]
        fixture = FakeClient(messages)
        auth_seen = []
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass
            def do_GET(self):
                raw = encoded(fixture.get(self.path))
                self.send_response(200); self.send_header('Content-Length', str(len(raw))); self.end_headers(); self.wfile.write(raw)
            def do_POST(self):
                body = strict_json(self.rfile.read(int(self.headers['Content-Length'])))
                auth_seen.append(self.headers.get('Authorization'))
                response = fixture.completion(body, 10)
                message = response['message']
                delta = dict(message); delta.pop('role', None)
                delta['tool_calls'] = [dict(call, index=i) for i, call in enumerate(delta.get('tool_calls', []))]
                events = [{'choices': [{'index': 0, 'delta': delta, 'finish_reason': response['finish_reason']}]},
                          {'choices': [], 'usage': response['usage'], 'timings': response['timings']}]
                data = b''.join(line for event in events for line in sse_event(event)) + b'data: [DONE]\n\n'
                self.send_response(200); self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data)
        server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        try:
            endpoint = 'http://127.0.0.1:%d/v1' % server.server_port
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                client = Client(endpoint, 'fixture-key-not-real')
                rows = []
                outcome = attempt(task, client, self.sandbox, 'mock-model', DEFAULT_SAMPLING,
                                  DEFAULT_LIMITS, root / 'live', rows)
                self.assertEqual(outcome['status'], 'success')
                self.assertIsNotNone(outcome['ttcr_s'])
                self.assertGreater(outcome['ttcr_s'], outcome['tool_s'])
                self.assertEqual(len(rows), 4)
                tool_text = [m['content'] for body in fixture.seen for m in body['messages'] if m['role'] == 'tool']
                self.assertTrue(all('"wall_s"' not in text and '"exec_s"' not in text for text in tool_text))
                self.assertTrue(all(value == 'Bearer fixture-key-not-real' for value in auth_seen))
                package = dict(schema=1, kind='agentops-exact-http-requests', tasks={task.id: task.identity},
                               sampling=DEFAULT_SAMPLING, limits=DEFAULT_LIMITS, rows=rows)
                (root / 'record.json').write_bytes(encoded(package))
                (root / 'identity.json').write_bytes(encoded(dict(source_commit='0' * 40, elf_sha256='0' * 64, config_sha256='0' * 64)))
                result = replay(argparse.Namespace(record=root / 'record.json', identity=root / 'identity.json',
                    out=root / 'replay', input_witness=None, base_url=endpoint, key_env='AGENTOPS_TEST_ABSENT_KEY',
                    allow_no_key=True, request_timeout=10))
                self.assertEqual(result['status'], 'PASS')
                self.assertIsNone(result['ttcr_s'])
                self.assertIsNone(result['semantic_success'])
                self.assertEqual([digest(encoded(x)) for x in fixture.seen[:4]], [digest(encoded(x)) for x in fixture.seen[4:]])
                recorded = b''.join(p.read_bytes() for p in root.rglob('*.json'))
                self.assertNotIn(b'fixture-key-not-real', recorded)
        finally:
            server.shutdown(); server.server_close(); thread.join(timeout=5)


if __name__ == '__main__':
    unittest.main()
