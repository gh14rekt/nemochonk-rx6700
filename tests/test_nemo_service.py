"""Standalone Nemo discovery, lifecycle and single-slot HTTP compatibility."""

import http.client
import json
import os
import select
import socket
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch

from serve.nemo.chat import EngineError, render
from serve.nemo.engine import Engine
from tests import test_nemo_serve as fixtures


class ServiceTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.ServingTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.request = fixture.request
        self.server = fixture.server
        self.tok = fixture.tok

    @patch('serve.nemo.server.MAX_CONNECTIONS', 1)
    def test_connection_limit(self):
        active = self.request(fixtures.chat('?', stream=True))
        try:
            self.assertEqual(self.request(path='/health').status, 503)
        finally:
            active.close()

    @patch('serve.nemo.server.MAX_PREPARING', 1)
    @patch('serve.nemo.server.MAX_JOBS', 2)
    def test_admission_and_control_routes(self):
        entered, release = threading.Event(), threading.Event()
        original = self.server.engine.sample

        def gated(*args):
            entered.set()
            if not release.wait(5):
                raise TimeoutError()
            return original(*args)

        with patch.object(self.server.engine, 'sample', side_effect=gated):
            try:
                active = self.request(fixtures.chat(stream=True))
                self.assertTrue(entered.wait(2))
                queued = self.request(fixtures.chat(stream=True))
                with patch('serve.nemo.server.render') as tokenizer:
                    self.assertEqual(self.request(fixtures.chat()).status, 429)
                    tokenizer.assert_not_called()
                self.assertEqual(json.load(self.request(path='/v1/status'))['activity']['in_flight'], 2)
                self.assertEqual(self.request({'id': queued.getheader('X-Request-Id')}, '/v1/cancel').status, 200)
                self.assertIn(b'request cancelled', queued.read())
            finally:
                release.set()
            self.assertIn(b'[DONE]', active.read())
        self.assertEqual(self.request(fixtures.chat(messages=[])).status, 400)
        self.assertEqual(self.request(fixtures.chat()).status, 200)

    @patch('serve.nemo.server.MAX_PREPARING', 1)
    def test_preprocessing_limit(self):
        entered, release = threading.Event(), threading.Event()

        def gated(*args):
            entered.set()
            if not release.wait(5):
                raise TimeoutError()
            return render(*args)

        with patch('serve.nemo.server.render', side_effect=gated) as tokenizer:
            client = http.client.HTTPConnection(*self.server.server_address, timeout=3)
            self.addCleanup(client.close)
            try:
                client.request('POST', '/v1/chat/completions', json.dumps(fixtures.chat()),
                               {'X-Api-Key': 'fixture'})
                self.assertTrue(entered.wait(2))
                self.assertEqual(json.load(self.request(path='/v1/status'))['activity']['in_flight'], 1)
                self.assertEqual(self.request(fixtures.chat()).status, 429)
                self.assertEqual(tokenizer.call_count, 1)
            finally:
                release.set()
            with client.getresponse() as response:
                self.assertEqual(response.status, 200)

    @patch('serve.nemo.server.KEEPALIVE_S', 0.01)
    def test_decode_heartbeat(self):
        response = self.request(fixtures.chat('?', stream=True, max_tokens=4))
        data = response.read()
        self.assertIn(b': keep-alive', data)
        self.assertTrue(data.endswith(b'data: [DONE]\n\n'))
        for line in data.splitlines():
            if line.startswith(b'data: ') and line != b'data: [DONE]':
                json.loads(line[6:])

    def test_props_and_slots(self):
        for path in ('/slots', '/props'):
            self.assertEqual(self.request(path=path, auth={}).status, 401)
        props = json.load(self.request(path='/props'))
        self.assertEqual(props['total_slots'], 1)
        self.assertEqual(props['default_generation_settings']['n_ctx'], 512)
        self.assertEqual(props['default_generation_settings']['params']['temperature'], 1.0)
        self.assertEqual(json.load(self.request(path='/slots')),
                         [{'id': 0, 'is_processing': False, 'n_ctx': 512, 'n_prompt_tokens': 0}])
        self.server.stopping.set()
        self.assertEqual(json.load(self.request(path='/slots')), [])
        self.assertEqual(self.request(path='/props').status, 503)

    def test_null_sampling_defaults_and_greedy(self):
        engine = self.server.engine
        with patch.object(engine, 'sample', wraps=engine.sample) as sample:
            for params, expected in [({}, (1.0, 1.0)), ({'temperature': None, 'top_p': None}, (1.0, 1.0)),
                                     ({'temperature': 0, 'top_p': None}, (0, 1.0)),
                                     ({'temperature': None, 'top_p': 0.4}, (1.0, 0.4))]:
                self.assertEqual(self.request(fixtures.chat(max_tokens=1, **params)).status, 200)
                self.assertEqual(sample.call_args.args[:2], expected)
        for params in ({'temperature': False}, {'top_p': 0}, {'top_p': False}, {'min_p': None}):
            self.assertEqual(self.request(fixtures.chat(**params)).status, 400)

    @patch('serve.nemo.server.KEEPALIVE_S', 0.025)
    def test_prefill_and_queued_heartbeats(self):
        engine = self.server.engine
        entered, release = threading.Event(), threading.Event()
        exchange = engine._exchange

        def gated(line):
            if line == 'C':
                entered.set()
                if not release.wait(5):
                    raise TimeoutError()
            return exchange(line)

        def heartbeat(response):
            self.assertIn(b'"assistant"', response.readline())
            self.assertEqual(response.readline(), b'\n')
            self.assertEqual(response.readline(), b': keep-alive\n')
            self.assertEqual(response.readline(), b'\n')

        prompt = fixtures.chat('@', stream=True)
        size = len(render(self.tok, prompt, engine.ctx))
        with patch.object(engine, '_exchange', side_effect=gated):
            try:
                active = self.request(prompt)
                self.assertTrue(entered.wait(2))
                queued = self.request(fixtures.chat('different size', stream=True))
                heartbeat(active)
                heartbeat(queued)
                self.assertEqual(json.load(self.request(path='/slots')),
                                 [{'id': 0, 'is_processing': True, 'n_ctx': 512, 'n_prompt_tokens': size}])
                self.assertEqual(self.request({'id': queued.getheader('X-Request-Id')}, '/v1/cancel').status, 200)
                self.assertIn(b'request cancelled', queued.read())
            finally:
                release.set()
            self.assertTrue(active.read().endswith(b'data: [DONE]\n\n'))
        self.assertEqual(json.load(self.request(path='/slots')),
                         [{'id': 0, 'is_processing': False, 'n_ctx': 512, 'n_prompt_tokens': size}])


class StandaloneTests(fixtures.Fixture):
    def stalled(self, prefix):
        mock = self.model.with_suffix('.py')
        mock.write_text('#!/usr/bin/env python3\nimport time\n' + prefix + '\ntime.sleep(15)\n')
        mock.chmod(0o700)
        return mock

    @patch('serve.nemo.engine.STARTUP_TIMEOUT_S', 0.15)
    def test_startup_timeout(self):
        with self.assertRaises(EngineError):
            Engine(self.stalled("print('REA', end='', flush=True)"), self.model, 512)

    @patch('serve.nemo.engine.COMMAND_TIMEOUT_S', 0.15)
    def test_command_timeout(self):
        for command in ('P 1', 'P ' + '1 ' * 500000):
            engine = Engine(self.stalled("print('READY', flush=True)"), self.model, 512)
            self.addCleanup(engine.close)
            with self.assertRaises(EngineError):
                engine._exchange(command)
            self.assertNotEqual(engine.proc.wait(timeout=2), 0)

    def test_intentional_stop_during_stalled_command(self):
        mock = self.stalled("print('READY', flush=True)\ninput()\nprint('MORE 1', flush=True)\ninput()")
        cmd = [sys.executable, '-B', '-m', 'serve.nemo', '--model', self.model, '--engine', mock,
               '--ctx', '512', '--port', '0']
        with subprocess.Popen(cmd, env=dict(os.environ, STRATA_API_KEY='fixture'), stderr=subprocess.PIPE) as proc:
            try:
                self.assertTrue(select.select([proc.stderr], [], [], 5)[0])
                port = int(proc.stderr.readline().split()[-1])
                with socket.create_connection(('127.0.0.1', port), timeout=3) as idle:
                    idle.sendall(b'GET /health HTTP/1.1')
                    client = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
                    self.addCleanup(client.close)
                    client.request('POST', '/v1/chat/completions', json.dumps(fixtures.chat(stream=True)),
                                   {'X-Api-Key': 'fixture'})
                    with client.getresponse() as response:
                        self.assertIn(b'assistant', response.readline())
                        proc.terminate()
                        self.assertEqual(proc.wait(timeout=6), 0)
            finally:
                if proc.poll() is None:
                    proc.kill()

    def test_discovery_and_unexpected_engine_exit(self):
        for exit_code in ('', 'import os, signal; os.kill(os.getpid(), signal.SIGKILL)'):
            with self.subTest(exit_code=exit_code):
                self.check_exit(exit_code)

    def check_exit(self, exit_code):
        mock = self.model.with_suffix('.py')
        mock.write_text("#!/usr/bin/env python3\nprint('READY', flush=True)\ninput()\n" + exit_code)
        mock.chmod(0o700)
        cmd = [sys.executable, '-B', '-m', 'serve.nemo', '--model', self.model, '--engine', mock,
               '--ctx', '512', '--port', '0']
        with subprocess.Popen(cmd, env=dict(os.environ, STRATA_API_KEY='fixture'), stderr=subprocess.PIPE) as proc:
            try:
                self.assertTrue(select.select([proc.stderr], [], [], 5)[0])
                port = int(proc.stderr.readline().split()[-1])
                for path in ('/health', '/api/health'):
                    client = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
                    client.request('GET', path)
                    health = json.load(client.getresponse())
                    self.assertEqual(health['service'], 'strata')
                    self.assertTrue(health['loaded'])
                client = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
                client.request('POST', '/v1/chat/completions', json.dumps(fixtures.chat()),
                               {'X-Api-Key': 'fixture'})
                with client.getresponse() as response:
                    self.assertEqual(response.status, 502)
                self.assertNotEqual(proc.wait(timeout=5), 0)
                self.assertIn(b'engine exited unexpectedly', proc.stderr.read())
            finally:
                if proc.poll() is None:
                    proc.kill()
