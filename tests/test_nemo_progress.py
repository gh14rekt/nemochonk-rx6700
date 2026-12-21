"""Opt-in request progress on the Nemo HTTP server."""

import io
import json
import threading
import unittest
from unittest.mock import patch

from serve.nemo.progress import ProgressLog
from tests import test_nemo_serve as fixtures


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.stderr = io.StringIO()
        self.fixture = fixtures.ServingTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.request = self.fixture.request
        self.server = self.fixture.server
        self.server.log_progress = ProgressLog(lambda fd, b: self.stderr.write(b.decode()))

    def progress(self, effort):
        # Join HTTP handlers before inspecting events written after the body.
        self.fixture.doCleanups()
        text = self.stderr.getvalue()
        for private in ('sentinel', '😀', r'\ud83d', '{}', 'fixture', 'Bearer', 'private diagnostic'):
            self.assertNotIn(private, text)
        self.assertNotRegex(text, r'\bok\b')
        lines = text.splitlines()
        self.assertTrue(lines)
        self.assertRegex(lines[0], rf'^\[REQ\] #\d+ .*\beffort={effort}\b')
        request_id = lines[0].split()[1]
        for line in lines:
            self.assertRegex(line, rf'^\[[A-Z]+\] {request_id}(?: |$)')
        return text

    def test_tool_progress(self):
        body = json.load(self.request(fixtures.chat('sentinel@', tools=fixtures.TOOLS)))
        usage = body['usage']
        text = self.progress('high')
        for tag in ('START', 'THINK', 'DECODE'):
            self.assertIn(f'[{tag}]', text)
        for pos in (10, 20):
            self.assertRegex(text, rf'\[PP\] .*\bpos={pos}/')
        self.assertRegex(text, rf"\[CACHE\] .*\breused=1\b.*\bfresh={usage['prompt_tokens'] - 1}\b")
        done, = (line for line in text.splitlines() if line.startswith('[DONE]'))
        self.assertIn(f"generated={usage['completion_tokens']}", done)
        self.assertIn(f"reasoning={usage['completion_tokens_details']['reasoning_tokens']}", done)
        self.assertIn('finish=tool_calls', done)

    def test_prefill_failure(self):
        response = self.request(fixtures.chat('sentinel!', reasoning_effort='low'))
        self.assertEqual(response.status, 502)
        response.read()
        text = self.progress('low')
        self.assertRegex(text, r'\[ERROR\] .*\bstage=prefill\b')
        self.assertNotIn('[DONE]', text)

    def test_cancel_during_prefill(self):
        engine = self.server.engine
        exchange = engine._exchange
        entered, release = threading.Event(), threading.Event()

        def gated(line):
            reply = exchange(line)
            if reply == ('MORE', 10):
                entered.set()
                if not release.wait(5):
                    raise TimeoutError()
            return reply

        with patch.object(engine, '_exchange', side_effect=gated):
            try:
                active = self.request(fixtures.chat('sentinel@', stream=True, reasoning_effort='max'))
                self.assertTrue(entered.wait(2))
                key = active.getheader('X-Request-Id')
                self.assertTrue(json.load(self.request({'id': key}, '/v1/cancel'))['cancelled'])
            finally:
                release.set()
            self.assertIn(b'request cancelled', active.read())
        text = self.progress('max')
        self.assertRegex(text, r'\[CANCEL\] .*\bstage=prefill\b')
        self.assertNotIn('[DONE]', text)

    def test_metrics_and_interval_while_running(self):
        engine = self.server.engine
        sample = engine.sample
        entered, release = threading.Event(), threading.Event()
        count = 0

        def gated(*args):
            nonlocal count
            count += 1
            if count == 145:
                entered.set()
                if not release.wait(5):
                    raise TimeoutError()
            return sample(*args)

        with patch.object(engine, 'sample', side_effect=gated):
            try:
                active = self.request(fixtures.chat('sentinel?', stream=True, max_tokens=146))
                self.assertTrue(entered.wait(6))
                live = json.load(self.request(path='/metrics'))['live']['progress']
                self.assertEqual((live['phase'], live['generated']), ('decode', 144))
                self.assertGreater(live['tg_tps'], 0)
                self.assertGreaterEqual(self.stderr.getvalue().count('[DECODE]'), 2)
            finally:
                release.set()
            self.assertIn(b'[DONE]', active.read())
        self.assertNotIn('progress', json.load(self.request(path='/metrics'))['live'])
        self.assertIn('[DONE]', self.progress('high'))

    def test_checkpoint_reuse(self):
        for prompt in ('sentinel@', 'sentinel'):
            self.assertIn('usage', json.load(self.request(fixtures.chat(prompt))))
        self.fixture.doCleanups()
        self.assertIn('mode=restore', self.stderr.getvalue())

    def test_full_log_pipe_cannot_block_inference(self):
        entered, release = threading.Event(), threading.Event()

        def blocked(fd, data):
            entered.set()
            release.wait(5)
            raise BrokenPipeError()

        self.server.log_progress.close()
        sink = self.server.log_progress = ProgressLog(blocked)
        try:
            sink('first')
            self.assertTrue(entered.wait(2))
            for _ in range(300):
                sink('fill')
            self.assertIn('usage', json.load(self.request(fixtures.chat('sentinel@'))))
        finally:
            release.set()
