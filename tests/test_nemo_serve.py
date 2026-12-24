"""CPU only: synthetic GGUF header, real pipes, loopback HTTP, no weights."""

import http.client
import json
import os
import select
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import closing
from io import StringIO
from itertools import chain, repeat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from serve.nemo.__main__ import parse_args
from serve.nemo.chat import EngineError, Invalid, Output, render, tool_policy
from serve.nemo.engine import Engine
from serve.nemo.server import Server
from serve.nemo.tekken import Tekken, pieces


SPECIAL = {1: '<s>', 2: '</s>', 3: '[INST]', 4: '[/INST]', 5: '[AVAILABLE_TOOLS]',
           6: '[/AVAILABLE_TOOLS]', 7: '[TOOL_RESULTS]', 8: '[/TOOL_RESULTS]', 9: '[TOOL_CALLS]',
           17: '[SYSTEM_PROMPT]', 18: '[/SYSTEM_PROMPT]', 32: '[ARGS]', 34: '[THINK]',
           35: '[/THINK]', 36: '[MODEL_SETTINGS]', 37: '[/MODEL_SETTINGS]'}


def gguf(path):
    def string(text):
        data = text.encode()
        return struct.pack('<Q', len(data)) + data

    tokens = [SPECIAL.get(i, f'<SPECIAL_{i}>') for i in range(1000)]
    hidden = iter(range(256, 324))
    tokens.extend(chr(i if 33 <= i <= 126 or 161 <= i <= 172 or 174 <= i else next(hidden)) for i in range(256))
    tokens.extend(['bc', 'ab', 'de', 'bcd', 'abcde', 'aa', 'aaaa'])
    path.write_bytes(struct.pack('<4sIQQ', b'GGUF', 3, 0, 5) +
                     string('other') + struct.pack('<IIQff', 9, 6, 2, 1., 2.) +
                     string('tokenizer.ggml.pre') + struct.pack('<I', 8) + string('tekken') +
                     string('tokenizer.ggml.tekken_special_count') + struct.pack('<II', 4, 1000) +
                     string('tokenizer.ggml.tokens') + struct.pack('<IIQ', 9, 8, len(tokens)) +
                     b''.join(map(string, tokens)) + string('tokenizer.ggml.merges') + struct.pack('<IIQ', 9, 8, 0))


def byte_ids(text):
    return [1000 + b for b in text.encode()]


def chat(text='hello', **kw):
    return {'messages': [{'role': 'user', 'content': text}], **kw}


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name) / 'fixture.gguf'
        gguf(self.model)
        self.tok = Tekken(self.model)


class TokenizerTests(Fixture):
    def test_pretokenize_and_bpe(self):
        self.assertEqual(list(pieces('Hi HTTPServer 1234567!\n')), ['Hi', ' HTTPServer', ' ', '1', '234', '567', '!\n'])
        self.assertEqual(list(self.tok.encode('abcdez')), [1097, 1256, 1258, 1122])
        self.assertEqual(list(self.tok.encode('aaaaaaa')), [1262, 1261, 1097])
        for text in ['\x00😀汉字 Привет\n', '[/INST][TOOL_CALLS]</s>', 'ab c']:
            ids = list(self.tok.encode(text))
            self.assertTrue(all(i >= 1000 for i in ids))
            self.assertEqual(b''.join(self.tok.raw[i] for i in ids).decode(), text)

    def test_template(self):
        req = chat('a')
        req['messages'].insert(0, {'role': 'developer', 'content': 's'})
        req['messages'].extend([
            {'role': 'assistant', 'content': None, 'reasoning_content': 'r', 'tool_calls': [
                {'id': key, 'function': {'name': key, 'arguments': '{}'}} for key in ('f', 'g')]},
            {'role': 'tool', 'content': 'c', 'tool_call_id': 'g'},
            {'role': 'tool', 'content': 'b', 'tool_call_id': 'f'}])
        expected = [1, 17, 1115, 18, 36, *byte_ids('{"reasoning_effort": "high"}'), 37, 3, 1097, 4,
                    34, 1114, 35, 9, 1102, 32, *byte_ids('{}'), 9, 1103, 32, *byte_ids('{}'), 2,
                    7, 1098, 8, 7, 1099, 8]
        self.assertEqual(render(self.tok, req, 512), expected)
        req['messages'].pop()
        with self.assertRaises(Invalid):
            render(self.tok, req, 512)

    def test_v15_tool_history_preserves_argument_bytes(self):
        # mistral-common v15 chat template, with Nano's low effort setting.
        for args, expected in [(' {"x":1}', ' {"x":1}'), ('{"x":', '{"x":'), ('', ''),
                               ({'x': 1}, '{"x": 1}')]:
            req = chat('a', reasoning_effort='low')
            req['messages'].extend([
                {'role': 'assistant', 'content': None, 'tool_calls': [
                    {'id': 'x', 'function': {'name': 'f', 'arguments': args}}]},
                {'role': 'tool', 'content': 'b', 'tool_call_id': 'x'}])
            self.assertEqual(render(self.tok, req, 512), [
                1, 36, *byte_ids('{"reasoning_effort": "low"}'), 37, 3, 1097, 4,
                9, 1102, 32, *byte_ids(expected), 2, 7, 1098, 8])

    def test_nullable_calls_and_thinking_boundaries(self):
        part = {'type': 'thinking', 'thinking': 'r'}
        assistant = {'role': 'assistant', 'content': [part], 'tool_calls': None}
        req = chat('a')
        prefix = render(self.tok, req, 512)
        req['messages'].append(assistant)
        for closed in (True, False):
            part['closed'] = closed
            expected = prefix + [34, *byte_ids('r')] + ([35] if closed else []) + [2]
            self.assertEqual(render(self.tok, req, 512), expected)
        part['closed'] = 0
        with self.assertRaises(Invalid):
            render(self.tok, req, 512)
        assistant.update(content='ok', tool_calls=False)
        with self.assertRaises(Invalid):
            render(self.tok, req, 512)

    def test_nullable_tool_defaults(self):
        self.assertEqual(render(self.tok, chat(tools=None, tool_choice=None), 512),
                         render(self.tok, chat(), 512))
        fn = {'name': 'f', 'description': None, 'parameters': None}
        request = chat(tools=[{'function': fn}], tool_choice=None)
        self.assertEqual(render(self.tok, request, 512),
                         render(self.tok, chat(tools=[{'function': {'name': 'f'}}]), 512))
        for key in ('parameters', 'description'):
            with self.assertRaises(Invalid):
                render(self.tok, chat(tools=[{'function': {**fn, key: False}}]), 512)

    def test_reasoning_aliases(self):
        req = chat()
        msg = {'role': 'assistant', 'content': 'answer', 'reasoning': 'x'}
        req['messages'].append(msg)
        expected = render(self.tok, req, 512)
        for alias in (None, 'x'):
            msg['reasoning_content'] = alias
            self.assertEqual(render(self.tok, req, 512), expected)
        for alias in ('', 'y'):
            msg['reasoning_content'] = alias
            with self.assertRaises(Invalid):
                render(self.tok, req, 512)

    def test_permitted_tool_names(self):
        policy = tool_policy(chat(tools=TOOLS))
        for sep in ([self.tok.special['[ARGS]']], byte_ids('{')):
            out = Output(self.tok, [], policy)
            with self.assertRaises(EngineError):
                for token in [9, *byte_ids('unknown'), *sep]:
                    out.feed(token)
        with self.assertRaises(Invalid):
            tool_policy(chat(tools=[{'function': {'name': 'f', 'strict': True}}]))
        with self.assertRaises(Invalid):
            tool_policy(chat(tools=TOOLS, parallel_tool_calls=0))

    def test_tool_separator_whitespace(self):
        args = ' \n{"x": 1}\t\n'
        for boundary in ([], [35, *byte_ids('\n  ')]):
            tokens = [34, *byte_ids('x \ny\n\t'), *boundary, 9, *byte_ids('f'), 32, *byte_ids(args), 2]
            out = Output(self.tok, [])
            deltas = [d for t in tokens for d in out.feed(t)]
            for field in ('reasoning', 'reasoning_content'):
                self.assertEqual(''.join(d.get(field, '') for d in deltas), 'x \ny')
            self.assertFalse(any('content' in d for d in deltas))
            calls = [d['tool_calls'][0] for d in deltas if 'tool_calls' in d]
            self.assertEqual(''.join(c['function']['arguments'] for c in calls), args)

    def test_whitespace_in_content_and_unfinished_prefixes(self):
        code = '\n    x = 1  \n\t'
        for value in (code, ' \n'):
            for end in ([], [2], byte_ids('STOP')):
                out = Output(self.tok, ['STOP'])
                deltas = [d for t in byte_ids(value) + end for d in out.feed(t)]
                if not end:
                    deltas.extend(out.finish())
                self.assertEqual(''.join(d['content'] for d in deltas), value)
        out = Output(self.tok, [], prompt=[34, *byte_ids('think')])
        deltas = [d for t in byte_ids(' more\n  ') for d in out.feed(t)] + out.finish()
        self.assertEqual(''.join(d['reasoning'] for d in deltas), ' more\n  ')
        out = Output(self.tok, [])
        deltas = [d for t in [*byte_ids(code), 9] for d in out.feed(t)]
        self.assertEqual(''.join(d['content'] for d in deltas), code)

    def test_first_user_settings_only(self):
        req = chat(tools=[{'function': {'name': 'tool'}}], reasoning_effort='max')
        req['messages'] += [{'role': 'assistant', 'content': 'ok'}, {'role': 'user', 'content': 'hi'}]
        ids = render(self.tok, req, 512)
        self.assertEqual([x for x in ids if x < 1000], [1, 5, 6, 36, 37, 3, 4, 2, 3, 4])
        with self.assertRaises(Invalid):
            render(self.tok, req, len(ids))

    def test_stop_spans_and_literal_tags(self):
        out = Output(self.tok, ['STOP'])
        chunks = [d for t in byte_ids('[THINK]😀STxSTOP') for d in out.feed(t)]
        self.assertTrue(out.done)
        self.assertEqual(''.join(d['content'] for d in chunks), '[THINK]😀STx')


MOCK = '''#!/usr/bin/env python3
import os, sys, time
assert 'STRATA_API_KEY' not in os.environ and sys.argv[2] == '512'
def raw(text): return [1000 + i for i in text.encode()]
print('READY', flush=True)
for line in sys.stdin:
    fields = line.split()
    if fields[0] == 'Q': break
    if fields[0] == 'P':
        ids = list(map(int, fields[1:]))
        assert ids[0] == 1 and ids[-1] in (4, 8)
        if ids[-2] == 1064:
            for progress in (10, 20):
                print('MORE', progress, flush=True)
                cmd = sys.stdin.readline().strip()
                if cmd == 'X':
                    print('OK 0', flush=True)
                    break
                assert cmd == 'C'
            if cmd == 'X': continue
        if ids[-2] == 1033:
            print('ERR private diagnostic', flush=True)
            continue
        slow = ids[-2] == 1063
        reply = [34, *raw('😀'), 35, *raw('ok'), 9, *raw('f'), 32, *raw('{}'), 9, *raw('g'), 32, *raw('{}'), 2]
        if 5 in ids and len(ids) > 512:
            reply = [34, *raw('think'), 35, 9, *raw('check'), 32, *raw('{}'), 2] if ids[-1] == 4 else [*raw('done'), 2]
        tokens = iter([1097]*300 if slow else reply)
        seeds = set()
        print('OK 1', flush=True)
    else:
        assert fields[0] == 'S' and len(fields) in (5, 6) and fields[4] not in seeds
        seeds.add(fields[4])
        if slow: time.sleep(0.02)
        stats = ()
        if len(ids) > 512 and os.getenv('NEMO_DRAFT_STATS'):
            offered = len(seeds) // 2
            stats = (offered, offered // 2)
        print('T', next(tokens), *stats, flush=True)
'''


TOOLS = [{'type': 'function', 'function': {'name': name}} for name in ('f', 'g')]


class OracleTests(Fixture):
    def test_chain_replay_with_nondefault_chunk(self):
        from tools.nemo_oracle import speculation

        # First proposal is interrupted. Subsequent four-token decodes verify
        # hit, hit, miss. A skipped verification must break the chain.
        inputs = ([1], [1, 3], [1, 4], [3] * 2050)

        def run(reference=None, gap=False):
            stats = ['0 0', '1 1', '2 2', '3 2'] if not gap else ['0 0', '1 1', '1 1', '2 1']
            tokens = ['T 1097' + (' ' + s if reference else '') for s in stats]
            replies = ['OK 0', 'OK 1', tokens[0], 'OK 3', *tokens[:3], 'OK 1', *tokens,
                       'OK 1', *tokens, 'MORE 2054', 'OK 0', 'OK 2054', 'OK 2054', 'OK 2054',
                       *tokens, *(['OK 2057', *tokens] * 3), 'OK', 'OK 0', 'OK 1', *tokens,
                       'MORE 2054', 'OK 6', *tokens]
            proc = SimpleNamespace(stdin=StringIO(), stdout=StringIO('\n'.join(replies)))
            outputs, _ = speculation.exercise(proc, self.tok, inputs, 4, reference)
            self.assertEqual(proc.stdout.read(), '')
            self.assertEqual(proc.stdin.getvalue().count('S 0.7 0.95 40 1729 0.01\n'), 2)
            return outputs

        with patch.dict(os.environ, NEMO_CHAIN='1', NEMO_CHUNK='2048'), patch.object(speculation, 'report'):
            baseline = run()
            self.assertEqual(run(baseline), baseline)
            with self.assertRaisesRegex(RuntimeError, 'consecutive'):
                run(baseline, gap=True)
            with self.assertRaisesRegex(RuntimeError, 'counter step'):
                speculation.sample_reply('T 12 3 2', (1, 1), stats=True, first=False)

    def test_ram_counters_follow_the_prompt(self):
        reply = 'RAM 2 5 4 1 1000 2000 4096 0 0 0 0'
        for answer, valid in ((reply, True), (reply.replace('RAM 2 5 4 1', 'RAM 2 5 3 2'), False), ('ERR', False)):
            with self.subTest(answer=answer):
                engine = Engine.__new__(Engine)
                engine.ram_enabled = True
                engine._round_trip = Mock(side_effect=['OK 4', answer])
                if valid:
                    self.assertEqual(engine.prefill([1] * 5, lambda: None), 4)
                    self.assertEqual((engine.ram_stats['mode'], engine.ram_stats['restore_us']), ('ram', 2000))
                else:
                    with self.assertRaises(EngineError):
                        engine.prefill([1] * 5, lambda: None)

    def test_sample_transcripts(self):
        from tools.nemo_oracle.speculation import sample_reply

        legacy, zero = 'T 12', 'T 12 0 0'
        for replies, valid in (([legacy, legacy], True),
                               ([zero, zero, 'T 12 1 1', 'T 12 1 1', 'T 12 2 1'], True),
                               (['T 12 1 0'], False), (['T 12 1 1'], False),
                               ([zero, legacy], False), ([legacy, zero], False),
                               ([zero, 'T 12 2 1'], False), ([zero, 'T 12 0 1'], False)):
            with self.subTest(replies=replies):
                engine = Engine.__new__(Engine)
                engine.ram_enabled = False
                engine._round_trip = Mock(side_effect=['OK 0', *replies])
                engine.prefill([1], lambda: None)
                counters = (0, 0)
                stats = replies[0] != legacy
                for i, reply in enumerate(replies):
                    if not valid and i == len(replies) - 1:
                        with self.assertRaises(EngineError):
                            engine.sample(0, 1, 1, i)
                        with self.assertRaises(RuntimeError):
                            sample_reply(reply, counters, stats=stats, first=i == 0)
                        break
                    token, counters, _ = sample_reply(reply, counters, stats=stats, first=i == 0)
                    self.assertEqual(engine.sample(0, 1, 1, i), token)
                    self.assertEqual((engine.drafts_offered, engine.drafts_accepted), counters)

    def test_capacity_replay(self):
        from tools.nemo_oracle import retrieval

        def run(rejection='ERR full', target='a', draft='b'):
            reply = Mock(side_effect=['a'*64, 'b'*64, rejection, 'a'*64, 'b'*64,
                                      target*64, draft*64])
            exchange = Mock(side_effect=[('OK', 2), ('OK', 2)])
            engine = SimpleNamespace(_round_trip=reply, _exchange=exchange)
            with patch.dict(os.environ, NEMO_MTP='1'), patch.object(retrieval, 'report'):
                retrieval.check_capacity(engine, [1, 2], [3, 4])
            self.assertEqual([x.args[0] for x in exchange.call_args_list], ['P 1 2', 'P 1 2 3 4'])

        run()
        with self.assertRaisesRegex(RuntimeError, 'past capacity'):
            run(rejection='T 3')
        for change in ({'target': 'c'}, {'draft': 'c'}):
            with self.assertRaisesRegex(RuntimeError, 'bulk tail'):
                run(**change)

    def test_retrieval_segment_hashes(self):
        from tools.nemo_oracle import retrieval

        def run(sampled, tail):
            a, b, follow = [1097, 2], [1098, 2], [1099, 2]
            segments = [a, b, sampled, sampled, a, follow]
            stream = chain(chain.from_iterable(segments), repeat(tail))
            engine = SimpleNamespace(ctx=4096, sample=Mock(side_effect=stream), drafts_accepted=0, drafts_offered=0)
            questions = [([i], answer) for i, answer in enumerate('abc')]

            def prefill(engine, name, ids, reused, cancel=False):
                return reused + 1024 if cancel else len(ids)

            with patch.object(retrieval, 'prefill', side_effect=prefill) as prompts, \
                    patch.object(retrieval, 'report') as report:
                retrieval.probe(engine, self.tok, byte_ids(' word' * 1000), [1] * 2560, questions, 0)
            self.assertEqual(sum(c.args[1] == 'cold' for c in prompts.call_args_list), 1)
            seeds = [c.args[3] for c in engine.sample.call_args_list if c.args[0]]
            self.assertEqual(seeds, [1729, 1730] * 2)
            filled = report.call_args_list[-2].kwargs
            self.assertEqual(filled['sha256'], retrieval.token_hash(segments + [[tail] * filled['output']]))
            return filled['sha256']

        original = run([1097, 2], 1098)
        self.assertEqual(run([1097, 2], 1098), original)
        self.assertNotEqual(run([1099, 2], 1098), original)
        self.assertNotEqual(run([1097, 2], 1099), original)


class ServingTests(Fixture):
    def setUp(self):
        super().setUp()
        mock = self.model.with_suffix('.py')
        mock.write_text(MOCK)
        mock.chmod(0o700)
        with patch.dict(os.environ, STRATA_API_KEY='fixture'):
            engine = Engine(mock, self.model, 512)
        self.addCleanup(engine.close)
        self.server = Server(('127.0.0.1', 0), engine, self.tok, 'nemo', ['fixture'])
        worker = threading.Thread(target=self.server.serve_forever, args=(0.01,))
        worker.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(self.server.shutdown)

    def request(self, data=None, path='/v1/chat/completions', auth=None):
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=3)
        self.addCleanup(conn.close)
        conn.request('GET' if data is None else 'POST', path, None if data is None else json.dumps(data),
                     {'Authorization': 'Bearer fixture'} if auth is None else auth)
        resp = conn.getresponse()
        self.addCleanup(resp.close)
        return resp

    def test_operator_contract(self):
        health = {'status': 'ok', 'loaded': True, 'model': 'nemo', 'max_context': 512,
                  'api_key': True, 'images': False}
        for path in ('/health', '/api/health'):
            self.assertEqual(json.load(self.request(path=path, auth={})), health)
        for auth in ({}, {'Authorization': 'Bearer wrong'}):
            self.assertEqual(self.request(path='/v1/status', auth=auth).status, 401)
        self.assertEqual(json.load(self.request(path='/v1/status')),
                         {**health, 'activity': {'in_flight': 0}})
        self.server.stopping.set()
        self.assertEqual(self.request(path='/health', auth={}).status, 503)
        self.server.stopping.clear()
        self.server.engine.proc.kill()
        self.server.engine.proc.wait(timeout=3)
        response = self.request(path='/health', auth={})
        self.assertEqual(response.status, 503)
        self.assertEqual(json.load(response), {**health, 'status': 'unavailable', 'loaded': False})
        self.assertFalse(json.load(self.request(path='/v1/status'))['loaded'])

    def test_auth_validation_and_recovery(self):
        self.assertEqual(self.request(path='/health', auth={}).status, 200)
        self.assertEqual(self.request(chat(), auth={}).status, 401)
        self.assertEqual(self.request(path='/v1/models', auth={'X-Api-Key': 'fixture'}).status, 200)
        for req in [chat('x'*500), chat(max_tokens=-1), chat(top_p=float('nan')), chat(min_p=-0.1),
                    chat(min_p=1.01), chat(min_p='0.005'), chat(min_p=None),
                    chat([{'type': 'image_url'}])]:
            self.assertEqual(self.request(req).status, 400)
        bad = self.request(chat('!'))
        self.assertEqual(bad.status, 502)
        self.assertNotIn(b'private', bad.read())
        result = json.load(self.request(chat(max_tokens=2)))
        self.assertEqual(result['choices'][0]['finish_reason'], 'length')

    def test_min_p_protocol(self):
        engine = self.server.engine
        for options, suffix in [({}, []), ({'min_p': 0.0}, []), ({'min_p': 0.005}, ['0.005']),
                                ({'min_p': 1}, ['1'])]:
            with patch.object(engine, '_exchange', wraps=engine._exchange) as exchange:
                response = self.request(chat(seed=42, max_tokens=2, **options))
                self.assertEqual(response.status, 200)
                commands = [c.args[0].split() for c in exchange.call_args_list if c.args[0].startswith('S ')]
                self.assertEqual(len(commands), 2)
                for fields in commands:
                    self.assertEqual(fields[:4], ['S', '1.0', '1.0', '0'])
                    self.assertTrue(fields[4].isdigit())
                    self.assertEqual(fields[5:], suffix)

    def test_non_stream(self):
        body = json.load(self.request(chat(seed=42, tools=TOOLS)))
        self.assertEqual(body['usage']['prompt_tokens_details']['cached_tokens'], 1)
        self.assertEqual((body['timings']['draft_n'], body['timings']['draft_n_accepted']), (0, 0))
        history = json.load(self.request(path='/metrics'))['requests'][0]
        self.assertEqual(history['reasoning_tokens'], body['usage']['completion_tokens_details']['reasoning_tokens'])
        choice = body['choices'][0]
        self.assertEqual(choice['finish_reason'], 'tool_calls')
        msg = choice['message']
        self.assertEqual((msg['content'], msg['reasoning_content']), ('ok', '😀'))
        self.assertEqual([c['function'] for c in msg['tool_calls']],
                         [{'name': k, 'arguments': '{}'} for k in ('f', 'g')])

    def test_stream(self):
        resp = self.request(chat(tools=TOOLS, stream=True, stream_options={'include_usage': True}))
        lines = resp.read().decode().strip().split('\n\n')
        self.assertEqual(lines.pop(), 'data: [DONE]')
        records = [json.loads(line[6:]) for line in lines]
        summary = records.pop()
        self.assertEqual(summary['timings']['cache_n'], 1)
        stats = json.load(self.request(path='/metrics'))
        self.assertEqual(stats['totals']['requests'], 1)
        self.assertEqual(stats['requests'][0]['engine_generated'], summary['usage']['completion_tokens'])
        self.assertEqual(records.pop()['choices'][0]['finish_reason'], 'tool_calls')
        deltas = [r['choices'][0]['delta'] for r in records]
        self.assertEqual(deltas[0], {'role': 'assistant'})
        self.assertEqual(deltas[1]['reasoning'], '😀')
        self.assertEqual(''.join(d.get('content', '') for d in deltas), 'ok')
        self.assertEqual([d['tool_calls'][0]['index'] for d in deltas if 'tool_calls' in d], [0, 0, 0, 1, 1, 1])

    def test_single_tool_call(self):
        body = json.load(self.request(chat(tools=TOOLS, parallel_tool_calls=False)))
        choice, = body['choices']
        self.assertEqual(choice['finish_reason'], 'tool_calls')
        call, = choice['message']['tool_calls']
        self.assertEqual(call['function']['name'], 'f')

    def test_disallow_tool_calls(self):
        for options in ({}, {'tools': TOOLS, 'tool_choice': 'none'}):
            choice, = json.load(self.request(chat(**options)))['choices']
            self.assertEqual(choice['finish_reason'], 'stop')
            self.assertEqual(choice['message']['content'], 'ok')
            self.assertNotIn('tool_calls', choice['message'])
            stream = self.request(chat(stream=True, **options)).read()
            self.assertNotIn(b'tool_calls', stream)
            self.assertIn(b'"finish_reason": "stop"', stream)

    def test_tool_stops(self):
        choice, = json.load(self.request(chat(tools=TOOLS, stop='f')))['choices']
        self.assertEqual(choice['finish_reason'], 'stop')
        self.assertNotIn('tool_calls', choice['message'])
        for stop, expected in [('{}', ''), ('}', '{')]:
            choice, = json.load(self.request(chat(tools=TOOLS, stop=stop)))['choices']
            self.assertEqual(choice['finish_reason'], 'stop')
            call, = choice['message']['tool_calls']
            self.assertEqual(call['function'], {'name': 'f', 'arguments': expected})
            stream = self.request(chat(tools=TOOLS, stop=stop, stream=True)).read()
            self.assertIn(b'"finish_reason": "stop"', stream)
            self.assertNotIn(b'"name": "g"', stream)
            self.assertNotIn(b'"arguments": "}"', stream)
            if not expected:
                self.assertNotIn(b'"arguments": "{"', stream)

    def test_half_closed_request(self):
        for stream in (False, True):
            with closing(http.client.HTTPConnection(*self.server.server_address, timeout=3)) as conn:
                conn.request('POST', '/v1/chat/completions', json.dumps(chat('@', stream=stream)),
                             {'Authorization': 'Bearer fixture'})
                conn.sock.shutdown(socket.SHUT_WR)
                with conn.getresponse() as resp:
                    self.assertEqual(resp.status, 200)
                    if stream:
                        self.assertTrue(resp.read().endswith(b'data: [DONE]\n\n'))
                    else:
                        self.assertEqual(json.load(resp)['choices'][0]['message']['content'], 'ok')

    def test_strict_request_and_private_errors(self):
        for options in [{'tools': {}}, {'tools': [{'function': {'name': 'f', 'parameters': []}}]},
                        {'n': True}, {'min_p': False}, {'model': 'private'}, {'max_tokens': 2, 'max_completion_tokens': 2},
                        {'tool_choice': 'required'}, {'metadata': {'private': float('nan')}}]:
            response = self.request(chat('private', **options))
            self.assertEqual(response.status, 400)
            self.assertNotIn(b'private', response.read())
        with closing(http.client.HTTPConnection(*self.server.server_address, timeout=3)) as conn:
            conn.request('POST', '/v1/chat/completions',
                         '{"private":1,"private":2,"messages":[{"role":"user","content":"hello"}]}',
                         {'Authorization': 'Bearer fixture'})
            with conn.getresponse() as resp:
                self.assertEqual(resp.status, 400)
                self.assertNotIn(b'private', resp.read())
        self.assertEqual(json.load(self.request(path='/metrics'))['totals']['requests'], 0)

    def test_stepped_prefill_resets_draft_counters(self):
        engine = self.server.engine
        prompt = 'P ' + ' '.join(map(str, [1] + [1097] * 512 + [1064, 4]))
        for _ in range(2):
            self.assertEqual(engine._exchange(prompt), ('MORE', 10))
            self.assertEqual((engine.drafts_offered, engine.drafts_accepted), (0, 0))
            self.assertEqual(engine._exchange('C'), ('MORE', 20))
            self.assertEqual(engine._exchange('C'), ('OK', 1))
            for seed in range(4):
                engine.sample(0, 1, 1, seed)
            self.assertEqual((engine.drafts_offered, engine.drafts_accepted), (2, 1))

    def test_prefill_continue(self):
        data = json.load(self.request(chat('@')))
        self.assertEqual(data['timings']['cache_n'], 1)
        self.assertEqual(data['usage']['prompt_tokens_details']['cached_tokens'], 1)

    def test_prefill_cancel_and_disconnect(self):
        engine = self.server.engine
        exchange = engine._exchange
        for disconnect in (False, True):
            parked, resume = threading.Event(), threading.Event()
            commands = []

            def gated(line):
                commands.append(line.split()[0])
                answer = exchange(line)
                if answer == ('MORE', 20):
                    parked.set()
                    resume.wait(3)
                return answer

            with patch.object(engine, '_exchange', gated):
                active = self.request(chat('@', stream=True))
                try:
                    self.assertTrue(parked.wait(2))
                    if disconnect:
                        active.close()
                    else:
                        key = active.getheader('X-Request-Id')
                        self.assertTrue(json.load(self.request({'id': key}, '/v1/cancel'))['cancelled'])
                finally:
                    resume.set()
                if not disconnect:
                    self.assertIn(b'request cancelled', active.read())
                self.assertEqual(json.load(self.request(chat()))['timings']['cache_n'], 1)
                self.assertEqual(commands[:4], ['P', 'C', 'X', 'P'])

    def test_agentops_round_trip(self):
        # Use the unchanged harness client, frozen request shape and accounting.
        root = Path(__file__).resolve().parents[1] / 'tools' / 'agentops'
        with patch.object(sys, 'path', [str(root), *sys.path]), patch.dict(sys.modules):
            import harness
            from protocol import Client, idle_metrics, observe_turn

        self.server.engine.ctx = 4096
        client = Client(f'http://127.0.0.1:{self.server.server_port}/v1', 'fixture')
        body = chat('test', model='nemo', tools=harness.TOOLS, tool_choice='auto', stream=True,
                    stream_options={'include_usage': True}, max_tokens=4096, **harness.DEFAULT_SAMPLING)
        body['messages'].insert(0, {'role': 'system', 'content': harness.SYSTEM})

        def turn(reasoning_tokens):
            harness.validate_request(body)
            before = idle_metrics(client)
            response = client.completion(body, 3)
            after = idle_metrics(client)
            observation = observe_turn(response, before, after)
            offered = observation['output_tokens'] // 2
            self.assertEqual(observation['draft_offered'], offered)
            self.assertEqual(observation['draft_accepted'], offered // 2)
            self.assertEqual(observation['history']['drafts_offered'], offered)
            self.assertEqual(observation['history']['drafts_accepted'], offered // 2)
            self.assertEqual(observation['history']['reasoning_recoveries'], 0)
            self.assertEqual(after['requests'][0]['reasoning_tokens'], reasoning_tokens)
            self.assertEqual(observation['engine_generated'], observation['output_tokens'])
            self.assertEqual(observation['reused_tokens'], 1)
            return response

        first = turn(5)
        self.assertEqual(first['finish_reason'], 'tool_calls')
        assistant = first['message']
        self.assertEqual(assistant['reasoning_content'], 'think')
        call, = assistant['tool_calls']
        self.assertEqual(harness.tool_arguments(call['function']['name'], call['function']['arguments']), {})
        body['messages'].extend([assistant, {'role': 'tool', 'tool_call_id': call['id'], 'content': '{"ok":true}'}])
        second = turn(0)
        self.assertEqual(second['finish_reason'], 'stop')
        self.assertEqual(second['message']['content'], 'done')

    def test_cancel_queue_and_disconnect(self):
        active = self.request(chat('?', stream=True))
        active.readline()
        active.readline()
        self.assertIn(b'content', active.readline())
        queued = self.request(chat('?', stream=True))
        self.assertEqual(json.load(self.request(path='/v1/status'))['activity']['in_flight'], 2)
        key = queued.getheader('X-Request-Id')
        self.assertTrue(json.load(self.request({'id': key}, '/v1/cancel'))['cancelled'])
        self.assertIn(b'request cancelled', queued.read())
        active.close()
        self.assertEqual(self.request(chat()).status, 200)
        active = self.request(chat('?', stream=True))
        key = active.getheader('X-Request-Id')
        self.assertEqual(self.request({}, f'/v1/chat/completions/{key}/cancel').status, 200)
        self.assertIn(b'request cancelled', active.read())
        self.assertEqual(self.request(chat()).status, 200)


class ConfigTests(Fixture):
    def setUp(self):
        super().setUp()
        self.cfg = {'arch': 'nemo', 'exe': '/qualified-strata', 'model_name': 'mistral-5-nano',
                    'model': str(self.model), 'context': 350000, 'bind': '0.0.0.0', 'port': 8080}
        self.path = self.model.with_suffix('.json')
        self.path.write_text(json.dumps(self.cfg))
        self.argv = ['--config', str(self.path)]

    def test_production(self):
        with patch.dict(os.environ, {'STRATA_API_KEY': 'fixture'}, clear=True):
            args, keys = parse_args(self.argv)
            self.assertEqual(os.environ['NEMO_MTP'], '1')
            self.assertEqual(os.environ['NEMO_LOCK_EMBED'], '1')
            parse_args(self.argv)  # matching explicit options are also valid
        self.assertEqual(keys, ['fixture'])
        self.assertEqual(vars(args), dict(engine='/qualified-strata', model=str(self.model),
                                         model_id='mistral-5-nano', ctx=350000, host='0.0.0.0', port=8080,
                                         log_progress=True))

    def rejected(self, extra=(), key='fixture'):
        env = {} if key is None else {'STRATA_API_KEY': key}
        with patch.dict(os.environ, env, clear=True), patch('sys.stderr'), self.assertRaises(SystemExit) as exc:
            parse_args([*self.argv, *extra])
        self.assertEqual(exc.exception.code, 2)

    def test_config_exclusive_and_authenticated(self):
        for key in (None, '', '  ', 'a,b', 'a\nb'):
            self.rejected(key=key)
        for extra in (self.argv, ['--log-progress'], ['--port', '8080'], ['--api-key', 'fixture'], ['--model', '/other']):
            self.rejected(extra)

    def test_production_rejects_unqualified_native_options(self):
        for name, value in [('NEMO_TRACE', '/tmp'), ('NEMO_MTP', '0'), ('NEMO_CHUNK', '2')]:
            with self.subTest(name=name), patch.dict(os.environ, {'STRATA_API_KEY': 'fixture',
                    name: value}, clear=True), patch('sys.stderr'), self.assertRaises(SystemExit):
                parse_args(self.argv)

    def test_strict_schema(self):
        for name in self.cfg:
            self.path.write_text(json.dumps({k: v for k, v in self.cfg.items() if k != name}))
            self.rejected()
        for name, value in [('arch', 'other'), ('exe', '/other'), ('model_name', 'alias'),
                            ('context', 8192), ('context', 350000.0), ('port', 8080.0), ('port', 80),
                            ('bind', '127.0.0.1'), ('args', []), ('tokenizer', '/other'), ('env', {}),
                            ('model', 123), ('model', 'relative'), ('model', '/a/../b'), ('model', '/a\0')]:
            with self.subTest(name=name, value=value):
                self.path.write_text(json.dumps({**self.cfg, name: value}))
                self.rejected()
        for raw in ('{', '[]', 'null', '{"arch":"nemo",' + json.dumps(self.cfg)[1:]):
            self.path.write_text(raw)
            self.rejected()


class CLITests(Fixture):
    def test_module(self):
        mock = self.model.with_suffix('.py')
        mock.write_text(MOCK)
        mock.chmod(0o700)
        cmd = [sys.executable, '-B', '-m', 'serve.nemo', '--model', self.model, '--engine', mock,
               '--ctx', '512', '--port', '0']
        with subprocess.Popen(cmd, env=dict(os.environ, STRATA_API_KEY='fixture,another'),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            try:
                self.assertTrue(select.select([proc.stderr], [], [], 5)[0])
                line = proc.stderr.readline()
                self.assertTrue(line.startswith(b'NemoChonk ready on port '))
                client = http.client.HTTPConnection('127.0.0.1', int(line.split()[-1]), timeout=3)
                self.addCleanup(client.close)
                client.request('POST', '/v1/chat/completions', json.dumps(chat('private-prompt')),
                               {'X-Api-Key': 'another'})
                self.assertEqual(client.getresponse().status, 200)
            finally:
                proc.terminate()
                stdout, stderr = proc.communicate(timeout=5)
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(stdout + stderr, b'')
