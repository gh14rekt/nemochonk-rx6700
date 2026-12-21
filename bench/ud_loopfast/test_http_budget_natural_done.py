#!/usr/bin/env python3
"""Host-only control-flow tests. A scripted engine is not a model quality gate."""
import argparse
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import queue
import sys
import threading
import types
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True  # imports from the canonical source tree are read-only

ARG = argparse.ArgumentParser()
ARG.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
ARG.add_argument('--candidate', type=Path)
ARGS, REMAIN = ARG.parse_known_args()
if ARGS.candidate is None:
    ARGS.candidate = ARGS.repo / "serve/server.py"
sys.path.insert(0, str(ARGS.repo))
spec = importlib.util.spec_from_file_location('serve.server', ARGS.candidate)
srv = importlib.util.module_from_spec(spec)
sys.modules['serve.server'] = srv
spec.loader.exec_module(srv)
srv.ROOT = ARGS.repo
from serve.frontend import ChatTemplate

ENV = 'STRATA_HTTP_BUDGET_NATURAL_DONE'
TOOLS = [{'name': 'search', 'parameters': {'type': 'object', 'properties': {'q': {'type': 'string'}}}}]
TOOL_OPEN = '<tool_call>\n<function=search>\n'
TOOL_BODY = '<parameter=q>\n2+2\n</parameter>\n</function>\n</tool_call>'


class ScriptedNative(srv.StrataEngine):
    """DONE appears only after iteration resumes past final T; premature close records STOP."""
    def __init__(self, tok, text, answer='Answer.', overrun=False, missing_done=False):
        self.tok, self.text, self.answer = tok, text, answer
        self.spawn = ('strata', ['--native', 'fake.gguf', '--loop-adapter', 'fake.safetensors'],
                      None, None, None, False, None)
        self.max_context = 32768
        self.last = {}
        self.info = {}
        self.base = None
        self.calls, self.ends = [], []
        self.overrun, self.missing_done = overrun, missing_done
        self.cancel_after = None

    def alive(self):
        return True

    def death_note(self):
        return 'scripted protocol only'

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        if self.base is None:
            self.base = list(ids)
        assert ids[:len(self.base)] == self.base
        suffix = ids[len(self.base):]
        decoded = self.tok.decode(suffix)
        if decoded.endswith(TOOL_OPEN):
            pending = self.tok.encode(TOOL_BODY, parse_special=True)
        elif srv.REASONING_WRAP_UP in decoded:
            pending = self.tok.encode(self.answer, parse_special=True)
        else:
            whole = self.tok.encode(self.text, parse_special=True)
            assert whole[:len(suffix)] == suffix, (decoded, self.text)
            pending = whole[len(suffix):]
        pending += self.tok.encode('<|im_end|>', parse_special=True)
        produced, natural = 0, False
        call = {'ids': list(ids), 'cap': max_new, 'sampling': dict(sampling or {})}
        self.calls.append(call)
        try:
            for token in pending[:max_new + int(self.overrun)]:
                if cancel.is_set():
                    return
                produced += 1
                yield token
                if self.cancel_after is not None and produced == self.cancel_after:
                    cancel.set()
            # Reading this heartbeat is not sufficient: the consumer must still read DONE.
            yield None
            natural = True
            if not self.missing_done:
                self.last = self.record(ids, produced, 'length')
        finally:
            if not natural:
                self.last = self.record(ids, produced, 'cancel')
            self.ends.append({'cap': max_new, 'generated': produced,
                              'natural_done': natural and not self.missing_done,
                              'stop_sent': not natural})

    @staticmethod
    def record(ids, produced, finish):
        return {'generated': produced, 'prompt_tokens': len(ids), 'prompt_ms': 1.0,
                'decode_ms': 1.0, 'finish': finish, 'reused': 0, 'prompt_read': len(ids)}


def fixture(text, flag='1', budget=20, cap=400, answer='Answer.', force=None,
            sampling=None, engine_options=None, before=None):
    tok = srv.ByteTokenizer()
    eng = ScriptedNative(tok, text, answer, **(engine_options or {}))
    svc = srv.Service(eng, tok, ChatTemplate(ARGS.repo / 'serve/chat_template.jinja'))
    svc.repeat_stop_tokens = 0
    ids = tok.encode('<|im_start|>assistant\n<think>\n', parse_special=True)
    cancel = threading.Event()
    if before:
        before(eng, svc, cancel)
    req = {'temperature': 0, 'reasoning_budget_tokens': budget, **(sampling or {})}
    with patch.dict(os.environ, {ENV: flag}), contextlib.redirect_stdout(io.StringIO()) as log:
        events = list(svc.run(ids, True, TOOLS if force else [], cap, req, cancel, force))
    return eng, svc, events, log.getvalue()


def semantic(events):
    evs = [(p.kind, p.text, (p.call.name, p.call.arguments) if p.call else None)
           for k, p in events if k == 'event']
    done = next(p for k, p in events if k == 'done')
    return evs, {k: done[k] for k in ['finish', 'completion_tokens', 'reasoning_tokens', 'reasoning_recoveries']}


class BudgetDoneTests(unittest.TestCase):
    LONG = 'Consider every requirement carefully. ' * 8 + '</think>\n\nAnswer.'

    def paired(self, text=None, **kwargs):
        base = fixture(text or self.LONG, flag='0', **kwargs)
        cand = fixture(text or self.LONG, flag='1', **kwargs)
        self.assertEqual(semantic(base[2]), semantic(cand[2]))
        return base, cand

    def test_budget_keeps_text_limit_and_drains_real_end(self):
        base, cand = self.paired()
        self.assertEqual([c['cap'] for c in cand[0].calls][0], 20)
        self.assertEqual(cand[0].ends[0], {'cap': 20, 'generated': 20, 'natural_done': True, 'stop_sent': False})
        self.assertTrue(base[0].ends[0]['stop_sent'])
        self.assertEqual(base[0].calls[1]['ids'], cand[0].calls[1]['ids'])
        self.assertIn('action=wrap', cand[3])
        self.assertEqual(cand[1].totals['requests'], 1)

    def test_early_content_transparently_continues_to_original_cap(self):
        base, cand = self.paired('ok</think>\n\n' + 'abcdefghijklmnopqrstuvwxyz' * 8, budget=20, cap=100)
        self.assertEqual([c['cap'] for c in cand[0].calls], [20, 80])
        self.assertTrue(cand[0].ends[0]['natural_done'])
        self.assertNotIn(srv.REASONING_WRAP_UP, cand[0].tok.decode(cand[0].calls[-1]['ids']))
        self.assertEqual(semantic(cand[2])[1]['completion_tokens'], 100)

    def test_utf8_dirty_boundary_uses_cap_one_without_losing_bytes(self):
        base, cand = self.paired('abcdЖ then more thoughts. ' * 8 + '</think>\n\nAnswer.', budget=5)
        self.assertEqual([c['cap'] for c in cand[0].calls][:2], [5, 1])
        self.assertTrue(all(x['natural_done'] for x in cand[0].ends[:2]))
        reasoning = ''.join(p.text for k, p in cand[2] if k == 'event' and p.kind == 'reasoning')
        self.assertTrue(reasoning.startswith('abcdЖ'))
        self.assertNotIn('\ufffd', reasoning)

    def test_partial_think_close_is_finished_then_transparent_content(self):
        base, cand = self.paired('abc</think>\n\nAnswer with a long enough tail.', budget=6)
        caps = [c['cap'] for c in cand[0].calls]
        self.assertEqual(caps[0], 6)
        self.assertIn(1, caps[1:])
        self.assertNotIn('action=wrap', cand[3])

    def test_dirty_fragment_has_bounded_cap_one_retries_then_old_path(self):
        # Force a long pending fragment to exercise the guard, not a tokenizer/model claim.
        with patch.object(srv.Detokenizer, 'pending', lambda d: len(d.ids) < 90):
            base, cand = self.paired()
        caps = [c['cap'] for c in cand[0].calls]
        self.assertEqual(caps[:65], [20] + [1] * 64)
        self.assertEqual(caps[65], 316)
        self.assertEqual(len(caps), 67)
        self.assertIn('dirty-boundary fallback', cand[3])
        self.assertTrue(cand[0].ends[65]['stop_sent'])

    def test_stop_string_after_transparent_leg_still_interrupts(self):
        base, cand = self.paired('ok</think>\n\nabcdefghijkSTOPdiscard this.', budget=20,
                                sampling={'stop': ['STOP']})
        self.assertEqual(semantic(cand[2])[1]['finish'], 'stop')
        self.assertTrue(cand[0].ends[-1]['stop_sent'])
        done = next(p for k, p in cand[2] if k == 'done')
        self.assertEqual(done['stop_sequence'], 'STOP')

    def test_forced_tool_wrap_keeps_call_and_arguments(self):
        base, cand = self.paired(force=TOOL_OPEN)
        self.assertTrue(cand[0].ends[0]['natural_done'])
        calls = [p.call for k, p in cand[2] if k == 'event' and p.kind == 'tool_call']
        self.assertEqual([(c.name, c.arguments) for c in calls], [('search', {'q': '2+2'})])
        self.assertEqual(base[0].calls[1]['ids'], cand[0].calls[1]['ids'])

    def test_forced_tool_after_early_thinking_close_preserves_interrupt(self):
        base, cand = self.paired('ok</think>\n\nText.', budget=50, force=TOOL_OPEN)
        self.assertTrue(cand[0].ends[0]['stop_sent'])
        self.assertEqual(base[0].calls[1]['ids'], cand[0].calls[1]['ids'])

    def test_user_cancel_still_stops_and_never_wraps(self):
        def stop(eng, svc, cancel):
            eng.cancel_after = 7
        base, cand = self.paired(before=stop)
        self.assertEqual(len(cand[0].calls), 1)
        self.assertTrue(cand[0].ends[0]['stop_sent'])
        self.assertEqual(semantic(cand[2])[1]['finish'], 'cancel')

    def test_disconnect_before_done_still_stops(self):
        tok = srv.ByteTokenizer(); eng = ScriptedNative(tok, self.LONG)
        svc = srv.Service(eng, tok, ChatTemplate(ARGS.repo / 'serve/chat_template.jinja'))
        ids = tok.encode('<|im_start|>assistant\n<think>\n', parse_special=True)
        with patch.dict(os.environ, {ENV: '1'}), contextlib.redirect_stdout(io.StringIO()):
            it = svc.run(ids, True, [], 400, {'temperature': 0, 'reasoning_budget_tokens': 20}, threading.Event())
            next(it); it.close()
        self.assertEqual(len(eng.calls), 1)
        self.assertTrue(eng.ends[0]['stop_sent'])

    def test_sampled_and_nonloop_requests_keep_old_caps(self):
        for changes in [dict(sampling={'temperature': .7}),
                        dict(before=lambda e, s, c: setattr(e, 'spawn',
                             ('strata', ['--native', 'fake.gguf'], *e.spawn[2:])) )]:
            with self.subTest(changes=list(changes)):
                base, cand = self.paired(**changes)
                self.assertEqual([c['cap'] for c in base[0].calls], [c['cap'] for c in cand[0].calls])
                self.assertTrue(cand[0].ends[0]['stop_sent'])
                self.assertNotIn('budget natural DONE', cand[3])

    def test_no_budget_does_not_split(self):
        base, cand = self.paired(budget=0)
        self.assertEqual(len(cand[0].calls), 1)
        self.assertEqual(cand[0].calls[0]['cap'], 400)

    def test_model_engine_env_enables_with_parent_off(self):
        def engine_env(eng, svc, cancel):
            eng.spawn = (*eng.spawn[:4], {ENV: '1'}, *eng.spawn[5:])
        eng, _, _, log = fixture(self.LONG, flag='0', before=engine_env)
        self.assertEqual(eng.calls[0]['cap'], 20)
        self.assertTrue(eng.ends[0]['natural_done'])
        self.assertIn('action=wrap', log)

    def test_model_engine_env_zero_or_empty_overrides_parent_on(self):
        for value in [{ENV: '0'}, {}]:
            with self.subTest(env=value):
                def engine_env(eng, svc, cancel):
                    eng.spawn = (*eng.spawn[:4], value, *eng.spawn[5:])
                eng, _, _, log = fixture(self.LONG, flag='1', before=engine_env)
                self.assertEqual(eng.calls[0]['cap'], 400)
                self.assertTrue(eng.ends[0]['stop_sent'])
                self.assertNotIn('budget natural DONE', log)

    def test_invalid_engine_overrun_fails_instead_of_dropping_token(self):
        with self.assertRaisesRegex(srv.EngineDied, 'exceeded its token cap'):
            fixture(self.LONG, engine_options={'overrun': True})

    def test_missing_done_cannot_be_mistaken_for_natural_finish(self):
        with self.assertRaisesRegex(srv.EngineDied, 'without its complete length DONE'):
            fixture(self.LONG, engine_options={'missing_done': True})


class WireDrainTests(unittest.TestCase):
    """Uses the actual StrataEngine.generate parser, not the scripted generator above."""
    @staticmethod
    def wire():
        eng = object.__new__(srv.StrataEngine)
        eng.proc = types.SimpleNamespace(stdin=io.StringIO())
        eng.lines = queue.Queue()
        for line in ['T 65', 'DONE 1 1 1.0 2.0 length 0 0 0 0 0 0 0 0 1 0']:
            eng.lines.put(line)
        eng.alive = lambda: True
        eng.can_stop = True
        eng.silence_s = 1
        eng.info = {}
        eng.last = {}
        eng.sampling_keys = lambda *args: ''
        eng.turn_key = lambda *args: ''
        return eng

    def test_close_after_final_t_still_sends_stop(self):
        eng = self.wire(); it = eng.generate([1], 1, {}, threading.Event())
        self.assertEqual(next(it), 65)
        it.close()
        self.assertIn('STOP\n', eng.proc.stdin.getvalue())

    def test_natural_iteration_reads_done_without_stop(self):
        eng = self.wire()
        self.assertEqual(list(eng.generate([1], 1, {}, threading.Event())), [65])
        self.assertNotIn('STOP\n', eng.proc.stdin.getvalue())
        self.assertEqual(eng.last['finish'], 'length')


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0], *REMAIN])
