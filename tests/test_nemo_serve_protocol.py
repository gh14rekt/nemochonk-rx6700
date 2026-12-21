"""NemoChonk V15 control boundaries, using the existing synthetic GGUF."""

from serve.nemo.chat import Invalid, Output, render
from tests.test_nemo_serve import Fixture, byte_ids, chat


class ProtocolTests(Fixture):
    def test_assistant_prefix(self):
        request = chat()
        base = render(self.tok, request, 512)
        assistant = {'role': 'assistant', 'content': 'answer  '}
        request['messages'].append(assistant)
        self.assertEqual(render(self.tok, request, 512), base + byte_ids('answer  ') + [2])
        request['continue_final_message'] = True
        self.assertEqual(render(self.tok, request, 512), base + byte_ids('answer'))
        request['add_generation_prompt'] = True
        with self.assertRaises(Invalid):
            render(self.tok, request, 512)
        for invalid in (True, 'false', 1):
            with self.assertRaises(Invalid):
                render(self.tok, chat(continue_final_message=invalid), 512)
        assistant['prefix'] = True
        request['messages'].append({'role': 'user', 'content': 'next'})
        with self.assertRaises(Invalid):
            render(self.tok, {'messages': request['messages']}, 512)

    def test_open_reasoning_continuation(self):
        request = chat()
        base = render(self.tok, request, 512)
        request['messages'].append({'role': 'assistant', 'prefix': True, 'content': [
            {'type': 'thinking', 'thinking': 'r', 'closed': False}]})
        ids = render(self.tok, request, 512)
        self.assertEqual(ids, base + [34, *byte_ids('r')])
        out = Output(self.tok, [], prompt=ids)
        result = [d for t in [*byte_ids('x'), 35, 35, *byte_ids('y'), 2] for d in out.feed(t)]
        self.assertEqual(result, [{'reasoning_content': 'x', 'reasoning': 'x'}, {'content': 'y'}])
        self.assertEqual(out.reasoning_tokens, 1)

    def test_aggregate_before_bpe(self):
        request = chat()
        base = render(self.tok, request, 512)
        request['messages'] += [
            {'role': 'assistant', 'content': [{'type': 'text', 'text': t} for t in 'ab']},
            {'role': 'assistant', 'reasoning_content': 'r', 'content': 'y'},
            {'role': 'assistant', 'content': 'z'}]
        self.assertEqual(render(self.tok, request, 512),
                         base + [1257, 34, *byte_ids('r'), 35, *byte_ids('y\n\nz'), 2])

    def test_implicit_think_end_and_parallel_calls(self):
        # vllm/parser/mistral.py: repeated THINK_START, TOOL_CALLS from
        # reasoning, then name{args} fallback alongside explicit ARGS.
        self.tok.raw.append(b'g{"x":1}')
        tokens = [34, 34, *byte_ids('r'), 9, *byte_ids('f'), 32, *byte_ids('{}'),
                  9, len(self.tok.raw) - 1, 2]
        out = Output(self.tok, [])
        deltas = [d for token in tokens for d in out.feed(token)]
        self.assertEqual(deltas.pop(0)['reasoning_content'], 'r')
        calls = [d['tool_calls'][0] for d in deltas]
        self.assertEqual([c['index'] for c in calls], [0, 0, 0, 1, 1])
        self.assertEqual([c['function']['name'] for c in calls if 'id' in c], ['f', 'g'])
        for c in calls:
            if 'id' in c:
                self.assertRegex(c['id'], r'^[A-Za-z0-9]{9}$')
        self.assertEqual(''.join(c['function']['arguments'] for c in calls), '{}{"x":1}')
        self.assertTrue(out.done)
        out = Output(self.tok, [], allow_tools=False)
        self.assertEqual([d for t in [34, 9] for d in out.feed(t)], [])
        self.assertTrue(out.stopped)

    def test_implicit_args_stop(self):
        out = Output(self.tok, ['{}'])
        deltas = [d for t in [9, *byte_ids('f{}')] for d in out.feed(t)]
        self.assertTrue(out.stopped)
        self.assertEqual(len(deltas), 1)
        self.assertEqual(deltas[0]['tool_calls'][0]['function'], {'name': 'f', 'arguments': ''})
