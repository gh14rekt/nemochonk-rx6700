"""A quoted reasoning closer must not turn code examples into live tool calls."""
import unittest

from serve.frontend import OutputParser


CALL = ('<tool_call>\n<function=read_file>\n<parameter=path>example.txt'
        '</parameter>\n</function>\n</tool_call>')
TOOLS = [{'name': 'read_file', 'parameters': {'properties': {'path': {'type': 'string'}}}}]


def parse(parts, *, finish='stop', stream=True):
    parser = OutputParser(thinking=True, tools=TOOLS, stream_tools=stream)
    events = []
    for part in parts:
        events.extend(parser.feed(part))
    events.extend(parser.finish(finish))
    return {
        'reasoning': ''.join(e.text for e in events if e.kind == 'reasoning'),
        'content': ''.join(e.text for e in events if e.kind == 'content'),
        'calls': [(e.call.name, e.call.arguments) for e in events if e.kind == 'tool_call'],
        'announced': [e.call.name for e in events if e.kind == 'tool_start'],
    }


class QuotedThinkEnd(unittest.TestCase):
    def test_fenced_special_token_literal_stays_reasoning_at_length_cap(self):
        thought = ('Plan.\n```python\ntext = "<think>a</think><|im_start|>b<|im_end|>"\n'
                   '```\nContinue considering the span boundaries.')
        for width in (1, 2, 7, 64, len(thought)):
            with self.subTest(width=width):
                got = parse([thought[i:i + width] for i in range(0, len(thought), width)], finish='length')
                self.assertEqual(got, dict(reasoning=thought, content='', calls=[], announced=[]))

    def test_quoted_closer_and_call_do_not_execute_then_real_call_survives(self):
        for fence in ('```', '~~~'):
            thought = 'Example:\n' + fence + 'xml\nprefix</think>suffix\n' + CALL + '\n' + fence + '\n'
            text = thought + '</think>\n' + CALL
            for width in (1, 7, 64, len(text)):
                for stream in (False, True):
                    with self.subTest(fence=fence, width=width, stream=stream):
                        got = parse([text[i:i + width] for i in range(0, len(text), width)], stream=stream)
                        self.assertEqual(got['reasoning'], thought)
                        self.assertEqual(got['content'], '')
                        self.assertEqual(got['calls'], [('read_file', {'path': 'example.txt'})])

    def test_fences_and_closers_cross_every_two_piece_boundary(self):
        thought = 'Closed `code`.\n```xml\nprefix</think>suffix\n' + CALL + '\n```\nDone.\n'
        text = thought + '</think>\nanswer'
        for cut in range(len(text) + 1):
            with self.subTest(cut=cut):
                self.assertEqual(parse([text[:cut], text[cut:]]),
                                 dict(reasoning=thought, content='answer', calls=[], announced=[]))

    def test_real_newline_closer_after_unfinished_example_remains_a_boundary(self):
        # Preserve the existing recovery contract; text alone is ambiguous here.
        for thought in ('plain', '```python\nunclosed example', 'inline `unfinished'):
            for newline in ('\n', '\r\n', '\r'):
                text = thought + '</think>' + newline + CALL
                for width in (1, 7, len(text)):
                    with self.subTest(thought=thought, newline=newline, width=width):
                        got = parse([text[i:i + width] for i in range(0, len(text), width)])
                        self.assertEqual(got['reasoning'], thought)
                        # Existing streaming behavior may retain a CR; it must
                        # not turn the real tool wrapper into ordinary content.
                        self.assertEqual(got['content'].strip('\r\n'), '')
                        self.assertEqual(got['calls'], [('read_file', {'path': 'example.txt'})])


if __name__ == '__main__':
    unittest.main()
