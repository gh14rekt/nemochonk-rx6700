"""CPU tests for model feedback only; no model or production API is contacted."""
import copy
import io
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from feedback import POLICY, shell_feedback, unittest_elapsed
from harness import DEFAULT_LIMITS, DEFAULT_SAMPLING, attempt
from oracle import load_task
from test_agentops import FakeClient, tool_message


def footer(seconds='0.001', count=1, outcome='FAILED (errors=1)'):
    return '-' * 70 + '\nRan %d test%s in %ss\n\n%s\n' % (count, '' if count == 1 else 's', seconds, outcome)


class FeedbackTests(unittest.TestCase):
    def test_duration_is_a_nonnumeric_marker_not_a_selected_time(self):
        prefix = 'E\nTraceback (most recent call last):\nValueError: example\n\n'
        results = []
        for seconds in ('0.000', '0.001', '0.002', '12.345', '3600.999'):
            text = prefix + footer(seconds)
            result, count = unittest_elapsed(text)
            self.assertEqual(count, 1)
            self.assertEqual(result, text.replace(' in ' + seconds + 's', ' in ?s'))
            results.append(result)
        self.assertTrue(all(result == results[0] for result in results))

    def test_counts_failure_details_and_other_elapsed_text_remain_exact(self):
        prefix = 'value=0.001\nassert latency < 0.002\nerror at 12:34:56\n'
        for count in (0, 1, 2, 100):
            for outcome in ('OK', 'OK (skipped=1, expected failures=2)',
                            'FAILED (failures=1, errors=2, skipped=3, expected failures=4, unexpected successes=5)',
                            'FAILED (unexpected successes=1)'):
                text = prefix + footer(count=count, outcome=outcome)
                result, changed = unittest_elapsed(text)
                self.assertEqual(changed, 1)
                self.assertEqual(result, text.replace(' in 0.001s', ' in ?s'))
                self.assertTrue(result.startswith(prefix))
                self.assertTrue(result.endswith(outcome + '\n'))

    def test_nonstandard_or_incomplete_reports_are_not_normalized(self):
        valid = footer()
        invalid = [
            'Ran 1 test in 0.001s\n', valid[:-22], valid.replace('-' * 70, '-' * 69),
            valid.replace('\n', '\r\n'), valid.replace('0.001', '-0.001'),
            valid.replace('0.001', 'NaN'), valid.replace('0.001', '1e-3'),
            valid.replace('0.001', '0.01'), valid.replace('0.001', '00.001'),
            valid.replace('1 test', '01 test'), valid.replace('1 test', '1 tests'),
            valid.replace('1 test', '2 test'), valid.replace('FAILED (errors=1)', 'FAILED'),
            valid.replace('FAILED (errors=1)', 'FAILED (errors=0)'),
            valid.replace('FAILED (errors=1)', 'FAILED (skipped=1)'),
            valid.replace('FAILED (errors=1)', 'OK (errors=1)'),
            valid.replace('FAILED (errors=1)', 'FAILED (errors=1, errors=2)'),
            valid.replace('FAILED (errors=1)', 'FAILED (errors=1, failures=2)'),
            valid + 'more output\n', 'prefix ' + valid,
        ]
        for text in invalid:
            with self.subTest(text=text):
                self.assertEqual(unittest_elapsed(text), (text, 0))

    def test_raw_result_not_mutated_and_nontext_fields_preserved(self):
        raw = {'exit_code': 7, 'stdout': footer(), 'stderr': 'unrelated 0.002s\n', 'output_truncated': True}
        original = copy.deepcopy(raw)
        visible, policy = shell_feedback(raw)
        self.assertEqual(raw, original)
        self.assertIsNot(visible, raw)
        self.assertEqual(policy, {'policy': POLICY, 'replacements': {'stdout': 1, 'stderr': 0}})
        self.assertEqual(visible['exit_code'], 7)
        self.assertTrue(visible['output_truncated'])
        self.assertEqual(visible['stderr'], raw['stderr'])
        self.assertEqual(shell_feedback({'tool_error': 'invalid arguments'})[0], {'tool_error': 'invalid arguments'})

    def test_real_stdlib_footer_and_actual_clock_output_are_preserved_separately(self):
        class Pass(unittest.TestCase):
            def runTest(self):
                pass
        output = io.StringIO()
        with mock.patch('unittest.runner.time.perf_counter', side_effect=(10.0 + i / 1000 for i in itertools.count())):
            unittest.TextTestRunner(stream=output).run(Pass())
        raw = output.getvalue()
        self.assertRegex(raw, r'Ran 1 test in [0-9]+\.[0-9]{3}s')
        visible, replacements = unittest_elapsed(raw)
        self.assertEqual(replacements, 1)
        lo = raw.index(' in ') + 4
        hi = raw.index('s\n\n', lo)
        self.assertEqual(visible, raw[:lo] + '?' + raw[hi:])

    def run_attempt(self, directory, seconds, long_output=False):
        task = load_task('cache-audit')
        client = FakeClient([tool_message('shell', {'command': 'python -m unittest test_public'})])
        clock = [0.0]
        class FixtureSandbox:
            def shell(self, files, _command, _timeout):
                clock[0] += 2.5
                return {'workspace': dict(files), 'exit_code': 1,
                        'stdout': ('x' * 12001 if long_output else 'raw exception\n') + footer(seconds),
                        'stderr': 'e' * (4001 if long_output else 1)}
        limits = dict(DEFAULT_LIMITS, max_turns=2)
        with mock.patch('harness.time.monotonic', side_effect=lambda: clock[0]):
            outcome = attempt(task, client, FixtureSandbox(), 'mock', DEFAULT_SAMPLING, limits, directory, [])
        return client, outcome

    def test_live_feedback_is_equal_raw_artifacts_and_true_time_retained(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = [self.run_attempt(root / str(i), seconds) for i, seconds in enumerate(('0.001', '0.002'))]
            records = [json.loads((root / str(i) / 'turn-01/tool-01.json').read_text()) for i in range(2)]
            self.assertNotEqual(records[0]['raw_output']['stdout'], records[1]['raw_output']['stdout'])
            self.assertNotEqual(records[0]['result']['stdout'], records[1]['result']['stdout'])
            self.assertEqual(records[0]['model_result'], records[1]['model_result'])
            self.assertEqual(results[0][0].seen[1], results[1][0].seen[1])
            self.assertEqual(records[0]['workspace_sha256'], records[1]['workspace_sha256'])
            self.assertEqual(records[0]['wall_s'], 2.5)
            for _client, result in results:
                self.assertEqual(result['status'], 'failure')
                self.assertEqual(result['reason'], 'turn_budget')
                self.assertIsNone(result['ttcr_s'])
                self.assertEqual(result['tool_s'], 5.0)
                self.assertEqual(result['wall_s'], 5.0)
                self.assertEqual(result['tool_calls'], 2)
            self.assertEqual(results[0][1]['trajectory_sha256'], results[1][1]['trajectory_sha256'])

    def test_existing_caps_apply_before_normalization_and_raw_output_is_complete(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / 'task'
            _client, result = self.run_attempt(root, '0.002', long_output=True)
            record = json.loads((root / 'turn-01/tool-01.json').read_text())
            self.assertGreater(len(record['raw_output']['stdout']), 12000)
            self.assertEqual(len(record['raw_output']['stderr']), 4001)
            self.assertEqual(record['result'], record['model_result'])
            self.assertEqual(len(record['model_result']['stdout']), 12000)
            self.assertEqual(len(record['model_result']['stderr']), 4000)
            self.assertTrue(record['model_result']['output_truncated'])
            self.assertEqual(record['feedback_normalization']['replacements'], {'stdout': 0, 'stderr': 0})
            self.assertEqual(result['reason'], 'turn_budget')


if __name__ == '__main__':
    unittest.main()
