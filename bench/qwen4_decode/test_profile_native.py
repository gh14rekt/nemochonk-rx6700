"""CPU protocol regressions for ordered diagnostics, output caps and pooled accounting."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('decode_profile', Path(__file__).with_name('profile_native.py'))
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)

TIMING = ('strata decode timing: 2 windows, avg T 2.00, 1.50 tokens/window, 10.00 ms/window = '
          'verify 7.00 (GPU-reach wait 1.00 + per-layer host 0.00 [plan 0.00 actq 0.00 jobs 0.00 '
          'CPU 0.00] + stage 0.00) + commit/emit 1.00 + draft 2.00; per layer-window: CPU experts 0.00')
SUMMARY = 'strata serve: prompt 2 tokens = 0 reused + 2 read'
SPLIT = 'strata serve: stage 0: 2 windows; per window: wait for the GPU 1.000 ms, pool + plan 0.000 ms, host staging 0.000 ms, commit 0.500 ms'
DEPTH = p.DEPTH_PREFIX + '1/2 0/0 0/0 0/0 0/0'
DONE = 'DONE 3 2 10.0 20.0 length 1 2 0 0 0 0 0 0.0 2 0 chunk=2 experts_streamed=0'
SOURCE = {'ids': [10, 11], 'cap': 4096, 'frozen_generated_cap': 3,
          'case': 'agentops/0', 'request_sha256': 'a' * 64, 'corpus_index': 0}


class ProfileTest(unittest.TestCase):
    def receive(self, lines, mode='timing', cap=3):
        values = list(enumerate(lines, start=2))
        def take():
            if not values:
                raise RuntimeError('native EOF before completion')
            return values.pop(0)
        result = p.receive_profile(take, lambda x: None, SOURCE, cap, mode, 1, 1)
        return result, [line for _, line in values]

    def test_decode_timer_scope_uses_effective_config_flag(self):
        off = p.decode_timer_scope({})
        self.assertIn('after decode_ms', off)
        for value in ('0', 0):
            self.assertEqual(p.decode_timer_scope({'STRATA_DFLASH2_TAP_CACHE': value}), off)
        for value in ('1', 1):
            env = {'STRATA_DFLASH2_TAP_CACHE': value}
            p.clean_profile_environment(env)
            scope = p.decode_timer_scope(env)
            self.assertIn('inside decode_ms', scope)
            self.assertIn('before live tap ownership is published', scope)
            self.assertNotEqual(scope, off)

    def test_depth_after_done_and_summary_is_consumed(self):
        row, remaining = self.receive(['T 20', 'T 21', 'T 22', TIMING, DONE, SUMMARY, SPLIT, DEPTH, 'NEXT'])
        self.assertEqual(remaining, ['NEXT'])
        self.assertEqual(row['generated'], 3)
        self.assertEqual(row['diagnostics']['timing']['windows'], 2)
        self.assertEqual(row['diagnostics']['timing']['tokens_per_window_actual'], 1.5)
        self.assertEqual(row['original_request_cap'], 4096)

    def test_stderr_barrier_may_precede_stdout_tokens_and_done(self):
        row, remaining = self.receive([TIMING, SUMMARY, SPLIT, DEPTH, 'T 20', 'T 21', 'T 22', DONE, 'NEXT'])
        self.assertEqual(remaining, ['NEXT'])
        self.assertEqual(row['tokens'], [20, 21, 22])

    def test_missing_barrier_fails_before_another_request(self):
        with self.assertRaisesRegex(RuntimeError, 'EOF'):
            self.receive(['T 20', 'T 21', 'T 22', TIMING, DONE, SUMMARY, SPLIT])

    def test_error_after_done_is_not_lost(self):
        with self.assertRaisesRegex(RuntimeError, 'FATAL'):
            self.receive(['T 20', 'T 21', 'T 22', TIMING, DONE, SUMMARY, 'FATAL failed callback'])

    def test_actual_count_must_not_exceed_cap(self):
        with self.assertRaisesRegex(RuntimeError, 'exceeds request cap'):
            self.receive(['T 20', 'T 21', 'T 22', DONE, SUMMARY], mode='clean', cap=2)

    def test_natural_stop_uses_actual_count(self):
        row, _ = self.receive(['T 20', 'T 21', 'T 22', DONE.replace(' length ', ' stop '), SUMMARY], mode='clean', cap=128)
        self.assertEqual(p.summarize([row])['pooled_tg_tps'], 150)

    def test_frozen_actual_cap_and_screening_are_distinct_from_http_budget(self):
        raw = {'ids': [10, 11], 'cap': 4096, 'request_sha256': 'a' * 64,
               'token_ids_sha256': p.q.ids_sha([10, 11]), 'expected_observation': {'engine_generated': 1931}}
        corpus = {'rows': [raw]}
        full = p.corpus_rows(corpus, None, None)[0]
        screen = p.corpus_rows(corpus, 128, None)[0]
        self.assertEqual((full['effective_cap'], screen['effective_cap'], screen['cap']), (1931, 128, 4096))
        raw['token_ids_sha256'] = 'b' * 64
        with self.assertRaisesRegex(RuntimeError, 'identity mismatch'):
            p.corpus_rows(corpus, None, None)

    def test_gpu_operator_names_and_unknown_suffix(self):
        d = p.Diagnostics()
        d.observe('strata decode GPU stages (ms/window): GDN layers: hc-read0 0.10 q8+qkv/q-idx gemv 2.30   hc0 norm 0.01 | QSA layers: attention 1.20 | total 3.61 ms/window over 2 windows')
        self.assertEqual(d.gpu[0]['GDN']['hc0 norm'], .01)
        self.assertEqual(d.gpu[0]['QSA']['attention'], 1.2)
        with self.assertRaisesRegex(RuntimeError, 'Unparsed GPU'):
            p.operators(' unknown-kernel 1.20')

    def test_invalid_depth_counter_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'Invalid depth'):
            p.Diagnostics().observe(p.DEPTH_PREFIX + '3/2 0/0 0/0 0/0 0/0')


if __name__ == '__main__':
    unittest.main()
