"""Warm native profiling protocol and accounting; synthetic CPU evidence only."""
import copy
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import test_profile_native as cold

p = cold.p
WIDTH = ('strata dflash2: widths cost_mode=affine noninitial_counts 0 1 0 0 0 0 0 0 '
         'noninitial_mean_ms 0.000 7.123 0.000 0.000 0.000 0.000 0.000 0.000 '
         'cost_samples 0 0 0 0 0 0 0 0')
DFLASH = ('strata dflash2: 2 windows, 3 tokens, T 8, 1 asks 2.00 ms, context 42 rows 3.00 ms '
          '(per window 1.50 ms), accepted 1/2, by depth 1/2')
DONE = 'DONE 3 6 10.0 20.0 stop 1 2 4 0 0 0 0 0.0 2 0 chunk=2 experts_streamed=0'


def corpus():
    rows = []
    for i, ids in enumerate(([10, 11], [10, 11, 20, 21, 22, 12])):
        rows.append({'ids': ids, 'cap': 64000, 'request_sha256': str(i)*64,
                     'token_ids_sha256': p.q.ids_sha(ids), 'expected_observation': {
                         'engine_generated': 3, 'finish': 'stop', 'reused_tokens': 4 if i else 0,
                         'fresh_tokens': len(ids)-(4 if i else 0), 'output_ids_sha256': p.q.ids_sha([20, 21, 22])}})
    return {'schema': 'qwen4-warm-decode-profile-corpus-v1', 'initial_cache_state': 'empty',
            'capture_sha256': 'f'*64, 'rows': rows}


def receive(lines=None, source=None, mode='timing'):
    source = source or p.corpus_rows(corpus(), None, None, True)[1]
    frames = list(enumerate(lines or ['RESUME 4', 'T 20', 'T 21', 'T 22', WIDTH, DFLASH,
                                    cold.TIMING, DONE, 'strata serve: prompt 6 tokens = 4 reused + 2 read',
                                    cold.SPLIT, cold.DEPTH], start=2))
    def take():
        if not frames:
            raise RuntimeError('EOF')
        return frames.pop(0)
    return p.receive_profile(take, lambda x: None, source, source['effective_cap'], mode, 1, 1, warm=True)


class WarmProfileTest(unittest.TestCase):
    def test_warm_preserves_original_budget_and_complete_sequence(self):
        value = corpus()
        original = copy.deepcopy(value)
        rows = p.corpus_rows(value, None, None, True)
        self.assertEqual([r['effective_cap'] for r in rows], [64000, 64000])
        self.assertEqual([r['frozen_generated_cap'] for r in rows], [3, 3])
        self.assertEqual(value, original)
        self.assertEqual(p.corpus_rows(value, None, None)[0]['effective_cap'], 3)

    def test_warm_rejects_missing_history_or_borrowed_observations(self):
        for change in (
                lambda x: x.update(initial_cache_state='unknown'),
                lambda x: x.update(capture_sha256=''),
                lambda x: x['rows'][0]['expected_observation'].update(reused_tokens=1, fresh_tokens=1),
                lambda x: x['rows'][1]['expected_observation'].update(reused_tokens=0, fresh_tokens=6),
                lambda x: x['rows'][1]['expected_observation'].update(fresh_tokens=6),
                lambda x: x['rows'][1]['expected_observation'].pop('engine_generated'),
                lambda x: x['rows'][1].pop('token_ids_sha256'),
                lambda x: x['rows'][1]['expected_observation'].update(output_ids_sha256='bad'),
                lambda x: x['rows'][1]['expected_observation'].update(output_ids_sha256=None),
                lambda x: x['rows'][1]['expected_observation'].update(finish='length')):
            value = corpus(); change(value)
            with self.assertRaises(RuntimeError):
                p.corpus_rows(value, None, None, True)
        for cap, indices in ((128, None), (None, [1])):
            with self.assertRaisesRegex(RuntimeError, 'history'):
                p.corpus_rows(corpus(), cap, indices, True)

    def test_explicit_policy_and_bracket_modes(self):
        base = ['--adapt-every', '0', '--pipeline-windows', '0', '--prompt-cache', '0']
        p.validate_cache_policy(base, False)
        with self.assertRaises(RuntimeError): p.validate_cache_policy(base, True)
        warm = base[:-1]+['6', '--prompt-cache-every', '16384', '--conversation-cache-mib', '0']
        p.validate_cache_policy(warm, True)
        p.validate_cache_policy(warm+['--prompt-cache-root', '2048'], True)
        for args in (warm+['--prompt-cache', '0'], warm+['--prompt-cache-root', '4096'], warm[:-1]+['2048']):
            with self.assertRaises(RuntimeError): p.validate_cache_policy(args, True)
        self.assertEqual(p.profile_modes(True, None), ['clean', 'timing', 'clean'])
        self.assertEqual(p.profile_modes(True, ['clean', 'phase', 'clean']), ['clean', 'phase', 'clean'])
        self.assertEqual(p.profile_modes(True, ['clean', 'rocprof', 'clean']), ['clean', 'rocprof', 'clean'])
        self.assertEqual(p.profile_modes(True, ['clean', 'hc-capture', 'clean']), ['clean', 'hc-capture', 'clean'])
        with self.assertRaises(RuntimeError): p.profile_modes(False, ['phase'])
        for modes in (['timing'], ['clean', 'verify', 'clean'], ['clean', 'timing']):
            with self.assertRaises(RuntimeError): p.profile_modes(True, modes)

    def test_arithmetic_profile_allows_configured_path_and_keeps_observers_out(self):
        env = {'STRATA_DFLASH2_QWEN_PROFILE': 'mixed', 'STRATA_DFLASH2': '/models/qwen4-dflash2-Q4_0.gguf',
               'STRATA_DFLASH2_T': '0', 'STRATA_Q4_MICROPIPE': '4'}
        original = dict(env)
        with self.assertRaises(RuntimeError): p.q.clean_environment(env)
        p.clean_profile_environment(env)
        self.assertEqual(env, original)
        p.clean_profile_environment(dict(env, STRATA_DFLASH2='/another-mount/qwen4-dflash2-Q4_0.gguf'))
        for key, value in (('STRATA_DFLASH2_QWEN_PROFILE', 'native'), ('STRATA_DFLASH2', 'relative.gguf'),
                           ('STRATA_TRACE', '0'), ('STRATA_STATE_HASH', '0'), ('STRATA_DECODE_TIMING', '0'),
                           ('STRATA_VERIFY_PROFILE', '0'), ('STRATA_SPEC_DEPTH', '0'),
                           ('STRATA_DFLASH2_REPLAY', '/forced.bin'), ('STRATA_DFLASH2_RECORD', '/record.bin')):
            with self.assertRaises(RuntimeError): p.clean_profile_environment(dict(env, **{key: value}))

    def test_causal_profile(self):
        env = {'STRATA_DYMOO': '1', 'STRATA_DFLASH2_QWEN_PROFILE': 'native', 'STRATA_DFLASH2': '/models/draft.gguf'}
        p.clean_profile_environment(env)
        for key, value in (('STRATA_DYMOO', '2'), ('STRATA_DFLASH2_QWEN_PROFILE', 'mixed'),
                           ('STRATA_DFLASH2', 'relative.gguf'), ('STRATA_DFLASH2_RECORD', '/record.bin')):
            with self.assertRaises(RuntimeError):
                p.clean_profile_environment(dict(env, **{key: value}))

    def test_warm_receive_exact_prefix_output_and_width_census(self):
        row = receive()
        self.assertEqual((row['reused'], row['read_n'], row['resume']), (4, 2, 4))
        census = p.summarize([row])['dflash_noninitial_widths']['2']
        self.assertEqual(census['windows'], 1)
        self.assertLessEqual(census['verify_commit_total_ms_bounds'][0], 7.123)
        self.assertGreaterEqual(census['verify_commit_total_ms_bounds'][1], 7.123)
        self.assertIn('excludes drafter', census['scope'])
        budget = row['diagnostics']['timing']['host_component_total_ms_bounds']
        self.assertAlmostEqual(budget['unattributed_ms'][0], -.08)
        self.assertAlmostEqual(budget['unattributed_ms'][1], .08)

    def test_warm_output_and_checkpoint_disagreement_fail(self):
        for key, value in (('output_ids_sha256', 'a'*64), ('reused_tokens', 3), ('engine_generated', 2)):
            source = p.corpus_rows(corpus(), None, None, True)[1]
            source['expected_observation'][key] = value
            with self.assertRaisesRegex(RuntimeError, 'Warm own capture mismatch'):
                receive(source=source)

    def test_depth_order_and_dflash_census_refusals(self):
        # Native DFlash reports precede the stderr completion summary even if
        # all stderr arrives before stdout. The existing stream barrier survives.
        lines = [WIDTH, DFLASH, cold.TIMING, 'strata serve: prompt 6 tokens = 4 reused + 2 read',
                 cold.SPLIT, cold.DEPTH, 'RESUME 4', 'T 20', 'T 21', 'T 22', DONE]
        self.assertEqual(receive(lines)['generated'], 3)
        for bad in (WIDTH.replace('counts 0 1', 'counts 0 2'), WIDTH.replace('7.123', 'nan'),
                    WIDTH.replace('affine', 'unknown')):
            with self.assertRaises(RuntimeError): receive([bad]+lines[1:])
        with self.assertRaisesRegex(RuntimeError, 'census differs'):
            receive([WIDTH, DFLASH.replace('3 tokens', '4 tokens')]+lines[2:])

    def test_cumulative_rounding_interval_not_difference_of_means(self):
        def stage(n, mean):
            return {0: {'cumulative_windows': n, **{k: mean for k in
                       ('gpu_wait_ms', 'pool_plan_ms', 'staging_ms', 'commit_ms')}}}
        delta = p.split_deltas(stage(100, 1), stage(110, 1.091))[0]
        self.assertEqual(delta['verifier_windows'], 10)
        lo, hi = delta['host_total_ms_bounds']['commit_ms']
        self.assertAlmostEqual(lo, 19.905); self.assertAlmostEqual(hi, 20.115)
        for current in (stage(99, 1), stage(100, 1), stage(110, .1)):
            with self.assertRaises(RuntimeError): p.split_deltas(stage(100, 1), current)

    def test_adaptive_work_may_differ_but_output_may_not(self):
        a = receive(); b = copy.deepcopy(a)
        b['accept'] += 1
        b['diagnostics']['widths']['noninitial_counts'][1] += 1
        with self.assertRaisesRegex(RuntimeError, 'trajectory mismatch'): p.compare([a], [b])
        result = p.compare([a], [b], warm=True)
        self.assertFalse(result['output_ids_and_spec_counters_equal'])
        self.assertTrue(result['raw_adaptive_differences'])
        b['tokens'][0] += 1
        with self.assertRaisesRegex(RuntimeError, 'trajectory mismatch'): p.compare([a], [b], warm=True)

    def test_clean_controls_bound_drift_without_overclaim(self):
        def arm(a, b): return [{'tg_ms': a, 'reused': 0}, {'tg_ms': b, 'reused': 100}]
        value = p.clean_bracket(arm(100, 200), arm(110, 250), arm(110, 220))
        low, high = value['scopes']['warm']['observed_ratio_to_clean_range']
        self.assertAlmostEqual(low, 249.95/220.05); self.assertAlmostEqual(high, 250.05/199.95)
        self.assertFalse(value['confidence_interval'])
        self.assertFalse(value['pure_observer_overhead_claim'])

    def test_trace_requires_dispatch_records_and_binds_raw_files(self):
        with tempfile.TemporaryDirectory(prefix='warm-trace-test-') as directory:
            arm = Path(directory)
            trace = arm / 'rocprof'
            trace.mkdir()
            with self.assertRaisesRegex(RuntimeError, 'no kernel trace records'):
                p.trace_manifest(trace, arm)
            kernel = trace / 'capture_kernel_trace.csv'
            kernel.write_text('Agent_Id,Kernel_Name,Start_Timestamp,End_Timestamp\n')
            with self.assertRaisesRegex(RuntimeError, 'no kernel trace records'):
                p.trace_manifest(trace, arm)
            with kernel.open('a') as stream:
                stream.write('1,fixture_only,10,20\n')
            manifest = p.trace_manifest(trace, arm)
            self.assertEqual(manifest['files'][0]['sha256'], p.q.sha(kernel))
            self.assertEqual(manifest['files'][0]['path'], 'rocprof/capture_kernel_trace.csv')
            self.assertIn('Instrumented', manifest['scope'])
            self.assertEqual(manifest['kernel_records'], 1)
            self.assertEqual(manifest['agent_ids'], [1])
            for record in ['1,,10,20', '1,fixture_only,20,10', '1,fixture_only,invalid,20']:
                kernel.write_text('Agent_Id,Kernel_Name,Start_Timestamp,End_Timestamp\n' + record + '\n')
                with self.assertRaises(RuntimeError):
                    p.trace_manifest(trace, arm)

    def test_complete_driver_uses_three_fresh_processes_with_ckpt_one(self):
        instances = []
        changed_arm = None
        class NativeSpy:
            def __init__(self, cmd, name, owner, log, timeout):
                self.ordinal = len(instances)
                self.timed = 'STRATA_DECODE_TIMING=1' in cmd
                self.env = dict(cmd[i+1].split('=', 1) for i, item in enumerate(cmd) if item == '-e')
                self.sent, self.frames = [], []
                self.p = types.SimpleNamespace(stdin=io.StringIO())
                self.info = {'prefill_stages': '4'}
                instances.append(self)
            def ready(self, timeout): pass
            def send(self, command):
                self.sent.append(command)
                index = len(self.sent)-1
                done = DONE if index else DONE.replace('3 6 10.0', '3 2 10.0').replace('1 2 4 0', '1 2 0 0')
                summary = 'strata serve: prompt 6 tokens = 4 reused + 2 read' if index else cold.SUMMARY
                self.frames = [f'RESUME {4 if index else 0}', 'T 20', 'T 21', 'T 22', WIDTH, DFLASH]
                if self.ordinal == changed_arm:
                    self.frames[3] = 'T 23'
                if self.timed: self.frames.append(cold.TIMING)
                self.frames += [done, summary]
                if self.timed:
                    self.frames += [cold.SPLIT.replace('stage 0', 'stage '+str(i)).replace('2 windows', str(2*(index+1))+' windows')
                                    for i in range(4)] + [cold.DEPTH]
            def take(self, until): return p.time.monotonic_ns(), self.frames.pop(0)
            def close(self, successful):
                if not successful or self.frames: raise RuntimeError('Incomplete synthetic protocol arm')
        with tempfile.TemporaryDirectory(prefix='warm-profile-test-') as directory:
            root = Path(directory)
            binary, config, inputs = (root/n for n in ('binary', 'config.json', 'corpus.json'))
            binary.write_bytes(b'cpu-only synthetic fixture, never executed')
            config.write_text(json.dumps({'args': ['--adapt-every', '0', '--pipeline-windows', '0',
                 '--prompt-cache', '6', '--prompt-cache-every', '16384', '--conversation-cache-mib', '0'],
                 'env': {'STRATA_DFLASH2': '/models/qwen4-dflash2-Q4_0.gguf', 'STRATA_DFLASH2_QWEN_PROFILE': 'mixed',
                         'STRATA_DFLASH2_T': '0', 'STRATA_Q4_MICROPIPE': '4'}}))
            value = corpus(); value.update(source_commit='a'*40, elf_sha256=p.q.sha(binary), config_sha256=p.q.sha(config))
            # Official HTTP captures retain input IDs and native counters but
            # cannot supply native output IDs by retokenizing canonical text.
            for row in value['rows']:
                row['expected_observation'].pop('output_ids_sha256')
            inputs.write_text(json.dumps(value))
            args = types.SimpleNamespace(cache_semantics='warm', binary=str(binary), elf_sha256=p.q.sha(binary),
                source_commit='a'*40, config=str(config), config_sha256=p.q.sha(config), corpus=str(inputs),
                corpus_sha256=p.q.sha(inputs), image='sha256:'+'b'*64, mount=[str(root)],
                screen_cap=None, index=None, mode=None, hc_capture_width=None, out=str(root/'out'), arm_timeout=10,
                startup_timeout=10, request_timeout=10)
            with patch.object(p.q, 'Native', NativeSpy), patch.dict(p.os.environ,
                    {'QWEN4_LAB_NAME': 'qwen4-prefill-frontier-cpu-test'}, clear=True), patch('builtins.print'):
                p.run(args)
            result = json.loads((root/'out/summary.private.json').read_bytes())
            expected_env = dict(json.loads(config.read_text())['env'], ROCR_VISIBLE_DEVICES='0,1,2,3')
            self.assertEqual(result['status'], 'PASS_NATIVE_DIAGNOSTIC')
            self.assertEqual([arm['arm'] for arm in result['arms']], ['00-clean', '01-timing', '02-clean'])
            self.assertTrue(all(arm['warm_continuations']['reused'] == 4 for arm in result['arms']))
            reference = result['output_id_reference']
            self.assertEqual(reference['arm'], '00-clean')
            self.assertEqual(reference['requests_sha256'], p.q.sha(root/'out/00-clean/requests.private.jsonl'))
            self.assertEqual(reference['provided_capture_hash_rows'], [])
            self.assertEqual(reference['first_clean_only_rows'], [0, 1])
            self.assertIn('Measured native token IDs', reference['provenance'])
            self.assertTrue(all(arm['parity']['output_ids_and_prefix_counters_equal'] for arm in result['arms'][1:]))
            self.assertEqual(json.loads(inputs.read_text()), value)
            self.assertEqual(len(instances), 3)
            for instance in instances:
                self.assertEqual(instance.env, dict(expected_env, **(p.MODE_ENV['timing'] if instance.timed else {})))
            self.assertEqual([len(x.sent) for x in instances], [2, 2, 2])
            self.assertTrue(all(command.startswith('GEN 64000 ') and 'ckpt=1' in command
                                for instance in instances for command in instance.sent))
            for changed_arm in (1, 2):
                instances.clear()
                args.out = str(root/('changed-arm-'+str(changed_arm)))
                with patch.object(p.q, 'Native', NativeSpy), patch.dict(p.os.environ,
                        {'QWEN4_LAB_NAME': 'qwen4-prefill-frontier-cpu-test'}, clear=True), patch('builtins.print'):
                    with self.assertRaisesRegex(RuntimeError, 'trajectory mismatch in tokens'):
                        p.run(args)
                failed = json.loads((Path(args.out)/'summary.private.json').read_bytes())
                self.assertEqual(failed['status'], 'FAIL')
                self.assertEqual(failed['output_id_reference']['arm'], '00-clean')
                self.assertEqual(len(instances), changed_arm+1)


if __name__ == '__main__': unittest.main()
