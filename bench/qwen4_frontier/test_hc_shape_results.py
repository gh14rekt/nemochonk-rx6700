#!/usr/bin/env python3
"""Strict parser tests from the actual C++ host driver with memory-only mocks."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


p = load('hc_results', HERE/'hc_shape_results.py')
h = load('hc_host_producer', HERE/'test_hc_shapes.py')


def encode(rows):
    return ''.join(json.dumps(row, separators=(',',':'))+'\n' for row in rows)


def prefix(t):
    return f'{1469598103934665603*pow(1099511628211,t*8192*2,1<<64)%(1<<64):016x}'


class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h.HcShapeTests.setUpClass()
        cls.producer = h.HcShapeTests()
        good, cls.good_rows = cls.producer.run_probe()
        reject, cls.reject_rows = cls.producer.run_probe(fault='down_word')
        diag, cls.diag_rows = cls.producer.run_probe(cls.producer.args+['--dispatch-only','1'])
        assert good.returncode == 0 and reject.returncode == 3 and diag.returncode == 0
        cls.good, cls.reject, cls.diag = good.stdout, reject.stdout, diag.stdout
        cls.reject_stderr = reject.stderr
        cls.expected = {k: cls.good_rows[0][k] for k in ('T','w_fnv64','wi_fnv64','source_x_fnv64','prefix_x_fnv64')}
        cls.expected.update(reps=1, rounds=2, device=0, compute_units=60)
        cls.names = 'Running kernel: MockDownK16\nRunning kernel: MockInjectGSU3\n'
        cls.commands = ''.join('./rocblas-bench -f gemm_ex --transposeA T --transposeB N '+
            f'-m {n} -n 512 -k 8192 --alpha 1 --a_type bf16_r --lda 8192 --b_type bf16_r --ldb 8192 '+
            f'--beta 0 --c_type f32_r --ldc {n} --d_type f32_r --ldd {n} --compute_type f32_r '+
            '--algo 0 --solution_index 0 --flags 0\n' for n in (256,4))

    @classmethod
    def tearDownClass(cls):
        h.HcShapeTests.tearDownClass()

    def validate(self, stdout=None, stderr='', code=0, expected=None, **kwargs):
        return p.validate(self.good if stdout is None else stdout, stderr, code,
                          self.expected if expected is None else expected, **kwargs)

    def test_actual_host_driver_abba_and_dual_clocks(self):
        result = self.validate()
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(result['kind'], 'HC_PAIR_PASS')
        self.assertEqual(result['timing_records'], 4)
        self.assertEqual(set(result['comparisons']), {'gpu_ms','wall_ms'})
        self.assertEqual(result['comparisons']['gpu_ms']['speed_ratio'], 1)
        self.assertFalse(result['runtime_qualified'])

    def test_actual_rejection_is_explicit_and_has_no_performance(self):
        result = self.validate(self.reject, self.reject_stderr, 3, allow_new_shape_rejection=True)
        self.assertEqual(result['status'], 'NUMERICAL_REJECT')
        self.assertEqual(result['timing_records'], 0)
        self.assertEqual(result['nonfinite'], 0)
        self.assertTrue(result['input_bytes_unchanged'])
        self.assertNotIn('comparisons', result)
        with self.assertRaises(RuntimeError):
            self.validate(self.reject, self.reject_stderr, 3)

    def test_rejection_rejects_partial_and_false_integrity(self):
        for key, value in [('all_input_bytes_equal',False),('guards_pass',False),('outputs_finite',False),
                           ('private_partial_checked',False),('allocations',6),('guard_bytes',3072),
                           ('unused_payloads_poisoned',False),('input_bytes',1),('guards_pass',1)]:
            rows = copy.deepcopy(self.reject_rows)
            rows[-2][key] = value
            with self.subTest(key=key,value=value), self.assertRaises(RuntimeError):
                self.validate(encode(rows),self.reject_stderr,3,allow_new_shape_rejection=True)
        for rows in (self.reject_rows[:-1], self.reject_rows[:4]+self.reject_rows[5:],
                     self.reject_rows+self.good_rows[-2:-1]):
            with self.assertRaises(RuntimeError):
                self.validate(encode(rows),self.reject_stderr,3,allow_new_shape_rejection=True)

    def test_no_control_or_late_mismatch_can_be_reclassified(self):
        rows = copy.deepcopy(self.reject_rows)
        expected = dict(self.expected, T=2560, prefix_x_fnv64=prefix(2560))
        rows[0].update(T=2560,prefix_rows=2560,prefix_x_fnv64=prefix(2560))
        for row in rows:
            if 'down_words' in row: row.update(down_words=2560*256,inject_words=2560*4)
            if 'input_bytes' in row: row['input_bytes']=(260+2560)*8192*2
        with self.assertRaises(RuntimeError):
            self.validate(encode(rows),self.reject_stderr,3,expected,allow_new_shape_rejection=True)
        rows = copy.deepcopy(self.reject_rows)
        for row in rows:
            if 'phase' in row: row['phase']='last_timed_pair'
        with self.assertRaises(RuntimeError):
            self.validate(encode(rows),self.reject_stderr,3,allow_new_shape_rejection=True)

    def test_nonfinite_missing_write_and_exit_mismatch_are_fatal(self):
        rows = copy.deepcopy(self.reject_rows)
        rows[3]['nonfinite']=1
        with self.assertRaises(RuntimeError):
            self.validate(encode(rows),self.reject_stderr,3,allow_new_shape_rejection=True)
        for code in (1,2,77,-9):
            with self.subTest(code=code), self.assertRaises(RuntimeError):
                self.validate(self.reject,self.reject_stderr,code,allow_new_shape_rejection=True)
        with self.assertRaises(RuntimeError): self.validate(self.reject,'',0)
        with self.assertRaises(RuntimeError): self.validate(self.good,self.reject_stderr,3,allow_new_shape_rejection=True)

    def test_no_wrong_fixture_or_device_identity(self):
        for target,key,value in [(0,'protocol',1),(0,'prefix_x_fnv64','0000000000000000'),
                (0,'source_x_fnv64','0000000000000000'),(0,'runtime_small_chunk_capture',True),
                (1,'device',1),(1,'wave_size',32),(1,'compute_units',64),(1,'arch','gfx908')]:
            rows = copy.deepcopy(self.good_rows);rows[target][key]=value
            with self.subTest(key=key), self.assertRaises(RuntimeError): self.validate(encode(rows))

    def test_no_wrong_timing_order_or_partial_scope(self):
        index = next(i for i,row in enumerate(self.good_rows) if row['kind']=='timing')
        for key,value in [('arm',p.ARMS[1]),('order',1),('round',1),('reps',6),('T',2560),
                          ('scope','injection_only'),('fullword',False),('private_partial_storage',False),
                          ('gpu_ms',0),('wall_ms',-1),('wall_ms',float('inf'))]:
            rows = copy.deepcopy(self.good_rows);rows[index][key]=value
            with self.subTest(key=key,value=value), self.assertRaises(RuntimeError): self.validate(encode(rows))
        with self.assertRaises(RuntimeError): self.validate(encode(self.good_rows[:-1]))
        with self.assertRaises(RuntimeError): self.validate(encode(self.good_rows+self.good_rows[-1:]))
        rows = copy.deepcopy(self.good_rows); rows[index] = []
        with self.assertRaises(RuntimeError): self.validate(encode(rows))

    def test_clean_refuses_library_output_stderr_and_json_duplicates(self):
        with self.assertRaises(RuntimeError): self.validate(self.names+self.good)
        with self.assertRaises(RuntimeError): self.validate(stderr=self.commands)
        with self.assertRaises(RuntimeError): self.validate(self.good.replace('"protocol":2','"protocol":2,"protocol":2',1))

    def test_diagnostic_checks_two_shapes_and_winning_names(self):
        result = self.validate(self.diag+self.names,self.commands,0,mode='diagnostic')
        self.assertEqual(result['kind'],'BLAS_DISPATCH_ONLY')
        self.assertEqual(result['selected_kernel_names'],['MockDownK16','MockInjectGSU3'])
        self.assertEqual([x['-m'] for x in result['blas_arguments']],['256','4'])
        self.assertNotIn('comparisons',result)

    def test_diagnostic_refuses_missing_unknown_or_changed_calls(self):
        for names,commands in [(self.names.splitlines()[0]+'\n',self.commands),
                (self.names,self.commands.splitlines()[0]+'\n'),(self.names,self.commands+'unexpected warning\n'),
                (self.names,self.commands.replace('bf16_r','f16_r',1)),
                (self.names,self.commands.replace('-n 512','-n 1024',1)),
                (self.names,self.commands.replace('--solution_index 0','--solution_index 1',1)),
                (self.names,self.commands.replace('--ldc 256','--ldc 255',1))]:
            with self.subTest(commands=commands[-70:]), self.assertRaises(RuntimeError):
                self.validate(self.diag+names,commands,0,mode='diagnostic')
        with self.assertRaises(RuntimeError):
            self.validate(self.diag+self.names,self.commands,0,mode='diagnostic',allow_new_shape_rejection=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
