"""Regression for observed Docker stdout progress splicing a stderr PFTRACE row."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import time
import unittest

root = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('native_qualification', root / 'bench/qwen4_decode/native_protocol.py')
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)

class NativeStreamTest(unittest.TestCase):
    def test_protocol_state_and_stop_gates(self):
        q.selftest()

    def observe(self, script):
        with tempfile.TemporaryDirectory(prefix='qwen4-stream-test-') as directory:
            log = Path(directory) / 'native.log'
            native = q.Native([sys.executable, '-u', '-c', script], 'not-a-container', 'host-test', log, 10)
            rows = []
            try:
                while True:
                    try:
                        _, row = native.take(time.monotonic() + 5)
                    except RuntimeError as exc:
                        self.assertIn('native EOF', str(exc))
                        break
                    rows.append(row)
                self.assertEqual(native.p.wait(timeout=5), 0)
            finally:
                if native.p.poll() is None:
                    native.p.terminate()
                    native.p.wait(timeout=5)
                native.close(False)
                native.p.stdin.close()
            self.assertTrue(all(not thread.is_alive() for thread in native.threads))
            self.assertEqual(log.read_text().splitlines(keepends=True), rows)
            return rows

    def test_progress_cannot_split_a_diagnostic_line(self):
        rows = self.observe("import os,time\nos.write(2,b'PFTRACE mmq useful');time.sleep(.02)\nos.write(1,b'PP 20480 65536 9595 2134.4\\n');time.sleep(.02)\nos.write(2,b'_ctas=2560\\n')\n")
        self.assertCountEqual(rows, ['PFTRACE mmq useful_ctas=2560\n', 'PP 20480 65536 9595 2134.4\n'])

    def test_stdout_eof_does_not_drop_trailing_state_summary(self):
        rows = self.observe("import os,time\nos.write(1,b'DONE length 32\\n');os.close(1);time.sleep(.03)\nos.write(2,b'STATE owner=3\\nstrata serve: prompt 33 tokens = 0 reused + 33 read\\n')\n")
        self.assertEqual(rows, ['DONE length 32\n', 'STATE owner=3\n', 'strata serve: prompt 33 tokens = 0 reused + 33 read\n'])

    def test_capture_controls_are_excluded_from_clean_qualification(self):
        self.assertTrue({'STRATA_MTP_PREFILL_PROFILE', 'STRATA_MTP_HIDDEN_CAPTURE',
                         'STRATA_Q4_DENSE_CAPTURE_DIR', 'STRATA_Q4_DENSE_CAPTURE_T'} <= q.DIAGNOSTICS)

    def test_already_exited_failure_cannot_pass_close(self):
        with tempfile.TemporaryDirectory(prefix='qwen4-exit-test-') as directory:
            native = q.Native([sys.executable, '-c', 'raise SystemExit(7)'],
                              'not-a-container', 'host-test', Path(directory)/'native.log', 10)
            self.assertEqual(native.p.wait(timeout=5), 7)
            with self.assertRaisesRegex(RuntimeError, 'native nonzero exit'):
                native.close(True)
            native.p.stdin.close()
            self.assertTrue(all(not thread.is_alive() for thread in native.threads))

if __name__ == '__main__':
    unittest.main()
