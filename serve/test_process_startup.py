"""Linux process errors retain their identity and failed vision starts leave no child."""
import errno
import io
import unittest
from types import SimpleNamespace
from unittest import mock

from serve import server


class ProcessStartup(unittest.TestCase):
    def vision(self):
        v = server.Vision({"exe": "strata-vision", "mmproj": "projector.gguf", "model": "target.gguf"}, lazy=True)
        self.addCleanup(v.shutdown)
        return v

    def test_engine_preserves_os_start_errors(self):
        for error in (FileNotFoundError(errno.ENOENT, "missing engine"), PermissionError(errno.EACCES, "not executable")):
            with self.subTest(error=error), mock.patch.object(server.subprocess, "Popen", side_effect=error):
                with self.assertRaises(type(error)) as raised:
                    server.StrataEngine("qualified-engine", [])
                self.assertIs(raised.exception, error)

    def test_vision_preserves_os_start_errors(self):
        v = self.vision()
        error = PermissionError(errno.EACCES, "not executable")
        with mock.patch.object(server.subprocess, "Popen", side_effect=error):
            with self.assertRaises(PermissionError) as raised:
                v._start()
        self.assertIs(raised.exception, error)
        self.assertIsNone(v.proc)
        self.assertTrue(v.stopped)

    def test_failed_vision_ready_kills_and_reaps_the_child(self):
        v = self.vision()
        proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO("ERR no mmproj\n"),
                               kill=mock.Mock(), wait=mock.Mock(return_value=0))
        with mock.patch.object(server.subprocess, "Popen", return_value=proc):
            with self.assertRaisesRegex(RuntimeError, "the vision encoder did not start: ERR no mmproj"):
                v._start()
        proc.kill.assert_called_once_with()
        proc.wait.assert_called_once_with(timeout=5)
        self.assertIsNone(v.proc)
        self.assertTrue(v.stopped)

    def test_vision_can_start_again_after_failed_ready(self):
        v = self.vision()
        bad = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO("ERR first start\n"),
                              kill=mock.Mock(), wait=mock.Mock(return_value=0))
        good = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO("READY 1\n"),
                               kill=mock.Mock(), wait=mock.Mock(return_value=0), poll=lambda: None)
        with mock.patch.object(server.subprocess, "Popen", side_effect=[bad, good]):
            with self.assertRaises(RuntimeError):
                v._start()
            v._start()
        self.assertIs(v.proc, good)
        self.assertFalse(v.stopped)
        self.assertTrue(v.alive())


if __name__ == "__main__":
    unittest.main()
