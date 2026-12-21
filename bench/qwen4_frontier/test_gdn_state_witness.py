#!/usr/bin/env python3
"""CPU-only tests of the production canonical mapper/reader; no HIP runtime."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class GdnStateWitness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="gdn-state-witness-")
        cls.binary = Path(cls.temporary.name) / "gdn-state-witness"
        subprocess.run([
            "c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
            "-DSTRATA_GEOMETRY_Q4_LITE=1", "-fsanitize=undefined", "-fno-sanitize-recover=undefined",
            "-I", str(ROOT / "include"), str(ROOT / "tests/core/gdn_state_witness_test.cpp"),
            "-o", str(cls.binary)], check=True, capture_output=True, text=True)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def run_case(self, mode):
        result = subprocess.run([str(self.binary), mode], check=True, capture_output=True, text=True, timeout=45)
        self.assertTrue(result.stdout.strip())
        return result.stdout

    def test_global_identity_survives_partition_and_includes_convolution_tail(self):
        self.assertIn("conv_tail_mutation_detected=1", self.run_case("mapping"))

    def test_geometry_owner_payload_and_scope_fail_closed(self):
        self.assertIn("owner_negatives=68", self.run_case("admission"))

    def test_copy_failure_cannot_publish_partial_witness(self):
        self.assertIn("partial_result_never_published=1", self.run_case("copy_failures"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
