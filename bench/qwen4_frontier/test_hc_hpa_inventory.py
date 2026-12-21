#!/usr/bin/env python3
"""Host-only inventory tests; no HIP compilation, container or device access."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("hc_inventory", Path(__file__).with_name("hc_hpa_inventory.py"))
h = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(h)
REAL_SCAN_PAYLOAD = h.scan_payload


def index_rows():
    return [[name, 0, 4, i*h.MATRIX_BYTES, h.MATRIX_BYTES, i*h.MATRIX_BYTES,
             h.MATRIX_BYTES, h.K, h.N, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
            for i, name in enumerate(h.TARGETS)]


def encoded(rows, header=None):
    if header is None:
        header = f"# align 64 pool {80*h.MATRIX_BYTES} tensors {len(rows)}"
    return (header+"\n"+"\n".join(" ".join(map(str, row)) for row in rows)+"\n").encode()


def anchor_bytes(sha):
    return json.dumps({"weight_coverage": [{"weight_name": n, "weight_sha256": sha}
                                           for n in sorted(h.ANCHOR_NAMES)]}).encode()


def positive_payload():
    data = bytearray(h.MATRIX_BYTES)
    for slab in range(4):
        data[slab*64*8192*2:slab*64*8192*2+2] = struct.pack("<H", 0x3f80)
    return bytes(data)


class Metadata(unittest.TestCase):
    def test_all_80_and_numeric_layer_order(self):
        idx, rows = h.parse_index(encoded(index_rows()))
        self.assertEqual(idx["tensor_rows"], 80)
        self.assertEqual([r["name"] for r in rows], list(h.TARGETS))
        self.assertEqual(sum(r["source_bytes"] for r in rows), 335544320)

    def test_missing_extra_duplicate_and_fields(self):
        rows = index_rows()
        cases = [rows[:-1], rows+[rows[0]], rows+[list(rows[0])], copy.deepcopy(rows)]
        cases[2][-1][0] = "blk.40.hc_attn_down.weight"
        cases[3][0].pop()
        for case in cases:
            with self.subTest(case=len(case)), self.assertRaises(ValueError):
                h.parse_index(encoded(case))

    def test_wrong_layout_and_overlapping_extents(self):
        for field, value in ((1, 3), (2, 1), (3, -64), (3, 1), (4, 8388608),
                             (5, 1), (6, 8388608), (7, 4096), (8, 128), (9, 4), (11, 0)):
            rows = index_rows()
            rows[0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                h.parse_index(encoded(rows))
        rows = index_rows()
        rows[1][3] = 0
        with self.assertRaisesRegex(ValueError, "overlapping"):
            h.parse_index(encoded(rows))

    def test_header_count_pool_alignment_and_ambiguous_json(self):
        rows = index_rows()
        for header in ("# missing", "# align 64 pool 335544320 tensors 79",
                       "# align 64 pool 10 tensors 80", "# align 256 pool 335544320 tensors 80",
                       "# align 64 pool 335544320 tensors 80\n# align 64 pool 335544320 tensors 80"):
            with self.subTest(header=header), self.assertRaises(ValueError):
                h.parse_index(encoded(rows, header))
        rows[0][3] = "0x0"
        with self.assertRaises(ValueError):
            h.parse_index(encoded(rows))
        for value in ('{"a":1,"a":2}', '{"a":NaN}'):
            with self.assertRaises(ValueError):
                h.json_read(value)


class ExactWords(unittest.TestCase):
    def test_exhaustive_65536_bf16_against_independent_struct_half(self):
        admitted = 0
        for word in range(65536):
            half = h.normal_half_word(word)
            exp = (word >> 7) & 255
            policy = (word & 0x7fff) == 0 or 113 <= exp <= 142
            self.assertEqual(half is not None, policy)
            if half is None:
                continue
            admitted += 1
            value = struct.unpack("<f", struct.pack("<I", word << 16))[0]
            independent_half = struct.pack("<e", value)
            self.assertEqual(struct.pack("<H", half), independent_half)
            restored = struct.pack("<f", struct.unpack("<e", independent_half)[0])
            self.assertEqual(restored, struct.pack("<I", word << 16))
        self.assertEqual(admitted, 7682)

    def test_signed_zero_and_normal_half_policy_boundaries(self):
        z = h.classify_counts({0: 3, 0x8000: 4})
        self.assertFalse(z["weights_only_admitted"])
        self.assertEqual(z["outside_normal_half_policy"], 0)
        self.assertEqual((z["zero_positive"], z["zero_negative"]), (3, 4))
        self.assertTrue(h.classify_counts({0: 1, 0x8000: 1, 113 << 7: 1, (142 << 7) | 127: 1})["weights_only_admitted"])
        for bad in (1, 0x8001, 112 << 7, 143 << 7, 0x7f80, 0x7fc1, 0xffff):
            r = h.classify_counts({0x3f80: 5, bad: 1})
            self.assertFalse(r["weights_only_admitted"])
            self.assertEqual(r["outside_normal_half_policy"], 1)
        # This value is exactly a *subnormal* binary16. The policy deliberately
        # refuses it; it must not be misreported as mathematically inexact.
        self.assertEqual(struct.pack("<e", 2**-24), b"\x01\x00")
        self.assertIsNone(h.normal_half_word(103 << 7))

    def test_every_complete_slab_including_last_word(self):
        data = bytearray(positive_payload())
        rows = h.scan_payload(data)
        self.assertEqual(sum(x["words"] for x in rows), 2097152)
        self.assertEqual(sum(x["weights_only_admitted"] for x in rows), 4)
        data[-2:] = struct.pack("<H", 112 << 7)
        rows = h.scan_payload(data)
        self.assertEqual([x["weights_only_admitted"] for x in rows], [True, True, True, False])
        self.assertEqual(rows[-1]["outside_normal_half_policy"], 1)
        with self.assertRaises(ValueError):
            h.scan_payload(data[:-2])


class PackIO(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = positive_payload()
        cls.sha = h.digest(cls.data)
        cls.slabs = h.scan_payload(cls.data)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="hc-inventory-test-")
        self.root = Path(self.temp.name)
        self.pack = self.root/"pack"
        self.pack.mkdir()
        self.idx = encoded(index_rows())
        (self.pack/"index.txt").write_bytes(self.idx)
        # Sparse 320 MiB descriptor; only 320 positive BF16 witnesses are
        # written. Test caching skips repeated Counter work, not real extent
        # reads, hashes, pre/post checks, metadata or the 80-row traversal.
        with (self.pack/"dense.bin").open("wb") as stream:
            stream.truncate(80*h.MATRIX_BYTES)
            for tensor in range(80):
                for slab in range(4):
                    stream.seek(tensor*h.MATRIX_BYTES+slab*64*8192*2)
                    stream.write(b"\x80\x3f")
        self.anchors = self.root/"anchors.json"
        self.anchors.write_bytes(anchor_bytes(self.sha))
        self.plan = self.root/"plan.json"
        h.prepare(self.pack/"index.txt", h.digest(self.idx), self.anchors,
                  h.digest(self.anchors.read_bytes()), self.plan)
        self.plan_sha = h.digest(self.plan.read_bytes())
        self.out = self.root/"result"

    def tearDown(self):
        self.temp.cleanup()

    def cached_scan(self, data):
        return copy.deepcopy(self.slabs) if data == self.data else REAL_SCAN_PAYLOAD(data)

    def run_scan(self, callback=None):
        with patch.object(h, "scan_payload", side_effect=callback or self.cached_scan):
            return h.scan_pack(self.pack, self.plan, self.plan_sha, self.out)

    def test_complete_inventory_and_fresh_output(self):
        result = self.run_scan()
        self.assertEqual(result["status"], "PASS_CPU_ADMISSION")
        self.assertEqual((result["matrices"], result["admitted_slabs"]), (80, 320))
        self.assertEqual(result["selected_read_bytes"], 671088640)
        self.assertFalse(result["device_parity"])
        before = (self.out/"receipt.private.json").read_bytes()
        with self.assertRaises(FileExistsError):
            self.run_scan()
        self.assertEqual(before, (self.out/"receipt.private.json").read_bytes())

    def test_bad_finite_word_retains_failed_complete_receipt(self):
        # Layer1 is intentionally not a historical SHA anchor.
        with (self.pack/"dense.bin").open("r+b") as f:
            f.seek(2*h.MATRIX_BYTES+2)
            f.write(struct.pack("<H", 112 << 7))
        result = self.run_scan()
        self.assertEqual(result["status"], "FAIL_ADMISSION")
        self.assertEqual((result["matrices"], result["admitted_slabs"]), (80, 319))
        self.assertTrue((self.out/"receipt.private.json").exists())

    def test_missing_input_and_truncated_extent_retained(self):
        with (self.pack/"dense.bin").open("r+b") as f:
            f.truncate(80*h.MATRIX_BYTES-2)
        with self.assertRaisesRegex(ValueError, "extent"):
            self.run_scan()
        self.assertTrue((self.out/"failure.private.json").exists())
        self.out = self.root/"missing"
        (self.pack/"dense.bin").unlink()
        with self.assertRaises(FileNotFoundError):
            self.run_scan()
        self.assertTrue((self.out/"failure.private.json").exists())

    def test_anchor_change_is_not_silently_relabelled(self):
        with (self.pack/"dense.bin").open("r+b") as f:
            f.write(b"\x00\x40")
        with self.assertRaisesRegex(ValueError, "anchor"):
            self.run_scan()
        self.assertFalse((self.out/"receipt.private.json").exists())

    def test_post_scan_payload_mutation_fails(self):
        calls = 0
        def mutate(data):
            nonlocal calls
            calls += 1
            if calls == 80:
                with (self.pack/"dense.bin").open("r+b") as f:
                    f.write(b"\x00\x40")
            return self.cached_scan(data)
        with self.assertRaisesRegex(ValueError, "changed after scan"):
            self.run_scan(mutate)
        self.assertTrue((self.out/"failure.private.json").exists())

    def test_symlink_source_and_output_inside_pack_refused(self):
        target = self.pack/"dense.bin"
        target.rename(self.root/"original.bin")
        target.symlink_to(self.root/"original.bin")
        with self.assertRaises(OSError):
            self.run_scan()
        self.out = self.pack/"must-not-create"
        with self.assertRaisesRegex(ValueError, "outside"):
            self.run_scan()
        self.assertFalse(self.out.exists())

    def test_selected_path_replacement_refused(self):
        calls = 0
        def replace(data):
            nonlocal calls
            calls += 1
            if calls == 80:
                (self.pack/"dense.bin").rename(self.root/"old.bin")
                (self.pack/"dense.bin").write_bytes(b"new")
            return self.cached_scan(data)
        with self.assertRaisesRegex(ValueError, "changed during inventory|path replaced"):
            self.run_scan(replace)

    def test_corrupted_plan_hash_and_guard_identity(self):
        with self.assertRaisesRegex(ValueError, "plan SHA"):
            h.load_plan(self.plan, "0"*64)
        plan = json.loads(self.plan.read_bytes())
        plan["guard_sha256"] = "0"*64
        modified = self.root/"modified-plan.json"
        h.write_json(modified, plan)
        with self.assertRaisesRegex(ValueError, "guard changed"):
            h.load_plan(modified, h.digest(modified.read_bytes()))

    def test_prepare_refuses_wrong_pins_and_anchors(self):
        out = self.root/"bad-plan.json"
        with self.assertRaisesRegex(ValueError, "index SHA"):
            h.prepare(self.pack/"index.txt", "0"*64, self.anchors,
                      h.digest(self.anchors.read_bytes()), out)
        self.assertFalse(out.exists())
        bad = json.loads(self.anchors.read_bytes())
        bad["weight_coverage"].pop()
        with self.assertRaisesRegex(ValueError, "anchor inventory"):
            h.anchors_from(json.dumps(bad))


if __name__ == "__main__":
    unittest.main(verbosity=2)
