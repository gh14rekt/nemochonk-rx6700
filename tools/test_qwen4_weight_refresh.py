import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import gguf_writer as writer
from gguf_reader import GGUFFile
import qwen4_weight_refresh as refresh
from qwen4_mtp_rt import build_mtp_rt
from qwen4_native_pack import bf16, dequantize, q8_0


class Response(io.BytesIO):
    status = 206
    def __init__(self, data, content_range="bytes 4-7/12", status=206):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Range": content_range}


class RangeTests(unittest.TestCase):
    def test_exact_range_and_reject_wrong_http_or_body(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "payload"
            record = refresh.fetch_range("https://example.invalid/blob", 4, 7, 12, path,
                                         opener=lambda req, **kw: Response(b"abcd"))
            self.assertEqual(path.read_bytes(), b"abcd")
            self.assertEqual(record["content_range"], "bytes 4-7/12")
            with self.assertRaises(ValueError):
                refresh.fetch_range("https://example.invalid/blob", 4, 7, 12, path)
            path.unlink()
            for body, cr, status in [(b"abcd", "bytes 4-7/12", 200), (b"abcd", "bytes 0-3/12", 206),
                                      (b"abc", "bytes 4-7/12", 206), (b"abcde", "bytes 4-7/12", 206)]:
                with self.subTest(body=body, content_range=cr, status=status):
                    with self.assertRaises(ValueError):
                        refresh.fetch_range("https://example.invalid/blob", 4, 7, 12, path,
                                            opener=lambda req, **kw: Response(body, cr, status))
                    self.assertFalse(path.exists())
                    self.assertFalse(path.with_name("payload.incoming").exists())

    def test_safetensor_uses_header_and_exact_descriptor(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "header"
            h = json.dumps({"weight": {"dtype": "BF16", "shape": [2, 4], "data_offsets": [0, 16]}}).encode()
            path.write_bytes(struct.pack("<Q", len(h)) + h)
            lo = len(h) + 8
            result = refresh.safetensor_descriptor(path, "weight", (2, 4), (lo, lo + 15))
            self.assertEqual(result["range"], [lo, lo + 15])
            for shape, extent in [((4, 2), (lo, lo + 15)), ((2, 4), (lo + 1, lo + 16))]:
                with self.assertRaises(ValueError):
                    refresh.safetensor_descriptor(path, "weight", shape, extent)


class EncodingTests(unittest.TestCase):
    def test_q8_roundf_ties_and_zero(self):
        x = np.zeros((2, 32), np.float32)
        x[0, :8] = [127, -127, 0.5, -0.5, 1.5, -1.5, np.nextafter(np.float32(0.5), np.float32(0)), -0.499]
        raw = q8_0(x)
        self.assertEqual(raw[:2], struct.pack("<e", 1))
        self.assertEqual(np.frombuffer(raw[2:10], np.int8).tolist(), [127, -127, 1, -1, 2, -2, 0, 0])
        self.assertEqual(raw[34:], bytes(34))
        for bad in [np.full((1, 32), np.nan, np.float32), np.zeros((1, 31), np.float32)]:
            with self.assertRaises(ValueError):
                q8_0(bad)

    def test_bf16_nearest_even_and_nonfinite(self):
        u = np.array([0x3f808000, 0x3f818000, 0xbf808000, 0], np.uint32)
        self.assertEqual(np.frombuffer(bf16(u.view(np.float32)), "<u2").tolist(), [0x3f80, 0x3f82, 0xbf80, 0])
        with self.assertRaises(ValueError):
            bf16(np.array([np.inf], np.float32))

    def test_q5_k_scale_min_and_high_bits(self):
        raw = bytearray(176)
        raw[:4] = struct.pack("<ee", 0.5, 0.25)
        raw[4:8] = bytes([1, 2, 3, 4])
        raw[8:12] = bytes([5, 6, 7, 8])
        raw[12:16] = bytes([0x95, 0xa6, 0xb7, 0xc8])
        raw[16:48] = bytes([0b10100101] * 32)
        raw[48:] = bytes([0x73] * 128)
        got = dequantize(bytes(raw), "Q5_K").reshape(8, 32)
        scales, mins = [1, 2, 3, 4, 5, 6, 7, 8], [5, 6, 7, 8, 9, 10, 11, 12]
        expected = [np.float32(0.5 * scales[i]) * (3 if i % 2 == 0 else 7) +
                    np.float32(0.5 * scales[i]) * (16 if (0b10100101 >> i) & 1 else 0) -
                    np.float32(0.25 * mins[i]) for i in range(8)]
        self.assertTrue(np.array_equal(got, np.repeat(np.array(expected, np.float32)[:, None], 32, axis=1)))


def tiny_file(path, tensors, metadata):
    w = writer.GGUFWriter()
    for k, v in metadata.items():
        w.add(k, v)
    for name, kind, shape, data in tensors:
        w.tensors.append(writer._Tensor(name, shape, kind, data))
    with patch.dict(writer.TYPE_IDS, {"Q8_0": 8, "BF16": 30, "Q5_K": 13}):
        w.write(path)


class ArtifactTests(unittest.TestCase):
    def test_head_graft_preserves_all_other_bytes_and_refuses_double_delta(self):
        with tempfile.TemporaryDirectory() as td, patch.multiple(refresh, WIDTH=32, VOCAB=4, HEAD_BYTES=136):
            root = Path(td)
            old = q8_0(np.arange(128, dtype=np.float32).reshape(4, 32) / 8)
            new = q8_0(np.arange(128, dtype=np.float32).reshape(4, 32) / 9)
            source, head, output = root / "source.gguf", root / "head.bin", root / "new.gguf"
            tiny_file(source, [("embedding.weight", "F32", [8], bytes(range(32))),
                               ("output.weight", "Q8_0", [32, 4], old),
                               ("suffix.weight", "F32", [8], bytes(range(31, -1, -1)))],
                      {"general.architecture": "qwen4exp", "general.name": "unchanged test metadata"})
            original = source.read_bytes()
            head.write_bytes(new)
            refresh.write_json(root / "head.bin.json", {"kind": "qwen4-global-v3.2-q8-head", "head": refresh.identity(head),
                               "shape": [32, 4], "type_id": 8,
                               "target_header_sha256": refresh.sha(source, 0, GGUFFile(source).data_start),
                               "base_requantized_q8_sha256": __import__("hashlib").sha256(old).hexdigest()})
            r = refresh.replace_head(source, head, output)
            off = r["offset"]
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(output.read_bytes(), original[:off] + new + original[off + len(old):])
            self.assertTrue(r["non_head_bytes_equal"])
            with self.assertRaises(ValueError):
                refresh.replace_head(output, head, root / "double.gguf")
            self.assertFalse((root / "double.gguf").exists())

    def test_native_mtp_mapping_without_external_library(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            n, ff, ne, hc, lr, nh, nkv, hd = 256, 256, 2, 4, 32, 2, 1, 128
            metadata = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 41,
                        "qwen4exp.nextn_predict_layers": 1}
            for k, v in {"embedding_length": n, "expert_feed_forward_length": ff, "expert_count": ne,
                         "hyper_connection.count": hc, "hyper_connection.low_rank": lr,
                         "attention.head_count": nh, "attention.head_count_kv": nkv, "attention.key_length": hd}.items():
                metadata["qwen4exp." + k] = v
            tensors = []
            def tensor(name, rows, cols, kind="Q8_0"):
                a = np.full((rows, cols), 0.25, np.float32)
                raw = q8_0(a) if kind == "Q8_0" else bf16(a) if kind == "BF16" else a.astype("<f4").tobytes()
                tensors.append(("blk.40." + name, kind, [cols] if rows == 1 else [cols, rows], raw))
                return raw
            for name, size in [("nextn.enorm.weight", n), ("nextn.hnorm.weight", hc * n),
                               ("hc_attn_norm.weight", hc * n), ("hc_ffn_norm.weight", hc * n),
                               ("attn_q_norm.weight", hd), ("attn_k_norm.weight", hd),
                               ("nextn.hc_head_norm.weight", hc * n)]:
                tensor(name, 1, size, "F32")
            tensor("nextn.eh_proj.weight", n, 2 * n, "BF16")
            for prefix in ("hc_attn", "hc_ffn"):
                tensor(prefix + "_down_inject.weight", lr + hc, hc * n)
                tensor(prefix + "_up.weight", hc * n, lr)
            for name, rows, cols in [("attn_q.weight", nh * 2 * hd, n), ("attn_k.weight", nkv * hd, n),
                                      ("attn_v.weight", nkv * hd, n), ("attn_output.weight", n, nh * hd),
                                      ("ffn_gate_shexp.weight", ff, n), ("ffn_up_shexp.weight", ff, n),
                                      ("ffn_down_shexp.weight", n, ff), ("nextn.hc_head_down.weight", lr, hc * n),
                                      ("nextn.hc_head_up.weight", hc * n, lr)]:
                tensor(name, rows, cols)
            tensor("ffn_gate_inp.weight", ne, n, "BF16")
            tensor("ffn_gate_inp_shexp.weight", 1, n, "BF16")
            expert_bytes = []
            for role, value in [("gate", 1), ("up", 2), ("down", 3)]:
                per = bytes([value]) * (n * ff // 256 * 176)
                expert_bytes.append(per)
                tensors.append((f"blk.40.ffn_{role}_exps.weight", "Q5_K", [n, ff, ne], per * ne))
            source, vocab, output = root / "mtp.gguf", root / "vocab.bin", root / "runtime"
            tiny_file(source, tensors, metadata)
            vocab.write_bytes(np.array([1, 4, 123, 248076], "<u4").tobytes())
            r = build_mtp_rt(source, output, vocab)
            self.assertEqual(r["expert_type_ids"], [13, 13])
            self.assertEqual((output / "experts.bin").read_bytes(), b"".join(expert_bytes) * ne)
            self.assertEqual((output / "draft_vocab.bin").read_bytes(), vocab.read_bytes())
            line = (output / "dense.txt").read_text().splitlines()[0].split()
            self.assertEqual(line[:4], ["pre_fc_norm_embedding.weight", "f32", "1", str(n)])
            # Native GGUF norms already include +1; converter must not add it again.
            first = (output / "dense.bin").read_bytes()[:n * 4]
            self.assertTrue(np.array_equal(np.frombuffer(first, "<f4"), np.full(n, 0.25, np.float32)))


if __name__ == "__main__":
    unittest.main()
