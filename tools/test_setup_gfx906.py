"""Explicit preparation and migration preserve launch identity without spawning a model."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

import setup
from serve.test_model_scope import gguf


class Prepare(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="strata setup ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.model = gguf(self.root / "inkling weights.gguf", "inkling2_loop")
        self.tok = self.root / "tokenizer"
        self.tok.mkdir()
        (self.tok / "vocab.json").write_text("{}")
        (self.tok / "merges.txt").write_text("")
        (self.tok / "tokenizer.json").write_text(json.dumps({"pre": "inkling2"}))
        self.output = self.root / "strata-inkling.json"
        self.argv = ["prepare", "--family", "inkling2", "--model", str(self.model), "--exe", sys.executable,
                     "--tokenizer", str(self.tok), "--context", "262144", "--output", str(self.output)]

    def config(self, extra=()):
        return setup.prepare(setup.parser().parse_args(self.argv + list(extra)))

    def test_prepare_preserves_exact_arguments_and_env_strings(self):
        cfg = self.config(["--engine-arg=--tp", "--engine-arg=2", "--env", "STRATA_CONTEXT_NOTE=a b'$x`z",
                           "--gpu", "0", "--gpu", "2"])
        self.assertEqual(cfg["arch"], "inkling2_loop")
        self.assertEqual(cfg["args"], ["--model", str(self.model), "--max-context", "262144", "--tp", "2"])
        self.assertEqual(cfg["env"]["STRATA_CONTEXT_NOTE"], "a b'$x`z")
        self.assertEqual(cfg["gpu"], [0, 2])
        setup.write_config(self.output, cfg)
        self.assertEqual(json.loads(self.output.read_text()), cfg)
        self.assertEqual(os.stat(self.output).st_mode & 0o777, 0o600)

    def test_snapshot_symlink_keeps_numbered_shard_name(self):
        from serve.model_scope import validate_model_config
        shard = self.root / "Inkling-00001-of-00001.gguf"
        shard.symlink_to(self.model)
        self.argv[self.argv.index(str(self.model))] = str(shard)
        cfg = self.config()
        self.assertEqual(cfg["args"][1], str(shard))
        self.assertEqual(validate_model_config(cfg)["target"]["path"], str(shard))

    def test_migrate_is_lossless_for_profile_and_does_not_rewrite_input(self):
        cfg = self.config()
        cfg.update(env={"STRATA_X": "0", "API_KEY": "test-private"}, sampling={"temperature": 0}, replicas=2,
                   aliases=["worker"], vram_elastic=True, custom_receipt={"hash": "sample"})
        self.output.write_text(json.dumps(cfg))
        before = self.output.read_bytes()
        got = setup.migrate(self.output)
        self.assertEqual(got, cfg)
        self.assertEqual(self.output.read_bytes(), before)
        self.assertNotIn("test-private", json.dumps(setup.summary(got, setup.validate(got))))

    def test_existing_output_requires_explicit_replace(self):
        cfg = self.config()
        self.output.write_text("previous")
        with self.assertRaisesRegex(ValueError, "already exists"):
            setup.write_config(self.output, cfg)
        self.assertEqual(self.output.read_text(), "previous")
        setup.write_config(self.output, cfg, replace=True)
        self.assertEqual(json.loads(self.output.read_text()), cfg)

    def test_migrate_pack_only_binds_identity_without_rewriting_pack(self):
        gguf(self.model, "qwen4exp")
        (self.tok / "tokenizer.json").write_text(json.dumps({"pre": "qwen35"}))
        pack = self.root / "pack"
        pack.mkdir()
        for name in ("index.txt", "dense.bin"):
            (pack / name).write_bytes(b"fixture")
        manifest = pack / "manifest.json"
        manifest.write_text(json.dumps({"format": "strata-pack", "source": {"shard1": str(self.model)}}))
        before = manifest.read_bytes()
        cfg = {"arch": "qwen4exp", "exe": sys.executable, "tokenizer": str(self.tok),
               "args": ["--pack", str(pack), "--max-context", "32768"], "env": {}}
        self.output.write_text(json.dumps(cfg))
        migrated = setup.migrate(self.output)
        self.assertEqual(migrated["args"], cfg["args"])
        self.assertEqual(migrated["env"], cfg["env"])
        self.assertEqual(manifest.read_bytes(), before)
        self.model.unlink()
        self.assertEqual(setup.validate(migrated)["target"]["format"], "runtime-pack")

    def test_failed_validation_and_publish_leave_old_file_and_no_temp(self):
        self.output.write_text("previous")
        cfg = self.config()
        bad = copy.deepcopy(cfg)
        bad["backend"] = "cuda"
        with self.assertRaises(ValueError):
            setup.write_config(self.output, bad, replace=True)
        with mock.patch.object(setup.os, "replace", side_effect=OSError("injected publish failure")):
            with self.assertRaises(OSError):
                setup.write_config(self.output, cfg, replace=True)
        self.assertEqual(self.output.read_text(), "previous")
        self.assertFalse(list(self.root.glob(".strata-config-*")))

    def test_role_admission_rejects_bad_target_and_sidecar(self):
        gguf(self.model, "qwen35moe")
        with self.assertRaisesRegex(ValueError, "architecture"):
            self.config()
        gguf(self.model, "inkling2_loop")
        draft = gguf(self.root / "draft.gguf", "clip")
        with self.assertRaisesRegex(ValueError, "Inkling drafter"):
            self.config(["--draft-model", str(draft)])

    def test_cpu_vision_has_typed_artifacts(self):
        clip = gguf(self.root / "clip.gguf", "clip")
        cfg = self.config(["--vision-exe", sys.executable, "--mmproj", str(clip)])
        self.assertEqual(cfg["vision"]["gpu"], False)
        self.assertTrue(cfg["vision"]["elastic"])
        self.assertEqual(cfg["vision"]["model"], str(self.model))
        self.assertIn("--vision", cfg["args"])

    def test_native_fp8_ple_i8_bytes_have_a_checkable_span(self):
        from tools.gguf_reader import GGUFFile, split_headers
        ple = gguf(self.root / "ple-fp8.gguf", "strata-ple", (24,))
        header = GGUFFile(ple)
        self.assertEqual(header.tensors[0].expected_bytes(), 256)
        ple.write_bytes(ple.read_bytes().ljust(header.data_start, b"\0") + bytes(256))
        self.assertEqual(len(split_headers(ple)), 1)
        ple.write_bytes(ple.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "is short"):
            split_headers(ple)

    def test_qwen_requires_pack_and_keeps_qwen35_tokenizer(self):
        gguf(self.model, "qwen4exp")
        self.argv[self.argv.index("inkling2")] = "qwen4exp"
        with self.assertRaisesRegex(ValueError, "requires --pack"):
            self.config()
        pack = self.root / "pack"
        pack.mkdir()
        for name in ("index.txt", "dense.bin"):
            (pack / name).write_bytes(b"fixture")
        with self.assertRaisesRegex(ValueError, "pre="):
            self.config(["--pack", str(pack)])
        (self.tok / "tokenizer.json").write_text(json.dumps({"pre": "qwen35"}))
        self.assertEqual(self.config(["--pack", str(pack)])["args"][0], "--native")
        clip = gguf(self.root / "clip.gguf", "clip")
        cfg = self.config(["--pack", str(pack), "--vision-exe", sys.executable, "--mmproj", str(clip)])
        self.assertEqual(cfg["args"].count("--vision"), 1)
        self.assertIs(cfg["vision"]["gpu"], False)
        self.assertIs(cfg["vision"]["elastic"], False)

    def test_managed_selectors_and_duplicate_env_cannot_hide_overrides(self):
        with self.assertRaisesRegex(ValueError, "named setup options"):
            self.config(["--engine-arg=--model", "--engine-arg=other"])
        with self.assertRaisesRegex(ValueError, "unique"):
            self.config(["--env", "X=1", "--env", "X=2"])

    def test_engine_args_file_is_argv_and_is_never_shell_evaluated(self):
        args = self.root / "argv.json"
        args.write_text(json.dumps(["--draft-max", "3", "--test-string", "$(touch NOT-RUN)"]))
        cfg = self.config(["--engine-args-file", str(args)])
        self.assertEqual(cfg["args"][-1], "$(touch NOT-RUN)")
        self.assertFalse((Path.cwd() / "NOT-RUN").exists())

    def test_old_implicit_installer_flags_are_rejected(self):
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            setup.parser().parse_args(["--family", "qwen36", "--yes"])
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            setup.parser().parse_args(["prepare", "--family", "llama"])


class Tokenizer(unittest.TestCase):
    def test_atomic_extract_keeps_raw_ids_for_both_retained_pretypes(self):
        from tools.strata_tokenizer import BYTE_TO_UNICODE, Tokenizer
        def string(s):
            raw = s.encode()
            return struct.pack("<Q", len(raw)) + raw
        def value(v):
            if isinstance(v, str):
                return struct.pack("<I", 8) + string(v)
            return struct.pack("<IIQ", 9, 8, len(v)) + b"".join(string(x) for x in v)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for family, pre in (("qwen4exp", "qwen35"), ("inkling2_loop", "inkling2")):
                vocab = [BYTE_TO_UNICODE[b] for b in range(256)]
                md = {"general.architecture": family, "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": pre,
                      "tokenizer.ggml.tokens": vocab, "tokenizer.ggml.merges": [], "tokenizer.chat_template": "{{ messages }}"}
                path = root / (family + ".gguf")
                path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(md)) + b"".join(string(k) + value(v) for k, v in md.items()))
                out = root / family
                setup.tokenizer(path, out)
                got, original = Tokenizer.from_dir(out), Tokenizer.from_gguf(path)
                for text in ("Hello, мир!", "e\u0301\n你好 123", "<think> literal", ""):
                    self.assertEqual(got.encode(text), original.encode(text))
                with self.assertRaisesRegex(ValueError, "already exists"):
                    setup.tokenizer(path, out)
            self.assertFalse(list(root.glob(".strata-tokenizer-*")))


if __name__ == "__main__":
    unittest.main()
