"""Header-only admission checks: no weights, GPU, network or engine processes."""
from __future__ import annotations

import copy
import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve.model_scope import validate_model_config


def gguf(path: Path, arch: str, tensor_types=()) -> Path:
    def string(s):
        b = s.encode()
        return struct.pack("<Q", len(b)) + b
    b = b"GGUF" + struct.pack("<IQQ", 3, len(tensor_types), 1)
    b += string("general.architecture") + struct.pack("<I", 8) + string(arch)
    for i, t in enumerate(tensor_types):
        b += string(f"weight{i}") + struct.pack("<IQIQ", 1, 256, t, i * 1024)
    path.write_bytes(b)
    return path


class Admission(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.native = gguf(self.root / "qwen.weights", "qwen4exp", (0, 6, 8, 14, 18, 20, 22, 23, 30, 42))
        self.ink = gguf(self.root / "inkling.gguf", "inkling2_loop", (0, 2, 3, 8, 14))
        self.draft = gguf(self.root / "drafter.gguf", "dflash", (0, 1, 2, 8))
        self.clip = gguf(self.root / "projector.gguf", "clip", (0, 1))

    def cfg(self, ink=False):
        return {"cwd": str(self.root), "exe": "qualified-engine", "args": ["--model", self.ink.name] if ink else ["--native", self.native.name], "env": {"STRATA_EXAMPLE": "unchanged"}}

    def test_retained_architectures_and_mixed_types(self):
        for arch in ("qwen4exp", "inkling2", "inkling2_loop"):
            with self.subTest(arch=arch):
                path = gguf(self.root / (arch + ".bin"), arch, (0, 2, 8, 14, 42))
                cfg = self.cfg(arch != "qwen4exp")
                cfg["args"][1] = str(path)
                ident = validate_model_config(cfg)
                self.assertEqual(ident["architecture"], arch)
                self.assertEqual(ident["backend"], "qwen4exp" if arch == "qwen4exp" else "inkling2")
                self.assertIn("Q2_0", ident["target"]["tensor_types"])

    def test_excluded_target_architectures_even_with_renamed_extension(self):
        for arch in ("qwen35moe", "qwen3moe", "qwen3", "llama", "gemma4", "glm4moe", "deepseek2", "deepseek4", "lfm2", "kolibri", "dflash", "clip", "", "invented"):
            with self.subTest(arch=arch):
                gguf(self.native, arch)
                with self.assertRaisesRegex(ValueError, "architecture"):
                    validate_model_config(self.cfg())

    def test_wrong_entry_points_rejected(self):
        for cfg in ({"args": ["--native", str(self.ink)]}, {"args": ["--model", str(self.native)]}):
            with self.subTest(cfg=cfg), self.assertRaisesRegex(ValueError, "engine"):
                validate_model_config(cfg)

    def test_conflicting_or_repeated_selectors(self):
        for args in (["--native", str(self.native), "--model", str(self.ink)], ["--native", str(self.native), "--native", str(self.native)], ["--native"], ["--native", "--model"], ["--native=" + str(self.native)]):
            with self.subTest(args=args), self.assertRaises(ValueError):
                validate_model_config({"args": args})

    def test_declarations_cannot_override_metadata(self):
        for key, value in (("arch", "qwen35moe"), ("arch", "inkling2"), ("architecture", "inkling2"),
                           ("architecture", "llama"), ("family", "gemma"), ("family", "inkling2")):
            cfg = self.cfg()
            cfg[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_model_config(cfg)
        cfg = self.cfg()
        cfg["family"] = "unsloth"
        self.assertEqual(validate_model_config(cfg)["backend"], "qwen4exp")

    def test_cpu_vision_preserves_config(self):
        for ink in (False, True):
            cfg = self.cfg(ink)
            cfg["vision"] = {"exe": "qualified-vision", "model": str(self.ink if ink else self.native), "mmproj": str(self.clip), "gpu": False, "elastic": ink}
            before = copy.deepcopy(cfg)
            ident = validate_model_config(cfg)
            self.assertEqual(ident["sidecars"][-1]["architecture"], "clip")
            self.assertEqual(cfg, before)

    def test_vision_role_and_target_family_are_checked(self):
        for ink in (False, True):
            cfg = self.cfg(ink)
            cfg["vision"] = {"exe": "vision", "model": str(self.native if ink else self.ink),
                             "mmproj": str(self.clip), "elastic": False}
            with self.assertRaisesRegex(ValueError, "different families"):
                validate_model_config(cfg)
            cfg["vision"]["model"] = str(self.ink if ink else self.native)
            cfg["vision"]["mmproj"] = str(self.draft)
            with self.assertRaisesRegex(ValueError, "vision projector"):
                validate_model_config(cfg)

    def test_inkling_drafter_role(self):
        cfg = self.cfg(True)
        cfg["args"] += ["--draft-model", str(self.draft)]
        self.assertEqual(validate_model_config(cfg)["sidecars"][0]["architecture"], "dflash")
        cfg["args"][-1] = str(self.clip)
        with self.assertRaisesRegex(ValueError, "Inkling drafter"):
            validate_model_config(cfg)
        cfg = self.cfg()
        cfg["args"] += ["--draft-model", str(self.draft)]
        with self.assertRaisesRegex(ValueError, "belongs to Inkling"):
            validate_model_config(cfg)

    def test_native_rejects_retired_mtp_selectors(self):
        for flag in ("--mtp", "--mtp-window", "--batch-mtp", "--loop-adapter"):
            cfg = self.cfg()
            cfg["args"] += [flag, "unused"]
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "retired"):
                validate_model_config(cfg)

    def test_native_vision_requires_resident_cpu_encoder(self):
        cfg = self.cfg()
        cfg["args"].append("--vision")
        with self.assertRaisesRegex(ValueError, "vision section"):
            validate_model_config(cfg)
        for options in ({"gpu": True, "elastic": False}, {"elastic": True}, {}):
            cfg["vision"] = {"exe": "vision", "model": str(self.native), "mmproj": str(self.clip), **options}
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "resident CPU"):
                validate_model_config(cfg)

    def test_ple_role_keeps_native_and_strata_ple(self):
        for arch in ("qwen4exp", "strata-ple"):
            path = gguf(self.root / "ple.gguf", arch)
            cfg = self.cfg()
            cfg["args"] += ["--ple-gguf", str(path)]
            self.assertEqual(validate_model_config(cfg)["sidecars"][0]["architecture"], arch)

    def test_metadata_less_qwen4_engram_requires_split_and_matching_target(self):
        from types import SimpleNamespace
        p = "qwen4exp."
        parent_md = {"general.architecture": "qwen4exp", p + "embedding_length": 2048,
                     p + "block_count": 41, p + "embedding_length_per_layer_input": 128,
                     p + "expert_count": 256, p + "expert_used_count": 8,
                     p + "ple.layers": [1], p + "ple.layer_multipliers": [1],
                     p + "ple.head_offsets": [0], p + "ple.head_vocab_sizes": [160003584],
                     p + "ple.ngram_size": 3, p + "ple.heads_per_ngram": 8,
                     p + "ple.conv_kernel": 4, p + "ple.eos_token_id": 248044,
                     p + "ple.image_token_id": 248056, "tokenizer.ggml.pre": "qwen4",
                     "tokenizer.ggml.tokens": ["test"], "tokenizer.ggml.merges": []}
        parent = SimpleNamespace(path=self.root / "q4-00001-of-00002.gguf", metadata=parent_md)
        path = self.root / "q4-00002-of-00002.gguf"
        table = SimpleNamespace(path=path, metadata={"split.no": 1},
                                tensors=[SimpleNamespace(name="per_layer_token_embd.weight",
                                    type_name="IQ4_NL", shape=[128, 160003584])],
                                by_type=lambda: {"IQ4_NL": 1})
        trunk = SimpleNamespace(metadata={**parent_md, p + "block_count": 40})
        from serve.model_scope import _ple_role
        def read(pth):
            return table if pth == path else trunk
        with mock.patch("serve.model_scope.read_header", side_effect=read), \
                mock.patch("serve.model_scope.split_headers", return_value=[parent, table]):
            ident = _ple_role(path, {"path": str(self.native)})
            self.assertEqual(ident["architecture_source"], str(parent.path))
            trunk.metadata[p + "ple.layer_multipliers"] = [2]
            with self.assertRaisesRegex(ValueError, "differs from target"):
                _ple_role(path, {"path": str(self.native)})
            trunk.metadata[p + "ple.layer_multipliers"] = [1]
            table.tensors[0].shape = [160, 160003584]
            with self.assertRaisesRegex(ValueError, "unexpected Engram"):
                _ple_role(path, {"path": str(self.native)})

    def test_pack_only_requires_explicit_identity_and_source_provenance(self):
        pack = self.root / "pack"
        pack.mkdir()
        for name in ("index.txt", "dense.bin"):
            (pack / name).write_bytes(b"fixture")
        (pack / "manifest.json").write_text(json.dumps({"format": "strata-pack", "source": {"shard1": str(self.native)}}))
        cfg = {"args": ["--pack", str(pack)], "arch": "qwen4exp"}
        self.assertEqual(validate_model_config(cfg)["backend"], "qwen4exp")
        del cfg["arch"]
        with self.assertRaisesRegex(ValueError, "explicit"):
            validate_model_config(cfg)
        cfg["arch"] = "qwen4exp"
        gguf(self.native, "llama")
        with self.assertRaisesRegex(ValueError, "architecture"):
            validate_model_config(cfg)

    def test_corrupt_missing_and_generation_configs_fail_closed(self):
        self.native.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "cannot read GGUF"):
            validate_model_config(self.cfg())
        self.native.unlink()
        with self.assertRaisesRegex(ValueError, "cannot read GGUF"):
            validate_model_config(self.cfg())
        cfg = self.cfg(True)
        cfg["images"] = {"exe": "sd-cli"}
        with self.assertRaisesRegex(ValueError, "image generation"):
            validate_model_config(cfg)


    def test_migrated_pack_identity_is_bound_to_unchanged_manifest(self):
        pack = self.root / "pack"
        pack.mkdir()
        for name in ("index.txt", "dense.bin"):
            (pack / name).write_bytes(b"fixture")
        manifest = pack / "manifest.json"
        manifest.write_text(json.dumps({"format": "strata-pack", "source": {"shard1": "/offline/original.gguf"}}))
        cfg = {"args": ["--pack", str(pack)], "arch": "qwen4exp",
               "pack_identity": {"architecture": "qwen4exp", "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}}
        self.assertEqual(validate_model_config(cfg)["target"]["format"], "runtime-pack")
        from serve.server import validate_launch_config
        self.assertEqual(validate_launch_config(cfg), [])
        bad = copy.deepcopy(cfg)
        bad["pack_identity"]["architecture"] = "inkling2"
        with self.assertRaisesRegex(ValueError, "pack_identity"):
            validate_model_config(bad)
        bad = copy.deepcopy(cfg)
        bad["args"] = ["--native", str(self.native)]
        with self.assertRaisesRegex(ValueError, "pack-only"):
            validate_model_config(bad)
        manifest.write_text(manifest.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "current manifest"):
            validate_model_config(cfg)


class LaunchAdmission(unittest.TestCase):
    setUp = Admission.setUp
    cfg = Admission.cfg

    def test_both_retained_families_and_cpu_vision_pass_lazy_start(self):
        from serve.server import ByteTokenizer, start_model
        for ink in (False, True):
            cfg = self.cfg(ink)
            if not ink:
                cfg["args"].append("--vision")
                cfg["env"]["STRATA_SWIFT_CYCLE"] = "1"
            cfg["vision"] = {"exe": "qualified-vision", "model": str(self.ink if ink else self.native),
                             "mmproj": str(self.clip), "elastic": ink}
            with self.subTest(ink=ink), mock.patch("serve.server.subprocess.Popen", side_effect=AssertionError("lazy start spawned a process")):
                engine, vision, _, _, groups = start_model(cfg, ByteTokenizer(), lazy=True)
                try:
                    self.assertEqual(groups, [])
                    self.assertEqual(engine.disk_sessions, not ink)
                    self.assertEqual(engine.whole_vocab, ink)
                    self.assertTrue(vision.on_cpu)
                    self.assertEqual(vision.elastic, ink)
                finally:
                    if vision:
                        vision.shutdown()
                    engine.close()

    def test_excluded_target_and_wrong_sidecar_fail_before_any_allocation(self):
        from serve.server import start_model
        invalid = gguf(self.root / "renamed-qwen.gguf", "llama")
        bad_target = self.cfg()
        bad_target["args"][1] = str(invalid)
        bad_sidecar = self.cfg(True)
        bad_sidecar["args"] += ["--draft-model", str(self.clip)]
        for cfg in (bad_target, bad_sidecar):
            cfg["vision"] = {"exe": "vision", "model": str(self.native), "mmproj": str(self.clip), "gpu": False}
            for lazy in (False, True):
                with self.subTest(cfg=cfg, lazy=lazy), mock.patch("serve.server.StrataEngine") as engine, \
                        mock.patch("serve.server.Vision") as vision:
                    with self.assertRaisesRegex(ValueError, "architecture"):
                        start_model(cfg, None, lazy=lazy)
                    engine.assert_not_called()
                    vision.assert_not_called()

    def test_switch_rechecks_metadata_before_unloading_current_engine(self):
        from serve.server import Service
        cfg = self.cfg()
        path = self.root / "strata-target.json"
        path.write_text(json.dumps(cfg))
        gguf(self.native, "qwen35moe")  # The registry's earlier observation is no longer authoritative.
        svc = Service.__new__(Service)
        svc.cfg_overrides, svc.overrides = {}, {}
        svc.engine, svc.vision, svc.fifo = mock.Mock(), mock.Mock(), mock.Mock()
        with self.assertRaisesRegex(ValueError, "qwen35moe"):
            svc._switch_to({"id": "target", "config": str(path)})
        svc.engine.unload.assert_not_called()
        svc.vision.unload.assert_not_called()
        svc.fifo.acquire.assert_not_called()

    def test_each_replica_is_validated_before_the_first_spawn(self):
        from serve.server import start_model
        for entry in ({"args": ["--model", str(self.ink)]},
                      {"env": {"STRATA_KV_GROW": "0"}}):
            cfg = self.cfg(True)
            cfg["replicas"] = [{"gpus": [0, 1]}, {"gpus": [2, 3], **entry}]
            with self.subTest(entry=entry), mock.patch("serve.server.StrataEngine") as engine, \
                    mock.patch("serve.server.Vision") as vision:
                with self.assertRaises(ValueError):
                    start_model(cfg, None)
                engine.assert_not_called()
                vision.assert_not_called()

    def test_valid_replica_groups_keep_their_order(self):
        from serve.server import validate_launch_config
        cfg = self.cfg(True)
        cfg["replicas"] = [{"gpus": [3, 1], "env": {"STRATA_LOOP_TARGET_CREDITS": "2"}}, {"gpus": [2, 0]}]
        before = copy.deepcopy(cfg)
        self.assertEqual(validate_launch_config(cfg), [[3, 1], [2, 0]])
        self.assertEqual(cfg, before)

    def test_parent_retired_environment_fails_before_switch_unload(self):
        from serve.server import Service
        cfg = self.cfg()
        path = self.root / "strata-target.json"
        path.write_text(json.dumps(cfg))
        svc = Service.__new__(Service)
        svc.cfg_overrides, svc.overrides = {}, {}
        svc.engine, svc.vision, svc.fifo = mock.Mock(), mock.Mock(), mock.Mock()
        with mock.patch.dict("os.environ", {"STRATA_KV_GROW": "0"}), self.assertRaisesRegex(ValueError, "STRATA_KV_GROW"):
            svc._switch_to({"id": "target", "config": str(path)})
        svc.engine.unload.assert_not_called()
        svc.vision.unload.assert_not_called()
        svc.fifo.acquire.assert_not_called()


class Registry(unittest.TestCase):
    setUp = Admission.setUp
    cfg = Admission.cfg

    def config(self, ink=False):
        cfg = self.cfg(ink)
        (self.root / "qualified-engine").touch()
        tok = self.root / "tok"
        tok.mkdir(exist_ok=True)
        (tok / "vocab.json").write_text("{}")
        cfg["tokenizer"] = "tok"
        path = self.root / "strata-fixture.json"
        path.write_text(json.dumps(cfg))
        return path

    def test_relative_paths_and_raw_architecture_are_visible(self):
        from serve.models import describe
        entry = describe(self.config(True))
        self.assertEqual(entry["status"], "available")
        self.assertEqual(entry["backend"], "inkling2")
        self.assertEqual(entry["architecture"], "inkling2_loop")
        self.assertIn("Q4_1", entry["tensor_types"])

    def test_metadata_admission_is_used_even_without_gguf_suffix(self):
        from serve.models import describe
        config = self.config()
        gguf(self.native, "qwen35moe")
        entry = describe(config)
        self.assertEqual(entry["status"], "unavailable")
        self.assertIn("qwen35moe", entry["problem"])

    def test_bound_pack_only_config_is_available_without_original_gguf(self):
        from serve.models import describe
        config = self.config()
        cfg = json.loads(config.read_text())
        pack = self.root / "pack"
        pack.mkdir()
        for name in ("index.txt", "dense.bin"):
            (pack / name).write_bytes(b"fixture")
        manifest = pack / "manifest.json"
        manifest.write_text(json.dumps({"format": "strata-pack", "source": {"shard1": "/offline/original.gguf"}}))
        cfg.update(args=["--pack", str(pack)], arch="qwen4exp",
                   pack_identity={"architecture": "qwen4exp", "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()})
        config.write_text(json.dumps(cfg))
        entry = describe(config)
        self.assertEqual(entry["status"], "available")
        self.assertEqual(entry["architecture"], "qwen4exp")
        self.assertEqual(entry["path"], str(pack))
        self.assertIsNone(entry["quantization"])

    def test_presentation_overlay_cannot_override_scope(self):
        from serve.models import discover
        self.config()
        gguf(self.native, "llama")
        (self.root / "models.json").write_text(json.dumps({"fixture": {"status": "available", "backend": "qwen4exp", "architecture": "qwen4exp", "path": "different", "display_name": "My label", "aliases": ["override"]}}))
        entry = discover(self.root)[0]
        self.assertEqual(entry["status"], "unavailable")
        self.assertEqual(entry["display_name"], "My label")
        self.assertNotEqual(entry["path"], "different")
        self.assertEqual(entry["aliases"], ["override"])


if __name__ == "__main__":
    unittest.main()
