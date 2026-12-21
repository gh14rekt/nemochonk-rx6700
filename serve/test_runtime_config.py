import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve.runtime_config import is_poly, resolve_profile, retired_controls, validate_config


class RuntimeConfiguration(unittest.TestCase):
    def test_retired_controls_fail_even_when_empty_or_zero(self):
        for name in retired_controls():
            for value in ("", "0", "1", "invalid"):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    resolve_profile({"env": {name: value}}, parent_env={})
            with self.assertRaisesRegex(ValueError, name):
                resolve_profile({}, parent_env={name: "0"})

    def test_precedence_and_exact_live_values(self):
        parent = {"HIP_VISIBLE_DEVICES": "3", "STRATA_DMA_BATCH": "01", "STRATA_ROUTE_TAIL_SKIP": "0"}
        cfg = {"backend": "hip", "exe": "/qualified-strata", "args": ["--adapt-every", "0"],
               "env": {"HIP_VISIBLE_DEVICES": "0,2", "STRATA_DMA_BATCH": ""}}
        before = json.dumps(cfg, sort_keys=True)
        profile = resolve_profile(cfg, parent_env=parent, visible_devices=[0, 1, 2, 3])
        self.assertEqual(profile.argv, ("--adapt-every", "0"))
        self.assertEqual(profile.environment, {"HIP_VISIBLE_DEVICES": "0,2", "STRATA_DMA_BATCH": "", "STRATA_ROUTE_TAIL_SKIP": "0"})
        self.assertEqual(profile.receipt()["session_backend"], "cuda")
        self.assertEqual(json.dumps(cfg, sort_keys=True), before)
        self.assertEqual(parent["HIP_VISIBLE_DEVICES"], "3")

    def test_supported_engine_identity_and_rejected_backends(self):
        for name in ("strata-poly", "strata-poly-1234abcd", "strata-poly-1234abcd1234.exe"):
            p = resolve_profile({"exe": name}, parent_env={})
            self.assertEqual(p.engine, "inkling2")
            self.assertEqual(p.receipt()["session_backend"], "hip")
        with self.assertRaises(ValueError):
            is_poly({"exe": "strata-glm"})
        for backend in ("cuda", "metal", "sycl", "rdna"):
            with self.assertRaises(ValueError):
                validate_config({"backend": backend})

    def test_secrets_and_string_controls_are_not_in_receipt(self):
        p = resolve_profile({"args": ["--api-key", "private-api-value", "--token=private-token"], "env": {"STRATA_API_KEY": "123456", "STRATA_SECRET": "987",
                                      "STRATA_LOOP_TARGET_CREDITS": "2", "STRATA_TRACE": "/private/path"}},
                            parent_env={"AWS_SECRET_ACCESS_KEY": "do-not-print", "HF_TOKEN": "do-not-print"})
        text = json.dumps(p.receipt())
        for hidden in ("123456", "987", "private", "AWS", "HF_TOKEN", "do-not-print"):
            self.assertNotIn(hidden, text)
        self.assertEqual(p.receipt()["env"]["STRATA_LOOP_TARGET_CREDITS"]["value"], "2")

    def test_library_path_and_scalar_conversion_match_launcher(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = {"lib_dirs": [td, td + "/missing"], "env": {"STRATA_KNOWN_PP4": 1}}
            p = resolve_profile(cfg, parent_env={"LD_LIBRARY_PATH": "/original"})
            self.assertEqual(p.environment["LD_LIBRARY_PATH"], td + ":/original")
            self.assertEqual(p.environment["STRATA_KNOWN_PP4"], "1")

    def test_native_vmm_retired_but_poly_and_cpu_vision_retained(self):
        for flag in ("--kv-grow", "--no-kv-grow", "--vram-elastic", "--vram-segment-mib=512"):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "VMM options are retired"):
                validate_config({"args": [flag]})
        with self.assertRaisesRegex(ValueError, "unavailable for native Qwen"):
            validate_config({"exe": "strata", "vram_elastic": True})
        validate_config({"arch": "inkling2_loop", "args": ["--kv-whole"], "vram_elastic": True})
        validate_config({"arch": "qwen4exp", "vision": {"gpu": False, "elastic": True}})
        self.assertTrue(is_poly({"arch": "inkling2", "exe": "qualified-elf"}))
        self.assertFalse(is_poly({"arch": "qwen4exp", "exe": "qualified-elf"}))

    def test_invalid_shapes_fail_without_loading_models(self):
        for cfg in ({"args": "--serve"}, {"args": [1]}, {"env": []}, {"env": ["STRATA_X"]},
                    {"env": {"BAD=NAME": "1"}}, {"env": {"X": []}}, {"lib_dirs": "path"},
                    {"images": {"exe": "sd-cli"}}):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                validate_config(cfg)


    def test_windows_power_hook_is_rejected_even_when_disabled(self):
        for value in (True, False, None, "false"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "prevent_sleep"):
                validate_config({"prevent_sleep": value})


class QualifiedLaunch(unittest.TestCase):
    def inkling(self):
        return {"backend": "hip", "exe": "/qualified/inkling-v8-r3-engine", "gpu": [2, 0, 3, 1],
                "args": ["--model", "/models/Inkling-2-Mini-Q4_0.gguf", "--draft-model", "/models/dflash2-mixed.gguf",
                         "--tp", "2", "--kv", "q8_0", "--max-context", "262144", "--prompt-batch", "2048",
                         "--vram-reserve-mib", "1024", "--threads", "16", "--kv-whole"],
                "env": {"STRATA_LOOP_TARGET_CREDITS": "2"}}

    def test_custom_elf_keeps_poly_protocol_and_exact_ordered_launch(self):
        from serve.server import StrataEngine, engine_args, resolve_launch
        cfg = self.inkling()
        before = json.dumps(cfg, sort_keys=True)
        with mock.patch.dict(os.environ, {"HIP_VISIBLE_DEVICES": "7", "STRATA_LOOP_TARGET_CREDITS": "1",
                                         "STRATA_DMA_BATCH": "01"}, clear=True), \
             mock.patch("serve.server.hip_speed_scores", side_effect=AssertionError("Inkling order must not be tuned")):
            args = engine_args(cfg)
            profile = resolve_launch(cfg, args)
        self.assertEqual(args, cfg["args"])
        self.assertEqual(profile.argv, tuple(cfg["args"]))
        self.assertEqual(profile.environment, {"HIP_VISIBLE_DEVICES": "2,0,3,1", "STRATA_LOOP_TARGET_CREDITS": "2",
                                               "STRATA_DMA_BATCH": "01"})
        self.assertEqual((profile.engine, profile.receipt()["session_backend"]), ("inkling2", "hip"))
        engine = StrataEngine(cfg["exe"], args, lazy=True)
        self.assertFalse(engine.disk_sessions)
        self.assertTrue(engine.whole_vocab)
        self.assertIn("top_k=0", engine.sampling_keys({"top_k": 0}, engine.whole_vocab))
        self.assertEqual(json.dumps(cfg, sort_keys=True), before)

    def test_explicit_config_environment_still_wins_gpu_selection(self):
        from serve.server import engine_args, resolve_launch
        cfg = self.inkling()
        cfg["env"]["HIP_VISIBLE_DEVICES"] = "1,3,2,0"
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_launch(cfg, engine_args(cfg)).environment["HIP_VISIBLE_DEVICES"], "1,3,2,0")

    def test_poly_native_split_options_fail_before_launch(self):
        for flag in ("--layer-split", "--layer-split=10,23,36", "--split-skip-if-fits"):
            cfg = self.inkling()
            cfg["args"].append(flag)
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "Inkling config"):
                validate_config(cfg)
        for key in ("layer_split", "split_skip_if_fits"):
            cfg = self.inkling()
            cfg[key] = "auto" if key == "layer_split" else True
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Inkling config"):
                validate_config(cfg)

    def test_native_auto_split_and_pack_only_identity_stay_native(self):
        from serve.server import StrataEngine, engine_args, ordered_gpus
        cfg = {"exe": "/qualified/qwen-stock-t1-engine", "arch": "qwen4exp", "gpu": [0, 1],
               "args": ["--pack", "/pack", "--max-context", "32768"]}
        self.assertEqual(engine_args(cfg), cfg["args"] + ["--layer-split", "auto"])
        self.assertEqual(ordered_gpus(cfg, {0: 2, 1: 1}), [1, 0])
        engine = StrataEngine(cfg["exe"], cfg["args"], lazy=True)
        self.assertTrue(engine.disk_sessions)
        self.assertFalse(engine.whole_vocab)
        self.assertEqual(resolve_profile(cfg, parent_env={}).receipt()["session_backend"], "cuda")

    def test_poly_batch_options_are_rejected_without_affecting_prompt_batches(self):
        from serve.server import engine_args, parallel_args
        for flag in ("--batch", "--slots", "--batch-mtp", "--check-batch", "--batch=0", "--slots=2"):
            cfg = self.inkling()
            cfg["args"].append(flag)
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "one sequence per engine"):
                engine_args(cfg)
        for n in (2, 8, "4"):
            cfg = {**self.inkling(), "parallel": n}
            with self.subTest(parallel=n), self.assertRaisesRegex(ValueError, "one sequence per engine"):
                parallel_args(cfg, cfg["args"])
        for n in (None, False, 0, 1):
            cfg = {**self.inkling(), "parallel": n}
            self.assertEqual(engine_args(cfg), cfg["args"])
            self.assertIn("--prompt-batch", cfg["args"])
            self.assertIn("--draft-model", cfg["args"])

    def test_batch_mtp_environment_is_native_only_at_both_admission_boundaries(self):
        from serve.server import validate_launch_config
        for value in ("", "0", "1"):
            cfg = self.inkling()
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "STRATA_BATCH_MTP"):
                    validate_config({**cfg, "env": {"STRATA_BATCH_MTP": value}})
                with self.assertRaisesRegex(ValueError, "STRATA_BATCH_MTP"):
                    resolve_profile(cfg, parent_env={"STRATA_BATCH_MTP": value})
                with mock.patch("serve.model_scope.validate_model_config", return_value={}), \
                     mock.patch.dict(os.environ, {"STRATA_BATCH_MTP": value}, clear=True), \
                     self.assertRaisesRegex(ValueError, "STRATA_BATCH_MTP"):
                    validate_launch_config(cfg)
                native = {"exe": "/qualified/qwen-engine", "arch": "qwen4exp", "parallel": 4,
                          "args": ["--pack", "/pack", "--batch-mtp"]}
                self.assertEqual(resolve_profile(native, parent_env={"STRATA_BATCH_MTP": value}).environment[
                    "STRATA_BATCH_MTP"], value)

    def test_native_batch_launch_is_unchanged(self):
        from serve.server import engine_args
        cfg = {"exe": "/qualified/qwen-engine", "arch": "qwen4exp", "parallel": 4,
               "args": ["--pack", "/pack", "--batch-mtp"]}
        self.assertEqual(engine_args(cfg), cfg["args"] + ["--batch", "4"])


if __name__ == "__main__":
    unittest.main()
