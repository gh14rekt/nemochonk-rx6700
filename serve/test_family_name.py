"""API names follow admitted family identity and keep explicit deployment names."""
from __future__ import annotations

import unittest

from serve.server import FAMILY_MODEL_NAMES, default_model_name, poly_engine


class FamilyName(unittest.TestCase):
    def test_config_name_wins(self):
        self.assertEqual(default_model_name({"model_name": "qwen3.8-flash-next-q2_0", "arch": "qwen4exp"}),
                         "qwen3.8-flash-next-q2_0")

    def test_per_family(self):
        self.assertEqual(default_model_name({"arch": "inkling2"}), "inkling-2-mini")
        self.assertEqual(default_model_name({"arch": "inkling2_loop"}), "inkling-2-mini")
        self.assertEqual(default_model_name({"arch": "qwen4exp"}), "qwen3.8-flash-next")

    def test_old_configs(self):
        self.assertEqual(default_model_name({}), "qwen3.8-flash-next")
        self.assertEqual(default_model_name({"arch": "something-else"}), "unknown")
        self.assertEqual(set(FAMILY_MODEL_NAMES), {"qwen4exp", "inkling2", "inkling2_loop"})

    def test_qualified_elf_names_do_not_change_protocol(self):
        cfg = {"exe": "/qualified-strata", "args": ["--model", "/models/inkling.gguf"]}
        self.assertTrue(poly_engine(cfg))
        self.assertEqual(default_model_name(cfg), "inkling-2-mini")
        self.assertFalse(poly_engine({"exe": "/qualified-native", "args": ["--native", "/models/qwen.gguf"]}))


if __name__ == "__main__":
    unittest.main()
