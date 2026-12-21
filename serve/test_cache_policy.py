import unittest

from serve.cache_policy import native_cache_policy
from serve.runtime_config import resolve_profile, validate_config


class CacheProfile(unittest.TestCase):
    def test_native_defaults_keep_continuation_without_host_parking(self):
        self.assertEqual(native_cache_policy({}), {"profile": "production", "checkpoints": 6,
                         "checkpoint_every": 16384, "conversation_cache_mib": 0})
        validate_config({"args": ["--prompt-cache", "6"]})

    def test_cold_config_cannot_be_inherited_as_production(self):
        for args in (["--prompt-cache", "0"], ["--prompt-cache=0"], ["--prompt-cache 0"]):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, "production requires"):
                validate_config({"args": args})
            validate_config({"cache_profile": "cold-benchmark", "args": args})
        for cfg in ({"cache_profile": "benchmark"}, {"cache_profile": "cold-benchmark"},
                    {"cache_profile": "cold-benchmark", "args": ["--prompt-cache", "6"]}):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                validate_config(cfg)

    def test_resolved_arguments_cannot_silently_disable_production(self):
        with self.assertRaisesRegex(ValueError, "production requires"):
            resolve_profile({"args": ["--prompt-cache", "6"]}, parent_env={},
                            resolved_args=["--prompt-cache", "0"])

    def test_malformed_and_duplicate_flags_fail_before_native_atoi(self):
        for args in (["--prompt-cache"], ["--prompt-cache", "six"], ["--prompt-cache", "-1"],
                     ["--prompt-cache", "0", "--prompt-cache", "6"], ["--prompt-cache", "6x"]):
            with self.subTest(args=args), self.assertRaises(ValueError):
                native_cache_policy({"args": args})

    def test_poly_has_its_own_cache_contract(self):
        validate_config({"arch": "inkling2", "args": ["--prompt-cache", "0"]})

    def test_default_and_alternate_profiles_share_the_same_guard(self):
        for args in (["--spec", "8"], ["--mtp", "/models/mtp1207", "--spec", "4"]):
            validate_config({"args": args + ["--prompt-cache", "6"]})
            with self.assertRaisesRegex(ValueError, "production requires"):
                validate_config({"args": args + ["--prompt-cache", "0"]})


if __name__ == "__main__":
    unittest.main()
