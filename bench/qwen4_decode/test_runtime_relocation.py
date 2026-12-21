"""CPU-only qualification-path contract; no filesystem or model relocation."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('runtime_relocation_qualification',
    ROOT / 'bench/qwen4_decode/native_protocol.py')
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)


class RuntimeRelocationTest(unittest.TestCase):
    def test_exact_runtime_paths_and_unchanged_original_model(self):
        args = ['--pack', '/derived/model/pack-trunk40',
                '--native', '/derived/model/trunk40.gguf',
                '--native-dense-gguf', '/derived/model/trunk40.gguf',
                '--ple-gguf', '/original/model/shard-2.gguf',
                '--expert-profile', '/derived/model/expert-profile.bin',
                '--mtp', '/derived/model/mtp/rt-blk40', '--prefill-pipe', '512']
        expected = ['--pack', '/mounted/runtime/pack-trunk40',
                    '--native', '/mounted/runtime/trunk40.gguf',
                    '--native-dense-gguf', '/mounted/runtime/trunk40.gguf',
                    '--ple-gguf', '/original/model/shard-2.gguf',
                    '--expert-profile', '/mounted/runtime/expert-profile.bin',
                    '--mtp', '/mounted/runtime/mtp/rt-blk40', '--prefill-pipe', '512']
        self.assertEqual(q.relocate_runtime_args(args, '/mounted/runtime'), expected)
        self.assertEqual(args[1], '/derived/model/pack-trunk40')

    def test_prefix_text_is_not_a_path_boundary(self):
        args = ['--pack', '/derived/model/pack', '--ple-gguf', '/derived/model-backup/shard.gguf',
                '--note', 'text:/derived/model/pack']
        self.assertEqual(q.relocate_runtime_args(args, '/new/runtime')[2:], args[2:])

    def test_identity_mapping(self):
        args = ['--pack', '/derived/model/pack', '--native', '/derived/model/native.gguf']
        self.assertEqual(q.relocate_runtime_args(args, '/derived/model'), args)

    def test_refuses_ambiguous_source(self):
        for args in ([], ['--pack'], ['--pack', 'relative/pack'], ['--pack', '/pack'],
                     ['--pack', '/derived/../model/pack'],
                     ['--pack', '/derived/model/pack', '--pack', '/other/pack'],
                     ['--pack', '/derived/model/pack', '--native', '/derived/model/../escape'],
                     ['--pack', '/derived/model/pack', 1]):
            with self.subTest(args=args), self.assertRaises(RuntimeError):
                q.relocate_runtime_args(args, '/mounted/runtime')


if __name__ == '__main__':
    unittest.main()
