import copy
import struct
import unittest

import numpy as np

from dflash2_qwen_pack import inventory, quantize


def config():
    return {"hidden_size": 2048, "num_attention_heads": 16, "num_key_value_heads": 2,
            "intermediate_size": 6144, "num_hidden_layers": 5, "head_dim": 128,
            "sliding_window": 2048, "vocab_size": 248320, "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000000},
            "dflash_config": {"target_layer_ids": [19, 23, 27, 31, 35],
                              "block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2,
                              "selector_rank": 256, "selector_top_k": 16, "mask_token_id": 248077}}


class PackTest(unittest.TestCase):
    def test_inventory(self):
        rows = inventory(config())
        self.assertEqual(len(rows), 81)
        self.assertEqual(len({r[0] for r in rows}), 81)
        self.assertEqual(len({r[1] for r in rows}), 81)
        self.assertEqual(sum(int(np.prod(r[2])) for r in rows), 395158784)
        shapes = {r[1]: r[2] for r in rows}
        self.assertEqual(shapes["blk.0.attn_q.weight"], (2048, 2048))
        self.assertEqual(shapes["blk.0.attn_k.weight"], (256, 2048))
        self.assertEqual(shapes["blk.0.attn_conv_base"], (2, 2, 2048))

    def test_reject_incompatible_metadata(self):
        for path, value in [(('rope_parameters', 'rope_theta'), 10000),
                            (('dflash_config', 'target_layer_ids'), [20, 24, 28, 32, 36]),
                            (('dflash_config', 'selector_rank'), 128),
                            (('num_key_value_heads',), 8), (('use_gemma_norm',), True)]:
            c = copy.deepcopy(config())
            d = c
            for key in path[:-1]: d = d[key]
            d[path[-1]] = value
            with self.assertRaises(ValueError): inventory(c)

    def test_q4_known_values(self):
        a = np.tile(np.arange(-8, 8, dtype=np.float32), 2).reshape(1, 32)
        raw = quantize(a, 'Q4_0')
        self.assertEqual(raw[:2], struct.pack('<e', 1))
        self.assertEqual(raw[2:], bytes(i | i << 4 for i in range(16)))
        self.assertEqual(quantize(np.zeros((1, 32), np.float32), 'Q4_0')[2:], b'\x88' * 16)

    def test_q8_known_values(self):
        a = np.zeros((1, 32), np.float32)
        a[0, :4] = [-127, -63, 63, 127]
        raw = quantize(a, 'Q8_0')
        self.assertEqual(raw[:2], struct.pack('<e', 1))
        self.assertEqual(raw[2:6], bytes([129, 193, 63, 127]))
        self.assertEqual(raw[6:], b'\0' * 28)

    def test_bf16_exact_and_reject_loss(self):
        values = np.array([0, 1, -3.5, 0.125], np.float32)
        raw = quantize(values, 'BF16')
        decoded = (np.frombuffer(raw, '<u2').astype(np.uint32) << 16).view(np.float32)
        self.assertTrue(np.array_equal(values.view(np.uint32), decoded.view(np.uint32)))
        with self.assertRaises(ValueError): quantize(np.array([1.00001], np.float32), 'BF16')


if __name__ == '__main__':
    unittest.main()
