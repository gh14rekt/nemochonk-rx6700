import struct
import unittest

import numpy as np

import dflash2_qwen_reference as ref


class ReferenceTest(unittest.TestCase):
    def test_known_q4_and_q8_blocks(self):
        q4 = np.frombuffer(struct.pack('<e', 0.5) + bytes(i | (15 - i) << 4 for i in range(16)), np.uint8)
        expected = 0.5 * (np.array(list(range(16)) + list(range(15, -1, -1))) - 8)
        np.testing.assert_array_equal(ref.dequantize(q4, 'Q4_0'), expected)
        q8 = np.frombuffer(struct.pack('<e', 0.25) + bytes(range(240, 256)) + bytes(range(16)), np.uint8)
        np.testing.assert_array_equal(ref.dequantize(q8, 'Q8_0'), np.arange(-16, 16) * 0.25)

    def test_q5k_all_scale_min_and_high_bit_positions(self):
        scales = [1, 17, 32, 63, 4, 36, 55, 61]
        mins = [2, 33, 5, 60, 48, 17, 63, 0]
        b = bytearray(176)
        b[:4] = struct.pack('<ee', 0.25, 0.125)
        for g in range(4):
            b[4 + g] = scales[g] | (scales[g + 4] >> 4) << 6
            b[8 + g] = mins[g] | (mins[g + 4] >> 4) << 6
            b[12 + g] = (scales[g + 4] & 15) | (mins[g + 4] & 15) << 4
        expected = []
        for j in range(256):
            q, g = (3 * j + 7) % 32, j // 32
            b[48 + j // 64 * 32 + j % 32] |= (q & 15) << (4 * (g % 2))
            b[16 + j % 32] |= (q >> 4) << g
            expected.append(0.25 * scales[g] * q - 0.125 * mins[g])
        np.testing.assert_array_equal(ref.dequantize(np.frombuffer(b, np.uint8), 'Q5_K'), expected)

    def test_gqa_uniform_attention_and_query_specific_cutoff(self):
        # Zero Q makes every visible key equiprobable. Head-specific values then
        # expose both KV ownership and an incorrectly shared sliding cutoff.
        for pos in (0, 2048, 6701, 350000):
            for block in (2, 8):
                first = max(0, pos - ref.WINDOW)
                qpos = np.arange(pos, pos + block)
                kpos = np.arange(first, pos + block)
                q = np.zeros((block, ref.NQ, ref.HD), np.float32)
                k = np.zeros((len(kpos), ref.NKV, ref.HD), np.float32)
                v = np.empty_like(k)
                for h in range(ref.NKV):
                    v[:, h] = (np.arange(len(kpos), dtype=np.float32) + h * 10000)[:, None]
                got = ref.attention(q, k, v, qpos, kpos).reshape(block, ref.NQ, ref.HD)
                for r, p in enumerate(qpos):
                    visible = np.abs(p - kpos) < ref.WINDOW
                    for h in range(ref.NQ):
                        want = v[visible, h // (ref.NQ // ref.NKV)].mean(axis=0, dtype=np.float64)
                        np.testing.assert_allclose(got[r, h], want, rtol=2e-6, atol=2e-3)


if __name__ == '__main__':
    unittest.main()
