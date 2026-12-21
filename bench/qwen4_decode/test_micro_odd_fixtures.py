"""Independent protocol simulator for forced linear prefixes and accepted EOS."""
import struct
import unittest
import micro_odd_fixtures as f


def simulate(raw, ids, target, eos=False):
    emitted, consumed, accepted, offered = [target[0]], [], 0, 0
    j = 0
    for pos, anchor, width, *drafts in struct.iter_unpack('<3q7i', raw):
        assert pos == len(ids) + j and anchor == target[j]
        out = [target[j + k + 1] if j + k + 1 < len(target) else 12345 for k in range(width)]
        a = 0
        while a < width - 1 and out[a] == drafts[a]:
            a += 1
        keep = min(a + 1, len(target) - 1 - j)
        if eos:
            for k, token in enumerate(out[:keep]):
                if token == target[-1]:
                    keep = k + 1
                    break
        consumed += [anchor, *drafts][:keep]
        emitted += out[:keep]
        accepted += a
        offered += width - 1
        j += keep
    assert j == len(target) - 1
    return emitted, consumed, accepted, offered


class ReplayFixtures(unittest.TestCase):
    def test_every_prefix_for_every_width(self):
        ids, target = [17, 18, 19], list(range(1000, 1064))
        for width in range(2, 9):
            with self.subTest(width=width):
                raw, meta = f.payload(ids, target, width)
                emitted, consumed, a, o = simulate(raw, ids, target)
                self.assertEqual((emitted, consumed), (target, target[:-1]))
                self.assertEqual((a, o), (meta['accepted'], meta['offered']))
                self.assertEqual({r['kept_rows'] for r in meta['records']}, set(range(1, width + 1)))
                self.assertEqual(len(raw), 52 * meta['windows'])

    def test_eos_is_accepted_but_never_committed_as_input(self):
        for width in range(2, 9):
            for length in range(width, width + 40):
                ids, target = [8, 9], list(range(1000, 1000 + length - 1)) + [200000]
                raw, meta = f.payload(ids, target, width, True)
                emitted, consumed, a, o = simulate(raw, ids, target, True)
                self.assertEqual((emitted, consumed), (target, target[:-1]))
                self.assertEqual((a, o), (meta['accepted'], meta['offered']))
                last = meta['records'][-1]
                self.assertTrue(last['accepted_eos_then_truncated'])
                self.assertEqual((last['accepted_drafts'], last['kept_rows']), (width - 1, width - 1))
                self.assertEqual(sum(r['accepted_eos_then_truncated'] for r in meta['records']), 1)

    def test_concatenated_request_keys_and_final_frontiers(self):
        cases = [([9] * 2048, list(range(1000, 1064)), False),
                 ([9] * 2112, list(range(2000, 2016)), False),
                 ([9] * 705, list(range(3000, 3051)) + [200000], True)]
        stream = bytearray()
        for ids, target, eos in cases:
            raw, meta = f.payload(ids, target, 7, eos)
            stream.extend(raw)
            self.assertEqual(meta['canonical_L'], len(ids) - 1 + len(target))
        offset = 0
        for ids, target, eos in cases:
            raw, _ = f.payload(ids, target, 7, eos)
            self.assertEqual(simulate(stream[offset:offset + len(raw)], ids, target, eos)[0], target)
            offset += len(raw)
        self.assertEqual(offset, len(stream))

    def test_bad_width_short_eos_ids_and_bounds_fail(self):
        for width in (0, 1, 9, True):
            with self.assertRaises(ValueError):
                f.payload([1], [2, 3], width)
        for ids, target, width, eos in (([], [2, 3], 2, False), ([1], [2], 2, False),
                                       ([1], [2, 3], 8, True), ([1], [2, -1], 2, False),
                                       ([1], [2, f.VOCAB], 2, False), ([1], [2, 3, 2], 2, True),
                                       ([1] * 349999, [2, 3], 2, False)):
            with self.assertRaises(ValueError):
                f.payload(ids, target, width, eos)


if __name__ == '__main__':
    unittest.main()
