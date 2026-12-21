import unittest

from compare_resident_checkpoints import witness


def markers():
    lines = ['EXACT_PP4_ACTIVE down=1 tail=1 mode=head4 prefill=original',
             'DFlash2 HEAD4 active: Q8 owners=0,1,2,3 rows=62080 prefill=4096']
    for i in range(4):
        size = 125354368 if i % 2 else 142901504
        floor = (2560 if i == 3 else 1280) << 20
        lines.append(f'PP4_GPU_CKPT ready owner={i} cache=6 slots=8 bytes={size} free={floor} floor={floor}')
        lines.append(f'STRATA_GFX906_QSA_ROW=1 active on device{i} G8 INT8 nq=2')
        for n in (16384, 32768, 43506):
            for op in ('save', 'restore'):
                lines.append(f'PP4_GPU_CKPT {op} owner={i} tokens={n} slot=2')
    lines.append('strata verify: capturing the 8-token window')
    for windows in (8, 0):  # include prefill STOP
        for i in range(4):
            floor = (2048 if i == 3 else 768) << 20
            lines.append(f'PP4_GPU_CKPT post_graph owner={i} windows={windows} free={floor} floor={floor}')
    return '\n'.join(lines)


class TestResidentMarkers(unittest.TestCase):
    def test_post_capture_and_stop(self):
        witness(markers(), False, 2)

    def test_incomplete_or_unsafe(self):
        for before, after in [('post_graph owner=0 windows=0', ''), ('windows=8', 'windows=0'),
                              ('free=2147483648', 'free=2147483647'), ('floor=2147483648', 'floor=0'),
                              ('bytes=142901504', 'bytes=1'), ('restore owner=0 tokens=32768', ''),
                              ('device2 G8', 'device1 G8'), ('capturing the', 'no capture'),
                              ('8-token', 'PP4_GPU_CKPT sync_failed')]:
            with self.subTest(before=before), self.assertRaises(ValueError):
                witness(markers().replace(before, after), False, 2)
