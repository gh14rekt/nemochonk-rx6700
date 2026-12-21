"""Verify the frozen original map independently of the runtime; never fit on requests."""
import hashlib
from pathlib import Path
import struct
import sys

SHA = '1eb2c4ee1e6b656c1420b38ea79bc4f8f3a01292db2b84ce5cddbdd8862a80dc'
ROWS = 24576


def verify(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError('wrong original.bin digest')
    ids = struct.unpack('<98304i', data)
    if not (0 <= ids[0] < ids[-1] < 248320 and all(a < b for a, b in zip(ids, ids[1:]))):
        raise ValueError('invalid map')
    # Ties across owners, sparse final slot wins. Compare mapped local top16
    # to the vocabulary-space reference without any workload observations.
    def score(i):
        return (-100 if i == ids[-1] else -(i % 97), i)
    winners = []
    for base in range(0, len(ids), ROWS):
        slots = sorted(range(ROWS), key=lambda j: score(ids[base+j]))[:16]
        winners.extend(ids[base+j] for j in slots)
    if sorted(winners, key=score)[:16] != sorted(ids, key=score)[:16]:
        raise ValueError('shard merge mismatch')
    return set(ids)


if __name__ == '__main__':
    print(len(verify(Path(sys.argv[1]))), SHA)
