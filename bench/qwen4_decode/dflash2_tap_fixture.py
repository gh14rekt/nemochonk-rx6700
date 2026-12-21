#!/usr/bin/env python3
"""Convert one finished Qwen4 tap dump and exact request IDs to a strict fixture."""
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

WIDTH, TAPS, VOCAB = 2048, 5, 248320
RECORD = 16 + WIDTH * 4
LIMIT = 384 << 20


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(4 << 20), b''):
            digest.update(data)
    return digest.hexdigest()


def convert(dump, prompt, output, directory):
    dump, directory = Path(dump), Path(directory)
    ids = prompt + output
    need(0 < len(prompt) <= 8192 and 8 <= len(output) <= 128, 'Unbounded or insufficient fixture tokens')
    need(all(type(x) is int and 0 <= x < VOCAB for x in ids), 'Invalid token IDs')
    size = dump.stat().st_size
    need(0 < size <= LIMIT and size % RECORD == 0, 'Truncated or oversized tap dump')
    directory.mkdir(mode=0o700, parents=False, exist_ok=False)
    stem = directory / 'agentops'
    taps_path = Path(str(stem) + '.taps.f32')
    data = np.memmap(taps_path, mode='w+', dtype='<f4', shape=(len(ids), TAPS, WIDTH))
    seen = np.zeros((len(ids), TAPS), dtype=np.bool_)
    duplicates = 0
    with dump.open('rb') as f:
        for _ in range(size // RECORD):
            pos, tap, width = struct.unpack('<qii', f.read(16))
            need(width == WIDTH and 0 <= tap < TAPS and 0 <= pos < len(ids), 'Tap record geometry/position differs')
            row = np.frombuffer(f.read(WIDTH * 4), dtype='<f4')
            need(np.isfinite(row).all(), 'Nonfinite target tap')
            if seen[pos, tap]:
                need(np.array_equal(data[pos, tap].view(np.uint32), row.view(np.uint32)),
                     'Repeated tap at the same position changed')
                duplicates += 1
            data[pos, tap] = row
            seen[pos, tap] = True
    complete = seen.all(axis=1)
    missing = np.flatnonzero(~complete)
    end = int(missing[0]) if len(missing) else len(ids)
    # Native emits a final anchor without running it through every target layer.
    # Keep only the contiguous fully captured prefix, never zero-fill missing taps.
    need(not seen[end:].any() and len(ids) - end <= 8, 'Missing tap owner or interior context gap')
    need(end >= len(prompt) + 8, 'Not enough fully captured generated rows for a block8 oracle')
    data.flush()
    del data
    with taps_path.open('r+b') as f:
        f.truncate(end * TAPS * WIDTH * 4)
    ids_path, start_path = Path(str(stem) + '.ids.bin'), Path(str(stem) + '.start')
    np.asarray(ids[:end], dtype='<i4').tofile(ids_path)
    start_path.write_text(str(len(prompt)) + '\n')
    receipt = {'status': 'COMPLETE_BLOCK_INPUT_TAP_FIXTURE', 'stem': str(stem),
               'prompt_tokens': len(prompt), 'output_tokens': len(output), 'complete_rows': end,
               'uncaptured_final_rows_trimmed': len(ids) - end, 'records': size // RECORD,
               'identical_duplicates': duplicates, 'tap_layers': [20, 24, 28, 32, 36],
               'width': WIDTH, 'bytes': taps_path.stat().st_size,
               'sha256': {str(p.name): sha(p) for p in (dump, taps_path, ids_path, start_path)}}
    (directory / 'fixture.private.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt
