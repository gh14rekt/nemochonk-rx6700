"""Build the pinned Swift Q8 trunk on Linux/Btrfs. Requires gguf-py and gguf_reader."""
import collections
import dataclasses
import fcntl
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import gguf
from gguf_reader import GGUFFile

ROOT = Path.home() / 'models-nvme'
BASE = ROOT / 'swift-qwen4-35b-a3b' / 'Swift-Qwen4-35B-A3B-Q8_0'
SOURCE = Path(f'{BASE}-00001-of-00002.gguf')
TARGET = Path(f'{BASE}-trunk40-v2.gguf')
REFERENCE = ROOT / 'swift-qwen4-derived-r12-20261212/trunk40.gguf'
SHA = '657e8f1d7e59073bb6edef638c4e0e0faf53c667aba64ffe1b3c1303037a6e30'
SIZE = 38232743904
FICLONERANGE = 0x4020940D
SHIFT = 16384  # Aligned room for the expanded directory; preserve all GGUF types.
FS_IOC_FIEMAP = 0xc020660b


def require(ok, message):
    if not ok:
        raise ValueError(message)


def views(model, ref):
    # Swift Q4 prepare.py physical order, NOT alphabetical tensor order.
    splits = {
        'hc_attn_down_inject': (('hc_attn_down', 256), ('hc_attn_inject', 4)),
        'hc_ffn_down_inject': (('hc_ffn_down', 256), ('hc_ffn_inject', 4)),
        'attn_qkv_gate': (('attn_qkv', 8192), ('attn_gate', 4096)),
        'ssm_beta_alpha': (('ssm_beta', 32), ('ssm_alpha', 32)),
    }
    tensors = []
    counts = collections.Counter()
    for t in model.tensors[:881]:
        family = t.name.split('.')[-2]
        if family not in splits:
            tensors.append(t)
            continue
        counts[family] += 1
        require(t.type_id == 8 and len(t.shape) == 2 and t.shape[0] % 32 == 0, t.name)
        offset = t.offset
        for role, rows in splits[family]:
            view = dataclasses.replace(t, name=t.name.replace(family, role),
                                       shape=[t.shape[0], rows], offset=offset)
            tensors.append(view)
            offset += view.expected_bytes()
        require(offset == t.offset + t.expected_bytes(), t.name)
    require(list(counts[k] for k in splits) == [40, 40, 30, 30], 'split counts')
    require(len(tensors) == 1021 and {t.name: t.shape for t in tensors} ==
            {t.name: t.shape for t in ref.tensors}, 'Q4 tensor schema')
    return tensors


def descriptor(t):
    name = t.name.encode()
    n = len(t.shape)
    return struct.pack(f'<Q{len(name)}sI{n}QIQ', len(name), name, n, *t.shape, t.type_id, t.offset)


def make_header(src, model, ref):
    reader = gguf.GGUFReader(str(SOURCE))
    start = model.data_start
    require(reader.data_offset == start == 11006432, 'unexpected data offset')
    require(len(reader.tensors) == len(model.tensors) == 911, 'source count')
    end = 0
    for i, t in enumerate(model.tensors):
        require(t.offset == end and t.name.startswith('blk.40.') == (i >= 881), t.name)
        end += t.expected_bytes()
    require(start + end == SIZE, 'unexpected tail')
    raw = os.pread(src, start, 0)
    metadata = dict(model.metadata)
    fields = []
    for key in model.metadata:
        field = reader.fields[key]
        record = raw[field.offset:field.offset + sum(p.nbytes for p in field.parts)]
        if key.startswith('split.') or key == 'qwen4exp.nextn_predict_layers':
            del metadata[key]
            continue
        if key == 'qwen4exp.block_count':
            metadata[key] = 40
            record = record[:-4] + struct.pack('<I', 40)
        if key in ('qwen4exp.attention.recurrent_layers', 'qwen4exp.attention.compress_ratios'):
            width = field.parts[-1].dtype.itemsize
            require(len(metadata[key]) == 41, key)
            metadata[key] = metadata[key][:40]
            record = record[:-41*width-8] + struct.pack('<Q', 40) + record[-41*width:-width]
        fields.append(record)
    for key in metadata.keys() | ref.metadata.keys():
        if key.startswith(('qwen4exp.', 'tokenizer.', 'general.architecture')):
            require(metadata[key] == ref.metadata[key], key)
    # An ordinary string KV consumes the freed space,
    # so alignment-based readers find the original first byte without a gap.
    tensors = views(model, ref)
    directory = b''.join(map(descriptor, tensors))
    prefix = raw[:8] + struct.pack('<QQ', len(tensors), len(fields)+1) + b''.join(fields)
    key = b'strata.padding'
    room = start + SHIFT - len(prefix) - len(directory) - 20 - len(key)
    require(room >= 0, 'header overflow')
    pad = struct.pack('<Q', len(key)) + key + struct.pack('<IQ', 8, room) + b' '*room
    metadata[key.decode()] = ' '*room
    return prefix + pad + directory, start + SHIFT + model.tensors[881].offset, metadata


def shared_bytes(fd, start, size):
    # Linux fiemap_extent: logical, physical, length, reserved[2], flags, reserved[3].
    buf = bytearray(32 + 56*4096)
    pos = start
    shared = 0
    while pos < size:
        struct.pack_into('<QQIIII', buf, 0, pos, size-pos, 1, 0, 4096, 0)
        fcntl.ioctl(fd, FS_IOC_FIEMAP, buf)
        count, = struct.unpack_from('<I', buf, 20)
        require(count, 'missing extents')
        for i in range(count):
            off, _, length, flags = struct.unpack_from('<QQQ16xI', buf, 32+56*i)
            require(off <= pos < off+length, 'extent gap')
            stop = min(size, off+length)
            if flags & 0x2000:
                shared += stop-pos
            pos = stop
    return shared


def verify(path, model, metadata):
    trunk = GGUFFile(path)
    reader = gguf.GGUFReader(str(path))
    require(trunk.metadata == metadata and trunk.tensors == views(model, GGUFFile(REFERENCE)), 'directory')
    require(reader.data_offset == trunk.data_start == model.data_start + SHIFT, 'data start')
    totals = collections.Counter()
    for a, b in zip(trunk.tensors, reader.tensors, strict=True):
        require((a.name, a.shape, a.type_id, a.offset + trunk.data_start, a.expected_bytes()) ==
                (b.name, list(b.shape), int(b.tensor_type), b.data_offset, b.n_bytes), a.name)
        totals[a.type_name] += b.n_bytes
    print('types', trunk.by_type(), 'bytes', dict(totals), flush=True)


def main():
    require(not os.path.lexists(TARGET), 'target exists')
    require(subprocess.check_output(['stat', '-f', '-c', '%T', SOURCE], text=True).strip() == 'btrfs', 'not Btrfs')
    model = GGUFFile(SOURCE)
    with SOURCE.open('rb') as source, tempfile.NamedTemporaryFile(dir=TARGET.parent) as tmp:
        src, dst = source.fileno(), tmp.fileno()
        original = os.fstat(src)
        require(original.st_size == SIZE and original.st_dev == os.fstat(dst).st_dev, 'size/device')
        header, size, metadata = make_header(src, model, GGUFFile(REFERENCE))
        fcntl.ioctl(dst, FICLONERANGE, struct.pack('<qQQQ', src, 0, 0, SHIFT))  # No copy fallback.
        require(os.pwrite(dst, header, 0) == model.data_start + SHIFT, 'short header')
        os.ftruncate(dst, size)
        os.fsync(dst)
        verify(Path(tmp.name), model, metadata)
        shared = shared_bytes(dst, len(header), size)
        print('size', size, 'shared tensor bytes', shared, flush=True)
        require(shared >= size-len(header)-2**20, 'insufficient sharing')
        # Hash the original after cloning and compare every retained byte, including
        # both COW boundaries. No destination is published on any mismatch.
        before = hashlib.sha256(source.read(model.data_start))
        after = hashlib.sha256(header)
        payload = hashlib.sha256()
        while source.tell() + SHIFT < size:
            pos = source.tell()
            block = source.read(min(8 << 20, size-SHIFT-pos))
            require(block and os.pread(dst, len(block), pos+SHIFT) == block, f'mismatch at {pos}')
            before.update(block)
            after.update(block)
            payload.update(block)
        while block := source.read(8 << 20):
            before.update(block)
        require(before.hexdigest() == SHA, 'source digest')
        current = SOURCE.stat()
        require(os.path.samestat(original, current) and original.st_mtime_ns == current.st_mtime_ns, 'source changed')
        os.link(tmp.name, TARGET)  # Atomic, no overwrite.
        print('source', SHA, 'payload', payload.hexdigest(), 'trunk', after.hexdigest())


if __name__ == '__main__':
    main()
