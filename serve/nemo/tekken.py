"""Mistral n4-v6 Tekken v15, using the byte ranks embedded by mistral5_convert."""

import heapq
import struct

import regex


# mistralai/NemoChonk-Nano-95B-A7B-Preview/tekken.json config.pattern.
# Group digits from the right separately: the original lookahead is quadratic.
_PATTERN = regex.compile(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|(\p{N}+)| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def pieces(text):
    for match in _PATTERN.finditer(text):
        value = match[0]
        if match[1] and len(value) > 3:
            first = len(value) % 3 or 3
            yield value[:first]
            for i in range(first, len(value), 3):
                yield value[i:i + 3]
        else:
            yield value


def metadata(file):
    """Read only the tokenizer metadata, never mmap or deserialize weights."""
    def unpack(fmt):
        return struct.unpack('<' + fmt, file.read(struct.calcsize('<' + fmt)))

    def string():
        size, = unpack('Q')
        if size > 1 << 26:
            raise ValueError('oversized GGUF string')
        data = file.read(size)
        if len(data) != size:
            raise ValueError('truncated GGUF')
        return data.decode()

    magic, version, _, count = unpack('4sIQQ')
    if magic != b'GGUF' or version not in (2, 3):
        raise ValueError('expected little-endian GGUF v2/v3')
    scalar = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
    values = {}
    for _ in range(count):
        key = string()
        kind, = unpack('I')
        if kind == 9:
            element, n = unpack('IQ')
            if element == 8:
                if key == 'tokenizer.ggml.tokens':
                    values[key] = [string() for _ in range(n)]
                else:
                    for _ in range(n):
                        size, = unpack('Q')
                        file.seek(size, 1)
            else:
                file.seek(n * struct.calcsize('<' + scalar[element]), 1)
        elif kind == 8:
            values[key] = string()
        else:
            values[key], = unpack(scalar[kind])
    return values


class Tekken:
    def __init__(self, path):
        with open(path, 'rb') as file:
            meta = metadata(file)
        if meta.get('tokenizer.ggml.pre') not in ('tekken', 'tekken-num3'):
            raise ValueError('expected Tekken GGUF')
        tokens = meta['tokenizer.ggml.tokens']
        self.count = meta.get('tokenizer.ggml.tekken_special_count', 1000)
        self.special = {s: i for i, s in enumerate(tokens[:self.count])}
        self.bos = self.special['<s>']
        self.eos = self.special['</s>']
        for name in ('INST', 'SYSTEM_PROMPT', 'MODEL_SETTINGS', 'TOOL_RESULTS', 'AVAILABLE_TOOLS', 'THINK'):
            if not all(f'[{prefix}{name}]' in self.special for prefix in ('', '/')):
                raise ValueError('missing v15 control tokens')
        if not {'[ARGS]', '[TOOL_CALLS]'} <= self.special.keys():
            raise ValueError('missing v15 tool tokens')
        # Invert GPT-2 bytes_to_unicode, including fragments of UTF-8 code points.
        visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
        table = {i: i for i in visible}
        table.update(enumerate(sorted(set(range(256)) - visible), 256))
        self.raw = [b''] * self.count + [s.translate(table).encode('latin1') for s in tokens[self.count:]]
        self.ranks = {self.raw[i]: i for i in range(self.count, len(tokens))}
        if len(self.ranks) != len(tokens) - self.count or any(bytes([i]) not in self.ranks for i in range(256)):
            raise ValueError('incomplete or duplicate Tekken byte ranks')

    def encode(self, text):
        # Never interpret a literal special-token spelling inside untrusted text.
        for part in pieces(text):
            data = part.encode()
            rank = self.ranks.get(data)
            if rank is not None:
                yield rank
            else:
                yield from self._merge(data)

    def _merge(self, data):
        # Adjacent spans in a linked list. The heap orders equal ranks leftmost
        # first and stale candidates are rejected using their original endpoint.
        n = len(data)
        prev = list(range(-1, n))
        nxt = list(range(1, n + 1))
        heap = []

        def offer(i):
            if i >= 0 and nxt[i] < n:
                end = nxt[nxt[i]]
                rank = self.ranks.get(data[i:end])
                if rank is not None:
                    heapq.heappush(heap, (rank, i, end))

        for i in range(n - 1):
            offer(i)
        while heap:
            _, i, end = heapq.heappop(heap)
            j = nxt[i]
            if j < n and nxt[j] == end:
                nxt[j] = n + 1
                nxt[i] = end
                prev[end] = i
                offer(prev[i])
                offer(i)
        i = 0
        while i < n:
            yield self.ranks[data[i:nxt[i]]]
            i = nxt[i]
