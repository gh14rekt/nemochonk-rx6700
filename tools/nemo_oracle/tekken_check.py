"""Compare a GGUF adapter with a pinned official Mistral v15 tokenizer.

Use --official tekken.json in an isolated mistral-common==1.13.1 installation,
then --model file.gguf with the normal service dependencies. Diff the outputs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import struct
import sys


def samples():
    rng = random.Random(767123)
    yield ''
    yield 'A\x00b\r\n\t3.14159265358979[THINK]</s>[/INST][TOOL_CALLS]'
    yield 'Пример 👨‍👩‍👧‍👦 检索 e\u0301\r\nΣΟΣ\nשלום\n𐐬हिन्दी'
    yield 'def parse(v: bytes) -> list[int]:\n    return [int(i) for i in v.split(b";")]\n'
    for i in range(1, 257):
        yield ('123٤５⑦Ⅳ⁹' * 33)[:i]
    alphabet = 'ⅠAaßÖéĀáאالعربية第中文\u0300Чч字٤⽊𐐀👋🏻[]</s>!#\r\n\t   0123456789²'
    for _ in range(2048):
        yield ''.join(rng.choices(alphabet, k=rng.randrange(1, 160)))


def dialogs():
    user = {'role': 'user', 'content': 'Look up item 01234.'}
    system = {'role': 'system', 'content': 'Act as an archivist.'}
    answer = {'role': 'assistant', 'content': 'Here it is.'}
    tool = {'type': 'function', 'function': {'name': 'lookup', 'description': 'Find an item',
            'parameters': {'type': 'object', 'properties': {'code': {'type': 'string'}}}}}
    call = {'type': 'function', 'id': '123abc456', 'function': {'name': 'lookup', 'arguments': '{"code": "01234"}'}}
    result = {'role': 'tool', 'tool_call_id': call['id'], 'content': 'Found.'}
    for effort in (None, 'low', 'high', 'max'):
        yield {'messages': [user], 'reasoning_effort': effort}
        yield {'messages': [system, user, answer, user], 'reasoning_effort': effort}
        yield {'messages': [system, user], 'tools': [tool], 'reasoning_effort': effort}
        yield {'messages': [system, user, {'role': 'assistant', 'tool_calls': [call]}, result],
               'tools': [tool], 'reasoning_effort': effort}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--official', type=Path)
    group.add_argument('--model', type=Path)
    args = parser.parse_args()
    if args.official:
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        if hashlib.sha256(args.official.read_bytes()).hexdigest() != '27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c':
            parser.error('expected mistralai/NemoChonk-Nano-95B-A7B-Preview at 734979ee6f2e51b194a223139ce58b00f7a6dde2')
        official = MistralTokenizer.from_file(str(args.official))
        tok = official.instruct_tokenizer.tokenizer
        raw = (tok._model.decode_single_token_bytes(i) for i in range(tok.n_words - 1000))
        text = (tok.encode(s, bos=False, eos=False) for s in samples())
        chat = (official.encode_chat_completion(ChatCompletionRequest(**d)).tokens for d in dialogs())
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from serve.nemo.chat import render
        from serve.nemo.tekken import Tekken
        tok = Tekken(args.model)
        raw = tok.raw[tok.count:]
        text = (list(tok.encode(s)) for s in samples())
        chat = (render(tok, d, 350000) for d in dialogs())
    result = {}
    for name, rows in (('ranks', raw), ('text', text), ('chat', chat)):
        h = hashlib.sha256()
        size = count = 0
        for row in rows:
            h.update(struct.pack('<I', len(row)))
            h.update(row if name == 'ranks' else struct.pack(f'<{len(row)}I', *row))
            size += len(row)
            count += 1
        result[name] = dict(rows=count, size=size, sha256=h.hexdigest())
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
