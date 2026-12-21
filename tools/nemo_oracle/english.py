"""Fixed English latency samples, not a coding score. See AgentOps for task TTCR.

Use the same model, corpus and runtime flags across both arms; toggle only
NEMO_MTP. Compare ID digests, including reasoning, before comparing timings.
"""

import argparse
import hashlib
import json
import random
import sys
import time
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.nemo.chat import Output, render
from serve.nemo.tekken import Tekken
from serve.nemo.engine import Engine


def run(engine, tok, ids, limit, stage, *, sampling=False, want=None, warm=False):
    rng = random.Random(4798)
    t = time.monotonic()
    reused = engine.prefill(ids, lambda: None)
    t1 = time.monotonic()
    out = Output(tok, [], False)
    content, tokens = [], []
    for _ in range(limit):
        token = engine.sample(.6 if sampling else 0, .95 if sampling else 1,
                              32 if sampling else 1, rng.getrandbits(63), .02 if sampling else 0)
        tokens.append(token)
        content.extend(chunk.get('content', '') for chunk in out.feed(token))
        if out.done:
            break
    t2 = time.monotonic()
    content.extend(chunk.get('content', '') for chunk in out.finish())
    text = ''.join(content).strip()
    print(json.dumps(dict(stage=stage, ctx=len(ids), reused=reused,
                          pp=round((len(ids)-reused)/(t1-t), 2), pp_s=round(t1-t, 4),
                          tokens=len(tokens), thinking=out.reasoning_tokens,
                          verified=engine.drafts_offered, hits=engine.drafts_accepted,
                          decode=round(len(tokens)/(t2-t1), 2), end=out.done,
                          matched=None if want is None else text == want, seconds=round(t2-t, 4),
                          digest=hashlib.sha256(json.dumps(tokens).encode()).hexdigest())), flush=True)
    if want is not None and (text != want or not out.done):
        raise RuntimeError(f'{stage}: wrong or incomplete answer')
    if reused != (len(ids) if warm else 0):
        raise RuntimeError(f'{stage}: unexpected prefix hit count')
    return tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--corpus', type=Path, required=True)
    args = parser.parse_args()
    tok = Tekken(args.model)
    book = list(tok.encode(args.corpus.read_text(encoding='utf-8')[:200000]))
    if len(book) < 16384:
        parser.error('need at least 16K English prose tokens')

    def question(text):
        return render(tok, {'reasoning_effort': 'low', 'messages': [
            {'role': 'user', 'content': text}]}, 350000)

    with closing(Engine(args.engine, args.model, 350000)) as engine:
        math = question('There are 7 red and 5 green marbles. I draw 3 without replacement. '
                        'What is the probability that exactly 2 are red? Give ONLY a reduced fraction.')
        a = run(engine, tok, math, 1024, 'math', sampling=True, want='21/44')
        if run(engine, tok, math, 1024, 'seed_replay', sampling=True, want='21/44', warm=True) != a:
            raise RuntimeError('seeded replay changed')
        code = question('In Python, implement an ordered LRU cache with capacity, get, put and eviction. '
                        'Include unit tests and explain time complexity.')
        run(engine, tok, code, 512, 'code')
        for n in (8192, 16384):
            if engine._round_trip(b'R\n', 30) != 'OK\n':
                raise RuntimeError('reset failed')
            prompt = question('Read this excerpt from War and Peace:\n\n')
            end = [*tok.encode('\n\nWrite an analytical essay of 800 words on the characterisation '
                               'and themes in this excerpt.'), prompt[-1]]
            ids = prompt[:-1] + book[:n-len(prompt)+1-len(end)] + end
            a = run(engine, tok, ids, 256, 'prose')
            b = run(engine, tok, ids, 64, 'prose_warm', warm=True)
            if b != a[:len(b)]:
                raise RuntimeError('greedy replay changed')


if __name__ == '__main__':
    main()
