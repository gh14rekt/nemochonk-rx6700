"""Supplemental English checks, not AgentOps. Compare greedy token digests across matched runs."""

import argparse
import ast
import hashlib
import json
import sys
import time
from contextlib import closing
from fractions import Fraction
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.nemo.chat import Output, render
from serve.nemo.engine import Engine
from serve.nemo.tekken import Tekken


# Code tasks deliberately specify the idiom: compare syntax trees, never run answers.
TASKS = [
    ('marbles', 'There are 7 red and 5 green marbles. I draw 3 without replacement. '
     'What is the probability that exactly 2 are red? Give ONLY a reduced fraction.',
     str(Fraction(comb(7, 2) * 5, comb(12, 3)))),
    ('count', 'How many integers from 1 through 500 inclusive are divisible by 6 or 10 '
     'but not by 15? Return only the integer.',
     str(sum((i % 6 == 0 or i % 10 == 0) and i % 15 != 0 for i in range(1, 501)))),
    ('squares', 'Given a list of integers xs, write one Python expression for the sum of '
     'the squares of its strictly positive entries. Use sum with a generator, variable x, '
     'test x > 0 and either multiplication or exponentiation. Return only the expression.',
     ('sum(x*x for x in xs if x > 0)', 'sum(x**2 for x in xs if x > 0)')),
    ('normalize', 'Given an ASCII string s, write one Python expression to lowercase it, '
     'remove surrounding whitespace and collapse internal whitespace runs to single spaces. '
     'Use only lower, split without arguments and join, once each. Return only the expression.',
     ("' '.join(s.lower().split())", "' '.join(s.split()).lower()")),
]


def matches(text, expected):
    if isinstance(expected, str):
        return text == expected
    lines = text.splitlines()
    if len(lines) == 3 and lines[0] in ('```python', '```py', '```') and lines[-1] == '```':
        text = lines[1].strip()
    if len(text) > 256 or not text.isascii() or '\n' in text or '\r' in text:
        return False
    try:
        tree = ast.dump(ast.parse(text, mode='eval'))
    except (SyntaxError, ValueError, RecursionError):
        return False
    return any(tree == ast.dump(ast.parse(ref, mode='eval')) for ref in expected)


def run(engine, tok, ctx, stage, prompt, expected):
    ids = render(tok, {'reasoning_effort': 'low', 'messages': [
        {'role': 'user', 'content': prompt}]}, ctx)
    limit = min(2048, ctx - len(ids))
    if limit <= 0:
        raise ValueError('no generation room')
    out = Output(tok, [], False, prompt=ids)
    tokens, content = [], []
    start = time.monotonic()
    reused = engine.prefill(ids, lambda: None)
    ready = time.monotonic()
    for _ in range(limit):
        token = engine.sample(0, 1, 1, 4798)
        tokens.append(token)
        content.extend(chunk.get('content', '') for chunk in out.feed(token))
        if out.done:
            break
    end = time.monotonic()
    content.extend(chunk.get('content', '') for chunk in out.finish())
    text = ''.join(content).strip()
    finish = 'length' if not out.done else 'stop' if token == tok.eos else 'unexpected_control'
    incomplete = finish != 'stop' or out.mode != 'content' or not text
    return dict(stage=stage, ctx=ctx, prompt_tokens=len(ids), reused=reused, limit=limit,
                tokens=len(tokens), thinking=out.reasoning_tokens, finish=finish,
                verified=engine.drafts_offered, hits=engine.drafts_accepted,
                decode_tps=round(len(tokens) / (end - ready), 2), seconds=round(end - start, 4),
                digest=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                answer=text, incomplete=incomplete, error=None,
                correct=not incomplete and matches(text, expected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', required=True, type=Path)
    parser.add_argument('--model', required=True)
    parser.add_argument('--ctx', type=int, default=350000)
    args = parser.parse_args()
    sha = None
    stage = 'startup'
    failed = False
    try:
        digest = hashlib.sha256()
        with args.engine.open('rb') as binary:
            for block in iter(lambda: binary.read(1 << 20), b''):
                digest.update(block)
        sha = digest.hexdigest()
        tok = Tekken(args.model)
        with closing(Engine(str(args.engine.absolute()), args.model, args.ctx)) as engine:
            for stage, prompt, expected in TASKS:
                row = run(engine, tok, args.ctx, stage, prompt, expected)
                print(json.dumps(dict(row, engine_sha256=sha)), flush=True)
                failed |= not row['correct']
            stage = 'shutdown'
    except Exception as exc:
        print(json.dumps(dict(stage=stage, finish='error', engine_sha256=sha,
                              error=f'{type(exc).__name__}: {exc}',
                              incomplete=True, correct=False)), flush=True)
        return 1
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
