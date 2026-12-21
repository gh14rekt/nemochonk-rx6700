"""Compare bulk and single-row Nemo continuation across the 64K radix switch.

From the repo root, with a UTF-8 book containing at least 65793 tokens:
  python3 -B tools/nemo_oracle/partition.py --engine ./native/strata-nemo \
      --model "$p" --corpus book --ctx 350000

One engine, one long fill. Force MTP, state digests and striped radix; inherit
other fast paths. Compare committed target and draft bytes, not proposal counts.
"""

import argparse
import hashlib
import json
import os
import re
import sys
from contextlib import closing
from itertools import islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.nemo.engine import COMMAND_TIMEOUT_S, Engine
from serve.nemo.tekken import Tekken


SWITCH = 65536
PREFIX = SWITCH - 1
END = SWITCH + 257  # A full 256-row tile plus a tail, also with PIPE_KV.
DRAWS = ((0.7, 1, 0), (0.7, 1, 0), (0.7, 0.95, 40), (0, 1, 1)) * 2


def report(event, **fields):
    print(json.dumps(dict(event=event, **fields)), flush=True)


def probe(engine, ids, vocab):
    def prompt(pos, expected):
        reused = engine.prefill(ids[:pos], lambda: None)
        if reused != expected:
            raise RuntimeError(f'P {pos}: reused {reused}, expected {expected}')

    def state(name, pos, expected=None):
        result = {}
        for cmd in ('D', 'J'):
            digest = engine._round_trip((cmd + '\n').encode('ascii'), COMMAND_TIMEOUT_S).strip()
            if not re.fullmatch('[0-9a-f]{64}', digest):
                raise RuntimeError(f'{name}: invalid {cmd} reply: {digest!r}')
            result[cmd] = digest
        report(name, pos=pos, **result)
        if expected is not None and result != expected:
            changed = ', '.join(k for k in result if result[k] != expected[k])
            raise RuntimeError(f'{name} at {pos}: {changed} mismatch')
        return result

    def sample(name, expected=None):
        # Fixed protocol steps even on EOS. The first draw uses checkpoint
        # scores; later draws can take device CDF, shortlist and greedy paths.
        tokens = []
        for i, (temp, p, k) in enumerate(DRAWS):
            token = engine.sample(temp, p, k, 1729 + i, 0.01 if k == 40 else 0)
            if not 0 <= token < vocab:
                raise RuntimeError(f'{name}: invalid token {token}')
            if expected is not None and expected[i] != token:
                raise RuntimeError(f'{name} draw {i}: got {token}, expected {expected[i]}')
            tokens.append(token)
        report(name, ids=tokens, offered=engine.drafts_offered, accepted=engine.drafts_accepted)
        return tokens

    # advance() always cuts at 16384 multiples. Starting at 65535 would
    # therefore process 65536 alone even in the bulk arm. End a three-row
    # tile there separately to exercise striped radix on pre-switch rows.
    prompt(SWITCH - 3, 0)
    prompt(SWITCH, SWITCH - 3)
    boundary = state('bulk_boundary', SWITCH)
    prompt(SWITCH - 3, SWITCH - 3)
    prompt(PREFIX, SWITCH - 3)
    prefix = state('prefix', PREFIX)
    prompt(END, PREFIX)
    bulk = state('bulk', END)
    draws = sample('bulk_samples')
    decoded = state('bulk_decoded', END + len(draws))

    # Rewind before the one-row prompts evict the six-slot checkpoint ring.
    # Each P must reuse the whole preceding prefix, not recompute a suffix.
    prompt(PREFIX, PREFIX)
    state('restored', PREFIX, prefix)
    for pos in range(SWITCH, END + 1):
        prompt(pos, pos - 1)
        if pos == SWITCH:
            state('single_boundary', pos, boundary)
    state('single', END, bulk)
    sample('single_samples', draws)
    state('single_decoded', END + len(draws), decoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--ctx', type=int, default=350000)
    args = parser.parse_args()
    if not END + len(DRAWS) <= args.ctx <= 350000:
        parser.error(f'expected {END + len(DRAWS)} <= ctx <= 350000')
    micro = int(os.getenv('NEMO_MICRO', '128'))
    chunk = int(os.getenv('NEMO_CHUNK', '1024'))
    if 'NEMO_RAW_Q8' in os.environ or not (3 <= micro <= 128 or micro == 256):
        parser.error('need plane Q8 and NEMO_MICRO in 3..128 or 256')
    if not END - SWITCH <= chunk <= 16384:
        parser.error('need NEMO_CHUNK in 257..16384')
    os.environ.pop('NEMO_TRACE', None)
    os.environ.update(NEMO_STATE_TEST='1', NEMO_MTP='1', NEMO_DSA_RADIX='1')
    tok = Tekken(args.model)
    ids = list(islice(tok.encode(args.corpus.read_text(encoding='utf-8')), END))
    if len(ids) != END:
        parser.error(f'need {END} corpus tokens, got {len(ids)}')
    report('input', ctx=args.ctx, micro=micro, chunk=chunk, tokens=len(ids),
           sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
    with closing(Engine(args.engine, args.model, args.ctx)) as engine:
        probe(engine, ids, len(tok.raw))
    if engine.proc.returncode:
        raise RuntimeError(f'engine exit {engine.proc.returncode}')
    report('pass', prefix=PREFIX, single_rows=END - PREFIX, sampled=len(DRAWS))


if __name__ == '__main__':
    main()
