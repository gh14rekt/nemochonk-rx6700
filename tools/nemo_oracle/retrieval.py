"""One cold native Nemo pass, sibling questions, cancelled continuation and full KV.

From the repo root (requires regex, as for serve.nemo):
  python3 -B tools/nemo_oracle/retrieval.py --engine ./strata-nemo \
      --model /path/model.gguf --corpus /path/english-book.txt [--ctx 8192]

Supply enough UTF-8 English prose for the context. No cycling or downloads.
One engine and one fill per invocation. Compare filled.sha256 across runs with
NEMO_MTP, NEMO_CHAIN, NEMO_BRANCH and NEMO_SPLIT_HEAD set as desired. The
hash covers all generated IDs, including reasoning, EOS and the capacity tail.
Use --state to re-prefill the actual generated tail as a batch and compare
committed target and draft digests. The extra digest reads are not timed.
Timings are synchronous native protocol round trips including IPC, not GPU time.
"""

import argparse
import hashlib
import json
import os
import sys
from contextlib import closing
from itertools import islice
from pathlib import Path
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.nemo.chat import Output, render
from serve.nemo.engine import COMMAND_TIMEOUT_S, Engine
from serve.nemo.tekken import Tekken


def report(event, **fields):
    print(json.dumps(dict(event=event, **fields)), flush=True)


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def template(tok, user):
    return render(tok, {'reasoning_effort': 'low', 'messages': [
        {'role': 'user', 'content': user}]}, 4096)


def passage(tok, source, start, size):
    # Cut before a word rather than inside a UTF-8 code point or BPE word.
    end = start + size
    check(size > 32 and end < len(source), 'invalid passage budget')
    while end > start and not tok.raw[source[end]].startswith((b' ', b'\n')):
        end -= 1
    check(end > start + size - 32, 'expected space-separated English prose')
    return source[start:end]


def document(tok, source, ctx):
    # The checkpoint is inside the open user turn, just before any question.
    intro = ('Read the following annotated book. The archive staff inserted transfer '
             'notices among the paragraphs. Use those notices to answer the question.\n\n')
    prefix = template(tok, intro)[:-1]
    towns = 'Milton Dover Bristol Lincoln Oxford York Richmond Durham Chester Salem Kent Portland'.split()
    seals = '819463 572804 931257 426019 748532 163895 294671 650328 387156 514792 862043 705381'.split()
    cursor = 0
    positions = []
    budget = ctx - 1536
    for i, (town, seal) in enumerate(zip(towns, seals)):
        target = budget * (2 * i + 1) // (2 * len(towns))
        part = passage(tok, source, cursor, target - len(prefix))
        prefix.extend(part)
        cursor += len(part)
        positions.append(len(prefix))
        prefix.extend(tok.encode(f'\n\nArchive transfer notice: The collection from {town} '
                                 f'arrived intact. The seal on its crate bore the number {seal}.\n\n'))
    # Keep the common question wording on this side of the checkpoint so
    # even a 16K boundary inside a question cannot extend sibling reuse.
    lead = list(tok.encode('\n\nQuestion about the collection from'))
    part = passage(tok, source, cursor, budget - len(prefix) - len(lead))
    prefix.extend(part)
    cursor += len(part)
    prefix.extend(lead)
    questions = []
    for i in (1, 6, 3):
        text = (f' {towns[i]}: What seal number was recorded for that collection? '
                'Reply with only the six digits, no explanation.')
        suffix = [*tok.encode(text), tok.special['[/INST]']]
        if i == 3:  # Follow-up starts a new turn without the shared question lead.
            suffix = lead + suffix
        questions.append((suffix, seals[i]))
    (a, _), (b, _), _ = questions
    check(a[0] != b[0], 'siblings must immediately diverge')
    report('document', tokens=len(prefix), notice_offsets=positions, queried_indices=[1, 6, 3])
    return prefix, questions, cursor


def prefill(engine, name, ids, reused, cancel=False):
    command = 'P ' + ' '.join(map(str, ids))
    start = perf_counter_ns()
    previous = reused
    while True:
        kind, value = engine._exchange(command)
        elapsed = (perf_counter_ns() - start) / 1e9
        if kind == 'OK':
            check(not cancel, 'continuation ended without a cancellable MORE')
            check(value == reused, f'{name}: reused {value}, expected {reused}')
            report(name, tokens=len(ids), reused=value, seconds=elapsed,
                   new_tps=round((len(ids) - value) / elapsed, 2))
            return len(ids)
        check(kind == 'MORE' and previous < value < len(ids), f'{name}: invalid progress')
        if cancel:
            check(engine._exchange('X') == ('OK', 0), 'cancellation not acknowledged')
            report(name, committed=value, pending=len(ids) - value, seconds_to_more=elapsed)
            return value
        if name == 'cold' and (value == 8192 or value % 16384 == 0):
            report('cold_progress', tokens=value, seconds=elapsed, tps=round(value / elapsed, 2))
        previous = value
        command = 'C'


def token_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode('ascii')).hexdigest()


def decode(engine, tok, name, limit, expected=None, failures=None, *, seeded=False):
    output = Output(tok, [], allow_tools=False)
    ids, text = [], []
    start = perf_counter_ns()
    for i in range(limit):
        before = engine.drafts_accepted
        token = engine.sample(0.7, 0.95, 40, 1729 + i, 0.01) if seeded else engine.sample(0, 1, 1, 0)
        ids.append(token)
        text.extend(d.get('content', '') for d in output.feed(token))
        if output.done:
            break
    elapsed = (perf_counter_ns() - start) / 1e9
    text.extend(d.get('content', '') for d in output.finish())
    answer = ''.join(text).strip()
    report(name, generated=len(ids), sha256=token_hash(ids), seconds=elapsed, tps=round(len(ids) / elapsed, 2),
           eos=ids[-1] == tok.eos, expected=expected, content=answer[:96],
           offered=engine.drafts_offered, accepted=engine.drafts_accepted,
           final_hit=engine.drafts_accepted > before)
    if expected is not None and (ids[-1] != tok.eos or answer != expected):
        failures.append(name)
    check(not output.stopped, f'{name}: unexpected tool call')
    return ids


def check_capacity(engine, prompt, tail):
    def state():
        def digest(command):
            value = engine._round_trip(command, COMMAND_TIMEOUT_S).strip()
            check(len(value) == 64 and all(c in '0123456789abcdef' for c in value), 'missing digest')
            return value

        return digest(b'D\n'), digest(b'J\n') if 'NEMO_MTP' in os.environ else None

    decoded = state()
    check(engine._round_trip(b'S 0 1 1 0\n', COMMAND_TIMEOUT_S).startswith('ERR '), 'accepted a sample past capacity')
    check(state() == decoded, 'rejected sample changed committed state')
    # Explicitly rewind first. Re-submitting the entire prefix at once would
    # reuse every row and never recompute the speculative suffix in bulk.
    prefill(engine, 'rewind_tail', prompt, len(prompt))
    prefill(engine, 'bulk_tail', prompt + tail, len(prompt))
    check(state() == decoded, 'bulk tail differs from single-row decode')
    report('capacity_state', target=decoded[0], draft=decoded[1])


def probe(engine, tok, source, prefix, questions, cursor, *, state=False):
    failures = []
    segments = []

    def generate(*args, **kwargs):
        ids = decode(engine, tok, *args, **kwargs)
        segments.append(ids)
        return ids

    base = prefill(engine, 'cold', prefix, 0)
    for name, index in [('A', 0), ('B', 1), ('replay_A', 0)]:
        suffix, expected = questions[index]
        prompt = prefix + suffix
        prefill(engine, 'branch_' + name, prompt, base)
        generated = generate(name, 160, expected, failures)
        if name == 'A':
            original = generated
        if name == 'B':
            # Restore B's scores and hidden, then sample beyond that first row
            # to exercise device-owned logits (including split-head gather).
            prefill(engine, 'restore_B', prompt, len(prompt))
            seeded = generate('seeded_B', 64, seeded=True)
            check(len(seeded) > 1, 'seeded sibling stopped before device score sampling')
            prefill(engine, 'restore_seeded_B', prompt, len(prompt))
            check(generate('repeat_seeded_B', 64, seeded=True) == seeded, 'seeded replay changed tokens')
    check(generated == original, 'rollback changed greedy tokens including reasoning')

    # Keep the actual assistant turn (including THINK and EOS). X drops pending
    # work, not the already committed rows. Require exact reuse on resubmission.
    history = prompt + generated
    suffix, expected = questions[2]
    turn = [tok.special['[INST]']] + list(tok.encode('Further pages from the book:\n\n'))
    size = engine.ctx - 256 - len(history) - len(turn) - len(suffix)
    prompt = history + turn + passage(tok, source, cursor, size) + suffix
    # Avoid a one-chunk request without changing the resumed token sequence.
    exact = len(prompt) - len(history) == int(os.getenv('NEMO_CHUNK', '1024'))
    committed = prefill(engine, 'cancel', prompt[:-1] if exact else prompt, len(history), cancel=True)
    prefill(engine, 'resume', prompt, committed)
    history = prompt + generate('follow_up', 160, expected, failures)

    # Capacity is a separate check, not a claim that filler is retrieval. End
    # on a real sampled token, never pad with EOS or count allocated slots.
    task = 'Write a detailed 600-word essay about how archives preserve historical records.'
    prompt = history + [tok.special['[INST]'], *tok.encode(task), tok.special['[/INST]']]
    prefill(engine, 'continue', prompt, len(history))
    tail = generate('capacity', engine.ctx - len(prompt))
    check(len(prompt) + len(tail) == engine.ctx, 'early stop before full context')
    digest = token_hash(segments)
    report('filled', prompt=len(prompt), output=len(tail), total=engine.ctx, failed_retrieval=failures,
           sha256=digest, capacity_sha256=token_hash(tail))
    check(not failures, f'retrieval failed: {failures}')
    if state:
        check_capacity(engine, prompt, tail)
    report('pass', sha256=digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--ctx', type=int, default=350000)
    parser.add_argument('--state', action='store_true', help='compare terminal state against bulk replay')
    args = parser.parse_args()
    if args.state:
        os.environ['NEMO_STATE_TEST'] = '1'
    if not 4096 <= args.ctx <= 350000:
        parser.error('expected 4096 <= ctx <= 350000')
    tok = Tekken(args.model)
    prose = args.corpus.read_text(encoding='utf-8')
    source = list(islice(tok.encode(prose), args.ctx))
    if len(source) < args.ctx:
        parser.error(f'need {args.ctx} corpus tokens, got {len(source)}; supply more prose or lower --ctx')
    report('input', ctx=args.ctx, corpus_sha256=hashlib.sha256(prose.encode()).hexdigest())
    prepared = document(tok, source, args.ctx)
    with closing(Engine(args.engine, args.model, args.ctx)) as engine:
        probe(engine, tok, source, *prepared, state=args.state)


if __name__ == '__main__':
    main()
