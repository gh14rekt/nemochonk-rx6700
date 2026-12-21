"""Compare native greedy and seeded decode with and without MTP (requires regex).

  python3 -B tools/nemo_oracle/speculation.py --engine ./strata-nemo \
      --model /path/model.gguf [--ctx 4096] [--tokens 128]

Two sequential processes, same arithmetic flags. Decode timings include IPC,
not model loading, prompt processing or checkpoint creation. Summary rates
remain greedy-only; seeded timings are in the individual events. The native MTP
destructor counters cover the whole process. With NEMO_CHAIN set, require
adjacent verified hit/hit and hit/miss transitions within requests. Compare
pass.sha256 across invocations to test split-head and branch settings.
--extended adds mixed sampling replay and multi-tile sibling overwrite. It
forces CDF, TOPK and PIPE_KV off for the reference and on for the MTP process.
--state compares committed target SHA-256 after prompts, cancel and decode
segments, and draft cache SHA-256 across equivalent boundaries within MTP.
Requires Linux AF_ALG sha256. Digest work is outside timings.
--malformed with --state also checks command rejection and unchanged digests.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.nemo.chat import render
from serve.nemo.tekken import Tekken


def report(event, **fields):
    print(json.dumps(dict(event=event, **fields)), flush=True)


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def prompts(tok, ctx):
    def user(text):
        return render(tok, {'reasoning_effort': 'low', 'messages': [
            {'role': 'user', 'content': text}]}, ctx)

    a = user('Write a Python function that merges sorted iterators using a heap. '
             'Include type hints, comments and three tests.')
    b = user('Explain why the sky changes colour at sunset in a story for children.')
    common = next(i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1])
    # Cross two MORE boundaries and reach sparse attention on resumption.
    notes = ''.join(f'Entry {i}: rain at dawn, clear by noon.\n' for i in range(400))
    turn = [tok.special['[INST]'], *list(tok.encode(notes))[:2050],
            *tok.encode('\nSummarize the weather in a short poem.'), tok.special['[/INST]']]
    return a[:common], a, b, turn


def compare(name, got, expected):
    for i, (actual, want) in enumerate(zip(got, expected)):
        check(actual == want, f'{name}[{i}]: got id {actual}, expected {want}')
    check(len(got) == len(expected), f'{name}: got {len(got)} ids, expected {len(expected)}')


def sample_reply(reply, previous, *, stats, first):
    fields = reply.split()
    check(len(fields) == (4 if stats else 2) and fields[0] == 'T' and all(v.isdigit() for v in fields[1:]),
          f'invalid sample: {reply}')
    if not stats:
        return int(fields[1]), previous, None
    offered, accepted = map(int, fields[2:])
    attempts, hits = offered - previous[0], accepted - previous[1]
    check(0 <= hits <= attempts <= (0 if first else 1), f'invalid draft counter step: {reply}')
    return int(fields[1]), (offered, accepted), bool(hits) if attempts else None


def exercise(proc, tok, inputs, limit, reference, *, extended=False, states=None, malformed=False):
    mode = 'off' if reference is None else 'on'
    outputs = {}
    seconds = 0.0
    transitions = [0, 0]  # hit -> miss, hit -> hit

    def exchange(line):
        proc.stdin.write(line + '\n')
        proc.stdin.flush()
        reply = proc.stdout.readline().strip()
        check(reply and not reply.startswith('ERR'), f'{mode} {line[0]}: {reply or "EOF"}')
        return reply

    draft_states = {}
    equivalent = {
        'checkpoint': 'first', 'restore_a': 'branch_a', 'replay': 'tail',
        'cancel_cursor': 'cancel', 'rewind_single': 'cancel',
        'restore_follow': 'resume', 'repeat': 'continuation',
        'seeded_follow': 'resume', 'repeat_seeded_follow': 'resume', 'repeat_seeded': 'seeded',
        'mixed_follow': 'resume', 'exact_mixed_follow': 'resume',
        'cold_shared': 'shared', 'cold_a': 'branch_a', 'reset': 'tail',
        'uninterrupted': 'resume', 'direct': 'continuation',
        'repeat_mixed_follow': 'resume', 'repeat_mixed': 'mixed',
    }

    def state(name):
        if states is None:
            return
        digest = exchange('D')
        check(re.fullmatch('[0-9a-f]{64}', digest), f'{name}: invalid state digest')
        if reference is None:
            # Catch shared replay bugs too, even if both engines agree.
            if name in equivalent:
                check(states[equivalent[name]] == digest, f'{name}: target replay state mismatch')
            states[name] = digest
        else:
            check(states.get(name) == digest, f'{name}: committed target state mismatch')
            draft = exchange('J')
            check(re.fullmatch('[0-9a-f]{64}', draft), f'{name}: invalid draft cache digest')
            if name in equivalent:
                prior = equivalent[name]
                check(draft_states[prior] == draft, f'{name} vs {prior}: draft cache mismatch')
            draft_states[name] = draft

    def reject_invalid():
        # Probe both a ready prompt and a live, unverified proposal. Compare
        # committed state only; the next valid command must still work.
        commands = ('D', 'J') if reference is not None else ('D',)
        before = [exchange(cmd) for cmd in commands]
        for bad in ('S 0 1 1 42.5', 'S 0 1 1 -1', 'S 0 1 1 18446744073709551616',
                    'S 0+1 1 42', 'S 0 1 1 42 0 extra', 'P 1+2', 'P 1 2x'):
            proc.stdin.write(bad + '\n')
            proc.stdin.flush()
            check(proc.stdout.readline().strip() == 'ERR invalid command or context', f'accepted {bad}')
            check([exchange(cmd) for cmd in commands] == before, f'state changed after {bad}')

    def prompt(name, ids, reused, cancel=False):
        reply = exchange('P ' + ' '.join(map(str, ids)))
        cursor = reused
        while reply.startswith('MORE '):
            pos = int(reply[5:])
            check(cursor < pos < len(ids), f'{name}: invalid progress {reply}')
            if cancel:
                check(exchange('X') == 'OK 0', 'cancel failed')
                state(name)
                report(name, mtp=mode, committed=pos, pending=len(ids)-pos)
                return pos
            cursor = pos
            reply = exchange('C')
        check(not cancel and reply == f'OK {reused}', f'{name}: {reply}, expected reuse {reused}')
        state(name)
        report(name, mtp=mode, prompt=len(ids), reused=reused)

    def decode(name, count, *, seeded=False, mixed=False):
        nonlocal seconds
        ids = []
        counters, last = (0, 0), None  # Each decode follows a new P.
        start = perf_counter()
        for i in range(count):
            # First full draw uses checkpoint scores. The next one must use
            # a fresh target projection, not the intervening draft's scores.
            if mixed and i % 2 == 0:
                command = f'S 0.7 1 0 {1729+i} 0'
            elif seeded or (mixed and i % 4 == 3):
                command = f'S 0.7 0.95 40 {1729+i} 0.01'
            else:
                command = 'S 0 1 1 0'
            reply = exchange(command)
            token, counters, hit = sample_reply(reply, counters, stats=reference is not None, first=i == 0)
            if last and hit is not None:
                transitions[int(hit)] += 1
            last = hit
            check(0 <= token < len(tok.raw), f'{name}: invalid token {token}')
            ids.append(token)
            if token == tok.eos:
                break
        elapsed = perf_counter() - start
        state(name)
        if mixed:
            check(len(ids) >= 5, f'{name}: EOS before full/greedy/full/filtered/full coverage')
        if not seeded and not mixed:
            seconds += elapsed
        outputs[name] = ids
        report(name, mtp=mode, generated=len(ids), seconds=elapsed,
               tps=round(len(ids)/elapsed, 2), eos=ids[-1] == tok.eos,
               sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
        if reference is not None:
            compare(name, ids, reference[name])
        return ids

    prefix, a, b, turn = inputs
    prompt('shared', prefix, 0)
    prompt('branch_a', a, len(prefix))
    if malformed:
        reject_invalid()
    # Interrupt the very first proposal before it can be verified. An exact
    # P must roll back provisional stages even though every visible id matches.
    first = decode('first', 1)
    if malformed:
        reject_invalid()
    check(first != [tok.eos], 'need a nonempty completion')
    prompt('checkpoint', a + first, len(a)+1)
    original = first + decode('tail', limit-1)
    prompt('branch_b', b, len(prefix))
    decode('sibling', limit)
    prompt('restore_a', a, len(prefix))
    replay = decode('replay', limit)
    compare('split vs uninterrupted', replay, original)

    history = a + replay
    follow = history + ([] if replay[-1] == tok.eos else [tok.eos]) + turn
    # Exact chunks have no MORE. Omit the final marker only from the
    # cancelled request so that the resumed workload is chunk-independent.
    exact = len(follow) - len(history) == int(os.getenv('NEMO_CHUNK', '1024'))
    committed = prompt('cancel', follow[:-1] if exact else follow, len(history), cancel=True)
    # Checkpoint the exact X cursor, overwrite the first pending row, then
    # rewind to it. The original suffix must match an uninterrupted run.
    prompt('cancel_cursor', follow[:committed], committed)
    other = tok.eos if follow[committed] != tok.eos else tok.special['[INST]']
    prompt('diverge', follow[:committed] + [other], committed)
    if extended:
        prompt('rewind_single', follow[:committed], committed)
        # One forward() with two complete microtiles and a one-row tail.
        # The sibling may run past the end of the pending suffix.
        rows = 2 * int(os.getenv('NEMO_MICRO', '128')) + 1
        prompt('diverge_tiles', follow[:committed] + [other] * rows, committed)
    prompt('resume', follow, committed)
    continuation = decode('continuation', limit)
    # Restore the prompt-end checkpoint directly, including scores and hidden.
    prompt('restore_follow', follow, len(follow))
    compare('continuation replay', decode('repeat', limit), continuation)
    prompt('seeded_follow', follow, len(follow))
    sampled = decode('seeded', limit, seeded=True)
    prompt('repeat_seeded_follow', follow, len(follow))
    compare('seeded replay', decode('repeat_seeded', limit, seeded=True), sampled)
    if extended:
        prompt('mixed_follow', follow, len(follow))
        prompt('exact_mixed_follow', follow, len(follow))
        mixed = decode('mixed', limit, mixed=True)
    check(exchange('R') == 'OK', 'reset failed')
    prompt('cold_shared', prefix, 0)
    prompt('cold_a', a, len(prefix))
    compare('reset replay', decode('reset', limit), original)
    prompt('uninterrupted', follow, len(history))
    compare('cancel vs uninterrupted', decode('direct', limit), continuation)
    if extended:
        prompt('repeat_mixed_follow', follow, len(follow))
        compare('mixed replay', decode('repeat_mixed', limit, mixed=True), mixed)
    if reference is not None:
        report('transitions', hit_miss=transitions[0], hit_hit=transitions[1])
        if 'NEMO_CHAIN' in os.environ:
            check(all(transitions), 'need consecutive hit/miss and hit/hit; increase --tokens')
    return outputs, seconds


def run(args, tok, inputs, reference=None, *, states=None):
    env = os.environ.copy()
    for key in ('STRATA_API_KEY', 'NEMO_TRACE', 'NEMO_MTP', 'NEMO_STATE_TEST'):
        env.pop(key, None)  # Presence alone enables tracing/MTP, even with value 0.
    if states is not None:
        env['NEMO_STATE_TEST'] = '1'
    if reference is not None:
        env['NEMO_MTP'] = '1'
        env['NEMO_DRAFT_STATS'] = '1'
    if args.extended:
        for key in ('NEMO_CDF', 'NEMO_TOPK', 'NEMO_PIPE_KV'):
            if reference is None:
                env.pop(key, None)
            else:
                env[key] = '1'
    cmd = [args.engine, args.model, str(args.ctx)]
    # serve.nemo.Engine discards stderr; capture the destructor counters without
    # blocking on a full pipe, and require a clean shutdown before the next run.
    with tempfile.TemporaryFile() as log, subprocess.Popen(
            cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=log, text=True, encoding='ascii') as proc:
        try:
            check(proc.stdout.readline() == 'READY\n', 'engine not ready')
            outputs, elapsed = exercise(proc, tok, inputs, args.tokens, reference,
                                        extended=args.extended, states=states, malformed=args.malformed)
            proc.communicate('Q\n', timeout=60)
            check(proc.returncode == 0, f'engine exit {proc.returncode}')
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            log.seek(0)
            stderr = log.read().decode(errors='replace')
            if proc.returncode:
                print(stderr[-2000:], file=sys.stderr)
    counters = re.findall(r'^mtp_verified=(\d+) accepted=(\d+)$', stderr, re.M)
    check(len(counters) == int(reference is not None), 'unexpected or missing MTP counters')
    if counters:
        verified, accepted = map(int, counters[0])
        total = sum(map(len, outputs.values()))
        check(0 < accepted < verified <= total, f'need hits and rejections: {counters}')
        report('yield', verified=verified, accepted=accepted, rejected=verified-accepted,
               acceptance=accepted/verified, accepted_per_token=accepted/total)
    return outputs, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--ctx', type=int, default=4096)
    parser.add_argument('--tokens', type=int, default=128)
    parser.add_argument('--extended', action='store_true', help='check mixed CDF replay and PIPE_KV overwrite')
    parser.add_argument('--state', action='store_true', help='compare target state and MTP cache digests')
    parser.add_argument('--malformed', action='store_true', help='test invalid commands (requires --state)')
    args = parser.parse_args()
    if args.malformed and not args.state:
        parser.error('--malformed requires --state')
    if args.tokens < 2 or not 2048 < args.ctx <= 350000:
        parser.error('need tokens >= 2 and 2048 < ctx <= 350000')
    tok = Tekken(args.model)
    inputs = prompts(tok, args.ctx)
    if len(inputs[1]) + 2*args.tokens + 1 + len(inputs[3]) > args.ctx:
        parser.error('increase --ctx or reduce --tokens for the follow-up')
    if args.extended:
        micro = int(os.getenv('NEMO_MICRO', '128'))
        if args.tokens < 5 or 'NEMO_RAW_Q8' in os.environ or not (2 <= micro <= 128 or micro == 256):
            parser.error('--extended needs >=5 tokens, plane Q8 and NEMO_MICRO in 2..128 or 256')
        if int(os.getenv('NEMO_CHUNK', '1024')) <= 2 * micro:
            parser.error('--extended needs NEMO_CHUNK > 2 * NEMO_MICRO')
        if len(inputs[1]) + args.tokens + 1 + len(inputs[3]) + 2 * micro > args.ctx:
            parser.error('increase --ctx for the multi-tile sibling')
    report('input', **{k: v for k, v in vars(args).items() if k not in ('extended', 'state', 'malformed') or v})
    states = {} if args.state else None
    reference, off = run(args, tok, inputs, states=states)
    _, on = run(args, tok, inputs, reference, states=states)
    if states is not None:
        report('state', identical_boundaries=len(states))
    total = sum(map(len, reference.values()))
    greedy = sum(len(ids) for name, ids in reference.items() if not name.endswith(('seeded', 'mixed')))
    digest = hashlib.sha256(json.dumps(reference, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    report('pass', sha256=digest, identical_ids=total, greedy_ids=greedy,
           off_tps=greedy/off, on_tps=greedy/on, speedup=off/on)


if __name__ == '__main__':
    main()
