"""CPU only: the lane scheduler against a strict fake of the native protocol."""

import random
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from serve.nemo.engine import Cancelled
from serve.nemo.lanes import LaneEngine, shared

ROWS = 65536
EOS = 2

# Tokens depend on the whole history of the lane and on the seed, so that a
# mixed-up conversation, a lost token or a repeated seed changes the answer.
RULES = '''
import hashlib
def draw(history, seed):
    n = int.from_bytes(hashlib.sha256(repr((len(history), history[-64:], history[:64], sum(history), seed)).encode()).digest()[:4], 'big')
    return 2 if n % 997 == 0 else 10 + n % 5000
'''
FAKE = '#!' + sys.executable + '\n' + RULES + '''
import signal, sys, time
signal.signal(signal.SIGUSR1, lambda *a: None)
rows = int(sys.argv[2]); lanes = [dict(base=0, cap=rows if not i else 0, t=[], ready=False, pending=[], reused=0) for i in range(4)]
cur = 0; step = 16384; ram = []; jobs = []
def out(*a): print(*a, flush=True)
def park(l):
    if l['t']: ram.append(list(l['t'])); del ram[:-8]
    l['t'] = []; l['ready'] = False; l['pending'] = []
def bad(why): out('ERR', why); print(why, file=sys.stderr); sys.exit(1)
def advance(l):
    n = min(step, len(l['pending']) - len(l['t']))
    l['t'] = l['pending'][:len(l['t']) + n]
    if len(l['t']) < len(l['pending']): return out('MORE', len(l['t']))
    l['pending'] = []; l['ready'] = True; out('OK', l['reused'])
out('READY')
for line in sys.stdin:
    c, *a = line.split(); l = lanes[cur]
    if c == 'Q': break
    if c == 'L':
        k, base, cap = map(int, a)
        if base + cap > rows or cap < 1: bad('region')
        for j, o in enumerate(lanes):
            if j != k and o['t'] and base < o['base'] + o['cap'] and o['base'] < base + cap: bad('overlap')
        cur = k; l = lanes[k]
        if l['base'] != base or len(l['t']) >= cap: park(l); l['base'] = base
        l['cap'] = cap; out('OK', len(l['t']))
    elif c == 'F': cur = int(a[0]); park(lanes[cur]); out('OK 0')
    elif c == 'H': step = int(a[0]); out('OK', step)
    elif c == 'P':
        ids = list(map(int, a))
        if len(ids) >= l['cap']: bad('long')
        best = 0
        for t in ram + [l['t']]:
            if len(t) <= len(ids) and ids[:len(t)] == t: best = max(best, len(t))
        l['t'] = ids[:best]; l['reused'] = best; l['pending'] = ids; l['ready'] = False; advance(l)
    elif c == 'C' and l['pending']: advance(l)
    elif c == 'X': l['pending'] = []; l['ready'] = False; out('OK 0')
    elif c == 'M' and l['ready']: out('RAM', 1 if l['reused'] else 0, 0, l['reused'], len(l['t']) - l['reused'], 0, 0, 0, 0, 0, 0, 0)
    elif c == 'S' and l['ready'] and len(l['t']) < l['cap']:
        t = draw(l['t'], int(a[3])); l['t'].append(t); out('T', t, 0, 0)
    elif c == 'A':
        k = int(a[0]); o = lanes[k]; seeds = list(map(int, a[5:]))
        if not o['ready'] or not seeds or len(seeds) > 128 or len(o['t']) + len(seeds) + 1 > o['cap'] or any(j[0] == k for j in jobs): bad('job')
        jobs.append((k, seeds)); out('OK', len(jobs))
    elif c == 'G' and jobs:
        stops = set(map(int, a)); live = list(jobs)
        for i in range(128):
            for j in list(live):
                o = lanes[j[0]]
                if i >= len(j[1]): live.remove(j); continue
                t = draw(o['t'], j[1][i]); o['t'].append(t); out('t', j[0], t)
                if t in stops: live.remove(j)
        out('DONE', len(jobs)); jobs = []
    else: bad('command ' + c)
'''
exec(RULES)


class LaneTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        fake = Path(folder.name) / 'engine.py'
        fake.write_text(FAKE)
        fake.chmod(0o700)
        self.engine = LaneEngine(str(fake), 'none', ROWS, 4, [EOS])
        self.addCleanup(self.engine.close)

    def answer(self, ids, limit, seed, check=lambda: None, pause=0.0):
        rng, got = random.Random(seed), []
        with self.engine.session(check, ids, limit) as client:
            client.prefill(ids, check, lambda position: None)
            for token in client.stream(1, 1, 0, 0, rng, check):
                got.append(token)
                if token == EOS or len(got) == limit:
                    return got
                if pause:
                    time.sleep(pause)

    def expected(self, ids, limit, seed):
        rng, history = random.Random(seed), list(ids)
        while len(history) < len(ids) + limit:
            history.append(draw(history, rng.getrandbits(63)))
            if history[-1] == EOS:
                break
        return history[len(ids):]

    def test_shared(self):
        self.assertEqual(shared([1, 2, 3, 4], [1, 2, 3, 9, 9]), 3)
        self.assertEqual(shared([], [1]), 0)
        self.assertEqual(shared([1, 2], [1, 2]), 2)

    def test_alone(self):
        ids = [7] * 40000
        self.assertEqual(self.answer(ids, 300, 1), self.expected(ids, 300, 1))

    def test_whole_context(self):
        ids = [7] * (ROWS - 60)
        self.assertEqual(self.answer(ids, 60, 5), self.expected(ids, 60, 5))

    def test_many_conversations(self):
        failures, lock = [], threading.Lock()

        def user(k):
            r, history = random.Random(k), [100 + k] * random.Random(k).choice((30, 900, 9000, 21000))
            for turn in range(4):
                ids = history + [50 + turn] * r.randrange(1, 400)
                limit, seed = r.choice((5, 40, 700)), r.randrange(1 << 30)
                if r.random() < 0.25:  # goes away in the middle of the prompt or the answer
                    calls = [r.randrange(1, 30)]

                    def check():
                        calls[0] -= 1
                        if calls[0] <= 0:
                            raise Cancelled()
                    try:
                        with self.engine.session(check, ids, limit) as client:
                            client.prefill(ids, check, lambda position: None)
                            for _ in client.stream(1, 1, 0, 0, random.Random(seed), check):
                                check()
                    except Cancelled:
                        continue
                got = self.answer(ids, limit, seed, pause=r.choice((0, 0, 0.001)))
                if got != self.expected(ids, limit, seed):
                    with lock:
                        failures.append((k, turn))
                history = ids + got
        users = [threading.Thread(target=user, args=(k,)) for k in range(9)]
        for u in users:
            u.start()
        for u in users:
            u.join(120)
        self.assertFalse(any(u.is_alive() for u in users))
        self.assertEqual(failures, [])
        self.assertFalse(self.engine.failed)
        self.assertTrue(self.engine.drain(2))

    def test_growth_past_a_neighbour(self):
        # Two answers of 24,000 tokens cannot keep their first regions.
        results = {}

        def user(k):
            ids = [k] * 12000
            results[k] = self.answer(ids, 9500, k) == self.expected(ids, 9500, k)
        users = [threading.Thread(target=user, args=(k,)) for k in (3, 4, 5)]
        for u in users:
            u.start()
        for u in users:
            u.join(120)
        self.assertEqual(results, {3: True, 4: True, 5: True})

    def test_long_prompt_between_neighbours(self):
        # The second writer sits in the middle. The long prompt fits only after it moves.
        # Both writers have at least 4,000 tokens to go, so waiting for one of them takes too long.
        results, started = {}, threading.Barrier(3)
        pair = [k for k in range(10, 400) if len(self.expected([k] * 600, 4000, k)) == 4000][:2]
        long = ROWS * 6 // 10

        def writer(k):
            ids, rng, got = [k] * 600, random.Random(k), []
            with self.engine.session(lambda: None, ids, 100000) as client:
                client.prefill(ids, lambda: None, lambda position: None)
                for token in client.stream(1, 1, 0, 0, rng, lambda: None):
                    got.append(token)
                    if len(got) == 1:
                        started.wait(20)
                    if done.is_set() or token == EOS:
                        break
                    time.sleep(0.001)
            results[k] = got == self.expected(ids, len(got), k)
        done = threading.Event()
        users = [threading.Thread(target=writer, args=(k,)) for k in pair]
        for u in users:
            u.start()
        started.wait(20)
        ids, deadline = [9] * long, time.monotonic() + 3

        def check():
            if time.monotonic() > deadline:
                raise Cancelled()
        try:
            results[9] = self.answer(ids, 20, 9, check) == self.expected(ids, 20, 9)
        finally:
            done.set()
            for u in users:
                u.join(20)
        self.assertEqual(results, {pair[0]: True, pair[1]: True, 9: True})


if __name__ == '__main__':
    unittest.main()
