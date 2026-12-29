#!/usr/bin/env python3
"""Native test of several conversations at once. Usage: lanes_test.py REPO ENGINE MODEL OUT"""
import glob, json, os, subprocess, sys, time
repo, exe, model, out = sys.argv[1:5]
sys.path.insert(0, repo)
from serve.nemo.tekken import Tekken
from serve.nemo.chat import render
TOTAL = 200704
t0 = time.time()
def say(*a): print(f'{time.time()-t0:7.1f}', *a, flush=True)
tok = Tekken(model)
src = lambda *names: '\n\n'.join(open(os.path.join(repo, n), errors='replace').read() for n in names)
tasks = [
  ('Add type hints and short docstrings. Return the whole file.\n\n' + src('serve/nemo/engine.py'), 'low'),
  ('Explain step by step how this scheduler works, then list its risks.\n\n' + src('src/nemo/main.hip')[:52000], 'low'),
  ('Write a Python module with an LRU cache with TTL, thread safety and unit tests.', 'low'),
  ('Napisz po polsku krótki opis tego kodu dla nowego programisty.\n\n' + src('src/nemo/ram_cache.hpp', 'src/nemo/head.hpp'), 'low'),
  ('Find bugs in this file and propose a patch.\n\n' + src('serve/nemo/server.py'), 'low'),
  ('Summarise this kernel code in ten points.\n\n' + src('src/nemo/gdp.hpp'), 'low'),
]
prompts = [render(tok, {'messages': [{'role': 'user', 'content': t}], 'reasoning_effort': e}, TOTAL) for t, e in tasks]
say('prompts', [len(p) for p in prompts])
env = dict(os.environ, NEMO_DRAFT_STATS='1')
err = open(out + '.err', 'w')
p = subprocess.Popen([exe, model, str(TOTAL)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, env=env, text=True, bufsize=1)
def read():
    s = p.stdout.readline()
    if not s: say('ENGINE EXIT', p.wait()); sys.exit(3)
    return s.split()
def cmd(s, want=None):
    p.stdin.write(s + '\n'); p.stdin.flush(); r = read()
    if want and r[0] != want: say('BAD', s[:60], r); sys.exit(4)
    return r
assert read() == ['READY']; say('ready')
def fill(ids):
    r = cmd('P ' + ' '.join(map(str, ids)))
    while r[0] == 'MORE': r = cmd('C')
    assert r[0] == 'OK', r
    return int(r[1])
SEEDS = lambda k, n: [1000003*(k+1) + 17*i for i in range(n)]
MODES = {'greedy': (0, 1, 0, 0), 'sampled': (0.7, 0.95, 0, 0.005)}
fails = 0
def check(name, ok, extra=''):
    global fails
    fails += not ok
    say('ok  ' if ok else 'FAIL', name, extra)
def solo(k, n, mode):
    t, tp, tk, mp = MODES[mode]; ids = []; s = SEEDS(k, n); st = time.time()
    for i in range(n): ids.append(int(cmd(f'S {t} {tp} {tk} {s[i]} {mp}', 'T')[1]))
    d = cmd('D')[0]  # joins the last decode
    return ids, time.time() - st, d
def joint(lanes, start, n, mode):
    t, tp, tk, mp = MODES[mode]
    for k in lanes: cmd(f'A {k} {t} {tp} {tk} {mp} ' + ' '.join(map(str, SEEDS(k, start+n)[start:])), 'OK')
    got = {k: [] for k in lanes}; p.stdin.write('G\n'); p.stdin.flush(); gaps = []; last = {}
    while True:
        r = read()
        if r[0] == 'DONE': return got, gaps
        k = int(r[1]); now = time.time(); got[k].append(int(r[2]))
        if k in last: gaps.append(now-last[k])
        last[k] = now
N = int(os.getenv('N', '192')); W = 32; res = {}
ref = {}
for mode in MODES:
    for k in range(len(prompts)):
        if mode == 'sampled' and k > 3: continue
        cmd('R', 'OK'); cmd(f'L 0 0 {TOTAL}', 'OK'); st = time.time(); fill(prompts[k]); pre = time.time()-st
        ref[mode, k] = solo(k, N, mode)
        r = cmd(f'S 0 1 0 1 0'); say('C1', mode, k, f'prefill {len(prompts[k])/pre:.0f} t/s, decode {N/ref[mode,k][1]:.1f} t/s, drafts {r[2]}/{r[3]}')
for mode in MODES:
    for c in ((1, 2, 3, 4, 6) if mode == 'greedy' else (2, 4)):
        cmd('R', 'OK')
        cap = TOTAL // 6 // 128 * 128
        # clear every lane, then fill
        for k in range(6): cmd(f'L {k} {k*cap} {cap}', 'OK'); cmd('R', 'OK')
        for k in range(c): cmd(f'L {k} {k*cap} {cap}', 'OK'); fill(prompts[k])
        cmd('U'); got = {k: [] for k in range(c)}; gaps = []; st = time.time()
        for i in range(0, N, W):
            g, q = joint(range(c), i, W, mode); gaps += q
            for k in g: got[k] += g[k]
        dt = time.time() - st; u = cmd('U', 'BUSY')
        same = [got[k] == ref[mode, k][0] for k in range(c)]
        digests = []
        for k in range(c): cmd(f'L {k} {k*cap} {cap}', 'OK'); digests.append(cmd('D')[0] == ref[mode, k][2])
        gaps.sort()
        check(f'C{c} {mode} tokens', all(same), same); check(f'C{c} {mode} state', all(digests), digests)
        say(f'C{c} {mode}: aggregate {c*N/dt:.1f} t/s, per user {N/dt:.1f}, gap p50 {gaps[len(gaps)//2]*1e3:.1f} p95 {gaps[int(len(gaps)*.95)]*1e3:.1f} max {gaps[-1]*1e3:.1f} ms, busy', ' '.join(f'{float(x)/dt:.2f}' for x in u[3:]))
        res[f'C{c} {mode}'] = c*N/dt
# back to speculation on one lane, then park and restore through another region
cmd('R', 'OK'); cap = TOTAL // 6 // 128 * 128
for k in range(6): cmd(f'L {k} {k*cap} {cap}', 'OK'); cmd('R', 'OK')
for k in (0, 1): cmd(f'L {k} {k*cap} {cap}', 'OK'); fill(prompts[k])
a, _ = joint((0, 1), 0, 64, 'greedy')
for k in (1, 0):
    cmd(f'L {k} {k*cap} {cap}', 'OK'); ids = []; st = time.time()
    for i in range(N-64): ids.append(int(cmd('S 0 1 0 1 0', 'T')[1]))
    d = cmd('D')[0]
    check(f'lane {k} joint then speculative', a[k]+ids == ref['greedy', k][0] and d == ref['greedy', k][2], f'{(N-64)/(time.time()-st):.1f} t/s')
hist = prompts[1] + ref['greedy', 1][0]
r = cmd(f'L 1 {4*cap} {cap}', 'OK'); st = time.time(); used = fill(hist); check('moved lane restored from RAM', used >= len(hist)-1, f'{used}/{len(hist)} in {time.time()-st:.2f} s')
check('state after the move', cmd('D')[0] == ref['greedy', 1][2])
check('overlap refused', cmd(f'L 2 {4*cap} {cap}')[0] == 'ERR')
p.stdin.write('Q\n'); p.stdin.flush(); p.wait()
json.dump(res, open(out + '.json', 'w')); say('FAILS', fails)
