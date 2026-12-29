#!/usr/bin/env python3
"""Does the way a prompt is read change the answer? lanes_split.py REPO ENGINE MODEL
With NEMO_LANES the steps are shortened and mixed with another lane; without it only
the comparison of a cold prompt with an extended one runs (engines without lanes)."""
import os, subprocess, sys, time
repo, exe, model = sys.argv[1:4]
sys.path.insert(0, repo)
from serve.nemo.tekken import Tekken
from serve.nemo.chat import render
TOTAL = 200704; lanes = int(os.getenv('NEMO_LANES', '1')) > 1
tok = Tekken(model); text = open(os.path.join(repo, 'src/nemo/main.hip'), errors='replace').read()
P = [render(tok, {'messages': [{'role': 'user', 'content': 'Explain this code.\n\n' + text[a:a+n]}], 'reasoning_effort': 'low'}, TOTAL)
     for a, n in ((0, 5000), (9000, 11000), (3000, 26000), (0, 70000))]
print('sizes', [len(p) for p in P], flush=True)
p = subprocess.Popen([exe, model, str(TOTAL)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
                     env=dict(os.environ, NEMO_STATE_TEST='1'))
def cmd(s):
    p.stdin.write(s + '\n'); p.stdin.flush(); return p.stdout.readline().split()
assert p.stdout.readline() == 'READY\n'
fails = 0
def fill(ids, between=lambda: None):
    r = cmd('P ' + ' '.join(map(str, ids))); n = 1
    while r[0] == 'MORE': between(); r = cmd('C'); n += 1
    assert r[0] == 'OK', r
    return int(r[1]), n
def gen(n): return [int(cmd('S 0 1 0 1 0')[1]) for _ in range(n)]
def report(name, ok, extra='', must=True):
    global fails; fails += must and not ok; print('same' if ok else 'DIFFERENT', name, extra, flush=True)
ref = []
for ids in P:
    cmd('R'); fill(ids); d = cmd('D'); ref.append((d, gen(64)))
for i, ids in enumerate(P):
    cmd('R'); cut = len(ids) * 2 // 3; fill(ids[:cut]); r = fill(ids); d = cmd('D'); g = gen(64)
    report(f'extended prompt {len(ids)} from {cut}', d == ref[i][0], f'reused {r[0]} tokens equal {g == ref[i][1]}', must=False)
if lanes:
    for h in (128, 1024, 4096):
        for i, ids in enumerate(P):
            for k in (0, 1): cmd(f'L {k} {k*65536} 65536'); cmd('R')
            cmd('L 0 0 65536'); cmd('H 16384'); fill(P[0]); g0 = []
            def between():
                cmd('A 0 0 1 0 0 1 2 3 4')
                p.stdin.write('G\n'); p.stdin.flush()
                while (r := p.stdout.readline().split())[0] != 'DONE': g0.append(int(r[2]))
                assert cmd('L 1 65536 65536')[0] == 'OK'
            cmd('L 1 65536 65536'); cmd(f'H {h}'); st = time.time(); _, n = fill(ids, between); dt = time.time() - st; d = cmd('D')
            report(f'prompt {len(ids)} in {n} steps of {h} beside a writer', d == ref[i][0], f'{dt:.2f} s, tokens equal {gen(64) == ref[i][1]}, writer equal {g0[:64] == ref[0][1][:len(g0)]}')
p.stdin.write('Q\n'); p.stdin.flush(); p.wait(); print('FAILS', fails)
