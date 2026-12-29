#!/usr/bin/env python3
"""Several users of one HTTP server: same answers as alone, speed, pauses, cancellation.

lanes_http.py URL REPO PART, with PART one of solo, joint, join, soak:SECONDS.
"solo" writes the reference answers next to this script; the others compare with it.
"""
import json, os, random, sys, threading, time, urllib.request
url, repo, part = sys.argv[1:4]
here = os.path.dirname(os.path.abspath(__file__)); store = os.path.join(here, 'lanes_http.ref.json')
def src(name, a=0, b=None): return open(os.path.join(repo, name), errors='replace').read()[a:b]
TASKS = [
    'Add type hints and short docstrings. Return the whole file.\n\n' + src('serve/nemo/engine.py'),
    'Explain step by step how this code works, then list its risks.\n\n' + src('src/nemo/main.hip', 0, 40000),
    'Write a Python module with an LRU cache with TTL, thread safety and unit tests.',
    'Napisz po polsku krótki opis tego kodu dla nowego programisty.\n\n' + src('src/nemo/ram_cache.hpp'),
    'Find bugs in this file and propose a patch.\n\n' + src('serve/nemo/server.py'),
    'Summarise this kernel code in ten points.\n\n' + src('src/nemo/gdp.hpp'),
]
LONG = 'Summarise in five points.\n\n' + src('src/nemo/main.hip') + src('src/nemo/dsa.hpp') + src('src/nemo/moe.hpp')

def ask(messages, limit, seed=None, temp=0, stop_after=None):
    body = dict(messages=messages, max_tokens=limit, temperature=temp, stream=True, reasoning_effort='low',
                stream_options={'include_usage': True})
    if temp: body.update(seed=seed, top_p=0.95, min_p=0.005)
    req = urllib.request.Request(url + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    r = dict(text='', think='', gaps=[], start=time.time(), ttft=None, end=None, usage=None, timings=None, finish=None)
    last = None; n = 0
    with urllib.request.urlopen(req, timeout=600) as f:
        for line in f:
            if not line.startswith(b'data:'): continue
            raw = line[5:].strip()
            if raw == b'[DONE]': break
            e = json.loads(raw)
            if 'error' in e: raise RuntimeError(e['error'])
            if e.get('usage'): r['usage'], r['timings'] = e['usage'], e['timings']
            for c in e['choices']:
                d = c['delta']; r['finish'] = c.get('finish_reason') or r['finish']
                if d.get('content') or d.get('reasoning_content'):
                    now = time.time()
                    if last: r['gaps'].append(now - last)
                    else: r['ttft'] = now - r['start']
                    last = now; n += 1
                    r['text'] += d.get('content') or ''; r['think'] += d.get('reasoning_content') or ''
                    if stop_after and n >= stop_after: return r
    r['end'] = time.time(); return r
def user(t): return [{'role': 'user', 'content': t}]
def key(r): return [r['think'], r['text'], r['finish'], r['usage']['completion_tokens']]
def together(jobs):
    out = [None] * len(jobs)
    def go(i):
        try: out[i] = jobs[i]()
        except Exception as e: out[i] = e
    ts = [threading.Thread(target=go, args=(i,)) for i in range(len(jobs))]
    for t in ts: t.start()
    for t in ts: t.join()
    for o in out:
        if isinstance(o, Exception): raise o
    return out
def pct(g, q): return sorted(g)[min(len(g)-1, int(len(g)*q))]*1e3 if g else 0
fails = 0
def check(name, ok, extra=''):
    global fails; fails += not ok; print('ok  ' if ok else 'FAIL', name, extra, flush=True)
N = int(os.getenv('N', '400'))
VAR = [(0, None), (0.7, 11)]
if part == 'solo':
    ref = {}
    for i, t in enumerate(TASKS):
        for temp, seed in VAR:
            r = ask(user(t), N, seed, temp); ref[f'{i}/{temp}'] = key(r); m = r['timings']
            print(i, temp, 'prompt', r['usage']['prompt_tokens'], f"pp {m['prompt_per_second'] or 0:.0f} td {m['predicted_per_second']:.1f} ttft {r['ttft']:.2f} n {m['predicted_n']} mtp {m['draft_n_accepted']}/{m['draft_n']} gap max {max(r['gaps'])*1e3:.0f} ms", flush=True)
    json.dump(ref, open(store, 'w'))
elif part == 'joint':
    ref = json.load(open(store))
    for temp, seed in VAR:
        for c in (2, 3, 4, 6):
            st = time.time(); rs = together([lambda i=i: ask(user(TASKS[i]), N, seed, temp) for i in range(c)]); dt = time.time()-st
            check(f'C{c} temp {temp}', all(key(r) == ref[f'{i}/{temp}'] for i, r in enumerate(rs)))
            n = sum(r['usage']['completion_tokens'] for r in rs); g = sum((r['gaps'] for r in rs), [])
            per = [r['usage']['completion_tokens']/(r['end']-r['start']-r['ttft']) for r in rs]
            print(f"     {n} tokens in {dt:.1f} s = {n/dt:.0f} t/s with prompts; per user {min(per):.0f}-{max(per):.0f}; ttft {min(r['ttft'] for r in rs):.1f}-{max(r['ttft'] for r in rs):.1f} s; gap p50 {pct(g,.5):.0f} p95 {pct(g,.95):.0f} max {pct(g,1):.0f} ms", flush=True)
elif part == 'join':
    ref = json.load(open(store))
    solo = ask(user(LONG), 60); print('long prompt alone', solo['usage']['prompt_tokens'], f"ttft {solo['ttft']:.1f} s", flush=True)
    late = LONG.replace('five', 'seven')
    def later(): time.sleep(6); return ask(user('x ' + late), 60)
    rs = together([lambda i=i: ask(user(TASKS[i]), 400) for i in (0, 2, 5)] + [later])
    check('three writers beside a long prompt', all(key(r) == ref[f'{i}/0'] for i, r in zip((0, 2, 5), rs)) if N == 400 else True)
    g = sum((r['gaps'] for r in rs[:3]), [])
    print(f"     long prompt ttft {rs[3]['ttft']:.1f} s; writers gap p95 {pct(g,.95):.0f} p99 {pct(g,.99):.0f} max {pct(g,1):.0f} ms", flush=True)
else:
    end = time.time() + float(part.split(':')[1]); counts = dict(turns=0, cancels=0, tokens=0); lock = threading.Lock(); seen = {}; bad = []
    def person(k):
        r = random.Random(k); i = 0
        while time.time() < end:
            # Conversations repeat between users and rounds; equal requests must give equal answers.
            t = r.randrange(len(TASKS)); hist = user(TASKS[t] + f'\nVariant {r.randrange(2)}.'); i += 1
            for turn in range(r.randrange(1, 4)):
                if time.time() > end: break
                limit = (60, 150, 300)[(t + turn) % 3]
                if r.random() < .15:
                    ask(hist, limit, stop_after=r.randrange(1, 40))
                    with lock: counts['cancels'] += 1
                a = ask(hist, limit); h = json.dumps([hist, limit])
                with lock:
                    counts['turns'] += 1; counts['tokens'] += a['usage']['completion_tokens']
                    if seen.setdefault(h, key(a)) != key(a): bad.append((k, i, turn)); print('DIFF', k, i, turn, 'cached', a['usage']['prompt_tokens_details'], flush=True)
                hist = hist + [{'role': 'assistant', 'content': a['text'] or '...'}, {'role': 'user', 'content': f'Continue, part {turn}. ' + 'Keep it short. ' * (turn * 40)}]
                if max(a['gaps'] or [0]) > 3: print('long gap', round(max(a['gaps']), 2), flush=True)
    st = time.time(); together([lambda k=k: person(k) for k in range(int(os.getenv('USERS', '6')))]); dt = time.time()-st
    check('soak', not bad, f"{counts} distinct {len(seen)} {counts['tokens']/dt:.0f} t/s")
print('FAILS', fails)
