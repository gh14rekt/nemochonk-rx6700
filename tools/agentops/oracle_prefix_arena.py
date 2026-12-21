"""Supervisor only. Derive ownership from immutable page tables, not refcounts."""
from collections import Counter


def _validate(req):
    def require(ok):
        if not ok:
            raise ValueError('invalid arena trace')

    def natural(x):
        return type(x) is int and x >= 0

    require(type(req) is dict)
    for key in ('pages', 'width'):
        require(natural(req.get(key)) and req[key])
    require(type(req.get('events')) is list)
    for e in req['events']:
        require(type(e) is dict)
        op = e.get('op')
        require(op in ['open', 'fork', 'append', 'park', 'resume', 'drop', 'snapshot'])
        if op == 'snapshot':
            continue
        for key in (('id', 'src') if op == 'fork' else ('id',)):
            require(type(e.get(key)) is str and e[key])
        if op == 'append':
            require(type(e.get('tokens')) is list and e['tokens'] and all(map(natural, e['tokens'])))
        if op == 'fork':
            require(natural(e.get('n')))


def _counts(tables):
    return Counter(slot for _, path in tables.values() for slot in path)


def _extend(cap, width, tables, cache, storage, key, tokens):
    # Speculate with immutable chunks. Unreachable slot contents are don't-care.
    tables, cache, storage = tables.copy(), cache.copy(), storage.copy()
    removed = []
    size, path = tables[key]
    end = size + len(tokens)
    while size < end:
        used = size % width
        refs = _counts(tables)
        if used and refs[path[-1]] == 1:
            slot = path[-1]
        elif len(refs) < cap:
            slot = next(i for i in range(cap) if i not in refs)
        elif cache:
            def savings(owner):
                remaining = tables.copy()
                del remaining[owner]
                return len(refs) - len(_counts(remaining))

            victim = max(cache, key=savings)  # stable: first parked wins ties
            removed.append(victim)
            cache.remove(victim)
            del tables[victim]
            continue
        else:
            return None
        prefix = storage[path[-1]][:used] if used else ()
        chunk = tuple(tokens[:width - used])
        tokens = tokens[len(chunk):]
        storage[slot] = prefix + chunk
        path = (path[:-1] if used else path) + (slot,)
        size += len(chunk)
        tables[key] = size, path
    return tables, cache, storage, removed


def expected(request):
    _validate(request)
    cap, width = request['pages'], request['width']
    tables, cache, storage, log = {}, [], {}, []

    def snapshot():
        refs = _counts(tables)
        seq = {key: [length, list(path), key in cache] for key, (length, path) in tables.items()}
        return dict(seq=seq, blocks=[[i, refs[i], list(storage[i])] for i in sorted(refs)])

    for e in request['events']:
        op, k = e['op'], e.get('id')
        result = 'ok'
        if op == 'snapshot':
            result = snapshot()
        elif op in ('open', 'fork') and k in tables:
            result = 'duplicate'
        elif op == 'open':
            tables[k] = (0, ())
        elif op == 'fork':
            parent = tables.get(e['src'])
            n = e['n']
            if parent is None:
                result = 'unknown'
            elif n > parent[0]:
                result = 'range'
            else:
                tables[k] = n, parent[1][:len(range(0, n, width))]
        elif k not in tables:
            result = 'unknown'
        elif op == 'drop':
            del tables[k]
            if k in cache:
                cache.remove(k)
        elif op == 'resume':
            if k in cache:
                cache.remove(k)
            else:
                result = 'active'
        elif k in cache:
            result = 'parked'
        elif op == 'park':
            cache.append(k)
        else:
            plan = _extend(cap, width, tables, cache, storage, k, e['tokens'])
            if plan is None:
                result = 'oom'
            else:
                tables, cache, storage, result = plan
        log.append(result)
    return dict(events=log, state=snapshot())


def _trace(pages, width, *steps):
    events = []
    for step in steps:
        if isinstance(step, str):
            op, *ids = step.split()
            event = dict(op=op)
            if ids:
                event['id'] = ids[0]
        elif len(step) == 3:
            dest, src, n = step
            event = dict(op='fork', id=dest, src=src, n=n)
        else:
            dest, tokens = step
            event = dict(op='append', id=dest, tokens=list(tokens))
        events.append(event)
    return dict(pages=pages, width=width, events=events)


def cases(rng):
    snap = 'snapshot'
    traces = [
        _trace(1, 1),
        _trace(2, 2, 'open x', 'open x', 'resume x', 'park x', 'park x', ('x', [1]),
               'open x', ('x', 'missing', 4), ('y', 'missing', 0), ('y', 'x', 1),
               ('y', 'x', 0), 'resume x', 'drop x', 'drop x', 'open x', 'park z',
               'resume z', ('z', [0]), snap, 'drop y'),
        # Truncate a grandchild after both longer views disappear.
        _trace(4, 4, 'open a', ('a', range(8)), ('b', 'a', 7), ('c', 'b', 5),
               ('d', 'c', 6), 'drop a', 'drop b', snap, ('c', [0]), snap,
               ('d', 'c', 4), ('d', [9]), 'drop c', ('d', range(6))),
        # Eviction both frees a lower slot and cancels COW: keep the old slot.
        _trace(3, 3, 'open z', ('z', [9]), 'open a', ('a', [2, 3]), 'drop z',
               ('a', [4, 5, 6, 7, 8]), 'park a', ('b', 'a', 1), ('b', [0]), snap,
               ('b', range(5))),
        # Zero-yield evictions until the writer owns the only page.
        _trace(1, 4, 'open p', ('p', [1, 2, 3]), ('a', 'p', 2), ('b', 'a', 1),
               'park a', 'park p', ('b', [7, 8, 9, 0]), snap, ('b', [6])),
        # Re-rank after zero yield: b now frees both slots, ahead of empty z.
        _trace(2, 2, 'open a', ('a', range(4)), ('b', 'a', 4), 'open z', 'park a',
               'park z', 'park b', 'open x', ('x', [5]), snap, 'resume z'),
        # A committed COW promotes the old tail to an exclusive eviction candidate.
        _trace(4, 2, 'open p', ('p', [1, 2, 3]), 'park p', ('x', 'p', 3),
               'open q', ('q', [0]), 'park q', ('x', [4, 5]), snap, ('x', [6, 7])),
        # Re-park changes tie order. OOM after a tail write and two victims must undo all.
        _trace(4, 2, 'open z', ('z', [4]), 'park z', 'open a', ('a', [3]), 'park a',
               'resume z', 'park z', 'open x', ('x', [2, 2, 2]), snap,
               ('x', range(6)), snap, ('x', range(3)), snap, ('x', range(2))),
        # More reclaimable pages beat age. Shared pages do not count.
        _trace(6, 1, 'open a', ('a', range(4)), ('b', 'a', 3), 'park a', 'open z',
               ('z', [7, 8]), 'park z', ('b', [9]), snap, ('b', [10, 11])),
        _trace(3, 2, 'open p', ('p', range(4)), ('y', 'p', 1), 'open z', ('z', [9]),
               'park z', ('y', [6, 7]), snap, 'drop p', ('y', [7, 8]), 'resume z'),
    ]
    # Stateful pressure cycles: create overlap, vary fork boundary, overcommit,
    # retry after changing pins, then recycle IDs in the surviving arena.
    for i in range(14):
        w = rng.randint(2, 5)
        cap = rng.randint(4, 7)
        a, b, c, d = rng.sample(list('abcd'), 4)
        def write(key, count):
            return key, [rng.randrange(10) for _ in range(count)]

        n = 2 * w + rng.randrange(w)
        cut = rng.choice([w, w + 1, n - 1, n])
        steps = [f'open {a}', write(a, n), f'park {a}', (b, a, cut),
                 (c, b, rng.randint(1, cut)), write(b, rng.randint(1, w)),
                 f'park {b}', f'open {d}', write(d, w), f'park {d}', snap,
                 write(c, cap * w), write(c, rng.randint(w, 2 * w)),
                 f'resume {a}', f'drop {b}', (b, c, cut // 2), f'park {c}',
                 write(b, rng.randint(1, 3 * w)), f'drop {d}', (d, b, 1),
                 write(d, w + 1), f'resume {c}', write(c, w)]
        traces.append(_trace(cap, w, *steps))
    traces.append(dict(pages=1, width=1, events=[dict(op='snapshot', id=[], extra=0)], extra=True))
    base = _trace(2, 3, 'open p')
    traces.extend([{}, dict(base, pages=0), dict(base, width=True), dict(base, pages=2.0),
                   dict(base, width=-1), dict(base, events={})])
    invalid = [None, {}, dict(op='flush', id='p'), dict(op='open', id=''),
               dict(op='drop'), dict(op='park', id=1), dict(op='append', id='p'),
               dict(op='fork', id='p', src='', n=1), dict(op='fork', id='p', src='p')]
    invalid.extend(dict(op='append', id='missing', tokens=t) for t in ([], 'x', [1, False], [-1], [1.0]))
    invalid.extend(dict(op='fork', id='p', src='p', n=n) for n in (False, -1, 1.0))
    traces.extend(dict(base, events=base['events'] + [e]) for e in invalid)
    return traces
