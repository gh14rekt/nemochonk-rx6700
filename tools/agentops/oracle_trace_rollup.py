"""Supervisor only. Reconstruct by grouping observations, then sample each
compressed time slot independently (no mutable active set or event ordering).
"""
from collections import Counter, defaultdict


def require(condition):
    if not condition:
        raise ValueError('invalid trace')


def expected(request):
    def text(s):
        return type(s) is str and len(s) > 0

    def number(n):
        return type(n) is int

    def vector(v, n):
        require(type(v) is list and len(v) == n)
        return v

    require(type(request) is dict)
    lo, hi = vector(request.get('window'), 2)
    require(number(lo) and number(hi) and lo < hi)
    shifts = request.get('offsets')
    require(type(shifts) is dict and all(text(k) and number(v) for k, v in shifts.items()))
    require(type(request.get('attempts')) is list and type(request.get('spans')) is list)
    by_request = defaultdict(dict)
    for attempt in request['attempts']:
        rid, i, start, finish, status = vector(attempt, 5)
        require(text(rid) and number(i) and i >= 0 and i not in by_request[rid])
        require(number(start) and status in ['error', 'ok', 'open'])
        require(finish is None if status == 'open' else number(finish) and start <= finish)
        by_request[rid][i] = (start, finish, status)
    winners = {}
    for rid, attempts in by_request.items():
        successes = sorted((end, i) for i, (_, end, status) in attempts.items() if status == 'ok')
        winners[rid] = successes[0][1] if successes else None

    labels = ['waste', 'transfer', 'prefill', 'decode']
    groups = defaultdict(list)
    for span in request['spans']:
        rid, i, sid, gpu, phase, a, b = vector(span, 7)
        require(text(rid) and number(i) and i in by_request[rid])
        require(text(sid) and text(gpu) and phase in labels[1:])
        require(a is not None or b is not None)
        groups[rid, i, sid].append((gpu, phase, a, b))

    def absolute(point):
        host, tick = vector(point, 2)
        require(text(host) and host in shifts and number(tick))
        return shifts[host] + tick

    bounds = {lo, hi}
    work = defaultdict(list)
    partial = 0
    for (rid, i, _), group in groups.items():
        devices, phases, begins, ends = zip(*group)
        require(len(set(devices)) == len(set(phases)) == 1)
        starts = {absolute(p) for p in begins if p is not None}
        stops = {absolute(p) for p in ends if p is not None}
        require(len(starts) <= 1 and len(stops) <= 1)
        if starts and stops:
            require(min(starts) <= max(stops))
        else:
            partial += 1
        begin, end, _ = by_request[rid][i]
        left = max(starts | {lo, begin})
        right = min(stops | {hi} | ({end} if end is not None else set()))
        if left < right:
            rank = labels.index(phases[0]) if i == winners[rid] else 0
            work[devices[0]].append((left, right, rank))
            bounds.update((left, right))

    times = sorted(bounds)
    histogram = Counter()
    result = {g: {'busy': 0, 'overlap': 0, 'charge': dict.fromkeys(labels, 0)} for g in work}
    for t, u in zip(times, times[1:]):
        load = 0
        for g, spans in work.items():
            owners = [p for a, b, p in spans if a <= t < b]
            if owners:
                load += 1
                result[g]['busy'] += u - t
                result[g]['charge'][labels[max(owners)]] += u - t
                if len(owners) > 1:
                    result[g]['overlap'] += u - t
        histogram[load] += u - t
    return dict(winners=winners, partial=partial, gpu=result,
                load=[histogram[k] for k in range(max(histogram) + 1)])


def cases(rng):
    out = []
    offsets = {'a': -4, 'b': 7, 'c': 0}

    def trace(attempts, spans, window=None):
        return dict(window=window or [0, 20], offsets=offsets.copy(), attempts=attempts, spans=spans)

    def span(sid, start, stop, gpu='x', phase='decode', num=0):
        return ['r', num, sid, gpu, phase, None if start is None else ['c', start],
                None if stop is None else ['c', stop]]

    ok = ['r', 0, -2, 20, 'ok']
    sample = span('s', 0, 8)
    out.append(trace([ok], [sample, sample, span('2', 2, 16), span('3', 5, 6),
                            span('4', 16, 20), span('5', 0, 20, 'y'), span('6', 0, 20, 'z')]))
    out.append(trace([ok], [span('p', 0, 15, phase='prefill'), span('d', 7, 9),
                            span('t', 3, 18, phase='transfer'), span('n', 18, 19, 'y')]))
    out.append(trace([ok, ['r', 4, 0, 20, 'ok'], ['r', 8, 0, 19, 'error']],
                     [span('s', 0, 20, num=4), span('s', 2, 5, phase='transfer'),
                      span('s', 0, 11, num=8), span('d', 4, 17, 'y', num=8)]))
    out.append(trace([['r', 5, -12, -1, 'ok'], ok, ['z', 1, 21, None, 'open']],
                     [sample, span('lost', 22, None), span('lost2', None, -9),
                      span('lost3', 0, 0, 'ghost'), span('lost4', 0, None, num=5)]))
    out.append(trace([['r', 0, -9, 0, 'error'], ['r', 2, -8, None, 'open']],
                     [span('p', -30, None), span('p', None, 0, num=2), span('q', 0, None, num=2)], [-10, 5]))
    out.append(trace([ok], [sample[:5] + [None, ['b', 1]], sample[:5] + [['a', 4], None],
                            sample, span('q', None, 5), span('q', None, 5)]))
    big = 10**16
    out.append(trace([['r', 0, -big, big, 'ok']], [span('a', -big, big - 1),
                      span('b', big - 2, big, 'y'), span('c', big - 1, big)], [-big, big]))
    out.append(trace([['r', 3, 4, 4, 'ok'], ['z', 0, 0, None, 'open']], []))

    for _ in range(12):
        attempts, spans = [], []

        def stamp(t):
            h = rng.choice('abc')
            return [h, t - offsets[h]]

        for rid in 'rs':
            for i, status in enumerate(['ok', rng.choice(['ok', 'error']), rng.choice(['open', 'ok'])]):
                stop = None if status == 'open' else rng.randint(8, 26)
                attempts.append([rid, i, rng.randint(-7, 6), stop, status])
                for sid in 'xyz':
                    head = [rid, i, sid, rng.choice('012'), rng.choice(['prefill', 'transfer', 'decode'])]
                    a, b = sorted([rng.randint(-10, 25), rng.randint(-10, 25)])
                    mode = rng.randrange(5)
                    spans.append(head + [None if mode == 0 else stamp(a), None if mode in (1, 2) else stamp(b)])
                    if mode == 2:
                        spans.append(head + [None, stamp(b)])
                    if mode == 3:
                        spans.append(head + [stamp(a), stamp(b)])
        rng.shuffle(attempts)
        rng.shuffle(spans)
        out.append(trace(attempts, spans))

    out.append(dict(trace([ok], [sample]), metadata={'host': 'extra'}))
    empty = trace([], [])
    for key in empty:
        out.append({k: v for k, v in empty.items() if k != key})
    for window in [[1, 1], [1, -1], [True, 8], [0, 4.0], [1], None]:
        out.append(dict(empty, window=window))
    for shifts in [{'': 0}, {'unused': False}, {'a': 1.0}, []]:
        out.append(dict(empty, offsets=shifts))
    out.extend([trace([ok, ok], []), trace([ok[:-1]], []), trace({}, []), trace([], None)])
    for pos, value in [(0, ''), (1, -1), (1, True), (2, False), (2, 21), (3, None),
                       (3, 20.0), (4, 'open'), (4, 'cancel')]:
        row = ok.copy()
        row[pos] = value
        out.append(trace([row], []))
    for pos, value in [(0, 'unknown'), (1, False), (1, 1), (2, ''), (3, ''), (4, 'wait'),
                       (5, ['c', False]), (5, ['z', 0]), (5, ['a']), (6, ['c', 8.0]),
                       (3, 'y'), (4, 'prefill'), (5, ['a', 5]), (6, ['b', 2])]:
        row = sample.copy()
        row[pos] = value
        out.append(trace([ok], [sample, row]))
    for rows in [[sample[:-1]], [span('s', None, None)], [span('s', 50, None), span('s', None, 30)],
                 [sample[:5] + [['b', 0], ['a', 8]]]]:
        out.append(trace([ok], rows))
    return out
