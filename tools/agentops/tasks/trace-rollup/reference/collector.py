"""Validate wire records and assemble normalized GPU intervals."""


def name(x):
    if not isinstance(x, str) or not x:
        raise ValueError('name')
    return x


def integer(x):
    if type(x) is not int:
        raise ValueError('integer')
    return x


def array(x, size=None):
    if not isinstance(x, list) or (size is not None and len(x) != size):
        raise ValueError('array')
    return x


def collect(data):
    if not isinstance(data, dict) or not data.keys() >= {'window', 'offsets', 'attempts', 'spans'}:
        raise ValueError('request')
    lo, hi = map(integer, array(data['window'], 2))
    offsets = data['offsets']
    if lo >= hi or not isinstance(offsets, dict):
        raise ValueError('configuration')
    for host, delta in offsets.items():
        name(host)
        integer(delta)

    def timestamp(point):
        if point is None:
            return None
        host, tick = array(point, 2)
        if name(host) not in offsets:
            raise ValueError('host')
        return integer(tick) + offsets[host]

    lifetimes, best = {}, {}
    for row in array(data['attempts']):
        rid, num, start, stop, state = array(row, 5)
        key = name(rid), integer(num)
        integer(start)
        if num < 0 or key in lifetimes or state not in ('ok', 'error', 'open'):
            raise ValueError('attempt')
        if state == 'open':
            if stop is not None:
                raise ValueError('open')
        elif integer(stop) < start:
            raise ValueError('lifetime')
        lifetimes[key] = start, hi if stop is None else stop
        best.setdefault(rid, None)
        if state == 'ok' and (best[rid] is None or (stop, num) < best[rid]):
            best[rid] = stop, num
    winners = {rid: pair[1] if pair else None for rid, pair in best.items()}

    reports = {}
    for row in array(data['spans']):
        rid, num, sid, gpu, phase, begin, end = array(row, 7)
        key = name(rid), integer(num), name(sid)
        if key[:2] not in lifetimes or phase not in ('decode', 'transfer', 'prefill'):
            raise ValueError('span')
        left, right = timestamp(begin), timestamp(end)
        if left is None and right is None:
            raise ValueError('empty report')
        record = reports.setdefault(key, [name(gpu), phase, None, None])
        for i, value in enumerate((gpu, phase, left, right)):
            if value is not None:
                if record[i] is not None and record[i] != value:
                    raise ValueError('conflict')
                record[i] = value

    intervals, partial = [], 0
    for (rid, num, sid), (gpu, phase, left, right) in reports.items():
        start, stop = lifetimes[rid, num]
        if left is None or right is None:
            partial += 1
        elif right < left:
            raise ValueError('reversed')
        a = max(lo, start, start if left is None else left)
        b = min(hi, stop, stop if right is None else right)
        if a < b:
            intervals.append((a, b, gpu, phase if winners[rid] == num else 'waste'))
    return winners, partial, intervals
