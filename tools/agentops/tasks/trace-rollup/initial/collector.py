"""Validate wire records and assemble normalized GPU intervals."""


def name(x):
    if not isinstance(x, str) or not x:
        raise ValueError('name')
    return x


def integer(x):
    if not isinstance(x, int):
        raise ValueError('integer')
    return x


def array(x, size=None):
    if not isinstance(x, list) or (size is not None and len(x) != size):
        raise ValueError('array')
    return x


def collect(data):
    lo, hi = map(integer, array(data['window'], 2))
    offsets = data['offsets']
    if lo > hi or not isinstance(offsets, dict):
        raise ValueError('configuration')

    def timestamp(point):
        if point is None:
            return None
        host, tick = array(point, 2)
        return integer(tick) - integer(offsets.get(name(host), 0))

    lifetimes = {}
    for row in array(data['attempts']):
        rid, num, start, stop, state = array(row, 5)
        key = name(rid), integer(num)
        integer(start)
        if num < 0 or state not in ('ok', 'error', 'open'):
            raise ValueError('attempt')
        if stop is not None and integer(stop) < start:
            raise ValueError('lifetime')
        lifetimes[key] = start, stop, state

    reports = {}
    for row in array(data['spans']):
        rid, num, sid, gpu, phase, begin, end = array(row, 7)
        if (name(rid), integer(num)) not in lifetimes or phase not in ('decode', 'transfer', 'prefill'):
            raise ValueError('span')
        left, right = timestamp(begin), timestamp(end)
        if left is None and right is None:
            raise ValueError('empty report')
        if left is not None and right is not None and right < left:
            raise ValueError('reversed')
        # Exporter resends a final snapshot after the initial report.
        reports[name(sid)] = rid, num, name(gpu), phase, left, right
    return lifetimes, reports
