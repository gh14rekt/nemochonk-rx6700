"""Supervisor only. Model a full token tape and recompute visibility offline."""
from itertools import groupby


def _uint(v):
    return type(v) is int and v >= 0


def _strings(v):
    return type(v) is list and all(type(s) is str for s in v)


def _schema(obj, **fields):
    if type(obj) is not dict or fields.keys() != obj.keys() or not all(
            predicate(obj[key]) for key, predicate in fields.items()):
        raise ValueError('schema')


def _ordered(r):
    _schema(r, prompt=_uint, cached=_uint, limit=lambda n: _uint(n) and n > 0,
            stops=lambda a: _strings(a) and '' not in a, events=lambda a: type(a) is list)
    if r['cached'] > r['prompt']:
        raise ValueError('cache')
    variants = {
        'draft': dict(rows=lambda a: _strings(a) and len(a) > 0),
        'verify': dict(through=_uint, fix=lambda s: s is None or type(s) is str),
        'fence': dict(keep=_uint),
        'end': dict(reason=lambda s: s in ('eos', 'cancel')),
    }
    for packet in r['events']:
        if type(packet) is not dict or type(packet.get('op')) is not str:
            raise ValueError('packet')
        _schema(packet, epoch=_uint, seq=_uint, op=variants.__contains__,
                **variants.get(packet['op'], {}))
    ready, pending = [], []
    for n, group in groupby(sorted(r['events'], key=lambda p: p['seq']), key=lambda p: p['seq']):
        first = next(group)
        if any(other != first for other in group):
            raise ValueError('fork')
        if n == len(ready):
            ready.append(first)
        else:
            pending.append(n)
    return ready, pending


def expected(request):
    ready, pending = _ordered(request)
    stops = request['stops']
    limit = request['limit']
    tape = []  # (text, is_draft), absolute positions including target corrections
    chunks = []
    epoch = count = offered = sent = 0
    held = ''
    reason = None
    for p in ready:
        if p['epoch'] < epoch:
            continue
        if p['epoch'] != epoch:
            raise ValueError('future')
        if p['op'] == 'draft':
            offered += len(p['rows'])
            tape.extend((s, True) for s in p['rows'])
            continue
        if p['op'] == 'end':
            reason = p['reason']
        else:
            boundary = p.get('keep', p.get('through'))
            if not count <= boundary <= len(tape):
                raise ValueError('position')
            if p['op'] == 'fence':
                tape = tape[:boundary]
                epoch += 1
                continue
            count = boundary
            if p['fix'] is not None:
                tape[count:] = [(p['fix'], False)]
                count += 1
            count = min(count, limit)
        full = ''.join(s for s, _ in tape[:count])
        hits = [(i + len(s), i) for s in stops if (i := full.find(s)) >= 0]
        if hits:
            end, visible = min(hits)
            reason = 'stop'
            offset = 0
            for count, (token, _) in enumerate(tape, 1):
                offset += len(token)
                if offset >= end:
                    break
        elif reason or count == limit:
            reason = reason or 'length'
            visible = len(full)
        else:
            visible = next(i for i in range(len(full) + 1)
                           if i == len(full) or any(s.startswith(full[i:]) for s in stops))
        if sent < visible:
            chunks.append({'seq': p['seq'], 'text': full[sent:visible]})
        sent = visible
        held = '' if reason else full[sent:]
        if reason:
            break
    accepted = sum(is_draft for _, is_draft in tape[:count])
    live = 0 if reason else len(tape) - count
    return {'next': len(ready), 'pending': pending, 'epoch': epoch, 'chunks': chunks,
            'held': held, 'finish': reason,
            'usage': {'fresh': request['prompt'] - request['cached'], 'cached': request['cached'],
                      'offered': offered, 'accepted': accepted, 'discarded': offered - live - accepted,
                      'provisional': live, 'generated': count, 'total': count + request['prompt']}}


def _request(*packets, **config):
    r = dict(prompt=17, cached=6, limit=12, stops=['</s>'], events=[])
    for i, packet in enumerate(packets):
        r['events'].append(dict({'seq': i, 'epoch': 0}, **packet))
    r.update(config)
    return r


def _draft(*rows, **kw):
    return dict(op='draft', rows=list(rows), **kw)


def _verify(n, fix=None, **kw):
    return dict(op='verify', through=n, fix=fix, **kw)


def _fence(n, **kw):
    return dict(op='fence', keep=n, **kw)


def _end(reason='eos', **kw):
    return dict(op='end', reason=reason, **kw)


def cases(rng):
    r, d, v, f, end = _request, _draft, _verify, _fence, _end
    samples = [
        r(prompt=0, cached=0, stops=[]), r(d('</s>', ''), cached=17),
        r(v(0, ''), d('', 'x', 'y'), v(3, ''), v(4, 'z'), stops=[]),
        r(d('a', 'b', 'c'), v(0, ''), d('d'), v(2), end()),
        r(d('ab', 'q'), v(1), v(1), stops=['abc', 'bq']),
        r(v(0, 'abc'), v(1, 'db'), v(2, 'x'), end(), stops=['abcdZ', 'bcdb!', 'bxz']),
        r(v(0, 'aaaa'), v(1, 'aba'), stops=['aaab', 'aab', 'aaab']),
        r(d('preA', 'BCDE', 'F'), v(3, '!'), stops=['ABCDEF', 'CD', 'BCD', 'CDE']),
        r(d('☀️e', '\u0301\n', 'x'), v(1), v(3, '!'), stops=['é', 'e\u0301', '\n']),
        r(d('X</', '', 's>tail', ''), v(4, 'fix'), limit=3),
        r(d('X</', '', 's>tail', ''), v(4, 'fix'), limit=2),
        r(d('x<', 'z'), v(1, '/s>'), limit=2),
        r(d('a<', 'b'), v(1, '/'), limit=2),
        r(v(0, '</s>'), f(999, epoch=9), d('later'), end(), end(seq=3)),
        r(f(0), f(0, epoch=1), f(12), end(epoch=1), v(0, 'x', epoch=2)),
        r(d('a', 'b', 'c'), v(1), f(2), v(3), d('d', epoch=1), v(3, epoch=1)),
        r(d('a', 'b'), v(1), f(1), v(1, 'x', epoch=1), end('cancel', epoch=1)),
        r(d('ab</', 's>'), v(1), end('cancel')), r(v(0, '<'), end()),
        r(v(9, seq=4), d('x', seq=10**9), v(9, seq=4), end(seq=2, epoch=9)),
        r(d('X'), dict(reversed(list(d('X', seq=0, epoch=0).items()))), v(1)),
        r(end(), d('x', seq=0)), r(d('a', seq=7), d('b', seq=7)),
        r(f(0), d('stale')), r(d('future', epoch=1)), r(f(0, epoch=1)),
        r(f(0), d('a'), d('b', seq=1)), r(d('a'), v(1), v(0)),
        r(d('a'), v(1), f(0)), r(v(0, ''), f(2)), r(v(1, '')),
        r(d('</s>'), v(2), limit=1), r(f(0), v(0, epoch=2)), r(end(epoch=1)),
        r(d('a'), f(0), v(1, epoch=1)), r(d('a'), v(0, 'x'), v(2)),
    ]
    for key, bad in [('prompt', True), ('cached', -1), ('cached', 18), ('cached', 0.0),
                     ('limit', 0), ('limit', True), ('stops', 'abc'), ('stops', ['x', '']),
                     ('stops', [None]), ('events', {}), ('events', [None]), ('extra', 1)]:
        samples.append(r(**{key: bad}))
    samples.append({'events': []})
    for bad in [d(), d(None), dict(op='draft', rows='abc'), d('x', seq=True), d('x', seq=-1),
                v(1.0), v(False), v(0, 0), f(-1), f(True), end('stop'), end(epoch=False),
                end(epoch=-1), end(unused=None), dict(op='verify', through=0), dict(op=[]), {}]:
        samples.append(r(end(), bad))
    samples.extend([r(f(0), v(-1)), r(f(0), d(3, seq=9)), r(v(0), v(False, seq=0)),
                    r(events=[dict(op='end', reason='eos', seq=0)])])

    # Cut a speculative window twice. A carried row may complete a held delimiter,
    # be rejected by the target, or remain buffered when a transport gap opens.
    for i in range(18):
        marker = rng.choice(['abab!', '🪶/終', '<|end|>', '\nEND\n'])
        a, b = sorted(rng.sample(range(1, len(marker)), 2))
        head = [rng.choice(['', 'x', 'ž']) for _ in range(rng.randrange(3))]
        n = len(head) + 1
        tail = marker[b:] + 'late' if i % 3 else '!' + marker[:a]
        packets = [d(*head, 'ok' + marker[:a], marker[a:b], marker[b:], 'junk'),
                   v(n), f(n + 1), v(n + 8, marker), d('bad', 'extra', epoch=1),
                   v(n + 1, epoch=1), f(n + 2, epoch=1), end(epoch=1),
                   v(n + 1, tail, epoch=2), d('', marker, epoch=2), v(n + 4, epoch=2)]
        sample = r(*packets, stops=[marker[1:], marker, marker + 'late'],
                   limit=n + [1, 2, 4, 9, 8, 7][i % 6], cached=rng.randrange(18))
        events = sample['events']
        if i % 6 == 4:
            del events[rng.choice([2, 5, 8, 9])]
        events.extend(rng.sample(events, 2))
        rng.shuffle(events)
        samples.append(sample)
    # Vary absolute offsets after corrections, including empty target tokens.
    for i in range(10):
        packets = []
        count = epoch = 0
        for _ in range(3):
            rows = rng.choices(['', 'α', 'bc', 'a', 'b', 'c', 'aa'], k=rng.randint(1, 4))
            packets.append(d(*rows, epoch=epoch))
            take = rng.randrange(len(rows) + 1)
            count += take
            packets.append(v(count, epoch=epoch))
            if rng.randrange(2):
                packets.append(f(count, epoch=epoch))
                epoch += 1
            packets.append(v(count, rng.choice(['', 'ab', 'αa', 'c']), epoch=epoch))
            count += 1
        if i % 2:
            packets.append(end(rng.choice(['cancel', 'eos']), epoch=epoch))
        sample = r(*packets, stops=['abc', 'aab', 'cαa', 'aba'], limit=rng.randint(4, 15))
        events = sample['events']
        events.append(rng.choice(events))
        rng.shuffle(events)
        samples.append(sample)
    return samples
