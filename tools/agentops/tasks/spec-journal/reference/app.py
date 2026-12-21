from collections import deque


def require(ok):
    if not ok:
        raise ValueError('invalid journal')


def natural(x):
    return type(x) is int and x >= 0


def deliveries(req):
    require(isinstance(req, dict) and set(req) == {'prompt', 'cached', 'limit', 'stops', 'events'})
    require(all(natural(req[k]) for k in ('prompt', 'cached', 'limit')))
    require(req['cached'] <= req['prompt'] and req['limit'] > 0)
    require(isinstance(req['stops'], list) and all(isinstance(s, str) and s for s in req['stops']))
    require(isinstance(req['events'], list))
    index = {}
    base = {'op', 'seq', 'epoch'}
    for e in req['events']:
        require(isinstance(e, dict) and base <= set(e))
        require(natural(e['seq']) and natural(e['epoch']))
        extra = set(e) - base
        if e['op'] == 'draft':
            require(extra == {'rows'} and isinstance(e['rows'], list) and e['rows'])
            require(all(isinstance(row, str) for row in e['rows']))
        elif e['op'] == 'verify':
            require(extra == {'through', 'fix'} and natural(e['through']))
            require(e['fix'] is None or isinstance(e['fix'], str))
        elif e['op'] == 'fence':
            require(extra == {'keep'} and natural(e['keep']))
        elif e['op'] == 'end':
            require(extra == {'reason'} and e['reason'] in ('eos', 'cancel'))
        else:
            raise ValueError('op')
        require(index.setdefault(e['seq'], e) == e)
    return index


def solve(request):
    index = deliveries(request)
    draft = deque()
    stops = request['stops']
    prefixes = {s[:n] for s in stops for n in range(1, len(s))}
    held = ''
    chunks = []
    finish = None
    epoch = offered = accepted = generated = cursor = 0

    def commit(token):
        nonlocal generated, held, finish
        generated += 1
        for char in token:
            held += char
            match = max((s for s in stops if held.endswith(s)), key=len, default='')
            if match:
                output.append(held[:-len(match)])
                held = ''
                finish = 'stop'
                return
            while held and held not in prefixes:
                output.append(held[0])
                held = held[1:]
        if generated == request['limit']:
            finish = 'length'

    while cursor in index:
        e = index[cursor]
        cursor += 1
        if finish or e['epoch'] < epoch:
            continue
        require(e['epoch'] == epoch)
        output = []
        if e['op'] == 'draft':
            draft.extend(e['rows'])
            offered += len(e['rows'])
        elif e['op'] == 'fence':
            require(generated <= e['keep'] <= generated + len(draft))
            while generated + len(draft) > e['keep']:
                draft.pop()
            epoch += 1
        elif e['op'] == 'verify':
            require(generated <= e['through'] <= generated + len(draft))
            while generated < e['through'] and not finish:
                accepted += 1
                commit(draft.popleft())
            if e['fix'] is not None and not finish:
                draft.clear()
                commit(e['fix'])
        else:
            finish = e['reason']
        if finish:
            draft.clear()
            output.append(held)
            held = ''
        text = ''.join(output)
        if text:
            chunks.append(dict(seq=e['seq'], text=text))
    usage = dict(fresh=request['prompt'] - request['cached'], cached=request['cached'],
                 offered=offered, accepted=accepted, provisional=len(draft),
                 discarded=offered - accepted - len(draft), generated=generated,
                 total=request['prompt'] + generated)
    return dict(next=cursor, pending=sorted(n for n in index if n > cursor), epoch=epoch,
                chunks=chunks, held=held, finish=finish, usage=usage)
