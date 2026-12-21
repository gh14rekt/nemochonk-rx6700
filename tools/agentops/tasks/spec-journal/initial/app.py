"""Rebuild the gateway's response from worker messages."""


def solve(request):
    seen = set()
    rows = []
    chunks = []
    epoch = offered = accepted = committed = 0
    finish = None
    for event in request['events']:
        seq = event['seq']
        if seq in seen or event['epoch'] < epoch:
            continue
        seen.add(seq)
        op = event['op']
        if op == 'draft':
            rows.extend(event['rows'])
            offered += len(event['rows'])
        elif op == 'fence':
            del rows[event['keep']:]
            epoch += 1
        elif op == 'verify':
            start = committed
            committed = event['through']
            accepted += committed - start
            if event['fix']:
                rows[committed:] = [event['fix']]
                committed += 1
            text = ''.join(rows[start:committed])
            for stop in request['stops']:
                if stop in text:
                    text = text.split(stop)[0]
                    finish = 'stop'
                    break
            if text:
                chunks.append(dict(seq=seq, text=text))
            if committed >= request['limit']:
                finish = 'length'
        elif op == 'end':
            finish = event['reason']
        else:
            raise ValueError('unknown event')
        if finish:
            del rows[committed:]
            break
    provisional = len(rows) - committed
    usage = dict(fresh=request['prompt'] - request['cached'], cached=request['cached'],
                 offered=offered, accepted=accepted, provisional=provisional,
                 discarded=offered - accepted - provisional, generated=committed,
                 total=request['prompt'] + committed)
    return dict(next=len(seen), pending=[], epoch=epoch, chunks=chunks, held='',
                finish=finish, usage=usage)
