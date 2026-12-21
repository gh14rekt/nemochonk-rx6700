"""Prototype: private page allocation only."""


def solve(request):
    capacity, width = request['pages'], request['width']
    seq, blocks, results = {}, {}, []

    def state():
        return {'seq': seq, 'blocks': [[i, 1, blocks[i]] for i in sorted(blocks)]}

    for event in request['events']:
        op, key = event['op'], event.get('id')
        result = 'ok'
        if op == 'snapshot':
            result = state()
        elif op == 'open':
            seq[key] = [0, [], False]
        elif op == 'fork':
            count = event['n']
            source = seq[event['src']][1]
            seq[key] = [count, source[:(count + width - 1) // width], False]
        elif key not in seq:
            result = 'unknown'
        elif op == 'drop':
            for page in seq.pop(key)[1]:
                del blocks[page]
        elif op in ('park', 'resume'):
            seq[key][2] = op == 'park'
        elif op == 'append':
            result = []
            length, table, parked = seq[key]
            for token in event['tokens']:
                if seq[key][0] % width == 0:
                    if len(blocks) == capacity:
                        result = 'oom'
                        break
                    page = min(set(range(capacity)) - blocks.keys())
                    table.append(page)
                    blocks[page] = []
                blocks[table[-1]].append(token)
                seq[key][0] += 1
        else:
            raise ValueError('op')
        results.append(result)
    return {'events': results, 'state': state()}
