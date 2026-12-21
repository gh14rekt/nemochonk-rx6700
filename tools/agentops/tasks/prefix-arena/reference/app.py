from copy import deepcopy


def positive(x):
    return type(x) is int and x > 0


def name(event, field):
    value = event.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(field)
    return value


class Arena:
    def __init__(self, pages, width):
        self.capacity = pages
        self.width = width
        self.seq = {}
        self.parked = {}
        self.refs = {}
        self.data = {}

    def state(self):
        return {'seq': {k: [n, ids.copy(), k in self.parked]
                        for k, (n, ids) in self.seq.items()},
                'blocks': [[i, self.refs[i], self.data[i].copy()] for i in sorted(self.data)]}

    def release(self, i):
        self.refs[i] -= 1
        if not self.refs[i]:
            del self.refs[i], self.data[i]

    def drop(self, key):
        self.parked.pop(key, None)
        for i in self.seq.pop(key)[1]:
            self.release(i)

    def priority(self, key):
        exclusive = sum(self.refs[i] == 1 for i in self.seq[key][1])
        return -exclusive, self.parked[key]

    def allocate(self, old, evicted):
        while old is None or self.refs[old] > 1:
            if len(self.data) < self.capacity:
                i = 0
                while i in self.data:
                    i += 1
                self.data[i] = []
                self.refs[i] = 1
                return i
            if not self.parked:
                return None
            victim = min(self.parked, key=self.priority)
            self.drop(victim)
            evicted.append(victim)
        return old

    def append(self, key, tokens):
        n, ids = self.seq[key]
        evicted = []
        for token in tokens:
            offset = n % self.width
            if not offset:
                i = self.allocate(None, evicted)
                if i is None:
                    return 'oom'
                ids.append(i)
            else:
                old = ids[-1]
                i = self.allocate(old, evicted)
                if i is None:
                    return 'oom'
                self.data[i] = self.data[old][:offset]
                if i != old:
                    ids[-1] = i
                    self.release(old)
            self.data[i].append(token)
            n += 1
        self.seq[key] = n, ids
        return evicted

    def step(self, e, tick):
        if not isinstance(e, dict):
            raise ValueError('event')
        op = e.get('op')
        if op == 'snapshot':
            return self.state()
        k = name(e, 'id')
        if op in ('open', 'fork'):
            if op == 'fork':
                src, n = name(e, 'src'), e.get('n')
                if type(n) is not int or n < 0:
                    raise ValueError('n')
            if k in self.seq:
                return 'duplicate'
            if op == 'open':
                self.seq[k] = 0, []
            else:
                if src not in self.seq:
                    return 'unknown'
                if n > self.seq[src][0]:
                    return 'range'
                ids = self.seq[src][1][:(n + self.width - 1) // self.width]
                for i in ids:
                    self.refs[i] += 1
                self.seq[k] = n, ids
            return 'ok'
        if op == 'append':
            tokens = e.get('tokens')
            if not isinstance(tokens, list) or not tokens or any(
                    type(t) is not int or t < 0 for t in tokens):
                raise ValueError('tokens')
        elif op not in ('drop', 'resume', 'park'):
            raise ValueError('op')
        if k not in self.seq:
            return 'unknown'
        if op == 'drop':
            self.drop(k)
        elif op == 'resume':
            if k not in self.parked:
                return 'active'
            del self.parked[k]
        elif k in self.parked:
            return 'parked'
        elif op == 'park':
            self.parked[k] = tick
        else:
            return self.append(k, tokens)
        return 'ok'


def solve(request):
    if not isinstance(request, dict) or not positive(request.get('pages')) or not positive(
            request.get('width')) or not isinstance(request.get('events'), list):
        raise ValueError('request')
    arena = Arena(request['pages'], request['width'])
    results = []
    for tick, event in enumerate(request['events']):
        trial = deepcopy(arena)
        result = trial.step(event, tick)
        if result != 'oom':
            arena = trial
        results.append(result)
    return {'events': results, 'state': arena.state()}
