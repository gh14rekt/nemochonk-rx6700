"""Supervisor only: forward label-setting oracle and independent check inputs."""
from itertools import combinations


def expected(request):
    jobs = {j['id']: j for j in request['jobs']}
    if len(jobs) != len(request['jobs']):
        raise ValueError('duplicate')
    numbers = [request['memory'], request['width']]
    for job in jobs.values():
        numbers.extend(job[k] for k in ('memory', 'deadline', 'reward', 'ticks'))
        if any(parent not in jobs for parent in job['needs']):
            raise ValueError('missing job')
    load = request['setup']
    if type(load) != int or load < 0 or any(type(n) != int or n <= 0 for n in numbers):
        raise ValueError('invalid integer')

    # Topological layers by number served. For identical completed set and
    # resident adapter an earlier label strictly improves any common suffix;
    # at equal time, plans can't be proper prefixes of each other.
    layers = [{} for _ in range(len(jobs) + 1)]
    layers[0][frozenset(), None] = (0, [])
    best = (0, 0, [])
    for count, layer in enumerate(layers):
        for (served, resident), (time, plan) in layer.items():
            best = min(best, (-sum(jobs[i]['reward'] for i in served), time, plan))
            ready = {}
            for name in sorted(jobs.keys() - served):
                job = jobs[name]
                if served.issuperset(job['needs']):
                    ready.setdefault(job['adapter'], []).append(name)
            for adapter, names in ready.items():
                start = time if resident == adapter else time + load
                for size in range(1, min(len(names), request['width']) + 1):
                    target = layers[count + size]
                    for batch in combinations(names, size):
                        if sum(jobs[i]['memory'] for i in batch) > request['memory']:
                            continue
                        end = start + max(jobs[i]['ticks'] for i in batch)
                        if any(jobs[i]['deadline'] < end for i in batch):
                            continue
                        key = served.union(batch), adapter
                        candidate = end, plan + [list(batch)]
                        if key not in target or candidate < target[key]:
                            target[key] = candidate
    return {'reward': -best[0], 'finish': best[1], 'batches': best[2]}


def cases(rng):
    def job(name, adapter='x', memory=2, ticks=2, deadline=12, reward=1, needs=()):
        return dict(id=name, adapter=adapter, memory=memory, ticks=ticks,
                    deadline=deadline, reward=reward, needs=list(needs))

    def queue(*jobs, memory=6, width=3, setup=2):
        return dict(memory=memory, width=width, setup=setup, jobs=list(jobs))

    rows = [
        queue(job('a'), job('b', reward=8, needs=['a', 'a'])),
        queue(job('too-big', memory=7), job('late', deadline=3)),
        queue(job('p', needs=['q']), job('q', needs=['p']), job('r', needs=['p']),
              job('self', needs=['self']), job('free')),
        queue(job('slow', ticks=5), job('fast', deadline=4), job('join', needs=['fast', 'slow'])),
        queue(job('a', deadline=4), job('b', 'y', deadline=8, needs=['a']),
              job('c', deadline=10, needs=['b']), job('d', deadline=12, needs=['b'])),
        queue(job('a', reward=8, deadline=4), job('z', ticks=1, reward=8, deadline=3), width=1),
        queue(job('10', 'a'), job('2', 'b'), job('1', 'a'), setup=0),
        queue(job('a', memory=5, reward=9, deadline=4), job('b', reward=4, deadline=4),
              job('c', reward=4, deadline=4), job('d', reward=4, deadline=4)),
        queue(job('a'), job('a', 'y')), queue(job('a', needs=['b'])),
        queue(memory=False), queue(width=0), queue(setup=-1), queue(setup=True),
        queue(job('a', ticks=1.5)), queue(job('a', deadline=0)),
        queue(job('a', reward=True)), queue(job('a', memory=-1)),
    ]
    for n in range(3, 9):
        for _ in range(4):
            jobs = [job(str(i), rng.choice('xxy'), rng.randint(1, 6), rng.randint(1, 5),
                        rng.randint(4, 17), rng.randint(1, 8),
                        [str(k) for k in range(i) if rng.randrange(7) == 0]) for i in range(n)]
            rng.shuffle(jobs)
            rows.append(queue(*jobs, width=rng.randint(1, 3), setup=rng.randrange(4)))

    # Two adapter queues, shared KV budget, and follow-up work. Even the
    # first ten independent jobs have 10! serial orders before batching.
    rows.append(queue(
        job('qa', 'chat', 4, 5, 16, 8), job('edit', 'code', 6, 6, 20, 10),
        job('tag', 'chat', 2, 2, 13, 4), job('lint', 'code', 2, 3, 15, 5),
        job('brief', 'chat', 5, 4, 24, 7), job('build', 'code', 5, 5, 23, 9),
        job('draft', 'chat', 3, 4, 21, 5), job('test', 'code', 3, 3, 18, 6),
        job('rank', 'chat', 2, 2, 22, 3), job('fix', 'code', 4, 4, 24, 7),
        job('review', 'chat', 6, 5, 27, 15, ['edit', 'lint']),
        job('patch', 'code', 4, 4, 30, 12, ['draft', 'qa']), memory=9, setup=3))
    # All 12! serial permutations meet the deadlines. Packing unequal
    # lengths and avoiding reloads decides the optimal finish and plan.
    rows.append(queue(*(job(f'r{i}', ('qa', 'code', 'chat')[i % 3], mem, ticks, 40, i + 1)
                        for i, (mem, ticks) in enumerate([
                            (3, 3), (4, 2), (2, 1), (6, 2), (3, 3), (4, 3),
                            (2, 2), (5, 1), (3, 2), (4, 1), (2, 2), (5, 3)])),
                      memory=8, setup=1))
    return rows
