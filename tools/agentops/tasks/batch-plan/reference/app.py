from functools import lru_cache
from itertools import combinations


def solve(request):
    def number(value, minimum=1):
        if type(value) is not int or value < minimum:
            raise ValueError('number')
        return value

    capacity = number(request['memory'])
    width = number(request['width'])
    setup = number(request['setup'], 0)
    jobs = sorted(request['jobs'], key=lambda job: job['id'])
    bits = {job['id']: 1 << i for i, job in enumerate(jobs)}
    if len(bits) != len(jobs):
        raise ValueError('duplicate id')
    for job in jobs:
        for field in ('memory', 'ticks', 'deadline', 'reward'):
            number(job[field])
        if not bits.keys() >= set(job['needs']):
            raise ValueError('unknown prerequisite')

    batches = []
    for size in range(1, width + 1):
        for group in combinations(jobs, size):
            adapter = group[0]['adapter']
            if any(j['adapter'] != adapter for j in group):
                continue
            if sum(j['memory'] for j in group) > capacity:
                continue
            ids = tuple(j['id'] for j in group)
            mask = sum(bits[name] for name in ids)
            needs = sum(bits[name] for name in {n for j in group for n in j['needs']})
            if not mask & needs:
                batches.append((mask, needs, adapter, max(j['ticks'] for j in group),
                                min(j['deadline'] for j in group),
                                sum(j['reward'] for j in group), ids))

    @lru_cache(None)
    def suffix(done, previous, now):
        best = (0, now, ())
        for mask, needs, adapter, ticks, deadline, reward, ids in batches:
            if done & mask or needs & ~done:
                continue
            end = now + ticks + (0 if previous == adapter else setup)
            if end <= deadline:
                cost, finish, tail = suffix(done | mask, adapter, end)
                best = min(best, (cost - reward, finish, (ids,) + tail))
        return best

    cost, finish, plan = suffix(0, None, 0)
    suffix.cache_clear()
    return dict(reward=-cost, finish=finish, batches=list(map(list, plan)))
