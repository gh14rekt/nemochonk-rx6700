from collections import defaultdict

PRIORITY = ('decode', 'prefill', 'transfer', 'waste')


def summarize(window, intervals):
    starts, ends = defaultdict(list), defaultdict(list)
    for start, stop, gpu, charge in intervals:
        starts[start].append((gpu, charge))
        ends[stop].append((gpu, charge))

    active, stats = defaultdict(set), {}
    load = [0]
    previous = window[0]
    for t in sorted(set(starts) | set(ends) | set(window)):
        width = t - previous
        concurrency = sum(len(labels) for labels in active.values())
        while len(load) <= concurrency:
            load.append(0)
        load[concurrency] += width
        for gpu, labels in active.items():
            if not labels:
                continue
            row = stats[gpu]
            row['busy'] += width
            row['overlap'] += width * (len(labels) - 1)
            row['charge'][min(labels)] += width
        for gpu, label in starts[t]:
            if gpu not in stats:
                stats[gpu] = dict(busy=0, overlap=0, charge=dict.fromkeys(PRIORITY, 0))
            active[gpu].add(label)
        for gpu, label in ends[t]:
            active[gpu].discard(label)
        previous = t
    return load, stats
