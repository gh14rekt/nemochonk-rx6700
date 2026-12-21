from collections import Counter, defaultdict

PRIORITY = ('decode', 'prefill', 'transfer', 'waste')


def summarize(window, intervals):
    changes = defaultdict(list)
    for t in window:
        changes[t] = []
    for start, stop, gpu, charge in intervals:
        changes[start].append((gpu, charge, 1))
        changes[stop].append((gpu, charge, -1))

    active, stats = {}, {}
    load = [0]
    previous = window[0]
    for t in sorted(changes):
        width = t - previous
        while len(load) <= len(active):
            load.append(0)
        load[len(active)] += width
        for gpu, counts in active.items():
            row = stats[gpu]
            row['busy'] += width
            if sum(counts.values()) >= 2:
                row['overlap'] += width
            owner = next(label for label in PRIORITY if counts[label])
            row['charge'][owner] += width
        for gpu, label, delta in changes[t]:
            if gpu not in stats:
                stats[gpu] = dict(busy=0, overlap=0, charge=dict.fromkeys(PRIORITY, 0))
            counts = active.setdefault(gpu, Counter())
            counts[label] += delta
            if not any(counts.values()):
                del active[gpu]
        previous = t
    return load, stats
