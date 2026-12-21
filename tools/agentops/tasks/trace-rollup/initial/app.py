from collector import collect
from timeline import summarize


def solve(request):
    lifetimes, spans = collect(request)
    winners = {}
    for (rid, num), (_, _, state) in sorted(lifetimes.items()):
        winners.setdefault(rid, None)
        if state == 'ok':
            winners[rid] = num

    partial = 0
    intervals = []
    lo, hi = request['window']
    for rid, num, gpu, phase, left, right in spans.values():
        start, stop, _ = lifetimes[rid, num]
        if left is None or right is None:
            partial += 1
        a = max(lo, left or start)
        b = min(hi, right or stop or hi)
        if a < b:
            charge = phase if winners[rid] == num else 'waste'
            intervals.append((a, b, gpu, charge))
    load, gpu = summarize(request['window'], intervals)
    return dict(winners=winners, partial=partial, load=load, gpu=gpu)
