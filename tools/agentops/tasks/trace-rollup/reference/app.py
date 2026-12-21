from collector import collect
from timeline import summarize


def solve(request):
    winners, partial, intervals = collect(request)
    load, gpu = summarize(request['window'], intervals)
    return dict(winners=winners, partial=partial, load=load, gpu=gpu)
