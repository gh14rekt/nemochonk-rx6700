import math


def solve(request):
    totals = dict(fresh=0, reused=0, generated=0, draft_offered=0, draft_accepted=0,
                  prompt_ms=0.0, decode_ms=0.0)
    for row in request['rows']:
        for name in ('prompt_total', 'reused', 'generated', 'draft_offered', 'draft_accepted'):
            if type(row[name]) is not int or row[name] < 0:
                raise ValueError(name)
        for name in ('prompt_ms', 'decode_ms'):
            if type(row[name]) not in (int, float) or not math.isfinite(row[name]) or row[name] < 0:
                raise ValueError(name)
        if row['reused'] > row['prompt_total'] or row['draft_accepted'] > row['draft_offered']:
            raise ValueError('inconsistent counters')
        totals['fresh'] += row['prompt_total'] - row['reused']
        for name in ('reused', 'generated', 'draft_offered', 'draft_accepted', 'prompt_ms', 'decode_ms'):
            totals[name] += row[name]
    for out, numerator, denominator, scale in (('pp_tps', 'fresh', 'prompt_ms', 1000),
            ('tg_tps', 'generated', 'decode_ms', 1000), ('acceptance', 'draft_accepted', 'draft_offered', 1)):
        totals[out] = round(scale * totals[numerator] / totals[denominator], 6) if totals[denominator] else None
    for name in ('prompt_ms', 'decode_ms'):
        totals[name] = round(totals[name], 6)
    return totals
