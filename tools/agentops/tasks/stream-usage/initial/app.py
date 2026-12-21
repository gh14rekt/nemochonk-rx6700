def solve(request):
    rows = request['rows']
    totals = {key: sum(row[key] for row in rows) for key in
              ('reused', 'generated', 'draft_offered', 'draft_accepted', 'prompt_ms', 'decode_ms')}
    totals['fresh'] = sum(row['prompt_total'] for row in rows)
    pp = [1000 * row['prompt_total'] / row['prompt_ms'] for row in rows if row['prompt_ms']]
    tg = [1000 * row['generated'] / row['decode_ms'] for row in rows if row['decode_ms']]
    totals['pp_tps'] = round(sum(pp) / len(pp), 6) if pp else None
    totals['tg_tps'] = round(sum(tg) / len(tg), 6) if tg else None
    totals['acceptance'] = round(totals['draft_accepted'] / totals['draft_offered'], 6) if totals['draft_offered'] else None
    return totals
