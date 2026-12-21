#!/usr/bin/env python3
"""Compare matched task runs; failures never become aggregate speed gains."""
import argparse
import json
from pathlib import Path

from common import strict_json, write_json


def compare(a, b, allow_policy_change=False):
    if a.get('kind') != b.get('kind') or a.get('kind') not in ('agentops-live', 'agentops-replay'):
        raise ValueError('compare two live runs or two replay runs, never CPU/scripted qualification')
    fields = ['implementation_sha256', 'tasks', 'sampling', 'limits']
    fields += ['image_sha256', 'model', 'clock_scope'] if a['kind'] == 'agentops-live' else ['package_sha256']
    for field in fields:
        if a[field] != b[field]:
            raise ValueError('unmatched experiment field: ' + field)
    same_policy = a['runtime_policy'] == b['runtime_policy']
    if not same_policy and not allow_policy_change:
        raise ValueError('runtime policy differs; label a deliberate policy+runtime comparison explicitly')
    result = {'schema': 1, 'kind': a['kind'] + '-comparison', 'baseline_identity': a['identity'],
              'candidate_identity': b['identity'], 'same_runtime_policy': same_policy,
              'comparison_scope': 'runtime' if same_policy else 'policy+runtime', 'rows': []}
    if a['kind'] == 'agentops-live':
        before, after = [{row['task_id']: row for row in run['results']} for run in (a, b)]
        complete = set(before) == set(after) == set(a['tasks'])
        for name in a['tasks']:
            x, y = before.get(name, {}), after.get(name, {})
            success = x.get('status') == y.get('status') == 'success'
            complete &= success
            row = {'task_id': name, 'baseline_status': x.get('status', 'missing'),
                   'candidate_status': y.get('status', 'missing'), 'baseline_ttcr_s': x.get('ttcr_s'),
                   'candidate_ttcr_s': y.get('ttcr_s'), 'baseline_tests_pass_s': x.get('time_to_tests_pass_s'),
                   'candidate_tests_pass_s': y.get('time_to_tests_pass_s'),
                   'same_application_trajectory': bool(x.get('trajectory_sha256')) and x.get('trajectory_sha256') == y.get('trajectory_sha256'),
                   'same_final_artifact': bool(x.get('final_workspace_sha256')) and x.get('final_workspace_sha256') == y.get('final_workspace_sha256')}
            if success:
                row['ttcr_candidate_over_baseline'] = y['ttcr_s'] / x['ttcr_s']
            result['rows'].append(row)
        result['solved'] = {side: sum(row[side + '_status'] == 'success' for row in result['rows'])
                            for side in ('baseline', 'candidate')}
        result['all_tasks_successful_both_arms'] = complete
        result['scope'] = 'Live task TTCR, including tools and independent acceptance. Seed does not ensure the same trajectory.'
        if complete:
            total_a, total_b = sum(x['ttcr_s'] for x in before.values()), sum(x['ttcr_s'] for x in after.values())
            result.update(baseline_total_ttcr_s=total_a, candidate_total_ttcr_s=total_b,
                          ttcr_candidate_over_baseline=total_b / total_a)
        else:
            result['aggregate_speed_claim'] = 'withheld: at least one task failed, timed out or is missing'
    else:
        if len(a['rows']) != len(b['rows']) or not a['rows']:
            raise ValueError('replay row count differs or is empty')
        exact = True
        token_ids = all(run.get('input_witness_sha256') for run in (a, b))
        for x, y in zip(a['rows'], b['rows']):
            if any(x[k] != y[k] for k in ('task_id', 'index', 'request_sha256')):
                raise ValueError('replay request order/identity differs')
            if token_ids and x.get('input_ids_sha256') != y.get('input_ids_sha256'):
                raise ValueError('actual rendered input token IDs differ')
            same_work = all(x[k] == y[k] for k in ('fresh_tokens', 'reused_tokens', 'output_tokens', 'engine_generated',
                                                  'draft_offered', 'draft_accepted'))
            row_exact = same_work and all(row[k] for row in (x, y) for k in ('application_exact', 'usage_exact', 'counters_exact'))
            exact &= row_exact
            result['rows'].append({'task_id': x['task_id'], 'index': x['index'], 'exact_application_and_counters': row_exact,
                                   'baseline_ttft_s': x['ttft_s'], 'candidate_ttft_s': y['ttft_s'],
                                   'baseline_pp_ms': x['prefill_ms'], 'candidate_pp_ms': y['prefill_ms'],
                                   'baseline_decode_ms': x['decode_ms'], 'candidate_decode_ms': y['decode_ms']})
        result['scope'] = 'Exact recorded HTTP requests; tools are not executed and semantic success/TTCR is not measured.'
        result['input_identity'] = 'CPU-rendered token IDs and HTTP bytes' if token_ids else 'HTTP bytes only'
        result['all_rows_application_exact'] = exact
        if exact:
            result['baseline_totals'] = a['totals']
            result['candidate_totals'] = b['totals']
            result['prefill_time_candidate_over_baseline'] = b['totals']['prefill_ms'] / a['totals']['prefill_ms'] if a['totals']['prefill_ms'] else None
        else:
            result['aggregate_speed_claim'] = 'withheld: output/counter/cache-work mismatch'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--allow-policy-change', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    paths = [p / 'run.json' if p.is_dir() else p for p in (args.baseline, args.candidate)]
    result = compare(*[strict_json(p.read_bytes()) for p in paths], args.allow_policy_change)
    if args.out:
        if args.out.exists():
            parser.error('fresh comparison output required')
        write_json(args.out, result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
