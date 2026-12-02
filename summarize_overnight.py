"""Summarize a matched, resumable RoyaleFish pilot without changing old reports."""
import argparse
from collections import defaultdict
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median

from summarize_royalefish_pilot import summarize


def analyze(rows, expected_policies=None):
    out = summarize(rows)
    seen = defaultdict(list)
    for row in rows:
        key = (row['seed'], row['matchup'], row['seat'], row['delay_ticks'], row['policy'],
               row.get('opponent_horizon'), row.get('opponent_positions'))
        seen[key].append(row)
    out['duplicate_identifiers'] = [list(k) for k, values in seen.items() if len(values) > 1]
    out['unique_identifiers'] = len(seen)
    clean = [r for r in rows if 'error' not in r and not r.get('opponent_snapshot_failures')]
    for bucket in (out['groups'], out['totals']):
        for label, summary in bucket.items():
            parts = label.split('/')
            if len(parts) == 3:
                delay, matchup, policy = parts
                games = [r for r in clean if f"delay{r['delay_ticks']}" == delay and
                         r['matchup'] == matchup and r['policy'] == policy]
            else:
                delay, policy = parts
                games = [r for r in clean if f"delay{r['delay_ticks']}" == delay and
                         r['policy'] == policy]
            summary['ambiguous_opponent_abilities'] = sum(r.get('ambiguous_opponent_abilities', 0) for r in games)
            gates = [r['mean_gate_play_probability'] for r in games if r.get('mean_gate_play_probability') is not None]
            summary['mean_gate_play_probability'] = round(mean(gates), 4) if gates else None
            summary['submitted_actions'] = sum(r['submitted'][r['seat']] for r in games)
            summary['decision_windows'] = sum(r['learner_decisions'] for r in games)
            summary['decisions_with_filtered_entities'] = sum(r.get('decisions_with_filtered_entities') or 0 for r in games)
            summary['filtered_opponent_entities_total'] = sum(r.get('filtered_opponent_entities') or 0 for r in games)
            reasons = Counter(str(item['reason']) for r in games for item in r.get('rejection_details', [])
                              if item['team'] == r['seat'])
            summary['rejection_reason_counts'] = dict(reasons)
            summary['input_mismatch_decisions_by_component'] = dict(Counter({name: sum(
                r.get('input_mismatch_by_component', {}).get(name, 0) for r in games)
                for name in ('entities', 'global', 'hand', 'history', 'ready')}))
    paired = defaultdict(dict)
    for row in clean:
        key = (row['seed'], row['matchup'], row['seat'], row['delay_ticks'],
               row.get('opponent_horizon'), row.get('opponent_positions'))
        paired[key][row['policy']] = row
    policies = expected_policies or sorted({r['policy'] for r in rows})
    out['matched_sets'] = sum(set(policies) <= set(p) for p in paired.values())
    out['expected_policies'] = policies
    out['by_matchup_seed'] = {}
    for seed, matchup in sorted({(r['seed'], r['matchup']) for r in clean}):
        matches = [(k[2], p) for k, p in paired.items() if k[0] == seed and k[1] == matchup]
        row = {'seats': len(matches), 'policies': {}, 'paired_tower_hp': {}}
        for policy in policies:
            games = [p[policy] for _, p in matches if policy in p]
            if games:
                row['policies'][policy] = {
                    'games': len(games),
                    'wdl': {name: sum(g['result'] == name for g in games)
                            for name in ('win', 'draw', 'loss')},
                    'tower_hp_difference_mean': round(mean(g['tower_hp_difference'] for g in games), 1),
                }
        for i, left in enumerate(policies):
            for right in policies[i + 1:]:
                diffs = {str(seat): p[left]['tower_hp_difference'] - p[right]['tower_hp_difference']
                         for seat, p in matches if left in p and right in p}
                if diffs:
                    row['paired_tower_hp'][f'{left}_minus_{right}'] = {
                        'pairs': len(diffs), 'mean': round(mean(diffs.values()), 1),
                        'by_seat': diffs,
                    }
        out['by_matchup_seed'][f'{matchup}/{seed}'] = row
    for i, left in enumerate(policies):
        for right in policies[i + 1:]:
            for matchup in ['all'] + sorted({r['matchup'] for r in clean}):
                selected = [p for k, p in paired.items() if left in p and right in p and
                            (matchup == 'all' or k[1] == matchup)]
                if not selected:
                    continue
                diffs = [p[left]['tower_hp_difference'] - p[right]['tower_hp_difference'] for p in selected]
                out['paired'][f'{matchup}/{left}_minus_{right}'] = {
                    'pairs': len(diffs), 'tower_hp_mean': round(mean(diffs), 1),
                    'tower_hp_median': round(median(diffs), 1),
                    'left_better_hp': sum(x > 0 for x in diffs),
                    'ties': sum(x == 0 for x in diffs),
                }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('input', type=Path)
    p.add_argument('--policies', default='')
    args = p.parse_args()
    rows = [json.loads(line) for line in args.input.open()]
    result = analyze(rows, args.policies.split(',') if args.policies else None)
    target = args.input.with_name('overnight_summary.json')
    target.write_text(json.dumps(result, indent=2) + '\n')
    print(target)
    print('games', result['games_clean'], '/', result['games_total'],
          'duplicates', len(result['duplicate_identifiers']), 'matched sets', result['matched_sets'])
    for k, v in result['totals'].items():
        print(k, v)
    for k, v in result['paired'].items():
        if '_minus_' in k:
            print(k, v)


if __name__ == '__main__':
    main()
