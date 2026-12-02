"""Verify exact matched IDs, environment, and realized timing in a pilot file."""
import argparse
from collections import Counter
import json
from pathlib import Path

from benchmark import OUR
from royalefish_pilot import ALL_MATCHUPS

CARD_TABLE_ID = 'cards-160635007-20261103.1'


def verify(rows, matchups, seed_start, seeds_per_matchup, policies, delay, horizon, positions):
    expected = {(seed_start + j * 100 + seed_offset, matchup, seat, delay, policy,
                 horizon, positions)
                for j, matchup in enumerate(matchups)
                for seed_offset in range(seeds_per_matchup)
                for seat in (0, 1) for policy in policies}
    def key(r):
        return (r['seed'], r['matchup'], r['seat'], r['delay_ticks'], r['policy'],
                r.get('opponent_horizon'), r.get('opponent_positions'))
    counts = Counter(key(r) for r in rows)
    found = set(counts)
    errors = [r for r in rows if 'error' in r]
    snapshot_failures = [key(r) for r in rows if r.get('opponent_snapshot_failures')]
    wrong_environment = [key(r) for r in rows if 'error' not in r and
                         (r.get('royalesim_version') != '0.1.59' or r.get('card_table') != CARD_TABLE_ID or
                          r.get('our_deck_forms') != [list(x) for x in OUR] or
                          r.get('opponent_deck_forms') != [list(x) for x in ALL_MATCHUPS[r['matchup']]])]
    expected_modes = {'royalefish_privileged': 'privileged', 'royalefish': 'privileged',
                      'royalefish_visible': 'visible_proxy', 'shared': 'visible_tracker'}
    wrong_modes = [key(r) for r in rows if 'error' not in r and
                   r.get('observation_mode') != expected_modes.get(r['policy'])]
    wrong_delay = [key(r) for r in rows if 'error' not in r and
                   any(lag != delay for team in r['execution_lag'] for lag in team)]
    lag_sets = [sorted({lag for r in rows if 'error' not in r
                        for lag in r['execution_lag'][team]}) for team in (0, 1)]
    spawns = [s for r in rows if 'error' not in r for s in r['sample_deployments']
              if s.get('spawn_tick') is not None]
    spawn_anomalies = [{'id': list(key(r)), 'sample': s} for r in rows if 'error' not in r
                       for s in r['sample_deployments'] if s.get('spawn_tick') is not None
                       and s['spawn_tick'] != s['execution_tick'] + 1]
    ready = [s for r in rows if 'error' not in r for s in r['sample_deployments']
             if s.get('ready_tick') is not None]
    result = {
        'planned': len(expected), 'rows': len(rows), 'unique': len(found),
        'missing': [list(k) for k in sorted(expected - found)],
        'extra': [list(k) for k in sorted(found - expected)],
        'duplicates': [{'id': list(k), 'count': n} for k, n in counts.items() if n > 1],
        'errors': errors, 'snapshot_failures': [list(k) for k in snapshot_failures],
        'wrong_environment': [list(k) for k in wrong_environment],
        'wrong_observation_mode': [list(k) for k in wrong_modes],
        'wrong_realized_delay': [list(k) for k in wrong_delay],
        'execution_lags_by_team': lag_sets,
        'spawns_at_execution_plus_one': sum(s['spawn_tick'] == s['execution_tick'] + 1 for s in spawns),
        'spawn_samples': len(spawns),
        'spawn_sample_anomalies': spawn_anomalies,
        'spawn_sample_timing_pass': not spawn_anomalies,
        'ready_offsets_from_execution': sorted({s['ready_tick'] - s['execution_tick'] for s in ready}),
    }
    result['pass'] = (len(rows) == len(expected) and len(found) == len(expected) and
                      all(not result[k] for k in ('missing', 'extra', 'duplicates', 'errors',
                          'snapshot_failures', 'wrong_environment', 'wrong_observation_mode',
                          'wrong_realized_delay')) and
                      all(lags == [delay] for lags in lag_sets))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('--matchups', required=True)
    parser.add_argument('--seed-start', type=int, required=True)
    parser.add_argument('--seeds-per-matchup', type=int, required=True)
    parser.add_argument('--policies', default='royalefish_privileged,royalefish_visible,shared')
    parser.add_argument('--delay', type=int, default=30)
    parser.add_argument('--horizon', type=int, default=120)
    parser.add_argument('--positions', type=int, default=2)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.open()]
    result = verify(rows, args.matchups.split(','), args.seed_start,
                    args.seeds_per_matchup, args.policies.split(','),
                    args.delay, args.horizon, args.positions)
    target = args.input.with_name('verification.json')
    target.write_text(json.dumps(result, indent=2) + '\n')
    print(target, 'PASS' if result['pass'] else 'FAIL',
          f"{result['rows']}/{result['planned']} games", 'lags', result['execution_lags_by_team'])
    if not result['pass']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
