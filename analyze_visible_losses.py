"""Audit final crowns, end condition, and rejected commands in visible losses."""
import argparse
from collections import Counter
import json
from pathlib import Path

import royalesim


def ending(row):
    if not row['final_game_over']:
        return 'harness_tick_cap_or_unfinished'
    regular = row['final_regular_ticks']
    overtime_end = regular + row['final_overtime_ticks']
    if row['tick'] > overtime_end:
        return 'post_overtime_tiebreak_drain'
    if row['tick'] > regular:
        return 'overtime_crown_decision'
    return 'regulation_crown_decision'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('games', type=Path)
    parser.add_argument('--older-diagnostics', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.games.open()]
    diagnostics = {(r['seed'], r['matchup'], r['seat']): r
                   for r in (json.loads(line) for line in args.older_diagnostics.open())}
    wanted = {'hog', 'golem', 'logbait_variant'}
    losses = []
    for original in rows:
        if original['policy'] != 'royalefish_visible' or original['result'] != 'loss' or original['matchup'] not in wanted:
            continue
        key = original['seed'], original['matchup'], original['seat']
        row = original if 'crowns_by_team' in original else diagnostics[key]
        assert row['result'] == original['result'] and row['tower_hp_difference'] == original['tower_hp_difference']
        seat = row['seat']
        rejects = [item for item in row.get('rejection_details', []) if item['team'] == seat]
        losses.append({
            'seed': row['seed'], 'matchup': row['matchup'], 'seat': seat,
            'source': 'benchmark_row' if row is original else 'deterministic_rerun',
            'outcome_reproduced': row.get('outcome_reproduced', True),
            'tick': row['tick'], 'end_condition': ending(row),
            'own_crowns': row['crowns_by_team'][seat],
            'opponent_crowns': row['crowns_by_team'][1 - seat],
            'own_tower_hp': row['tower_hp_by_team'][seat],
            'opponent_tower_hp': row['tower_hp_by_team'][1 - seat],
            'total_tower_hp_difference': row['tower_hp_difference'],
            'positive_total_hp_loss': row['tower_hp_difference'] > 0,
            'rejected_commands': len(rejects),
            'rejection_details': [{**item, 'reason_name': royalesim.DEPLOY_REASONS[item['reason']]}
                                  for item in rejects],
        })
    losses.sort(key=lambda r: (r['matchup'], r['seed'], r['seat']))
    result = {
        'losses': losses,
        'counts_by_matchup': dict(Counter(r['matchup'] for r in losses)),
        'counts_by_end_condition': dict(Counter(r['end_condition'] for r in losses)),
        'positive_total_hp_losses': sum(r['positive_total_hp_loss'] for r in losses),
        'reruns_reproduced': all(r['outcome_reproduced'] for r in losses),
        'tiebreak_source': '.venv/lib/python3.12/site-packages/royalesim/data/calibration.json OVERTIME_TIEBREAK',
    }
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(args.output, len(losses), 'losses', result['counts_by_end_condition'])
    for row in losses:
        print(row['matchup'], row['seed'], row['seat'],
              f"crowns {row['own_crowns']}-{row['opponent_crowns']}",
              'HP', row['total_tower_hp_difference'], row['end_condition'],
              'rejects', row['rejected_commands'])


if __name__ == '__main__':
    main()
