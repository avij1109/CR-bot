"""Reproduce older visible-policy losses with final crowns and end-state fields."""
import argparse
import json
import os
from pathlib import Path
import pickle

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import torch

from royalefish_pilot import ROOT, UPSTREAM, load_model, run_game


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--matchups', default='hog,golem,logbait_variant')
    args = parser.parse_args()
    torch.set_num_threads(1)
    wanted = set(args.matchups.split(','))
    source = [json.loads(line) for line in args.input.open()]
    targets = [r for r in source if r['policy'] == 'royalefish_visible' and
               r['matchup'] in wanted and r['result'] == 'loss' and 'crowns_by_team' not in r]
    net, tau = load_model(UPSTREAM / 'models' / 'C-furnace-graveyard-v862.pt')
    with (ROOT / 'artifacts' / 'shared_policy_pilot.pkl').open('rb') as file:
        shared = pickle.load(file)['model']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = {(r['seed'], r['matchup'], r['seat']) for line in args.output.open()
                 for r in [json.loads(line)]} if args.output.exists() else set()
    for old in targets:
        key = old['seed'], old['matchup'], old['seat']
        if key in completed:
            continue
        row = run_game(*key, old['delay_ticks'], old['policy'], net, tau, shared,
                       old['opponent_horizon'], old['opponent_positions'])
        row['original_result'] = old['result']
        row['original_tower_hp_difference'] = old['tower_hp_difference']
        row['outcome_reproduced'] = (row['result'] == old['result'] and
                                     row['tower_hp_difference'] == old['tower_hp_difference'])
        with args.output.open('a') as file:
            file.write(json.dumps(row) + '\n')
        print(key, 'reproduced', row['outcome_reproduced'], 'crowns', row['crowns_by_team'],
              'tick', row['tick'], flush=True)


if __name__ == '__main__':
    main()
