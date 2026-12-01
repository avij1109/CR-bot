"""Print the original Hog scene trigger and legal Hut placement ranking."""

import argparse
import json
from pathlib import Path
import pickle
import random

import numpy as np

from benchmark import SearchPolicy, candidate_actions, features
from simulator_fixtures import get_state
from tactical_eval import describe, scene_hog_hut
from visible_tracker import VisibleTracker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="artifacts/two_stage_bc_before_hog.pkl")
    args = parser.parse_args()
    with Path(args.checkpoint).open("rb") as file:
        checkpoint = pickle.load(file)
    battle, history = scene_hog_hut()
    catalogue = {i: row for i, row in enumerate(json.loads(battle.catalogue_json()))}
    tracker = VisibleTracker(0, {i: row[2] for i, row in catalogue.items()})
    for event in history:
        tracker.record_play(*event)
    obs = tracker.observation(get_state(battle), battle.hidden_uids())
    options = candidate_actions(battle, 0, catalogue, 3)
    width = checkpoint["ranker"].n_features_in_
    scores = checkpoint["ranker"].decision_function(np.stack([features(obs, action, catalogue)[:width] for action in options]))
    ranked = sorted(zip(options, scores), key=lambda pair: -pair[1])
    ranks = {action: index + 1 for index, (action, _) in enumerate(ranked)}
    huts = [action for action in options if action[1] < len(obs["our_hand"]) and catalogue[obs["our_hand"][action[1]]][0] == "GoblinHut"]
    probability = float(checkpoint["trigger"].predict_proba(features(obs, None, catalogue)[:14].reshape(1, -1))[0, 1])
    teacher = SearchPolicy(160, 3).choose(battle, 0, catalogue, random.Random(0), obs)
    result = {
        "checkpoint": args.checkpoint, "tick": obs["tick"],
        "play_probability": probability, "threshold": checkpoint["threshold"],
        "trigger_fired": probability >= checkpoint["threshold"],
        "teacher": describe(teacher, obs, catalogue),
        "ranker_choice": describe(ranked[0][0], obs, catalogue),
        "hut_available": bool(huts),
        "hut_ranking": [
            {"placement": describe(action, obs, catalogue), "rank_all_legal_plays": ranks[action],
             "ranker_score": round(float(scores[options.index(action)]), 6)} for action in huts
        ],
    }
    if args.checkpoint == "artifacts/two_stage_bc_before_hog.pkl":
        Path("artifacts/hog_hut_baseline_diagnostic.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
