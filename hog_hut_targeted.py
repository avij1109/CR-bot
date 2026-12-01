"""Held-out Hog approaches for the visible-state Hut placement ranker."""

import json
from pathlib import Path
import pickle
import random

import numpy as np
import royalesim

from benchmark import FEATURE_SCHEMA, SearchPolicy, TABLE, candidate_actions, features
from simulator_fixtures import SCALE, get_state
from tactical_eval import describe, rollout_value, scene_hog_hut
from visible_tracker import VisibleTracker


FIXTURES = (
    ("left_early", 301, 3300, 145),
    ("left_middle", 302, 3800, 155),
    ("left_late", 303, 3500, 165),
    ("right_early", 304, 14700, 145),
    ("right_middle", 305, 14200, 155),
    ("right_late", 306, 14500, 165),
)


def follow_hog(battle, action, hog_id, hut_id, until_tick=500):
    branch = royalesim.Battle(card_names=None, slot_of_k=[[0, 1, 2], [0, 1, 2]], calibration_overrides={"cards.CARD_TABLE": json.dumps(TABLE)})
    branch.load(battle.save())
    branch.step([] if action is None else [action], 1)
    previous_hp = get_state(branch)["players"][0]["tower_hp"][:]
    hits, damage, pulled = 0, 0, False
    while get_state(branch)["tick"] <= until_tick:
        current = get_state(branch)
        entities = {e[0]: e for e in current["entities"]}
        for hog in (e for e in entities.values() if e[1] == 1 and e[3] == hog_id):
            target = entities.get(hog[15])
            pulled |= target is not None and target[1] == 0 and target[3] == hut_id
        hp = current["players"][0]["tower_hp"]
        loss = sum(max(0, old - new) for old, new in zip(previous_hp, hp))
        if loss:
            hits += 1
            damage += loss
        previous_hp = hp[:]
        branch.step([], 1)
    return {"pull": pulled, "tower_hits": hits, "tower_damage": damage}


def evaluate(name, seed, hog_x, decision_tick, checkpoint):
    battle, history = scene_hog_hut(seed=seed, hog_x=hog_x, decision_tick=decision_tick)
    catalogue = {i: row for i, row in enumerate(json.loads(battle.catalogue_json()))}
    ids = {row[0]: card_id for card_id, row in catalogue.items()}
    tracker = VisibleTracker(0, {i: row[2] for i, row in catalogue.items()})
    for tick, team, card in history:
        tracker.record_play(tick, team, card)
    obs = tracker.observation(get_state(battle), battle.hidden_uids())
    options = candidate_actions(battle, 0, catalogue, 3)
    huts = [action for action in options if action[1] < royalesim.HAND_SIZE and obs["our_hand"][action[1]] == ids["GoblinHut"]]
    assert huts and ids["GoblinHut"] in obs["our_hand"]
    probability = float(checkpoint["trigger"].predict_proba(features(obs, None, catalogue)[:14].reshape(1, -1))[0, 1])
    fired = probability >= checkpoint["threshold"]
    scores = checkpoint["ranker"].decision_function(np.stack([features(obs, action, catalogue) for action in options]))
    ranking = sorted(zip(options, scores), key=lambda item: -item[1])
    chosen = ranking[0][0] if fired else None
    teacher = SearchPolicy(160, 3).choose(battle, 0, catalogue, random.Random(0), obs)
    assert teacher is None or teacher in options
    hut_outcomes = {action: follow_hog(battle, action, ids["HogRider"], ids["GoblinHut"]) for action in huts}
    pulling = [action for action in huts if hut_outcomes[action]["pull"]]
    assert pulling, name
    correct = min(pulling, key=lambda action: (hut_outcomes[action]["tower_hits"], -rollout_value(battle, action)))
    ranks = {action: i + 1 for i, (action, _) in enumerate(ranking)}
    chosen_outcome = follow_hog(battle, chosen, ids["HogRider"], ids["GoblinHut"])
    hog = min((e for e in obs["entities"] if e[1] == 1 and e[2] == ids["HogRider"]), key=lambda e: e[5])
    return {
        "fixture": name, "seed": seed, "decision_tick": decision_tick,
        "visible_hog_at": [round(hog[4] / SCALE), round(hog[5] / SCALE)],
        "hut_available": True, "play_probability": round(probability, 6),
        "threshold": checkpoint["threshold"], "trigger_fired": bool(fired),
        "teacher": describe(teacher, obs, catalogue),
        "chosen": describe(chosen, obs, catalogue),
        "chosen_outcome": chosen_outcome,
        "correct_pull": describe(correct, obs, catalogue),
        "correct_pull_rank_all_legal_plays": ranks[correct],
        "correct_pull_rank_among_huts": 1 + sorted(huts, key=lambda action: ranks[action]).index(correct),
        "correct_pull_outcome": hut_outcomes[correct],
        "hut_rankings": [
            {"placement": describe(action, obs, catalogue), "rank_all_legal_plays": ranks[action],
             "score": round(float(dict(ranking)[action]), 5), **hut_outcomes[action]}
            for action in huts
        ],
    }


def main():
    with Path("artifacts/two_stage_bc.pkl").open("rb") as file:
        checkpoint = pickle.load(file)
    assert checkpoint["feature_schema"] == FEATURE_SCHEMA
    rows = [evaluate(*fixture, checkpoint) for fixture in FIXTURES]
    Path("artifacts/hog_hut_targeted.json").write_text(json.dumps(rows, indent=2))
    for row in rows:
        print(json.dumps({key: value for key, value in row.items() if key != "hut_rankings"}, indent=2))


if __name__ == "__main__":
    main()
