"""Evaluate the learned candidate ranker on decision-sensitive simulator scenes."""

import json
from pathlib import Path
import pickle
import random

import royalesim

from benchmark import ClonedPolicy, OUR, SearchPolicy, candidate_actions, score_state
from pairwise_bc import PairwisePolicy
from two_stage_bc import TwoStagePolicy
from simulator_fixtures import OUR_FORMS, RED, SCALE, get_state, play, setup
from visible_tracker import VisibleTracker


def scene_hog_hut(*, seed=1, hog_x=3500, decision_tick=140):
    blue = ["GoblinHut"] + [name for name, _ in OUR if name != "GoblinHut"]
    forms = [OUR_FORMS[[name for name, _ in OUR].index(card)] for card in blue]
    red = ["HogRider", "Fireball", "Goblins", "Cannon", "Knight", "Skeletons", "Arrows", "Musketeer"]
    b, ids = setup(blue, red, forms, seed=seed, delay=5)
    b.step([], 100)
    play(b, 1, "HogRider", ids, hog_x, 23500)
    assert decision_tick >= 101
    b.step([], decision_tick - 101)
    history = [(105, 1, ids["HogRider"])]
    return b, history


def scene_evo_knight_graveyard():
    blue = [name for name, _ in OUR]
    b, ids = setup(blue, RED, OUR_FORMS, evo_counts=[[0, 0, 2, 0, 0, 0, 0, 0], [0] * 8], delay=5)
    b.step([], 100)
    play(b, 0, "Knight", ids, 14500, 14500)
    b.step([], 99)
    return b, [(105, 0, ids["Knight"])]


def scene_evo_knight_defense():
    blue = [name for name, _ in OUR]
    red = ["HogRider", "Fireball", "Goblins", "Cannon", "Knight", "Skeletons", "Arrows", "Musketeer"]
    b, ids = setup(blue, red, OUR_FORMS, evo_counts=[[0, 0, 2, 0, 0, 0, 0, 0], [0] * 8], delay=5)
    b.step([], 100)
    play(b, 1, "HogRider", ids, 3500, 23500)
    b.step([], 49)
    return b, [(105, 1, ids["HogRider"])]


def describe(action, observation, catalogue):
    if action is None:
        return "wait"
    if action[1] >= royalesim.HAND_SIZE:
        return "ability"
    card = observation["our_hand"][action[1]]
    return f"{catalogue[card][0]} at ({action[2] // SCALE},{action[3] // SCALE})"


def rollout_value(b, action, horizon=160):
    snapshot = b.save()
    branch = royalesim.Battle(card_names=None, slot_of_k=[[0, 1, 2], [0, 1, 2]], calibration_overrides={"cards.CARD_TABLE": json.dumps("client160635007_20261103")})
    branch.load(snapshot)
    branch.step([] if action is None else [action], horizon)
    return score_state(branch, 0)


def main():
    with Path("artifacts/search_teacher_bc.pkl").open("rb") as file:
        checkpoint = pickle.load(file)
    model = ClonedPolicy(checkpoint["model"])
    with Path("artifacts/pairwise_bc.pkl").open("rb") as file:
        pairwise = PairwisePolicy(pickle.load(file)["model"])
    with Path("artifacts/two_stage_bc.pkl").open("rb") as file:
        checkpoint = pickle.load(file)
    two_stage = TwoStagePolicy(checkpoint["trigger"], checkpoint["ranker"], checkpoint["threshold"])
    scenes = {
        "hog_hut_defense": scene_hog_hut,
        "evo_knight_graveyard": scene_evo_knight_graveyard,
        "evo_knight_defense": scene_evo_knight_defense,
    }
    results = []
    for name, build in scenes.items():
        b, history = build()
        rows = json.loads(b.catalogue_json())
        catalogue = {i: row for i, row in enumerate(rows)}
        tracker = VisibleTracker(0, {i: row[2] for i, row in catalogue.items()})
        for tick, team, card in history:
            tracker.record_play(tick, team, card)
        obs = tracker.observation(get_state(b), b.hidden_uids())
        candidates = [None] + candidate_actions(b, 0, catalogue, 3)
        teacher = SearchPolicy(160, 3).choose(b, 0, catalogue, random.Random(0), obs)
        learned = model.choose(b, 0, catalogue, random.Random(0), obs)
        pairwise_action = pairwise.choose(b, 0, catalogue, random.Random(0), obs)
        two_stage_action = two_stage.choose(b, 0, catalogue, random.Random(0), obs)
        assert teacher in candidates and learned in candidates and pairwise_action in candidates and two_stage_action in candidates
        values = {describe(action, obs, catalogue): round(rollout_value(b, action), 2) for action in candidates}
        results.append({
            "scene": name, "tick": get_state(b)["tick"],
            "teacher": describe(teacher, obs, catalogue),
            "clone": describe(learned, obs, catalogue),
            "pairwise": describe(pairwise_action, obs, catalogue),
            "two_stage": describe(two_stage_action, obs, catalogue),
            "teacher_value": round(rollout_value(b, teacher), 2),
            "clone_value": round(rollout_value(b, learned), 2),
            "pairwise_value": round(rollout_value(b, pairwise_action), 2),
            "two_stage_value": round(rollout_value(b, two_stage_action), 2),
            "candidate_values": values,
        })
    Path("artifacts/tactical_eval.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
