"""Check the shared policy against the six held-out Hog–Hut approaches."""

import json
from pathlib import Path
import pickle

import numpy as np

from hog_hut_targeted import FIXTURES, follow_hog
from shared_policy import FEATURE_SCHEMA, feature_matrix, legal_actions
from simulator_fixtures import SCALE, get_state
from tactical_eval import describe, scene_hog_hut
from visible_tracker import VisibleTracker


def main():
    with Path("artifacts/shared_policy_pilot.pkl").open("rb") as file:
        checkpoint = pickle.load(file)
    assert checkpoint["feature_schema"] == FEATURE_SCHEMA
    rows = []
    for name, seed, hog_x, tick in FIXTURES:
        battle, history = scene_hog_hut(seed=seed, hog_x=hog_x, decision_tick=tick)
        catalogue = {i: row for i, row in enumerate(json.loads(battle.catalogue_json()))}
        ids = {row[0]: card_id for card_id, row in catalogue.items()}
        tracker = VisibleTracker(0, {i: row[2] for i, row in catalogue.items()})
        for event in history:
            tracker.record_play(*event)
        obs = tracker.observation(get_state(battle), battle.hidden_uids())
        actions = legal_actions(battle)
        values = checkpoint["model"].predict(feature_matrix(obs, actions, catalogue))
        ordering = np.argsort(-values)
        best = int(ordering[0])
        fired = best != 0 and values[best] > values[0]
        chosen = actions[best] if fired else None
        hut_available = any(action is not None and action[1] < 4 and obs["our_hand"][action[1]] == ids["GoblinHut"] for action in actions)
        reference = next(action for action in actions if action is not None and action[1] < 4 and obs["our_hand"][action[1]] == ids["GoblinHut"] and action[2] == 9000 * SCALE and action[3] == 10000 * SCALE)
        outcome = follow_hog(battle, chosen, ids["HogRider"], ids["GoblinHut"])
        reference_outcome = follow_hog(battle, reference, ids["HogRider"], ids["GoblinHut"])
        assert reference_outcome["pull"] and reference_outcome["tower_hits"] == 0
        assert hut_available and fired and chosen is not None and chosen[1] < 4 and obs["our_hand"][chosen[1]] == ids["GoblinHut"], name
        assert outcome["pull"] and outcome["tower_hits"] == 0, (name, outcome)
        row = {"fixture": name, "seed": seed, "tick": tick,
               "legal_actions_including_wait": len(actions), "hut_available": hut_available,
               "play_fired": bool(fired), "predicted_best_advantage_over_wait": round(float(values[best] - values[0]), 5),
               "chosen": describe(chosen, obs, catalogue), "chosen_outcome": outcome,
               "known_zero_hit_pull": describe(reference, obs, catalogue),
               "known_zero_hit_pull_rank": 1 + int(np.flatnonzero(ordering == actions.index(reference))[0]),
               "known_zero_hit_pull_outcome": reference_outcome}
        rows.append(row)
    Path("artifacts/shared_hog_regression.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
