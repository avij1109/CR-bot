"""Append clean, search-labeled Hog approaches to the v2 teacher examples."""

import argparse
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np

from benchmark import FEATURE_SCHEMA, SearchPolicy, candidate_actions, features
from simulator_fixtures import get_state
from tactical_eval import describe, scene_hog_hut
from visible_tracker import VisibleTracker


TRAIN_FIXTURES = tuple(
    (11 + index, hog_x, tick)
    for index, (hog_x, tick) in enumerate(
        (hog_x, tick)
        for hog_x in (3200, 3600, 4000, 14000, 14400, 14800)
        for tick in (125, 135, 140)
    )
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="artifacts/search_teacher_examples.npz")
    args = parser.parse_args()
    source_path = Path(args.source)
    source = np.load(source_path)
    assert str(source["feature_schema"]) == FEATURE_SCHEMA
    assert not any(str(identifier).startswith("hog_scene_train:") for identifier in source["match_ids"]), "source already contains targeted scenes; regenerate full-match examples first"
    if source_path == Path("artifacts/search_teacher_examples.npz"):
        shutil.copy2(source_path, "artifacts/search_teacher_examples_full_v2.npz")
    start = time.monotonic()
    added_x, added_y, added_ids, scenes = [], [], [], []
    for seed, hog_x, tick in TRAIN_FIXTURES:
        battle, history = scene_hog_hut(seed=seed, hog_x=hog_x, decision_tick=tick)
        catalogue = {i: row for i, row in enumerate(json.loads(battle.catalogue_json()))}
        tracker = VisibleTracker(0, {i: row[2] for i, row in catalogue.items()})
        for event in history:
            tracker.record_play(*event)
        obs = tracker.observation(get_state(battle), battle.hidden_uids())
        options = [None] + candidate_actions(battle, 0, catalogue, 3)
        chosen = SearchPolicy(160, 3).choose(battle, 0, catalogue, random.Random(seed), obs)
        assert chosen in options
        identifier = f"hog_scene_train:{seed}:{hog_x}:{tick}"
        for option in options:
            added_x.append(features(obs, option, catalogue))
            added_y.append(int(option == chosen))
            added_ids.append(identifier)
        scenes.append({"seed": seed, "hog_x": hog_x, "tick": tick,
                       "teacher": describe(chosen, obs, catalogue), "legal_candidates": len(options)})
        print(identifier, scenes[-1]["teacher"], flush=True)
    added_x = np.stack(added_x)
    added_y = np.array(added_y)
    assert added_x.shape[1] == source["features"].shape[1]
    assert int((added_x[:, -7] != 0).sum()) > 0
    hut_choices = sum(scene["teacher"].startswith("GoblinHut") for scene in scenes)
    assert hut_choices > 0, "teacher never chose Hut in targeted training scenes"
    np.savez_compressed(
        "artifacts/search_teacher_examples.npz",
        features=np.concatenate([source["features"], added_x]),
        labels=np.concatenate([source["labels"], added_y]),
        match_ids=np.concatenate([source["match_ids"], np.array(added_ids)]),
        feature_schema=np.array(FEATURE_SCHEMA),
    )
    report = {"feature_schema": FEATURE_SCHEMA, "scenes": scenes, "teacher_hut_choices": hut_choices,
              "added_candidate_examples": len(added_y),
              "visible_hog_hut_candidate_examples": int((added_x[:, -7] != 0).sum()),
              "seconds": round(time.monotonic() - start, 2),
              "heldout_seed_range": [301, 306]}
    Path("artifacts/hog_hut_training_examples.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({key: value for key, value in report.items() if key != "scenes"}, indent=2))


if __name__ == "__main__":
    main()
