"""Two-stage behavior clone with an explicit play-versus-wait trigger."""

import json
import os
from pathlib import Path
import pickle

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score

from benchmark import FEATURE_SCHEMA, candidate_actions, features


class TwoStagePolicy:
    def __init__(self, trigger, ranker, threshold):
        self.trigger = trigger
        self.ranker = ranker
        self.threshold = threshold

    def choose(self, battle, team, catalogue, rng, observation=None):
        assert team == 0
        options = candidate_actions(battle, team, catalogue, 3)
        if not options:
            return None
        wait_features = features(observation, None, catalogue)
        probability = self.trigger.predict_proba(wait_features[:14].reshape(1, -1))[0, 1]
        if probability < self.threshold:
            return None
        x = np.stack([features(observation, action, catalogue) for action in options])
        scores = self.ranker.decision_function(x)
        return options[int(np.argmax(scores))]


def main():
    source = np.load("artifacts/search_teacher_examples.npz")
    assert str(source["feature_schema"]) == FEATURE_SCHEMA
    x, y, match_ids = source["features"], source["labels"], source["match_ids"]
    starts = np.append(np.flatnonzero(x[:, 14] == 1.0), len(y))
    states = x[starts[:-1], :14]
    play_labels = 1 - y[starts[:-1]]
    groups = match_ids[starts[:-1]]
    seed1 = np.array([name.endswith(":1") for name in groups])
    seed2 = np.array([name.endswith(":2") for name in groups])
    assert seed1.sum() and seed2.sum() and not np.any(seed1 & seed2)
    validator = LogisticRegression(max_iter=500, class_weight="balanced", random_state=0)
    validator.fit(states[seed1], play_labels[seed1])
    probabilities = validator.predict_proba(states[seed2])[:, 1]
    thresholds = np.linspace(0.15, 0.85, 71)
    scores = [fbeta_score(play_labels[seed2], probabilities >= threshold, beta=2, zero_division=0) for threshold in thresholds]
    threshold = float(thresholds[int(np.argmax(scores))])
    trigger = LogisticRegression(max_iter=500, class_weight="balanced", random_state=0)
    trigger.fit(states, play_labels)

    differences, labels = [], []
    play_groups = 0
    for a, b in zip(starts[:-1], starts[1:]):
        group_x, group_y = x[a:b], y[a:b]
        if group_y[0] == 1:
            continue
        play_groups += 1
        chosen = group_x[int(np.argmax(group_y))]
        for candidate, label in zip(group_x[1:], group_y[1:]):
            if label:
                continue
            differences += [chosen - candidate, candidate - chosen]
            labels += [1, 0]
    ranker = LogisticRegression(max_iter=500, C=0.3, fit_intercept=False, random_state=0)
    ranker.fit(np.stack(differences), np.array(labels))
    checkpoint = {"trigger": trigger, "ranker": ranker, "threshold": threshold, "table": "client160635007_20261103", "train_seeds": [1, 2], "feature_schema": FEATURE_SCHEMA}
    path = Path("artifacts/two_stage_bc.pkl")
    with path.open("wb") as file:
        pickle.dump(checkpoint, file)
    with path.open("rb") as file:
        loaded = pickle.load(file)
    assert np.array_equal(trigger.predict_proba(states[:16]), loaded["trigger"].predict_proba(states[:16]))
    assert np.array_equal(ranker.decision_function(x[:16]), loaded["ranker"].decision_function(x[:16]))
    summary = {
        "train_match_ids": sorted(set(str(name) for name in match_ids)),
        "decision_groups": len(states), "teacher_play_decisions": int(play_labels.sum()),
        "seed2_validation_decisions": int(seed2.sum()),
        "threshold": round(threshold, 3),
        "seed2_play_f2": round(float(max(scores)), 4),
        "trigger_weight_norm": round(float(np.linalg.norm(trigger.coef_)), 4),
        "ranker_weight_norm": round(float(np.linalg.norm(ranker.coef_)), 4),
        "play_groups_for_ranker": play_groups,
        "feature_schema": FEATURE_SCHEMA,
        "checkpoint_reload_identical": True,
    }
    Path("artifacts/two_stage_training_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
