"""Pairwise legal-candidate ranker trained on saved search-teacher examples."""

import json
import os
from pathlib import Path
import pickle

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from sklearn.linear_model import LogisticRegression

from benchmark import FEATURE_SCHEMA, candidate_actions, features


class PairwisePolicy:
    def __init__(self, model):
        self.model = model

    def choose(self, battle, team, catalogue, rng, observation=None):
        assert team == 0
        options = [None] + candidate_actions(battle, team, catalogue, 3)
        x = np.stack([features(observation, option, catalogue) for option in options])
        scores = self.model.decision_function(x)
        return options[int(np.argmax(scores))]


def main():
    source = np.load("artifacts/search_teacher_examples.npz")
    assert str(source["feature_schema"]) == FEATURE_SCHEMA
    x, y = source["features"], source["labels"]
    # Each choice group starts with the wait candidate (feature 14).
    starts = np.flatnonzero(x[:, 14] == 1.0)
    assert len(starts) == int(y.sum())
    starts = np.append(starts, len(y))
    differences = []
    labels = []
    group_correct = 0
    for a, b in zip(starts[:-1], starts[1:]):
        group_x, group_y = x[a:b], y[a:b]
        assert group_y.sum() == 1
        chosen = group_x[int(np.argmax(group_y))]
        for candidate, label in zip(group_x, group_y):
            if label:
                continue
            differences.append(chosen - candidate)
            labels.append(1)
            differences.append(candidate - chosen)
            labels.append(0)
    differences = np.stack(differences)
    labels = np.array(labels)
    model = LogisticRegression(max_iter=500, C=0.3, fit_intercept=False, random_state=0)
    model.fit(differences, labels)
    for a, b in zip(starts[:-1], starts[1:]):
        scores = model.decision_function(x[a:b])
        group_correct += int(np.argmax(scores) == np.argmax(y[a:b]))
    output = Path("artifacts/pairwise_bc.pkl")
    with output.open("wb") as file:
        pickle.dump({"model": model, "table": "client160635007_20261103", "train_seeds": [1, 2], "feature_schema": FEATURE_SCHEMA}, file)
    with output.open("rb") as file:
        loaded = pickle.load(file)["model"]
    assert np.array_equal(model.decision_function(x[:16]), loaded.decision_function(x[:16]))
    summary = {
        "choice_groups": len(starts) - 1,
        "pairwise_examples": len(labels),
        "training_choice_accuracy": round(group_correct / (len(starts) - 1), 4),
        "weight_norm": round(float(np.linalg.norm(model.coef_)), 4),
        "checkpoint_reload_identical": True,
    }
    Path("artifacts/pairwise_training_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
