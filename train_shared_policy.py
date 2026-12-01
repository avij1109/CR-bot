"""Train one nonlinear action-value model across the corrected deck."""

import json
from pathlib import Path
import pickle

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit

from shared_policy import CARD_NAMES, FEATURE_SCHEMA


def sample_weights(x, y, groups):
    weights = np.zeros(len(y), dtype=np.float32)
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        weights[indices] = 1 / len(indices)
        top = y[indices] >= np.quantile(y[indices], 0.95)
        weights[indices[top]] *= 8
        weights[indices[x[indices, 10] == 1]] *= 4
    return weights


def group_decisions(model, x, y, groups):
    rows = []
    predicted = model.predict(x)
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        chosen = indices[int(np.argmax(predicted[indices]))]
        best = float(y[indices].max())
        rows.append({"group": str(group), "teacher_play": best > 0,
                     "model_play": bool(x[chosen, 10] == 0),
                     "regret": round(best - float(y[chosen]), 4)})
    return rows


def main():
    source = np.load("artifacts/shared_examples.npz")
    collection = json.loads(Path("artifacts/shared_examples.json").read_text())
    assert str(source["feature_schema"]) == FEATURE_SCHEMA
    x, y, groups = source["features"], source["advantages"] / 1000, source["group_ids"]
    assert x.shape[1] == 37 and len(x) == len(y) == len(groups)
    coverage = {name: {"candidate_rows": int((x[:, 12 + i] == 1).sum()),
                       "source_groups": len(set(groups[x[:, 12 + i] == 1]))} for i, name in enumerate(CARD_NAMES)}
    assert all(row["candidate_rows"] > 0 and row["source_groups"] >= 2 for row in coverage.values()), coverage
    assert int((x[:, 10] == 1).sum()) == len(set(groups)), "one wait action required per state"
    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=7)
    train, validation = next(split.split(x, y, groups))
    parameters = dict(max_iter=120, max_depth=6, min_samples_leaf=25,
                      learning_rate=0.08, l2_regularization=10.0, random_state=0)
    validator = HistGradientBoostingRegressor(**parameters)
    validator.fit(x[train], y[train], sample_weight=sample_weights(x[train], y[train], groups[train]))
    decisions = group_decisions(validator, x[validation], y[validation], groups[validation])
    validation_mae = float(np.mean(np.abs(validator.predict(x[validation]) - y[validation])))
    model = HistGradientBoostingRegressor(**parameters)
    model.fit(x, y, sample_weight=sample_weights(x, y, groups))
    checkpoint = {"model": model, "feature_schema": FEATURE_SCHEMA,
                  "card_names": CARD_NAMES, "grid_step_millitile": 1000,
                  "teacher_horizon_ticks": collection["horizon"], "target_scale": 1000,
                  "train_groups": sorted(set(str(group) for group in groups))}
    path = Path("artifacts/shared_policy_pilot.pkl")
    with path.open("wb") as file:
        pickle.dump(checkpoint, file)
    with path.open("rb") as file:
        loaded = pickle.load(file)
    assert np.array_equal(model.predict(x[:32]), loaded["model"].predict(x[:32]))
    summary = {
        "feature_schema": FEATURE_SCHEMA, "candidate_rows": len(y),
        "teacher_horizon_ticks": collection["horizon"],
        "whole_state_groups": len(set(groups)), "card_coverage": coverage,
        "training_wait_rows": int((x[:, 10] == 1).sum()),
        "training_ability_rows": int((x[:, 11] == 1).sum()),
        "validation_groups": sorted(set(str(group) for group in groups[validation])),
        "validation_mae_scaled_advantage": round(validation_mae, 4),
        "validation_mean_choice_regret_scaled": round(sum(row["regret"] for row in decisions) / len(decisions), 4),
        "validation_teacher_play_count": sum(row["teacher_play"] for row in decisions),
        "validation_model_play_count": sum(row["model_play"] for row in decisions),
        "validation_decisions": decisions,
        "checkpoint_reload_identical": True,
    }
    Path("artifacts/shared_training_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({key: value for key, value in summary.items() if key not in ("card_coverage", "validation_decisions")}, indent=2))


if __name__ == "__main__":
    main()
