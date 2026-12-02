"""Check PPO pilot integrity, sampled legality, and actual parameter changes."""
import argparse
from collections import Counter
import __main__
import json
from pathlib import Path

import torch

from ppo_warmstart import PositionMask, SOURCE, SOURCE_SHA256, digest

# Rollouts were serialized by ppo_warmstart.py as __main__.PositionMask.
__main__.PositionMask = PositionMask


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    args = p.parse_args()
    directory = args.run_dir
    plan = json.loads((directory / "manifest.json").read_text())
    assert digest(SOURCE) == digest(directory / "v862_untrained_copy.pt") == SOURCE_SHA256
    probe = json.loads((directory / "copy_probe.json").read_text())
    assert probe["full_match_nonwait_decisions"] > 0
    checkpoints = [torch.load(directory / name, map_location="cpu", weights_only=True)
                   for name in ("v862_untrained_copy.pt", "batch1.pt", "batch2.pt")]
    differences = []
    for left, right in zip(checkpoints, checkpoints[1:]):
        changed = [k for k in left if k.startswith("net.") and torch.is_tensor(left[k])
                   and not torch.equal(left[k], right[k])]
        assert changed and all(k.startswith(("net.card_head", "net.ability_head", "net.pos_head"))
                               for k in changed)
        differences.append({"changed_head_tensors": len(changed), "changed_encoder_tensors": 0,
                            "max_abs_change": max(float((right[k].float()-left[k].float()).abs().max())
                                                  for k in changed)})
    actions = Counter()
    illegal = 0
    rollouts = list(directory.glob("batch*_game*_rollout.pt"))
    for path in rollouts:
        saved = torch.load(path, map_location="cpu", weights_only=False)
        for t in saved["trajectory"]:
            a = t["action"]
            actions["wait" if a == 0 else "ability" if a >= 5 else "card_placement"] += 1
            illegal += int(a > 0 and not t["mask"][a])
            if 1 <= a <= 4:
                illegal += int(not t["posmask"].mask[t["posmask"].selected])
    assert len(rollouts) == len(plan["training"]) and illegal == 0
    train_rows = [json.loads(line) for line in (directory / "train_games.jsonl").open()]
    eval_rows = [json.loads(line) for line in (directory / "eval_games.jsonl").open()]
    assert len(train_rows) == len(plan["training"]) == len(set(
        (r["seed"], r["matchup"], r["seat"], r["opponent_policy"]) for r in train_rows))
    assert len(eval_rows) == 2*len(plan["evaluation"]) == len(set(
        (r["seed"], r["matchup"], r["seat"], r["policy"]) for r in eval_rows))
    updates = [json.loads((directory / f"batch{i}_update.json").read_text()) for i in (1, 2)]
    assert all(u["ratio_max_deviation_before_update"] < 1e-4 and
               u["gradient_norm_max"] < float("inf") for u in updates)
    result = {
        "pass": True,
        "source_and_copy_sha256": SOURCE_SHA256,
        "copy_full_match_compared_decisions": probe["full_match_compared_decisions"],
        "copy_full_match_nonwait_decisions": probe["full_match_nonwait_decisions"],
        "training_games": len(train_rows), "evaluation_games": len(eval_rows),
        "sampled_actions": actions, "illegal_sampled_actions": illegal,
        "updates": updates, "weight_changes": differences,
        "training_execution_lags_by_team": [
            sorted({lag for r in train_rows for lag in r["execution_lag"][team]})
            for team in (0, 1)],
        "evaluation_execution_lags_by_team": [
            sorted({lag for r in eval_rows for lag in r["execution_lag"][team]})
            for team in (0, 1)],
    }
    assert result["training_execution_lags_by_team"] == [[30], [30]]
    assert result["evaluation_execution_lags_by_team"] == [[30], [30]]
    target = directory / "integrity.json"
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(target, "PASS", actions, differences)


if __name__ == "__main__":
    main()
