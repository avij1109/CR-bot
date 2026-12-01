"""Matched whole-match CPU pilot against a fixed held-out search opponent."""

import json
from pathlib import Path
import pickle

from benchmark import MATCHUPS, SearchPolicy, run_match
from shared_policy import FEATURE_SCHEMA, SharedPolicy, legal_actions
from two_stage_bc import TwoStagePolicy


SEEDS = (501, 502)


class CountedPolicy:
    def __init__(self, policy):
        self.policy = policy
        self.decisions = self.plays = self.waits_with_legal = 0
        self.card_plays = {}

    def choose(self, battle, team, catalogue, rng, observation=None):
        available = len(legal_actions(battle, team)) > 1
        action = self.policy.choose(battle, team, catalogue, rng, observation)
        self.decisions += 1
        self.plays += action is not None
        self.waits_with_legal += action is None and available
        if action is not None:
            name = "ability" if action[1] >= 4 else catalogue[observation["our_hand"][action[1]]][0]
            self.card_plays[name] = self.card_plays.get(name, 0) + 1
        return action


def summarize(rows):
    summary = {}
    for policy in ("current_hog_checkpoint", "shared_pilot"):
        policy_rows = [row for row in rows if row["policy"] == policy]
        clean = [row for row in policy_rows if not row["red_search_snapshot_failures"] and not row["blue_search_snapshot_failures"]]
        card_plays = {}
        for row in clean:
            for card, count in row["card_plays"].items():
                card_plays[card] = card_plays.get(card, 0) + count
        summary[policy] = {
            "matches": len(policy_rows), "clean": len(clean),
            "wins": sum(row["winner"] == 0 for row in clean),
            "losses": sum(row["winner"] == 1 for row in clean),
            "draws": sum(row["winner"] not in (0, 1) for row in clean),
            "decisions": sum(row["decisions"] for row in clean),
            "plays": sum(row["plays"] for row in clean),
            "waits": sum(row["decisions"] - row["plays"] for row in clean),
            "waits_with_legal_play": sum(row["waits_with_legal_play"] for row in clean),
            "play_fraction": round(sum(row["plays"] for row in clean) / sum(row["decisions"] for row in clean), 4),
            "card_plays": card_plays,
            "mean_tower_hp_difference": round(sum(row["tower_hp_difference"] for row in clean) / len(clean)) if clean else None,
            "by_matchup": {},
        }
        for matchup in MATCHUPS:
            group = [row for row in clean if row["matchup"] == matchup]
            summary[policy]["by_matchup"][matchup] = {
                "wins": sum(row["winner"] == 0 for row in group),
                "losses": sum(row["winner"] == 1 for row in group),
                "mean_tower_hp_difference": round(sum(row["tower_hp_difference"] for row in group) / len(group)) if group else None,
                "plays": sum(row["plays"] for row in group),
                "decisions": sum(row["decisions"] for row in group),
                "waits_with_legal_play": sum(row["waits_with_legal_play"] for row in group),
            }
    return summary


def main():
    with Path("artifacts/two_stage_bc_hog_v2.pkl").open("rb") as file:
        old = pickle.load(file)
    with Path("artifacts/shared_policy_pilot.pkl").open("rb") as file:
        new = pickle.load(file)
    assert new["feature_schema"] == FEATURE_SCHEMA
    rows = []
    for matchup in MATCHUPS:
        for seed in SEEDS:
            for name in ("current_hog_checkpoint", "shared_pilot"):
                base = TwoStagePolicy(old["trigger"], old["ranker"], old["threshold"]) if name == "current_hog_checkpoint" else SharedPolicy(new["model"])
                counted = CountedPolicy(base)
                result = run_match(seed, matchup, counted, SearchPolicy(120, 3))
                row = {key: value for key, value in result.items() if key not in ("examples", "trace")}
                row.update({"policy": name, "decisions": counted.decisions, "plays": counted.plays,
                            "waits_with_legal_play": counted.waits_with_legal,
                            "card_plays": counted.card_plays})
                rows.append(row)
                print(name, matchup, seed, "winner", row["winner"], "plays", row["plays"], "decisions", row["decisions"], "seconds", round(row["wall_seconds"], 1), flush=True)
    pairs = {(row["matchup"], row["seed"], row["policy"]) for row in rows}
    assert len(rows) == len(pairs) == len(MATCHUPS) * len(SEEDS) * 2
    output = Path("artifacts/shared_pilot_matches.json")
    output.write_text(json.dumps(rows, indent=2))
    summary = summarize(rows)
    Path("artifacts/shared_pilot_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
