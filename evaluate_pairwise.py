"""Held-out evaluation of the pairwise ranker on the same benchmark seeds."""

import json
from pathlib import Path
import pickle

from benchmark import MATCHUPS, SearchPolicy, report_matches, run_match
from pairwise_bc import PairwisePolicy


def main():
    with Path("artifacts/pairwise_bc.pkl").open("rb") as file:
        checkpoint = pickle.load(file)
    assert checkpoint["table"] == "client160635007_20261103"
    policy = PairwisePolicy(checkpoint["model"])
    results = []
    for matchup in MATCHUPS:
        for seed in (101, 102):
            row = run_match(seed, matchup, policy, SearchPolicy(180, 3))
            results.append(row)
            print("pairwise", matchup, seed, "winner", row["winner"], "seconds", round(row["wall_seconds"], 2), flush=True)
    summary = report_matches(results, "artifacts/benchmark_pairwise.json")
    Path("artifacts/benchmark_pairwise_summary.json").write_text(json.dumps(summary, indent=2))
    losses = [r for r in results if r["winner"] == 1 and not r["red_search_snapshot_failures"]][:3]
    lines = []
    for row in losses:
        lines.append(f"LOSS: pairwise vs {row['matchup']} search, seed {row['seed']}; HP difference {row['tower_hp_difference']}")
        for event in row["trace"]:
            if "tower_damage_taken" in event:
                lines.append(f"  t{event['tick']}: our towers took {event['tower_damage_taken']} damage; HP {event['tower_hp']}")
            else:
                lines.append(f"  t{event['tick']}: {'our' if event['team'] == 0 else 'opp'} {event['kind']} {event['card']} at ({event['x']},{event['y']})")
        lines.append("")
    Path("artifacts/loss_traces_pairwise.txt").write_text("\n".join(lines))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
