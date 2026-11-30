"""Evaluate the two-stage clone on fixed seeds against search or a weak script."""

import argparse
import json
from pathlib import Path
import pickle

from benchmark import MATCHUPS, Scripted, SearchPolicy, report_matches, run_match
from two_stage_bc import TwoStagePolicy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--opponent", choices=("search", "scripted"), default="search")
    parser.add_argument("--seed-start", type=int, default=101)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--tag", default="", help="output suffix for a separate evaluation run")
    parser.add_argument("--opponent-horizon", type=int, default=180)
    parser.add_argument("--opponent-positions", type=int, default=3)
    args = parser.parse_args()
    with Path("artifacts/two_stage_bc.pkl").open("rb") as file:
        checkpoint = pickle.load(file)
    assert checkpoint["table"] == "client160635007_20261103"
    policy = TwoStagePolicy(checkpoint["trigger"], checkpoint["ranker"], checkpoint["threshold"])
    results = []
    for matchup in MATCHUPS:
        for seed in range(args.seed_start, args.seed_start + args.seeds):
            row = run_match(seed, matchup, policy, SearchPolicy(args.opponent_horizon, args.opponent_positions) if args.opponent == "search" else Scripted())
            results.append(row)
            print("two_stage", args.opponent, matchup, seed, "winner", row["winner"], "seconds", round(row["wall_seconds"], 2), flush=True)
    suffix = "two_stage" if args.opponent == "search" else "two_stage_vs_scripted"
    if args.tag:
        suffix += f"_{args.tag}"
    Path(f"artifacts/benchmark_{suffix}_manifest.json").write_text(json.dumps({
        "seed_start": args.seed_start, "seeds": args.seeds, "matchups": list(MATCHUPS),
        "opponent": args.opponent, "opponent_horizon": args.opponent_horizon,
        "opponent_positions": args.opponent_positions, "command_delay_ticks": 5,
        "card_table": checkpoint["table"],
    }, indent=2))
    summary = report_matches(results, f"artifacts/benchmark_{suffix}.json")
    Path(f"artifacts/benchmark_{suffix}_summary.json").write_text(json.dumps(summary, indent=2))
    losses = [r for r in results if r["winner"] == 1 and not r["red_search_snapshot_failures"]][:3]
    lines = []
    for row in losses:
        lines.append(f"LOSS: two-stage vs {row['matchup']} search, seed {row['seed']}; HP difference {row['tower_hp_difference']}")
        for event in row["trace"]:
            if "tower_damage_taken" in event:
                lines.append(f"  t{event['tick']}: our towers took {event['tower_damage_taken']} damage; HP {event['tower_hp']}")
            else:
                lines.append(f"  t{event['tick']}: {'our' if event['team'] == 0 else 'opp'} {event['kind']} {event['card']} at ({event['x']},{event['y']})")
        lines.append("")
    Path(f"artifacts/loss_traces_{suffix}.txt").write_text("\n".join(lines))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
