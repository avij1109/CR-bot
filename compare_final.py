"""Verify matched final evaluation and summarize each whole-match pairing."""

import json
from pathlib import Path

from benchmark import MATCHUPS


def main():
    root = Path("artifacts")
    tag = "final201_205"
    manifests = [json.loads((root / name).read_text()) for name in (
        f"benchmark_two_stage_{tag}_manifest.json", f"benchmark_manifest_{tag}.json"
    )]
    for key in ("seed_start", "seeds", "matchups", "opponent_horizon", "opponent_positions", "command_delay_ticks", "card_table"):
        assert manifests[0][key] == manifests[1][key], f"manifest mismatch: {key}"
    assert manifests[0]["seed_start"] == 201 and manifests[0]["seeds"] == 5
    reports = {}
    for policy in ("two_stage", "teacher_search"):
        rows = json.loads((root / f"benchmark_{policy}_{tag}.json").read_text())
        report = {(row["matchup"], row["seed"]): row for row in rows}
        assert len(report) == len(rows), f"duplicate match for {policy}"
        reports[policy] = report
    expected = {(matchup, seed) for matchup in MATCHUPS for seed in range(201, 206)}
    assert all(set(report) == expected for report in reports.values()), "unmatched matchup-seed pairs"
    paired = []
    for matchup, seed in sorted(expected):
        clone, teacher = (reports[name][(matchup, seed)] for name in ("two_stage", "teacher_search"))
        assert not clone["blue_search_snapshot_failures"] and not clone["red_search_snapshot_failures"]
        assert not teacher["blue_search_snapshot_failures"] and not teacher["red_search_snapshot_failures"]
        paired.append({"matchup": matchup, "seed": seed,
                       "clone_win": clone["winner"] == 0, "teacher_win": teacher["winner"] == 0,
                       "clone_tower_hp_difference": clone["tower_hp_difference"],
                       "teacher_tower_hp_difference": teacher["tower_hp_difference"]})
    summary = {}
    for matchup in MATCHUPS:
        rows = [row for row in paired if row["matchup"] == matchup]
        summary[matchup] = {
            "matches": len(rows), "clone_wins": sum(row["clone_win"] for row in rows),
            "teacher_wins": sum(row["teacher_win"] for row in rows),
            "mean_clone_tower_hp_difference": round(sum(row["clone_tower_hp_difference"] for row in rows) / len(rows)),
            "mean_teacher_tower_hp_difference": round(sum(row["teacher_tower_hp_difference"] for row in rows) / len(rows)),
        }
    runtime = {}
    for name, report in reports.items():
        rows = list(report.values())
        ticks = sum(row["tick"] for row in rows)
        seconds = sum(row["wall_seconds"] for row in rows)
        runtime[name] = {
            "matches": len(rows), "simulated_ticks": ticks,
            "sum_match_wall_seconds": round(seconds, 2),
            "simulated_ticks_per_match_wall_second": round(ticks / seconds, 1),
            "snapshot_rebuilds": sum(len(row["blue_search_snapshot_rebuilds"]) + len(row["red_search_snapshot_rebuilds"]) for row in rows),
        }
    result = {"matched_clean_pairs": len(paired), "opponent": {"horizon": 120, "positions": 3},
              "by_matchup": summary, "runtime": runtime, "paired_matches": paired}
    (root / "benchmark_final_comparison.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "paired_matches"}, indent=2))


if __name__ == "__main__":
    main()
