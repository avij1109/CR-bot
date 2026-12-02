"""Verify and summarize the fixed, matched PPO warm-start evaluation."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

from benchmark import OUR
from royalefish_pilot import ALL_MATCHUPS

POLICIES = ("frozen_v862", "ppo_batch2")


def ending(row):
    if not row["final_game_over"]:
        return "tick_cap"
    if row["tick"] > row["final_regular_ticks"] + row["final_overtime_ticks"]:
        return "tiebreak"
    if row["tick"] > row["final_regular_ticks"]:
        return "overtime"
    return "regulation"


def summarize(rows, plan):
    expected = {(seed, matchup, seat, policy)
                for seed, matchup, seat in plan["evaluation"] for policy in POLICIES}
    actual = [(r["seed"], r["matchup"], r["seat"], r["policy"]) for r in rows]
    counts = Counter(actual)
    bad = [r for r in rows if r.get("delay_ticks") != 30 or
           r.get("royalesim_version") != "0.1.59" or
           r.get("card_table") != "cards-160635007-20261103.1" or
           r.get("our_deck_forms") != [list(x) for x in OUR] or
           r.get("opponent_deck_forms") != [list(x) for x in ALL_MATCHUPS[r["matchup"]]] or
           r.get("observation_mode") != "visible_proxy" or
           r.get("opponent_policy") != "SearchPolicy(horizon=120,positions=3)" or
           r.get("opponent_snapshot_failures") or
           any(sorted(set(lags)) != [30] for lags in r["execution_lag"])]
    assert set(actual) == expected and len(rows) == len(expected)
    assert all(n == 1 for n in counts.values()) and not bad
    pairs = defaultdict(dict)
    for r in rows:
        pairs[(r["seed"], r["matchup"], r["seat"])][r["policy"]] = r
    outcome_score = {"win": 1, "draw": 0, "loss": -1}
    report = {"rows": len(rows), "unique": len(counts), "paired_seats": len(pairs),
              "delay_execution_verified": True, "policies": {}, "paired": {}, "matchups": {},
              "logbait_losses": []}
    for name in POLICIES:
        games = [r for r in rows if r["policy"] == name]
        report["policies"][name] = {
            "wdl": {result: sum(r["result"] == result for r in games)
                    for result in ("win", "draw", "loss")},
            "mean_tower_hp_difference": round(mean(r["tower_hp_difference"] for r in games), 1),
            "mean_crown_difference": round(mean(
                r["crowns_by_team"][r["seat"]] - r["crowns_by_team"][1-r["seat"]] for r in games), 2),
            "mean_weakest_princess_hp": round(mean(
                min(r["tower_hp_by_team"][r["seat"]][1:]) for r in games), 1),
            "overtime_endings": Counter(ending(r) for r in games),
            "graveyard_plays": sum(r["gy_plays"][r["seat"]] for r in games),
            "poison_plays": sum(r["poison_plays"][r["seat"]] for r in games),
            "wait_rate": round(sum(r["learner_waits"] for r in games) /
                               sum(r["learner_decisions"] for r in games), 4),
            "rejected_commands": sum(r["rejected"][r["seat"]] for r in games),
            "runtime_seconds": round(sum(r["wall_seconds"] for r in games), 1),
        }
    for matchup in sorted({k[1] for k in pairs}):
        selected = [v for k, v in pairs.items() if k[1] == matchup]
        report["matchups"][matchup] = {
            name: {
                "wdl": {result: sum(p[name]["result"] == result for p in selected)
                        for result in ("win", "draw", "loss")},
                "mean_hp": round(mean(p[name]["tower_hp_difference"] for p in selected), 1),
            } for name in POLICIES
        }
        report["matchups"][matchup]["paired_hp_trained_minus_frozen"] = round(mean(
            p["ppo_batch2"]["tower_hp_difference"] - p["frozen_v862"]["tower_hp_difference"]
            for p in selected), 1)
    changes = Counter()
    for p in pairs.values():
        old, new = p["frozen_v862"], p["ppo_batch2"]
        delta = outcome_score[new["result"]] - outcome_score[old["result"]]
        changes["improved" if delta > 0 else "regressed" if delta < 0 else "tied"] += 1
    report["paired"] = {
        "outcomes": changes,
        "tower_hp_trained_minus_frozen_mean": round(mean(
            p["ppo_batch2"]["tower_hp_difference"] - p["frozen_v862"]["tower_hp_difference"]
            for p in pairs.values()), 1),
        "crown_diff_trained_minus_frozen_mean": round(mean(
            (p["ppo_batch2"]["crowns_by_team"][p["ppo_batch2"]["seat"]] -
             p["ppo_batch2"]["crowns_by_team"][1-p["ppo_batch2"]["seat"]]) -
            (p["frozen_v862"]["crowns_by_team"][p["frozen_v862"]["seat"]] -
             p["frozen_v862"]["crowns_by_team"][1-p["frozen_v862"]["seat"]])
            for p in pairs.values()), 2),
        "weakest_princess_hp_trained_minus_frozen_mean": round(mean(
            min(p["ppo_batch2"]["tower_hp_by_team"][p["ppo_batch2"]["seat"]][1:]) -
            min(p["frozen_v862"]["tower_hp_by_team"][p["frozen_v862"]["seat"]][1:])
            for p in pairs.values()), 1),
    }
    for r in rows:
        if r["matchup"] == "logbait_variant" and r["result"] == "loss":
            report["logbait_losses"].append({
                "policy": r["policy"], "seed": r["seed"], "seat": r["seat"],
                "crowns": [r["crowns_by_team"][r["seat"]], r["crowns_by_team"][1-r["seat"]]],
                "tower_hp_difference": r["tower_hp_difference"],
                "weakest_princess_hp": min(r["tower_hp_by_team"][r["seat"]][1:]),
                "ending": ending(r), "tick": r["tick"],
                "rejected": r["rejected"][r["seat"]],
            })
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    args = p.parse_args()
    plan = json.loads((args.run_dir / "manifest.json").read_text())
    rows = [json.loads(line) for line in (args.run_dir / "eval_games.jsonl").open()]
    import hashlib
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    expected_hashes = {"frozen_v862": sha(args.run_dir / "v862_untrained_copy.pt"),
                       "ppo_batch2": sha(args.run_dir / "batch2.pt")}
    assert all(r.get("checkpoint_sha256") == expected_hashes[r["policy"]] for r in rows)
    report = summarize(rows, plan)
    target = args.run_dir / "evaluation_summary.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(target)
    print("paired outcomes", report["paired"])
    for k, v in report["matchups"].items():
        print(k, v)
    print("logbait losses", report["logbait_losses"])


if __name__ == "__main__":
    main()
