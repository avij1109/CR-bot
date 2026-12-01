"""Summarize incrementally written, matched RoyaleFish pilot games."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean, median


def summarize(rows):
    clean = [r for r in rows if "error" not in r and not r.get("opponent_snapshot_failures")]
    groups = defaultdict(list)
    for r in clean:
        groups[(r["delay_ticks"], r["matchup"], r["policy"])].append(r)
    report = {"games_total": len(rows), "games_clean": len(clean), "errors": [r for r in rows if "error" in r],
              "snapshot_failure_games": len(rows) - len(clean) - sum("error" in r for r in rows),
              "groups": {}, "totals": {}, "paired": {}}
    for (delay, matchup, policy), games in sorted(groups.items()):
        key = f"delay{delay}/{matchup}/{policy}"
        report["groups"][key] = {
            "games": len(games), "wdl": dict(Counter(r["result"] for r in games)),
            "tower_hp_difference_mean": round(mean(r["tower_hp_difference"] for r in games), 1),
            "tower_hp_difference_median": round(median(r["tower_hp_difference"] for r in games), 1),
            "graveyard_plays": sum(r["gy_plays"][r["seat"]] for r in games),
            "poison_plays": sum(r["poison_plays"][r["seat"]] for r in games),
            "wait_rate_mean": round(mean(r["wait_rate"] for r in games), 4),
            "rejected_actions": sum(r["rejected"][r["seat"]] for r in games),
            "runtime_seconds": round(sum(r["wall_seconds"] for r in games), 1),
            "runtime_seconds_per_game": round(mean(r["wall_seconds"] for r in games), 1),
            "observed_execution_lags": sorted({lag for r in games for team_lags in r["execution_lag"] for lag in team_lags}),
            "sample_spawns": sum(s["spawn_tick"] is not None for r in games for s in r["sample_deployments"]),
        }
    for delay in sorted({r["delay_ticks"] for r in clean}):
        for policy in sorted({r["policy"] for r in clean}):
            games = [r for r in clean if r["delay_ticks"] == delay and r["policy"] == policy]
            if not games:
                continue
            report["totals"][f"delay{delay}/{policy}"] = {
                "games": len(games), "wdl": dict(Counter(r["result"] for r in games)),
                "tower_hp_difference_mean": round(mean(r["tower_hp_difference"] for r in games), 1),
                "graveyard_plays": sum(r["gy_plays"][r["seat"]] for r in games),
                "poison_plays": sum(r["poison_plays"][r["seat"]] for r in games),
                "wait_rate_mean": round(mean(r["wait_rate"] for r in games), 4),
                "rejected_actions": sum(r["rejected"][r["seat"]] for r in games),
                "runtime_seconds": round(sum(r["wall_seconds"] for r in games), 1),
            }
    report["timing"] = {}
    for delay in sorted({r["delay_ticks"] for r in clean}):
        games = [r for r in clean if r["delay_ticks"] == delay]
        lags_by_team = [sorted({lag for r in games for lag in r["execution_lag"][team]}) for team in (0, 1)]
        samples = [s for r in games for s in r["sample_deployments"]]
        spawned = [s for s in samples if s["spawn_tick"] is not None]
        ready = [s for s in samples if s["ready_tick"] is not None]
        report["timing"][f"delay{delay}"] = {
            "execution_lags_by_team": lags_by_team,
            "spawns_with_exact_plus_one": sum(s["spawn_tick"] == s["execution_tick"] + 1 for s in spawned),
            "spawns_sampled": len(spawned),
            "ready_ticks_minus_execution": sorted({s["ready_tick"] - s["execution_tick"] for s in ready}),
        }
    pairs = defaultdict(dict)
    for r in clean:
        pairs[(r["seed"], r["matchup"], r["seat"], r["delay_ticks"])][r["policy"]] = r
    for delay in sorted({r["delay_ticks"] for r in clean}):
        for matchup in sorted({r["matchup"] for r in clean}):
            ready = [p for k,p in pairs.items() if k[3] == delay and k[1] == matchup and {"royalefish", "shared"} <= p.keys()]
            if ready:
                diffs = [p["royalefish"]["tower_hp_difference"] - p["shared"]["tower_hp_difference"] for p in ready]
                report["paired"][f"delay{delay}/{matchup}"] = {"pairs": len(diffs), "rf_minus_shared_tower_hp_mean": round(mean(diffs), 1),
                                                            "rf_minus_shared_tower_hp_median": round(median(diffs), 1),
                                                            "rf_better_hp_pairs": sum(x > 0 for x in diffs)}
        ready = [p for k,p in pairs.items() if k[3] == delay and {"royalefish", "shared"} <= p.keys()]
        if ready:
            diffs = [p["royalefish"]["tower_hp_difference"] - p["shared"]["tower_hp_difference"] for p in ready]
            report["paired"][f"delay{delay}/all"] = {"pairs": len(diffs), "rf_minus_shared_tower_hp_mean": round(mean(diffs), 1),
                                                       "rf_minus_shared_tower_hp_median": round(median(diffs), 1),
                                                       "rf_better_hp_pairs": sum(x > 0 for x in diffs)}
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    args = p.parse_args()
    rows = [json.loads(line) for line in args.input.open()]
    result = summarize(rows)
    target = args.input.with_name("pilot_summary.json")
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(target)
    print("games", result["games_clean"], "/", result["games_total"], "errors", len(result["errors"]))
    for k,v in result["groups"].items():
        print(k, v["games"],v["wdl"], "hp",v["tower_hp_difference_mean"], "GY",v["graveyard_plays"], "Poison",v["poison_plays"],
              "wait",v["wait_rate_mean"], "reject",v["rejected_actions"], "sec",v["runtime_seconds"])
    for k,v in result["totals"].items():
        print("total",k,v)
    for k,v in result["paired"].items():
        print("paired",k,v)


if __name__ == "__main__":
    main()
