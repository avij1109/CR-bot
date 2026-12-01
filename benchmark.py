"""Small CPU-only RoyaleSim benchmark and search-teacher imitation baseline.

The search policies are local reference opponents, not validated human-strength
players. Training and evaluation use disjoint match seeds and whole matches.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import royalesim
from sklearn.linear_model import LogisticRegression

from visible_tracker import VisibleTracker


TABLE = "client160635007_20261103"
FEATURE_SCHEMA = "hog_relative_v2"
SCALE = royalesim.SUBTILE_PER_MILLITILE
OUR = [("Graveyard", 0), ("Poison", 0), ("Knight", 1), ("IceWizard", 2), ("FirespiritHut", 1), ("Skeletons", 0), ("GoblinHut", 0), ("BarbLog", 0)]
MATCHUPS = {
    "mirror": OUR,
    "hog": [("Cannon", 1), ("Fireball", 0), ("HogRider", 0), ("IceGolemite", 0), ("IceSpirits", 0), ("Musketeer", 2), ("Skeletons", 1), ("Log", 0)],
    "golem": [("Arrows", 0), ("Bomber", 0), ("AngryBarbarians", 1), ("Golem", 0), ("MiniPekka", 2), ("DarkWitch", 0), ("Phoenix", 0), ("Zap", 1)],
    "graveyard": [("Arrows", 0), ("Bowler", 2), ("Giant", 0), ("Snowball", 1), ("Graveyard", 0), ("SkeletonWarriors", 0), ("Witch", 1), ("MiniSparkys", 0)],
}
ARTIFACTS = Path("artifacts")


def make_battle(seed, matchup, delay=5):
    b = royalesim.Battle(card_names=None, slot_of_k=[[0, 1, 2], [0, 1, 2]], calibration_overrides={"cards.CARD_TABLE": json.dumps(TABLE)})
    rows = json.loads(b.catalogue_json())
    ids = {row[0]: i for i, row in enumerate(rows)}
    decks = [OUR, MATCHUPS[matchup]]
    b.set_command_delay_ticks(delay, delay)
    b.reset(
        seed=seed, decks=[[ids[name] for name, _ in deck] for deck in decks],
        forms=[[form for _, form in deck] for deck in decks],
        shuffle=1, start_tick=0, elixir_milli=[5000, 5000], tower_hp=None, spawns=[],
    )
    return b, ids, {i: row for i, row in enumerate(rows)}


def state(b):
    return json.loads(b.state_json())


def own_half_y(team):
    return 10000 if team == 0 else 22000


def candidate_actions(b, team, catalogue, limit=3):
    s = state(b)
    hand = s["players"][team]["hand"]
    hidden = set(b.hidden_uids())
    enemies = [e for e in s["entities"] if e[1] != team and e[3] >= 0 and e[4] == -1 and e[0] not in hidden]
    enemies.sort(key=lambda e: e[6] if team == 0 else 32000 * SCALE - e[6])
    pressure_x = enemies[0][5] // SCALE if enemies else 3500
    pressure_x = 3500 if pressure_x < 6500 else 14500 if pressure_x > 11500 else 9000
    enemy_y = enemies[0][6] // SCALE if enemies else (25500 if team == 0 else 6500)
    defensive_y = max(4000, min(14500, enemy_y - 1800)) if team == 0 else min(28000, max(17500, enemy_y + 1800))
    points = []
    for slot, card_id in enumerate(hand):
        if card_id < 0:
            continue
        name = catalogue[card_id][0]
        if name in ("Graveyard", "Poison", "Fireball", "Arrows", "Zap", "Snowball", "Lightning", "Rocket"):
            options = [(3500, 25500 if team == 0 else 6500), (14500, 25500 if team == 0 else 6500)]
            if enemies:
                options.insert(0, (pressure_x, enemy_y))
        elif catalogue[card_id][8] == "BUILDING":
            options = [(9000, own_half_y(team)), (pressure_x, own_half_y(team)), (pressure_x, defensive_y)]
        elif name in ("BarbLog", "Log", "GoblinBarrel"):
            options = [(pressure_x, defensive_y), (3500, 14500 if team == 0 else 17500), (14500, 14500 if team == 0 else 17500)]
        else:
            options = [(pressure_x, defensive_y), (3500, 13500 if team == 0 else 18500), (14500, 13500 if team == 0 else 18500)]
        added = 0
        for x, y in dict.fromkeys(options):
            command = (team, slot, x * SCALE, y * SCALE)
            if royalesim.DEPLOY_REASONS[b.check_deploy(*command)] == "OK":
                points.append(command)
                added += 1
                if added >= limit:
                    break
    ability = (team, royalesim.HAND_SIZE, 0, 0)
    if royalesim.DEPLOY_REASONS[b.check_deploy(*ability)] == "OK":
        points.append(ability)
    return points


def score_state(b, team):
    s = state(b)
    own, opp = s["players"][team], s["players"][1 - team]
    towers = sum(own["tower_hp"]) - sum(opp["tower_hp"])
    material = sum((1 if e[1] == team else -1) * e[7] for e in s["entities"] if e[3] >= 0)
    mana = own["elixir_milli"] - opp["elixir_milli"]
    crown = (own["crowns"] - opp["crowns"]) * 3000
    return towers + 0.13 * material + 0.06 * mana + crown


class SearchPolicy:
    def __init__(self, horizon=120, positions=2):
        self.horizon = horizon
        self.positions = positions
        self.snapshot_failures = []
        self.snapshot_rebuilds = []
        self.rebuild_fn = None

    def choose(self, b, team, catalogue, rng, observation=None):
        options = [None] + candidate_actions(b, team, catalogue, self.positions)
        snapshot = b.save()
        best, best_score = None, float("-inf")
        branch = royalesim.Battle(card_names=None, slot_of_k=[[0, 1, 2], [0, 1, 2]], calibration_overrides={"cards.CARD_TABLE": json.dumps(TABLE)})
        for command in options:
            try:
                branch.load(snapshot)
            except ValueError:
                # Some snapshots fail when loaded over a branch with a
                # different entity table. Retry into a fresh Battle before
                # declaring the current match unscorable.
                branch = royalesim.Battle(card_names=None, slot_of_k=[[0, 1, 2], [0, 1, 2]], calibration_overrides={"cards.CARD_TABLE": json.dumps(TABLE)})
                try:
                    branch.load(snapshot)
                except ValueError as error:
                    directory = ARTIFACTS / "snapshot_failures"
                    directory.mkdir(parents=True, exist_ok=True)
                    digest = hashlib.sha256(snapshot).hexdigest()[:12]
                    sample = directory / f"tick_{state(b)['tick']}_{digest}.bin"
                    if not sample.exists():
                        sample.write_bytes(snapshot)
                    try:
                        assert self.rebuild_fn is not None
                        branch = self.rebuild_fn()
                        assert branch.state_hash() == b.state_hash()
                        self.snapshot_rebuilds.append(state(b)["tick"])
                    except (AssertionError, ValueError, RuntimeError) as rebuild_error:
                        self.snapshot_failures.append({"tick": state(b)["tick"], "load_error": str(error), "rebuild_error": str(rebuild_error)})
                        return Scripted().choose(b, team, catalogue, rng, observation)
            branch.step([] if command is None else [command], self.horizon)
            value = score_state(branch, team)
            if value > best_score:
                best, best_score = command, value
        return best


class RandomLegal:
    def choose(self, b, team, catalogue, rng, observation=None):
        options = candidate_actions(b, team, catalogue, 2)
        return rng.choice(options) if options and rng.random() < 0.8 else None


class Scripted:
    def choose(self, b, team, catalogue, rng, observation=None):
        options = candidate_actions(b, team, catalogue, 2)
        if not options:
            return None
        s = state(b)
        hidden = set(b.hidden_uids())
        enemies = [e for e in s["entities"] if e[1] != team and e[3] >= 0 and e[4] == -1 and e[0] not in hidden]
        danger = any((e[6] // SCALE < 15500 if team == 0 else e[6] // SCALE > 16500) for e in enemies)
        priorities = ("GoblinHut", "Cannon", "Knight", "IceWizard", "Skeletons", "MiniPekka", "BarbLog", "Log") if danger else ("Graveyard", "HogRider", "Golem", "Giant", "FirespiritHut", "BattleRam", "Knight", "Poison")
        by_name = {catalogue[s["players"][team]["hand"][c[1]]][0]: c for c in options if c[1] < royalesim.HAND_SIZE}
        if danger:
            ability = next((c for c in options if c[1] >= royalesim.HAND_SIZE), None)
            if ability is not None:
                return ability
        for name in priorities:
            if name in by_name:
                return by_name[name]
        return options[0] if rng.random() < 0.5 else None


def features(obs, action, catalogue):
    team = 0  # The benchmark learner always controls blue.
    enemies = [e for e in obs["entities"] if e[1] != team and e[2] >= 0 and e[3] == -1]
    allies = [e for e in obs["entities"] if e[1] == team and e[2] >= 0 and e[3] == -1]
    near = sum(1 for e in enemies if e[5] < 16000 * SCALE)
    ally_push = sum(1 for e in allies if e[5] > 16000 * SCALE)
    base = [obs["tick"] / 6000, obs["our_elixir_milli"] / 10000, sum(obs["our_tower_hp"]) / 11000, sum(obs["opponent_tower_hp"]) / 11000, min(near, 10) / 10, min(ally_push, 10) / 10]
    canonical_ids = [next(card_id for card_id, row in catalogue.items() if row[0] == name) for name, _ in OUR]
    base += [1.0 if card in obs["our_hand"] else 0.0 for card in canonical_ids]
    one_hot = [0.0] * len(canonical_ids)
    geometry = [0.0] * 7
    if action is None:
        return np.array(base + [1.0, 0.0, 0.0, 0.0, 0.0] + one_hot + geometry, dtype=np.float32)
    if action[1] >= royalesim.HAND_SIZE:
        return np.array(base + [0.0, 0.1, 0.0, 0.0, 1.0] + one_hot + geometry, dtype=np.float32)
    card = obs["our_hand"][action[1]]
    cost = catalogue[card][2]
    one_hot[canonical_ids.index(card)] = 1.0
    if catalogue[card][0] == "GoblinHut":
        hog_id = next(card_id for card_id, row in catalogue.items() if row[0] == "HogRider")
        visible_hogs = [entity for entity in obs["entities"] if entity[1] == 1 and entity[2] == hog_id and entity[3] == -1]
        if visible_hogs:
            hog = min(visible_hogs, key=lambda entity: entity[5])
            hog_x, hog_y = hog[4] / SCALE, hog[5] / SCALE
            hut_x, hut_y = action[2] / SCALE, action[3] / SCALE
            lane_center = 3500 if hog_x < 9000 else 14500
            geometry = [
                1.0,  # Visible Hog and legal Hut candidate.
                (hut_x - hog_x) / 18000,
                abs(hut_x - hog_x) / 18000,
                (hog_y - hut_y) / 32000,
                abs(hut_x - lane_center) / 18000,
                float((hut_x < 7000 and hog_x < 9000) or (hut_x > 11000 and hog_x >= 9000)),
                float(7000 <= hut_x <= 11000),
            ]
    return np.array(base + [0.0, cost / 10, action[2] / (18000 * SCALE), action[3] / (32000 * SCALE), 0.0] + one_hot + geometry, dtype=np.float32)


class ClonedPolicy:
    def __init__(self, model):
        self.model = model

    def choose(self, b, team, catalogue, rng, observation=None):
        assert team == 0
        options = [None] + candidate_actions(b, team, catalogue, 3)
        x = np.stack([features(observation, option, catalogue) for option in options])
        scores = self.model.predict_proba(x)[:, list(self.model.classes_).index(1)]
        return options[int(np.argmax(scores))]


def run_match(seed, matchup, blue_policy, red_policy, *, collect=False, max_tick=6200):
    for policy in (blue_policy, red_policy):
        if hasattr(policy, "snapshot_failures"):
            policy.snapshot_failures.clear()
            policy.snapshot_rebuilds.clear()
    b, ids, catalogue = make_battle(seed, matchup)
    command_history = []

    def rebuild_from_history():
        replay, _, _ = make_battle(seed, matchup)
        for commands, ticks in command_history:
            replay.step(commands, ticks)
        return replay

    for policy in (blue_policy, red_policy):
        if hasattr(policy, "rebuild_fn"):
            policy.rebuild_fn = rebuild_from_history
    rng = random.Random(seed)
    tracker = VisibleTracker(0, {i: row[2] for i, row in catalogue.items()}, {name: {ids[card] for card, _ in deck} for name, deck in MATCHUPS.items()})
    examples, trace = [], []
    missed_defenses = counterpush_wait_steps = 0
    tracker_checks = tracker_elixir_covered = tracker_cycle_violations = 0
    tracker_elixir_misses = []
    last_hp = state(b)["players"][0]["tower_hp"][:]
    start = time.monotonic()
    while not state(b)["game_over"] and state(b)["tick"] < max_tick:
        s = state(b)
        tick = s["tick"]
        if tick < 100:
            ticks = min(20, 100 - tick)
            b.step([], ticks)
            command_history.append(([], ticks))
            continue
        obs = tracker.observation(s, b.hidden_uids())
        tracker_checks += 1
        true_opponent_elixir = s["players"][1]["elixir_milli"]
        low, high = obs["opponent_elixir_interval"]
        tracker_elixir_covered += low <= true_opponent_elixir <= high
        if not (low <= true_opponent_elixir <= high) and len(tracker_elixir_misses) < 5:
            tracker_elixir_misses.append({"tick": tick, "estimated": [low, high], "actual": true_opponent_elixir})
        true_opponent_hand = s["players"][1]["hand"]
        tracker_cycle_violations += sum(
            belief["definitely_out_of_hand"] and card_id in true_opponent_hand
            for card_id, belief in obs["opponent_cycle"].items()
        )
        blue = blue_policy.choose(b, 0, catalogue, rng, obs)
        red = red_policy.choose(b, 1, catalogue, rng)
        unanswered_lethal_risk = blue is None and bool(candidate_actions(b, 0, catalogue, 1))
        if collect:
            options = [None] + candidate_actions(b, 0, catalogue, 3)
            for option in options:
                examples.append((features(obs, option, catalogue), int(option == blue), seed, matchup))
        commands = [cmd for cmd in (blue, red) if cmd is not None]
        responses = b.step(commands, 20)
        command_history.append((commands, 20))
        for cmd, response in zip(commands, responses):
            reason = royalesim.DEPLOY_REASONS[response[1]]
            if reason == "OK":
                trace.append({"tick": response[2], "team": cmd[0], "kind": "ability" if cmd[1] >= royalesim.HAND_SIZE else "submit", "card": catalogue[response[0]][0], "x": cmd[2] // SCALE, "y": cmd[3] // SCALE})
        for executed, team, kind, what, reason in b.step_commands_run():
            if kind == "deploy" and reason == 0:
                tracker.record_play(executed, team, what)
            elif kind == "ability" and reason == 0:
                tracker.record_ability(executed, team)
        current = state(b)
        hp = current["players"][0]["tower_hp"]
        lost = sum(a - z for a, z in zip(last_hp, hp))
        if lost > 0:
            trace.append({"tick": current["tick"], "tower_damage_taken": lost, "tower_hp": hp})
            if unanswered_lethal_risk and any(a > 0 and z == 0 for a, z in zip(last_hp, hp)):
                missed_defenses += 1  # Diagnostic heuristic, not a ground-truth label.
        last_hp = hp[:]
        own_push = any(e[1] == 0 and e[3] >= 0 and e[6] > 18000 * SCALE for e in current["entities"])
        if own_push and blue is None and s["players"][0]["elixir_milli"] >= 5000:
            counterpush_wait_steps += 1  # One 20-tick window, not a verified miss.
    final = state(b)
    blue_hp = sum(final["players"][0]["tower_hp"])
    red_hp = sum(final["players"][1]["tower_hp"])
    return {
        "seed": seed, "matchup": matchup, "winner": final["winner"], "tick": final["tick"],
        "blue_crowns": final["players"][0]["crowns"], "red_crowns": final["players"][1]["crowns"],
        "tower_hp_difference": blue_hp - red_hp,
        "missed_lethal_defenses_heuristic": missed_defenses,
        "counterpush_wait_steps_heuristic": counterpush_wait_steps,
        "tracker_elixir_coverage": round(tracker_elixir_covered / tracker_checks, 4) if tracker_checks else None,
        "tracker_cycle_violations": tracker_cycle_violations,
        "tracker_elixir_misses_sample": tracker_elixir_misses,
        "blue_search_snapshot_failures": list(getattr(blue_policy, "snapshot_failures", [])),
        "red_search_snapshot_failures": list(getattr(red_policy, "snapshot_failures", [])),
        "blue_search_snapshot_rebuilds": list(getattr(blue_policy, "snapshot_rebuilds", [])),
        "red_search_snapshot_rebuilds": list(getattr(red_policy, "snapshot_rebuilds", [])),
        "wall_seconds": time.monotonic() - start, "examples": examples, "trace": trace,
    }


def report_matches(results, path):
    clean = [{key: value for key, value in row.items() if key not in ("examples", "trace")} for row in results]
    Path(path).write_text(json.dumps(clean, indent=2))
    grouped = {}
    for matchup in MATCHUPS:
        all_rows = [r for r in clean if r["matchup"] == matchup]
        if not all_rows:
            continue
        rows = [r for r in all_rows if not r["blue_search_snapshot_failures"] and not r["red_search_snapshot_failures"]]
        grouped[matchup] = {
            "evaluated": len(all_rows),
            "clean": len(rows),
            "excluded_snapshot_failures": len(all_rows) - len(rows),
            "wins": sum(r["winner"] == 0 for r in rows),
            "losses": sum(r["winner"] == 1 for r in rows),
            "draws": sum(r["winner"] not in (0, 1) for r in rows),
            "mean_tower_hp_difference": round(sum(r["tower_hp_difference"] for r in rows) / len(rows)) if rows else None,
            "missed_lethal_defenses_heuristic": sum(r["missed_lethal_defenses_heuristic"] for r in rows),
            "counterpush_wait_steps_heuristic": sum(r["counterpush_wait_steps_heuristic"] for r in rows),
        }
    return grouped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("throughput", "train", "evaluate"))
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--seed-start", type=int, default=101, help="first evaluation seed")
    parser.add_argument("--policies", nargs="+", choices=("random", "scripted", "bc", "teacher_search"), help="evaluation policies (default: all)")
    parser.add_argument("--tag", default="", help="output suffix for a separate evaluation run")
    parser.add_argument("--opponent-horizon", type=int, default=180, help="held-out search rollout ticks")
    parser.add_argument("--opponent-positions", type=int, default=3, help="held-out search placements per card")
    args = parser.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
    if args.mode == "throughput":
        rows = [run_match(101, "hog", Scripted(), Scripted()), run_match(102, "hog", SearchPolicy(120, 2), Scripted())]
        print(json.dumps([{"seed": r["seed"], "tick": r["tick"], "wall_seconds": r["wall_seconds"], "simulated_ticks_per_second": round(r["tick"] / r["wall_seconds"])} for r in rows], indent=2))
        return
    if args.mode == "train":
        results = []
        for matchup in MATCHUPS:
            for seed in range(1, args.seeds + 1):
                row = run_match(seed, matchup, SearchPolicy(120, 2), Scripted(), collect=True)
                results.append(row)
                print("teacher", matchup, seed, "winner", row["winner"], "seconds", round(row["wall_seconds"], 2), flush=True)
        x = np.stack([entry[0] for result in results for entry in result["examples"]])
        y = np.array([entry[1] for result in results for entry in result["examples"]])
        match_ids = np.array([f"{entry[3]}:{entry[2]}" for result in results for entry in result["examples"]])
        np.savez_compressed(ARTIFACTS / "search_teacher_examples.npz", features=x, labels=y, match_ids=match_ids, feature_schema=np.array(FEATURE_SCHEMA))
        model = LogisticRegression(max_iter=300, class_weight="balanced", random_state=0)
        model.fit(x, y)
        with (ARTIFACTS / "search_teacher_bc.pkl").open("wb") as file:
            pickle.dump({"model": model, "train_seeds": list(range(1, args.seeds + 1)), "matchups": list(MATCHUPS), "table": TABLE, "feature_schema": FEATURE_SCHEMA}, file)
        with (ARTIFACTS / "search_teacher_bc.pkl").open("rb") as file:
            loaded = pickle.load(file)["model"]
        assert np.array_equal(model.predict_proba(x[:16]), loaded.predict_proba(x[:16]))
        weight_norm = float(np.linalg.norm(model.coef_))
        assert weight_norm > 0
        summary = {"matches": len(results), "examples": len(y), "positive": int(y.sum()), "seconds": round(sum(r["wall_seconds"] for r in results), 2), "weight_norm": round(weight_norm, 4), "feature_schema": FEATURE_SCHEMA, "checkpoint_reload_identical": True}
        (ARTIFACTS / "teacher_training_summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        return
    with (ARTIFACTS / "search_teacher_bc.pkl").open("rb") as file:
        checkpoint = pickle.load(file)
    assert checkpoint["table"] == TABLE
    policies = {
        "random": RandomLegal(), "scripted": Scripted(),
        "bc": ClonedPolicy(checkpoint["model"]), "teacher_search": SearchPolicy(120, 2),
    }
    if args.policies:
        policies = {name: policies[name] for name in args.policies}
    suffix = f"_{args.tag}" if args.tag else ""
    (ARTIFACTS / f"benchmark_manifest{suffix}.json").write_text(json.dumps({
        "seed_start": args.seed_start, "seeds": args.seeds, "matchups": list(MATCHUPS),
        "policies": list(policies), "opponent_horizon": args.opponent_horizon,
        "opponent_positions": args.opponent_positions, "command_delay_ticks": 5,
        "card_table": TABLE,
    }, indent=2))
    all_summaries = {}
    for name, policy in policies.items():
        results = []
        for matchup in MATCHUPS:
            for seed in range(args.seed_start, args.seed_start + args.seeds):
                row = run_match(seed, matchup, policy, SearchPolicy(args.opponent_horizon, args.opponent_positions))
                results.append(row)
                print("heldout", name, matchup, seed, "winner", row["winner"], "seconds", round(row["wall_seconds"], 2), flush=True)
        summary = report_matches(results, ARTIFACTS / f"benchmark_{name}{suffix}.json")
        all_summaries[name] = summary
        losses = [r for r in results if r["winner"] == 1 and not r["blue_search_snapshot_failures"] and not r["red_search_snapshot_failures"]][:3]
        (ARTIFACTS / f"loss_traces_{name}{suffix}.json").write_text(json.dumps([{"seed": r["seed"], "matchup": r["matchup"], "events": r["trace"]} for r in losses], indent=2))
        lines = []
        for row in losses:
            lines.append(f"LOSS: {name} vs {row['matchup']} search, seed {row['seed']}; HP difference {row['tower_hp_difference']}")
            for event in row["trace"]:
                if "tower_damage_taken" in event:
                    lines.append(f"  t{event['tick']}: our towers took {event['tower_damage_taken']} damage; HP {event['tower_hp']}")
                else:
                    lines.append(f"  t{event['tick']}: {'our' if event['team'] == 0 else 'opp'} {event['kind']} {event['card']} at ({event['x']},{event['y']})")
            lines.append("")
        (ARTIFACTS / f"loss_traces_{name}{suffix}.txt").write_text("\n".join(lines))
    (ARTIFACTS / f"benchmark_summary{suffix}.json").write_text(json.dumps(all_summaries, indent=2))
    print(json.dumps(all_summaries, indent=2))


if __name__ == "__main__":
    main()
