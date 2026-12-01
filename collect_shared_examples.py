"""CPU pilot: search-label every legal grid action in varied visible states."""

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import royalesim

from benchmark import MATCHUPS, RandomLegal, Scripted, SearchPolicy, TABLE, make_battle, score_state, state
from shared_policy import ACTION_GRID, FEATURE_SCHEMA, feature_matrix, legal_actions
from tactical_eval import scene_hog_hut
from visible_tracker import VisibleTracker


def visible_observation(battle, catalogue, plays):
    tracker = VisibleTracker(0, {i: row[2] for i, row in catalogue.items()})
    for tick, team, card in plays:
        tracker.record_play(tick, team, card)
    return tracker.observation(state(battle), battle.hidden_uids())


class WaitPolicy:
    def choose(self, battle, team, catalogue, rng, observation=None):
        return None


def match_state(seed, matchup, opponent, target_tick, blue_mode="active"):
    battle, _, catalogue = make_battle(seed, matchup)
    blue = WaitPolicy() if blue_mode == "wait" else Scripted() if seed % 2 else RandomLegal()
    red = {"scripted": Scripted, "random": RandomLegal, "search": lambda: SearchPolicy(120, 2)}[opponent]()
    history, plays = [], []

    def rebuild():
        restored, _, _ = make_battle(seed, matchup)
        for commands, ticks in history:
            restored.step(commands, ticks)
        return restored

    if isinstance(red, SearchPolicy):
        red.rebuild_fn = rebuild
    rng = random.Random(seed)
    battle.step([], 100)
    history.append(([], 100))
    while (state(battle)["tick"] < target_tick or len(legal_actions(battle)) == 1) and state(battle)["tick"] < target_tick + 240 and not state(battle)["game_over"]:
        obs = visible_observation(battle, catalogue, plays)
        commands = [command for command in (blue.choose(battle, 0, catalogue, rng, obs), red.choose(battle, 1, catalogue, rng)) if command is not None]
        responses = battle.step(commands, 20)
        assert all(royalesim.DEPLOY_REASONS[response[1]] == "OK" for response in responses)
        history.append((commands, 20))
        for tick, team, kind, card, reason in battle.step_commands_run():
            if kind == "deploy" and reason == 0:
                plays.append((tick, team, card))
    if state(battle)["game_over"] or len(legal_actions(battle)) == 1:
        return None, {"source": "match", "seed": seed, "matchup": matchup, "opponent_policy": opponent, "reason": "game_over_or_no_legal_play_near_target", "target_tick": target_tick}
    return (battle, catalogue, visible_observation(battle, catalogue, plays)), {
        "source": "match", "seed": seed, "matchup": matchup,
        "blue_policy": type(blue).__name__, "opponent_policy": opponent,
        "tick": state(battle)["tick"], "target_tick": target_tick,
        "opponent_search_rebuilds": len(getattr(red, "snapshot_rebuilds", [])),
        "opponent_search_failures": len(getattr(red, "snapshot_failures", [])),
    }


def hog_state(seed, hog_x, tick):
    battle, history = scene_hog_hut(seed=seed, hog_x=hog_x, decision_tick=tick)
    catalogue = {i: row for i, row in enumerate(json.loads(battle.catalogue_json()))}
    return (battle, catalogue, visible_observation(battle, catalogue, history)), {
        "source": "hog_training_scene", "seed": seed, "hog_x": hog_x, "tick": tick,
    }


def rollout_labels(battle, actions, horizon):
    snapshot = battle.save()
    branch = royalesim.Battle(card_names=None, slot_of_k=[[0, 1, 2], [0, 1, 2]], calibration_overrides={"cards.CARD_TABLE": json.dumps(TABLE)})
    values = np.empty(len(actions), dtype=np.float32)
    for index, action in enumerate(actions):
        try:
            branch.load(snapshot)
        except ValueError:
            branch = royalesim.Battle(card_names=None, slot_of_k=[[0, 1, 2], [0, 1, 2]], calibration_overrides={"cards.CARD_TABLE": json.dumps(TABLE)})
            branch.load(snapshot)
        branch.step([] if action is None else [action], horizon)
        values[index] = score_state(branch, 0)
    return values - values[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-states", type=int, default=22)
    parser.add_argument("--horizon", type=int, default=120)
    parser.add_argument("--output", default="artifacts/shared_examples.npz")
    args = parser.parse_args()
    scenarios = []
    for matchup in MATCHUPS:
        for opponent, target in (("scripted", 900), ("random", 2600), ("search", 320)):
            scenarios.append(("match", 11 + len(scenarios), matchup, opponent, target))
    scenarios += [
        ("hog", 41, 3200, 125), ("hog", 42, 3800, 135),
        ("hog", 43, 14200, 125), ("hog", 44, 14800, 135),
    ]
    scenarios += [
        ("match", 51, "mirror", "scripted", 400, "wait"),
        ("match", 52, "hog", "random", 500, "wait"),
        ("match", 54, "golem", "scripted", 600, "wait"),
        ("match", 57, "graveyard", "random", 700, "wait"),
        ("match", 61, "hog", "scripted", 800, "wait"),
        ("match", 64, "mirror", "random", 900, "wait"),
    ]
    all_x, all_y, all_group, reports = [], [], [], []
    start = time.monotonic()
    for number, scenario in enumerate(scenarios[:args.max_states]):
        if scenario[0] == "match":
            built, report = match_state(*scenario[1:])
        else:
            built, report = hog_state(*scenario[1:])
        if built is None:
            reports.append(report)
            print(number, "skipped", report, flush=True)
            continue
        battle, catalogue, obs = built
        actions = legal_actions(battle)
        matrix = feature_matrix(obs, actions, catalogue)
        assert len(matrix) == len(actions) and actions[0] is None
        try:
            targets = rollout_labels(battle, actions, args.horizon)
        except ValueError as error:
            reports.append({**report, "reason": "snapshot_load_failed", "error": str(error)})
            print(number, "skipped snapshot", error, flush=True)
            continue
        group = f"{report['source']}:{report['seed']}"
        all_x.append(matrix)
        all_y.append(targets)
        all_group.append(np.full(len(actions), group))
        report.update({"group": group, "legal_actions": len(actions),
                       "best_advantage": round(float(targets.max()), 2),
                       "best_action_index": int(targets.argmax()),
                       "wait_is_best": bool(targets.argmax() == 0),
                       "state_hash": battle.state_hash()})
        reports.append(report)
        print(number, group, "tick", report["tick"], "actions", len(actions), "best", report["best_advantage"], "seconds", round(time.monotonic() - start, 1), flush=True)
    assert all_x, "no labeled states"
    x, y, groups = np.concatenate(all_x), np.concatenate(all_y), np.concatenate(all_group)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, features=x, advantages=y, group_ids=groups, feature_schema=np.array(FEATURE_SCHEMA))
    summary = {"feature_schema": FEATURE_SCHEMA, "grid_points": len(ACTION_GRID), "horizon": args.horizon,
               "labeled_states": len(all_x), "candidate_examples": len(y),
               "best_action_is_wait": sum(row.get("wait_is_best", False) for row in reports),
               "seconds": round(time.monotonic() - start, 2), "scenarios": reports}
    Path(args.output).with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({key: value for key, value in summary.items() if key != "scenarios"}, indent=2))


if __name__ == "__main__":
    main()
