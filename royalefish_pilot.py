"""Offline, side-swapped RoyaleFish v862 vs preserved shared policy pilot.

The RoyaleFish encoder mirrors its pinned league worker. It intentionally uses
the upstream simulator inputs, including opponent ability readiness, so its
result is a privileged simulator reference rather than a fair visible policy.
"""
import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import pickle
import random
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import royalesim
import torch

from benchmark import OUR, MATCHUPS, SCALE, SearchPolicy, TABLE, state
from shared_policy import ACTION_GRID, SharedPolicy, feature_matrix
from visible_tracker import VisibleTracker

ROOT = Path(__file__).resolve().parent
RF = ROOT / "artifacts" / "royalefish_20261201"
UPSTREAM = RF / "upstream"
sys.path[:0] = [str(UPSTREAM), str(UPSTREAM / "conversion")]
os.environ["RF_TABLE"] = TABLE
import prepare_dataset as P
from royalefish12m.load import load_model

EF = {name: i for i, name in enumerate(royalesim.ENTITY_FIELDS)}
EXTRA_MATCHUPS = {
    "royal_giant_variant": [("RoyalGiant", 1), ("Fisherman", 0), ("Hunter", 0), ("Phoenix", 0),
                            ("Fireball", 0), ("Log", 0), ("IceSpirits", 0), ("Skeletons", 0)],
    "logbait_variant": [("GoblinBarrel", 1), ("Princess", 0), ("Knight", 0), ("GoblinGang", 0),
                        ("InfernoTower", 0), ("Rocket", 0), ("Log", 0), ("IceSpirits", 0)],
}
ALL_MATCHUPS = {**MATCHUPS, **EXTRA_MATCHUPS}


def make_battle(seed, matchup, seat, delay):
    b = royalesim.Battle(card_names=None, slot_of_k=[[0, 1, 2]] * 2,
                         calibration_overrides={"cards.CARD_TABLE": json.dumps(TABLE),
                          "placement.SPELL_AS_DEPLOY_NO_DEPLOY_CELLS": json.dumps("client16635_can_place_on_buildings")})
    rows = json.loads(b.catalogue_json())
    ids = {r[0]: i for i, r in enumerate(rows)}
    decks = [ALL_MATCHUPS[matchup], ALL_MATCHUPS[matchup]]
    decks[seat], decks[1 - seat] = OUR, ALL_MATCHUPS[matchup]
    b.set_command_delay_ticks(delay, delay)
    b.reset(seed, [[ids[n] for n, _ in d] for d in decks], 1, 0, [5000, 5000], None, [],
            forms=[[f for _, f in d] for d in decks])
    assert tuple(b.command_delay_ticks()) == (delay, delay), b.command_delay_ticks()
    actual = state(b)["players"][seat]
    assert sorted((rows[c][0], f) for c, f in zip(actual["deck"], actual["forms"])) == sorted(OUR)
    return b, {i: r for i, r in enumerate(rows)}, ids


def own_observation(tracker, b, seat):
    obs = tracker.observation(state(b), b.hidden_uids())
    if seat == 0:
        return obs
    o = dict(obs)
    o["entities"] = tuple((e[0], 0 if e[1] == seat else 1, e[2], e[3],
                             18000 * SCALE - e[4], 32000 * SCALE - e[5], e[6], e[7])
                            for e in obs["entities"])
    return o


class SharedSidePolicy:
    def __init__(self, model):
        self.base = SharedPolicy(model)
        self.decisions = 0
        self.waits = 0

    def choose(self, b, seat, catalogue, rng, observation):
        self.decisions += 1
        if seat == 0:
            answer = self.base.choose(b, seat, catalogue, rng, observation)
            self.waits += answer is None
            return answer
        hand = state(b)["players"][seat]["hand"]
        actual = [None]
        own_frame = [None]
        for slot, cid in enumerate(hand):
            if cid < 0:
                continue
            for x, y in ACTION_GRID:
                cmd = (seat, slot, x, y)
                if b.check_deploy(*cmd) == 0:
                    actual.append(cmd)
                    own_frame.append((0, slot, 18000 * SCALE - x, 32000 * SCALE - y))
        for k in range(3):
            cmd = (seat, royalesim.HAND_SIZE + k, 0, 0)
            if b.check_deploy(*cmd) == 0:
                actual.append(cmd)
                own_frame.append((0, royalesim.HAND_SIZE + k, 0, 0))
        values = self.base.model.predict(feature_matrix(observation, own_frame, catalogue))
        best = int(np.argmax(values))
        chosen = actual[best] if best and values[best] > values[0] + self.base.margin else None
        self.waits += chosen is None
        return chosen


class RoyalefishPolicy:
    def __init__(self, net, tau, delay):
        self.net, self.tau, self.delay = net, tau, delay
        self.history = []
        self.decisions = self.waits = 0
        self.gate_probs = []

    def encode(self, b, seat):
        st = state(b)
        names = [r[0] for r in json.loads(b.catalogue_json())]
        ents = []
        for e in st["entities"]:
            x, y, tm = e[EF["x"]] // SCALE, e[EF["y"]] // SCALE, e[EF["team"]]
            if seat == 1:
                x, y, tm = 18000 - x, 32000 - y, 1 - tm
            ents.append((e[EF["uid"]], tm, e[EF["kind"]], e[EF["card_id"]], x, y,
                         e[EF["hp"]], e[EF["max_hp"]], e[EF["flying"]], e[EF["deploy_ticks"]],
                         e[EF["stun_ticks"]], e[EF["knockback_ticks"]], e[EF["attack_phase"]],
                         e[EF["status_flags"]] or 0, e[EF["unit_type"]], e[EF["shield"]] or 0,
                         e[EF["charge"]] or 0, len(e[EF["buffs"]] or ())))
        spells = []
        for sp in st["spells"]:
            x, y, tm = sp[5] // SCALE, sp[6] // SCALE, sp[0]
            if seat == 1:
                x, y, tm = 18000 - x, 32000 - y, 1 - tm
            spells.append((tm, sp[1], x, y, sp[7]))
        players = [(p["elixir_milli"], tuple(p["hand"]), p["next_card"], tuple(p["tower_hp"]),
                    tuple(map(tuple, p["evo"])), tuple(map(tuple, p["abilities"]))) for p in st["players"]]
        if seat == 1:
            players.reverse()
        now = st["tick"] + self.delay
        E, G, hand, buttons, ready = P.encode({"tick": now, "ents": ents, "spells": spells,
                                                "players": players, "overtime": st["overtime"],
                                                "rate": st["elixir_rate"]}, names)
        forms = dict(zip([names[c] for c in st["players"][seat]["deck"]], st["players"][seat]["forms"]))
        H = np.zeros((8, 3), np.int16)
        for k, h in enumerate(hand):
            nm = P.VOCAB[h[0]] if h[0] else None
            H[k] = [h[0], h[1] if h[1] is not None else (2 if forms.get(nm) == 2 else 0), h[2]]
        for k, x in enumerate(buttons):
            H[5 + k] = [x[0], x[1], 0]
        rows = []
        for tk, tm, nm, form, x, y in self.history[-160:]:
            land = tk + self.delay
            if tm != seat and land > now - self.delay:
                continue
            if seat == 1:
                x, y = 18000 - x, 32000 - y
            rows.append((P.VID.get(nm, 3), form, 1.0 if tm == seat else 0.0,
                         x / 18000, y / 32000, (now - land) / 600, 1.0))
        M = np.array(rows, np.float32).reshape(-1, 7)
        return E, G, H, M, ready

    def choose(self, b, seat, catalogue, rng, observation=None):
        self.decisions += 1
        E, G, H, M, ready = self.encode(b, seat)
        n = max(1, len(E))
        m = max(1, len(M))
        e = np.zeros((1, n, 20), np.float32)
        e[0, :len(E)] = E
        mem = np.zeros((1, m, 7), np.float32)
        mem[0, :len(M)] = M
        with torch.no_grad():
            h, logits = self.net(torch.from_numpy(e), torch.tensor([len(E)]),
                                 torch.from_numpy(G[None]), torch.from_numpy(H[None].astype(np.int64)),
                                 torch.from_numpy(mem), torch.tensor([ready]))
            logits = logits[0].clone()
            st = state(b)
            player = st["players"][seat]
            for k in range(4):
                if k >= len(player["hand_costs"]) or player["hand_costs"][k] * 1000 > player["elixir_milli"] or player["pending"]:
                    logits[k + 1] = -1e4
            z = torch.logsumexp(logits[1:], 0) - (logits[0] + math.log(4.0))
            p_play = float(torch.sigmoid(z))
            self.gate_probs.append(p_play)
            if p_play <= self.tau or torch.max(logits[1:]) < -1000:
                self.waits += 1
                return None
            selected = int(torch.argmax(logits[1:])) + 1
            if selected >= 5:
                return (seat, royalesim.HAND_SIZE + selected - 5, 0, 0)
            slot = selected - 1
            card_id = player["hand"][slot]
            kind = catalogue[card_id][1]
            allow_enemy = kind in (2, 4, 5)
            pos = self.net.pos_logits(h, torch.tensor([slot]))[0].clone()
            if not allow_enemy:
                pos[15 * 18:] = -1e9
            cell = int(torch.argmax(pos))
            cx, cy = cell % 18, cell // 18
            if seat == 1:
                cx, cy = 17 - cx, 31 - cy
            return (seat, slot, (cx * 1000 + 500) * SCALE, (cy * 1000 + 500) * SCALE)

    def record(self, tick, team, name, form, x, y):
        self.history.append((tick, team, name, form, x, y))


def form_at_play(player, card_id):
    form = player["forms"][player["deck"].index(card_id)]
    if form == 1:
        return int(any(r[0] == card_id and r[2] for r in player["evo"]))
    return form


def run_game(seed, matchup, seat, delay, learner_kind, net, tau, shared_model, horizon, positions):
    b, catalogue, ids = make_battle(seed, matchup, seat, delay)
    learner = RoyalefishPolicy(net, tau, delay) if learner_kind == "royalefish" else SharedSidePolicy(shared_model)
    opponent = SearchPolicy(horizon, positions)
    tracker = VisibleTracker(seat, {i: r[2] for i, r in catalogue.items()},
                             {name: {ids[c] for c, _ in deck} for name, deck in ALL_MATCHUPS.items()})
    rng = random.Random(seed)
    command_history = []
    def rebuild():
        x, _, _ = make_battle(seed, matchup, seat, delay)
        for commands, ticks in command_history:
            x.step(commands, ticks)
        return x
    opponent.rebuild_fn = rebuild
    metrics = {"seed": seed, "matchup": matchup, "seat": seat, "delay_ticks": delay,
               "policy": learner_kind, "opponent_horizon": horizon, "opponent_positions": positions,
               "submitted": [0,0], "executed": [0,0], "rejected": [0,0],
               "gy_plays": [0,0], "poison_plays": [0,0], "execution_lag": [[],[]],
               "sample_deployments": []}
    start = time.monotonic()
    pending = [[], []]
    awaiting_spawn = []
    sample_uids = {}
    seen_uids = {e[0] for e in state(b)["entities"]}

    def executed_at(executed, team, kind, what, reason, submitted=None):
        row = submitted or (pending[team].pop(0) if pending[team] else None)
        if reason != 0:
            metrics["rejected"][team] += 1
            return
        metrics["executed"][team] += 1
        if row:
            metrics["execution_lag"][team].append(executed - row["submission_tick"])
        if kind == "deploy":
            tracker.record_play(executed, team, what)
        elif kind == "ability":
            tracker.record_ability(executed, team)
        if len(metrics["sample_deployments"]) < 16:
            sample = {"submission_tick": row["submission_tick"] if row else None,
                      "execution_tick": executed, "spawn_tick": None, "ready_tick": None,
                      "team": team, "kind": kind,
                      "card": catalogue[what][0] if what in catalogue else what}
            metrics["sample_deployments"].append(sample)
            if kind == "deploy" and what in catalogue and catalogue[what][1] in (0, 1):
                awaiting_spawn.append((team, what, sample))

    def inspect_spawn():
        nonlocal seen_uids
        now = state(b)
        current = {e[0]: e for e in now["entities"]}
        for uid, e in current.items():
            if uid not in seen_uids:
                for j, (team, cid, sample) in enumerate(awaiting_spawn):
                    if e[1] == team and e[3] == cid:
                        sample["spawn_tick"] = now["tick"]
                        sample_uids[uid] = sample
                        awaiting_spawn.pop(j)
                        break
            if uid in sample_uids and e[EF["deploy_ticks"]] == 0:
                sample_uids[uid]["ready_tick"] = now["tick"]
                del sample_uids[uid]
        seen_uids = set(current)

    while not state(b)["game_over"] and state(b)["tick"] < 6200:
        s = state(b)
        tick = s["tick"]
        if tick < 100:
            step = min(20, 100 - tick)
            b.step([], step)
            command_history.append(([], step))
            continue
        obs = own_observation(tracker, b, seat)
        chosen = learner.choose(b, seat, catalogue, rng, obs)
        other = opponent.choose(b, 1 - seat, catalogue, rng)
        cmds = [c for c in (chosen, other) if c is not None]
        before = state(b)
        meta = []
        for cmd in cmds:
            team, slot, x, y = cmd
            cid = before["players"][team]["hand"][slot] if slot < royalesim.HAND_SIZE else None
            meta.append((team, cid, form_at_play(before["players"][team], cid) if cid is not None else 2,
                         x // SCALE, y // SCALE))
        responses = b.step(cmds, 1)
        command_history.append((cmds, 20))
        for cmd, info, response in zip(cmds, meta, responses or []):
            team, cid, form, x, y = info
            if response[1] == 0:
                metrics["submitted"][team] += 1
                submitted = {"submission_tick": response[2], "card_id": cid}
                if delay:
                    pending[team].append(submitted)
                if cid is not None:
                    name = catalogue[cid][0]
                    if name == "Graveyard": metrics["gy_plays"][team] += 1
                    if name == "Poison": metrics["poison_plays"][team] += 1
                    if isinstance(learner, RoyalefishPolicy): learner.record(response[2], team, name, form, x, y)
                if delay == 0:
                    executed_at(response[2], team, "ability" if cid is None else "deploy", cid, 0, submitted)
            else:
                metrics["rejected"][team] += 1
        for event in b.step_commands_run():
            executed_at(*event)
        inspect_spawn()
        for _ in range(19):
            b.step([], 1)
            for event in b.step_commands_run():
                executed_at(*event)
            inspect_spawn()
    final = state(b)
    own, foe = final["players"][seat], final["players"][1 - seat]
    metrics.update(winner=final["winner"], result="win" if final["winner"] == seat else "draw" if final["winner"] == -1 else "loss",
                   tick=final["tick"], tower_hp_difference=sum(own["tower_hp"]) - sum(foe["tower_hp"]),
                   own_tower_hp=sum(own["tower_hp"]), opponent_tower_hp=sum(foe["tower_hp"]),
                   learner_decisions=learner.decisions, learner_waits=learner.waits,
                   wait_rate=round(learner.waits / max(1, learner.decisions), 4),
                   mean_gate_play_probability=round(sum(getattr(learner,"gate_probs",[])) / max(1,len(getattr(learner,"gate_probs",[]))),4) if learner_kind == "royalefish" else None,
                   opponent_snapshot_failures=opponent.snapshot_failures,
                   opponent_snapshot_rebuilds=opponent.snapshot_rebuilds,
                   wall_seconds=round(time.monotonic() - start, 3))
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games-per-policy-delay", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=120)
    parser.add_argument("--positions", type=int, default=2)
    parser.add_argument("--seed-start", type=int, default=1201)
    parser.add_argument("--tag", default="royalefish_20261201")
    parser.add_argument("--matchups", default="mirror,hog,golem,graveyard")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    assert importlib.metadata.version("royalesim") == "0.1.59"
    meta = json.loads((UPSTREAM / "royalefish12m" / "meta.json").read_text())
    assert P.VOCAB == meta["vocab"] and len(P.UNITS_ALL) + 1 == meta["units"]
    assert (P.ENT_W, P.G_W) == (meta["ent_w"], meta["g_w"]) == (20, 25)
    net, tau = load_model(UPSTREAM / "models" / "C-furnace-graveyard-v862.pt")
    with (ROOT / "artifacts" / "shared_policy_pilot.pkl").open("rb") as f:
        shared = pickle.load(f)["model"]
    out = ROOT / "artifacts" / args.tag / "pilot_games.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["seed"], r["matchup"], r["seat"], r["delay_ticks"], r["policy"]) for line in out.open() for r in [json.loads(line)]} if out.exists() else set()
    matchups = args.matchups.split(",")
    assert matchups and len(set(matchups)) == len(matchups) and all(m in ALL_MATCHUPS for m in matchups)
    if args.smoke:
        jobs = [(args.seed_start, "hog", 0, 0, "royalefish"),
                (args.seed_start, "hog", 1, 30, "shared")]
    else:
        assert args.games_per_policy_delay % (2 * len(matchups)) == 0
        jobs = []
        for delay in (0,30):
            for matchup in matchups:
                for j in range(args.games_per_policy_delay // (2 * len(matchups))):
                    seed = args.seed_start + matchups.index(matchup) * 100 + j
                    for seat in (0,1):
                        for policy in ("royalefish", "shared"):
                            jobs.append((seed, matchup, seat, delay, policy))
    for seed, matchup, seat, delay, policy in jobs:
        key = seed, matchup, seat, delay, policy
        if key in done:
            continue
        try:
            row = run_game(seed, matchup, seat, delay, policy, net, tau, shared, args.horizon, args.positions)
        except Exception as exc:
            row = {"seed": seed, "matchup": matchup, "seat": seat, "delay_ticks": delay,
                   "policy": policy, "error": f"{type(exc).__name__}: {exc}"}
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(key, row.get("error") or (row["result"],row["tower_hp_difference"],row["wall_seconds"]), flush=True)


if __name__ == "__main__":
    main()
