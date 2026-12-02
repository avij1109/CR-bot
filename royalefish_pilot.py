"""Offline, side-swapped RoyaleFish v862 vs preserved shared policy pilot.

The RoyaleFish encoder mirrors its pinned league worker. It intentionally uses
the upstream simulator inputs, including opponent ability readiness, so its
result is a privileged simulator reference rather than a fair visible policy.
"""
import argparse
from bisect import bisect_right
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

from benchmark import OUR, MATCHUPS, SCALE, RandomLegal, Scripted, SearchPolicy, TABLE, state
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
    "tesla_variant": [("Tesla", 0), ("HogRider", 0), ("IceGolemite", 0), ("Fireball", 0),
                      ("Log", 0), ("Skeletons", 0), ("IceSpirits", 0), ("Musketeer", 0)],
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
    enemy = state(b)["players"][1 - seat]
    assert sorted((rows[c][0], f) for c, f in zip(enemy["deck"], enemy["forms"])) == sorted(ALL_MATCHUPS[matchup])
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
        self.last_input = None

    def encode(self, b, seat, observation=None):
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
        E, G, H, M, ready = self.encode(b, seat, observation)
        self.last_input = (E, G, H, M, ready)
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


class VisibleRoyalefishPolicy(RoyalefishPolicy):
    """The same checkpoint with opponent inputs built from visible evidence.

    The numeric entity fields for an on-screen unit remain simulator proxies
    for its visible health bar, animation, buffs, and form. There is no
    documented unknown value for opponent ability bits: absent/unresolved
    buttons use zero, which is within the checkpoint's training support.
    """

    def __init__(self, net, tau, delay):
        super().__init__(net, tau, delay)
        self.hero_slots = {}
        self.hero_uid_by_card = {}
        self.used_hero_cards = set()
        self.pending_enemy_forms = []
        self.ambiguous_abilities = 0
        self.filtered_opponent_entities = 0
        self.decisions_with_filtered_entities = 0

    def record_own(self, tick, team, name, form, x, y):
        self.history.append((tick, team, name, form, x, y))

    def record_enemy_visible(self, tick, team, card_id, name, x, y):
        # Fixed command delay makes submission time inferable once the play
        # executes. Insert then, preserving upstream chronological ordering.
        submitted = tick - self.delay
        index = bisect_right([row[0] for row in self.history], submitted)
        self.history.insert(index, (submitted, team, name, 0, x, y))
        self.pending_enemy_forms = [(played, owner, want, old_index + (old_index >= index))
                                    for played, owner, want, old_index in self.pending_enemy_forms]
        self.pending_enemy_forms.append((tick, team, card_id, index))

    def observe_spawn(self, entity, tick, seat, hidden_uids=()):
        uid, team, cid = entity[EF["uid"]], entity[EF["team"]], entity[EF["card_id"]]
        if team == seat or uid in hidden_uids:
            return
        flags = entity[EF["status_flags"]] or 0
        form = P.ent_form(flags)
        for j, (played, owner, want, index) in enumerate(self.pending_enemy_forms):
            if owner == team and want == cid and 0 <= tick - played <= 40:
                old = self.history[index]
                self.history[index] = (old[0], old[1], old[2], form, old[4], old[5])
                self.pending_enemy_forms.pop(j)
                break
        self.pending_enemy_forms = [p for p in self.pending_enemy_forms if tick - p[0] <= 40]
        if flags & P.BITS["hero"]:
            if cid not in self.hero_slots and len(self.hero_slots) < 3:
                self.hero_slots[cid] = len(self.hero_slots)
            if self.hero_uid_by_card.get(cid) != uid:
                self.used_hero_cards.discard(cid)
                self.hero_uid_by_card[cid] = uid

    def observe_ability(self, battle, team, seat):
        if team == seat:
            return
        hidden = set(battle.hidden_uids())
        heroes = {e[EF["card_id"]] for e in state(battle)["entities"]
                  if e[EF["team"]] == team and e[EF["uid"]] not in hidden
                  and (e[EF["status_flags"]] or 0) & P.BITS["hero"]}
        if len(heroes) == 1:
            self.used_hero_cards.add(next(iter(heroes)))
        else:
            self.ambiguous_abilities += 1

    def encode(self, battle, seat, observation=None, raw_state=None):
        assert observation is not None
        st = raw_state if raw_state is not None else state(battle)
        names = [r[0] for r in json.loads(battle.catalogue_json())]
        visible_ids = {e[0] for e in observation["entities"]}
        filtered = sum(e[EF["team"]] != seat and e[EF["uid"]] not in visible_ids
                       for e in st["entities"])
        self.filtered_opponent_entities += filtered
        self.decisions_with_filtered_entities += filtered > 0
        ents = []
        visible_heroes = set()
        for e in st["entities"]:
            uid, team = e[EF["uid"]], e[EF["team"]]
            if team != seat and uid not in visible_ids:
                continue
            x, y, tm = e[EF["x"]] // SCALE, e[EF["y"]] // SCALE, team
            if seat == 1:
                x, y, tm = 18000 - x, 32000 - y, 1 - tm
            flags = e[EF["status_flags"]] or 0
            if team != seat and flags & P.BITS["hero"]:
                cid = e[EF["card_id"]]
                visible_heroes.add(cid)
                if cid not in self.hero_slots and len(self.hero_slots) < 3:
                    self.hero_slots[cid] = len(self.hero_slots)
            ents.append((uid, tm, e[EF["kind"]], e[EF["card_id"]], x, y,
                         e[EF["hp"]], e[EF["max_hp"]], e[EF["flying"]], e[EF["deploy_ticks"]],
                         e[EF["stun_ticks"]], e[EF["knockback_ticks"]], e[EF["attack_phase"]],
                         flags, e[EF["unit_type"]], e[EF["shield"]] or 0,
                         e[EF["charge"]] or 0, len(e[EF["buffs"]] or ())))
        spells = []
        for sp in st["spells"]:
            x, y, tm = sp[5] // SCALE, sp[6] // SCALE, sp[0]
            if seat == 1:
                x, y, tm = 18000 - x, 32000 - y, 1 - tm
            spells.append((tm, sp[1], x, y, sp[7]))
        own = st["players"][seat]
        own_row = (own["elixir_milli"], tuple(own["hand"]), own["next_card"],
                   tuple(observation["our_tower_hp"]), tuple(map(tuple, own["evo"])),
                   tuple(map(tuple, own["abilities"])))
        buttons = [(0, 0, 0, -1, 0) for _ in range(3)]
        for cid, slot in self.hero_slots.items():
            used = cid in self.used_hero_cards and cid in visible_heroes
            buttons[slot] = (int(cid in visible_heroes and not used), int(used), 0, -1, 0)
        other_row = (0, (), -1, tuple(observation["opponent_tower_hp"]), (), tuple(buttons))
        now = observation["tick"] + self.delay
        E, G, hand, own_buttons, ready = P.encode({"tick": now, "ents": ents,
            "spells": spells, "players": [own_row, other_row], "overtime": st["overtime"],
            "rate": st["elixir_rate"]}, names)
        forms = dict(zip([names[c] for c in own["deck"]], own["forms"]))
        H = np.zeros((8, 3), np.int16)
        for k, h in enumerate(hand):
            nm = P.VOCAB[h[0]] if h[0] else None
            H[k] = [h[0], h[1] if h[1] is not None else (2 if forms.get(nm) == 2 else 0), h[2]]
        for k, button in enumerate(own_buttons):
            H[5 + k] = [button[0], button[1], 0]
        rows = []
        for tk, tm, nm, form, x, y in self.history[-160:]:
            land = tk + self.delay
            if tm != seat and land > now - self.delay:
                continue
            if seat == 1:
                x, y = 18000 - x, 32000 - y
            rows.append((P.VID.get(nm, P.VID["<unknown>"]), form,
                         1.0 if tm == seat else 0.0, x / 18000, y / 32000,
                         (now - land) / 600, 1.0))
        M = np.array(rows, np.float32).reshape(-1, 7)
        return E, G, H, M, ready


def form_at_play(player, card_id):
    form = player["forms"][player["deck"].index(card_id)]
    if form == 1:
        return int(any(r[0] == card_id and r[2] for r in player["evo"]))
    return form


def run_game(seed, matchup, seat, delay, learner_kind, net, tau, shared_model, horizon, positions,
             learner_override=None, opponent_kind="search", shadow_inputs=True):
    b, catalogue, ids = make_battle(seed, matchup, seat, delay)
    if learner_override is not None:
        learner = learner_override
    elif learner_kind in ("royalefish", "royalefish_privileged"):
        learner = RoyalefishPolicy(net, tau, delay)
    elif learner_kind == "royalefish_visible":
        learner = VisibleRoyalefishPolicy(net, tau, delay)
    elif learner_kind == "shared":
        learner = SharedSidePolicy(shared_model)
    else:
        raise ValueError(f"unknown policy: {learner_kind}")
    opponent = SearchPolicy(horizon, positions) if opponent_kind == "search" else Scripted() if opponent_kind == "scripted" else RandomLegal() if opponent_kind == "random_legal" else None
    if opponent is None:
        raise ValueError(f"unknown opponent kind: {opponent_kind}")
    shadow = RoyalefishPolicy(net, tau, delay) if shadow_inputs and isinstance(learner, VisibleRoyalefishPolicy) else None
    tracker = VisibleTracker(seat, {i: r[2] for i, r in catalogue.items()},
                             {name: {ids[c] for c, _ in deck} for name, deck in ALL_MATCHUPS.items()})
    rng = random.Random(seed)
    command_history = []
    def rebuild():
        x, _, _ = make_battle(seed, matchup, seat, delay)
        for commands, ticks in command_history:
            x.step(commands, ticks)
        return x
    if isinstance(opponent, SearchPolicy):
        opponent.rebuild_fn = rebuild
    metrics = {"seed": seed, "matchup": matchup, "seat": seat, "delay_ticks": delay,
               "policy": learner_kind, "opponent_horizon": horizon, "opponent_positions": positions,
               "opponent_policy": f"SearchPolicy(horizon={horizon},positions={positions})" if opponent_kind == "search" else opponent_kind,
               "royalesim_version": importlib.metadata.version("royalesim"), "card_table": b.card_table(),
               "checkpoint": "C-furnace-graveyard-v862.pt" if isinstance(learner,RoyalefishPolicy) else "shared_policy_pilot.pkl",
               "our_deck_forms": OUR, "opponent_deck_forms": ALL_MATCHUPS[matchup],
               "submitted": [0,0], "executed": [0,0], "rejected": [0,0],
               "gy_plays": [0,0], "poison_plays": [0,0], "execution_lag": [[],[]],
               "sample_deployments": [], "rejection_details": []}
    if shadow is not None:
        metrics["input_mismatch_by_component"] = {name: 0 for name in ("entities", "global", "hand", "history", "ready")}
        metrics["first_input_mismatches"] = []
    start = time.monotonic()
    pending = [[], []]
    awaiting_spawn = []
    sample_uids = {}
    seen_uids = {e[0] for e in state(b)["entities"]}

    def executed_at(executed, team, kind, what, reason, submitted=None):
        row = submitted or (pending[team].pop(0) if pending[team] else None)
        if reason != 0:
            metrics["rejected"][team] += 1
            if len(metrics["rejection_details"]) < 20:
                metrics["rejection_details"].append({"tick": executed, "team": team,
                    "phase": "execution", "kind": kind, "card": row.get("name") if row else None,
                    "reason": reason})
            return
        metrics["executed"][team] += 1
        if row:
            metrics["execution_lag"][team].append(executed - row["submission_tick"])
        if kind == "deploy":
            tracker.record_play(executed, team, what)
            if isinstance(learner, VisibleRoyalefishPolicy) and team != seat and row and row.get("card_id") is not None:
                learner.record_enemy_visible(executed, team, row["card_id"], row["name"], row["x"], row["y"])
        elif kind == "ability":
            tracker.record_ability(executed, team)
            if isinstance(learner, VisibleRoyalefishPolicy):
                learner.observe_ability(b, team, seat)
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
                if isinstance(learner, VisibleRoyalefishPolicy):
                    learner.observe_spawn(e, now["tick"], seat, b.hidden_uids())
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
        if shadow is not None:
            original = shadow.encode(b, seat)
            for name, a, z in zip(("entities", "global", "hand", "history", "ready"), original, learner.last_input):
                same = a == z if name == "ready" else np.array_equal(a, z)
                if not same:
                    metrics["input_mismatch_by_component"][name] += 1
                    if len(metrics["first_input_mismatches"]) < 8:
                        detail = {"tick": tick, "component": name}
                        if name != "ready":
                            detail["shapes"] = [list(a.shape), list(z.shape)]
                            if a.shape == z.shape:
                                detail["changed_cells"] = int(np.count_nonzero(a != z))
                                index = tuple(int(v) for v in np.argwhere(a != z)[0])
                                detail["first_changed_index"] = list(index)
                                detail["first_values"] = [float(a[index]), float(z[index])]
                                if name == "history":
                                    detail["history_card"] = P.VOCAB[int(a[index[0], 0])]
                                    detail["history_rows"] = [a[index[0]].tolist(), z[index[0]].tolist()]
                        metrics["first_input_mismatches"].append(detail)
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
                submitted = {"submission_tick": response[2], "card_id": cid, "name": catalogue[cid][0] if cid is not None else None,
                             "x": x, "y": y}
                if delay:
                    pending[team].append(submitted)
                if cid is not None:
                    name = catalogue[cid][0]
                    if name == "Graveyard": metrics["gy_plays"][team] += 1
                    if name == "Poison": metrics["poison_plays"][team] += 1
                    if isinstance(learner, VisibleRoyalefishPolicy):
                        if team == seat: learner.record_own(response[2], team, name, form, x, y)
                    elif isinstance(learner, RoyalefishPolicy):
                        learner.record(response[2], team, name, form, x, y)
                    if shadow is not None:
                        shadow.record(response[2], team, name, form, x, y)
                if delay == 0:
                    executed_at(response[2], team, "ability" if cid is None else "deploy", cid, 0, submitted)
            else:
                metrics["rejected"][team] += 1
                if len(metrics["rejection_details"]) < 20:
                    metrics["rejection_details"].append({"tick": tick, "team": team,
                        "phase": "submission", "kind": "ability" if cid is None else "deploy",
                        "card": catalogue[cid][0] if cid is not None else None,
                        "reason": response[1], "position": [x,y]})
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
                   crowns_by_team=[p["crowns"] for p in final["players"]],
                   tower_hp_by_team=[p["tower_hp"] for p in final["players"]],
                   final_game_over=final["game_over"], final_overtime=final["overtime"],
                   final_regular_ticks=final["regular_ticks"], final_overtime_ticks=final["overtime_ticks"],
                   learner_decisions=learner.decisions, learner_waits=learner.waits,
                   wait_rate=round(learner.waits / max(1, learner.decisions), 4),
                   mean_gate_play_probability=round(sum(getattr(learner,"gate_probs",[])) / max(1,len(getattr(learner,"gate_probs",[]))),4) if isinstance(learner,RoyalefishPolicy) else None,
                   observation_mode="visible_proxy" if isinstance(learner,VisibleRoyalefishPolicy) else "privileged" if isinstance(learner,RoyalefishPolicy) else "visible_tracker",
                   ambiguous_opponent_abilities=getattr(learner,"ambiguous_abilities",0),
                   filtered_opponent_entities=getattr(learner,"filtered_opponent_entities",None),
                   decisions_with_filtered_entities=getattr(learner,"decisions_with_filtered_entities",None),
                   opponent_snapshot_failures=getattr(opponent, "snapshot_failures", []),
                   opponent_snapshot_rebuilds=getattr(opponent, "snapshot_rebuilds", []),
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
    parser.add_argument("--delays", default="0,30")
    parser.add_argument("--policies", default="royalefish,shared")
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
    done = {(r["seed"], r["matchup"], r["seat"], r["delay_ticks"], r["policy"],
             r.get("opponent_horizon",args.horizon),r.get("opponent_positions",args.positions))
            for line in out.open() for r in [json.loads(line)]} if out.exists() else set()
    matchups = args.matchups.split(",")
    delays = [int(x) for x in args.delays.split(",")]
    policies = args.policies.split(",")
    assert matchups and len(set(matchups)) == len(matchups) and all(m in ALL_MATCHUPS for m in matchups)
    assert delays and all(d >= 0 for d in delays) and len(set(delays)) == len(delays)
    assert policies and len(set(policies)) == len(policies) and all(p in ("royalefish","royalefish_privileged","royalefish_visible","shared") for p in policies)
    if args.smoke:
        jobs = [(args.seed_start, "hog", 0, 0, "royalefish"),
                (args.seed_start, "hog", 1, 30, "shared")]
    else:
        assert args.games_per_policy_delay % (2 * len(matchups)) == 0
        jobs = []
        for delay in delays:
            for matchup in matchups:
                for j in range(args.games_per_policy_delay // (2 * len(matchups))):
                    seed = args.seed_start + matchups.index(matchup) * 100 + j
                    for seat in (0,1):
                        for policy in policies:
                            jobs.append((seed, matchup, seat, delay, policy))
    for seed, matchup, seat, delay, policy in jobs:
        key = seed, matchup, seat, delay, policy, args.horizon, args.positions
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
