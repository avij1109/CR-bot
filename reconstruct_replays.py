"""Audit 50 exact-deck replays without pretending hidden state is known.

The source lacks initial hands, seed, and board frames. This script searches
possible opening cycles, checks a conservative elixir bound, then attempts one
fully specified simulator reconstruction per match. It never exports a board
state as a trusted training observation when the comparison is unverified.
"""

from collections import Counter, deque
import itertools
import json
from pathlib import Path

import royalesim


ROOT = Path("artifacts/il_replay_1115")
TABLE = "client160635007_20261103"
SCALE = royalesim.SUBTILE_PER_MILLITILE

DECKS = {
    "mirror": frozenset({"graveyard", "poison", "knight-ev1", "ice-wizard-hero", "furnace-ev1", "skeletons", "goblin-hut", "barbarian-barrel"}),
    "hog": frozenset({"cannon-ev1", "fireball", "hog-rider", "ice-golem", "ice-spirit", "musketeer-hero", "skeletons-ev1", "the-log"}),
    "golem": frozenset({"arrows", "bomber", "elite-barbarians-ev1", "golem", "mini-pekka-hero", "night-witch", "phoenix", "zap-ev1"}),
    "graveyard": frozenset({"arrows", "bowler-hero", "giant", "giant-snowball-ev1", "graveyard", "guards", "witch-ev1", "zappies"}),
}
QUOTAS = {"mirror": 20, "hog": 10, "golem": 10, "graveyard": 10}
NAMES = {
    "graveyard": "Graveyard", "poison": "Poison", "knight": "Knight",
    "ice-wizard": "IceWizard", "furnace": "FirespiritHut", "skeletons": "Skeletons",
    "goblin-hut": "GoblinHut", "barbarian-barrel": "BarbLog",
    "cannon": "Cannon", "fireball": "Fireball", "hog-rider": "HogRider",
    "ice-golem": "IceGolemite", "ice-spirit": "IceSpirits", "musketeer": "Musketeer",
    "the-log": "Log", "arrows": "Arrows", "bomber": "Bomber",
    "elite-barbarians": "AngryBarbarians", "golem": "Golem",
    "mini-pekka": "MiniPekka", "night-witch": "DarkWitch", "phoenix": "Phoenix",
    "zap": "Zap", "bowler": "Bowler", "giant": "Giant",
    "giant-snowball": "Snowball", "guards": "SkeletonWarriors",
    "witch": "Witch", "zappies": "MiniSparkys",
}


def split_form(slug):
    if slug.endswith("-ev1"):
        return slug[:-4], 1
    if slug.endswith("-hero"):
        return slug[:-5], 2
    return slug, 0


def selected_rows():
    buckets = {key: [] for key in QUOTAS}
    seen = set()
    with (ROOT / "exact_matches.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["replay_tag"] in seen:
                continue
            seen.add(row["replay_tag"])
            other = "opponent" if row["our_side"] == "team" else "team"
            deck = frozenset(card["card_key"] for card in row["payload"]["battle"][other]["players"][0]["deck"])
            for archetype, expected in DECKS.items():
                if deck == expected:
                    buckets[archetype].append(row)
    chosen = []
    for archetype, quota in QUOTAS.items():
        matches = sorted(buckets[archetype], key=lambda row: row["replay_tag"])
        assert len(matches) >= quota, (archetype, len(matches), quota)
        chosen.extend((archetype, row) for row in matches[:quota])
    return chosen


def plays_for(payload, side):
    return [
        (event["replay_tick_20hz"], split_form(event["card_key"])[0])
        for event in payload["events"]
        if event["side"] == side and event["kind"] == "play_card"
    ]


def cycle_legal(order, plays):
    """Test a candidate opening deck order with one shared refill timer."""
    hand = list(order[:4])
    queue = deque(order[4:])
    timer = 0
    last_tick = 0
    for tick, card in plays:
        remaining = (tick - last_tick) * 50
        if remaining < 0:
            return False
        while timer and remaining >= timer:
            remaining -= timer
            timer = 0
            if None in hand:
                hand[hand.index(None)] = queue.popleft()
                timer = 1000 if tick < 2400 else 500 if tick < 4800 else 350
        timer = max(0, timer - remaining)
        if card not in hand:
            return False
        slot = hand.index(card)
        hand[slot] = None
        queue.append(card)
        if timer == 0:
            hand[slot] = queue.popleft()
            timer = 1000 if tick < 2400 else 500 if tick < 4800 else 350
        last_tick = tick
    return True


def hand_candidates(payload, side):
    deck = tuple(split_form(c["card_key"])[0] for c in payload["battle"][side]["players"][0]["deck"])
    plays = plays_for(payload, side)
    candidates = [order for order in itertools.permutations(deck) if cycle_legal(order, plays)]
    return candidates


def elixir_audit(payload, side, catalogue):
    """Upper bound: start at 10, ignore abilities, and allow ideal regeneration."""
    # A failure of this generous bound is decisive; passing it is not proof.
    mana = 10_000.0
    last_tick = 0
    failures = []
    for tick, slug in plays_for(payload, side):
        for t in range(last_tick, tick):
            rate = 1 if t < 2400 else 2 if t < 4800 else 3
            mana = min(10_000.0, mana + 1000.0 * rate / 56.0)
        name = NAMES.get(slug)
        if name is None:
            failures.append({"tick": tick, "card": slug, "reason": "unmapped_card"})
            continue
        cost = catalogue[name][2] * 1000
        if mana + 50 < cost:
            failures.append({"tick": tick, "card": slug, "reason": "above_elixir_upper_bound", "upper_milli": round(mana), "cost_milli": cost})
        mana -= cost
        last_tick = tick
    return failures


def simulator_attempt(payload, orders, ids):
    side_to_team = {"team": 0, "opponent": 1}
    decks, forms, levels = [], [], []
    for side in ("team", "opponent"):
        source_levels = {
            split_form(card["card_key"])[0]: card["level"]
            for card in payload["battle"][side]["players"][0]["deck"]
        }
        decks.append([ids[NAMES[slug]] for slug in orders[side]])
        form_by_base = {
            split_form(card["card_key"])[0]: split_form(card["card_key"])[1]
            for card in payload["battle"][side]["players"][0]["deck"]
        }
        forms.append([form_by_base[slug] for slug in orders[side]])
        levels.append([source_levels[slug] for slug in orders[side]])
    tower_levels = [payload["battle"][side]["players"][0]["tower_card"]["level"] for side in ("team", "opponent")]
    battle = royalesim.Battle(card_names=None, slot_of_k=[[0, 1, 2], [0, 1, 2]], calibration_overrides={"cards.CARD_TABLE": json.dumps(TABLE)})
    battle.reset(seed=0, decks=decks, forms=forms, levels=levels, tower_levels=tower_levels, shuffle=0, start_tick=0, elixir_milli=[5000, 5000], tower_hp=None, spawns=[])
    accepted = 0
    for tick, group in itertools.groupby(payload["events"], key=lambda event: event["replay_tick_20hz"]):
        events = list(group)
        current = json.loads(battle.state_json())
        if current["game_over"]:
            return {"accepted": accepted, "failure": {"tick": tick, "reason": "simulator_game_over_before_recorded_action"}}
        if tick < current["tick"]:
            return {"accepted": accepted, "failure": {"tick": tick, "reason": "nonmonotonic_source_tick"}}
        if tick > current["tick"]:
            battle.step([], tick - current["tick"])
        commands = []
        for event in events:
            team = side_to_team[event["side"]]
            if event["kind"] == "play_card":
                slug = split_form(event["card_key"])[0]
                card_id = ids[NAMES[slug]]
                hand = json.loads(battle.state_json())["players"][team]["hand"]
                if card_id not in hand:
                    return {"accepted": accepted, "failure": {"tick": tick, "reason": "not_in_reconstructed_hand", "card": slug, "hand": hand}}
                slot = hand.index(card_id)
                point = event.get("coordinates", {}).get("native_world_units")
                if point is None:
                    return {"accepted": accepted, "failure": {"tick": tick, "reason": "no_position"}}
                x, y = point["x"] * SCALE, point["y"] * SCALE
            else:
                # The selected decks have at most one hero. The source's ability
                # owner is not guaranteed to identify a live runtime object.
                slot, x, y = royalesim.HAND_SIZE, 0, 0
            reason = battle.check_deploy(team, slot, x, y)
            if royalesim.DEPLOY_REASONS[reason] != "OK":
                return {"accepted": accepted, "failure": {"tick": tick, "reason": royalesim.DEPLOY_REASONS[reason], "kind": event["kind"], "card": event.get("card_key")}}
            commands.append((team, slot, x, y))
        for event, result in zip(events, battle.step(commands, 1)):
            if royalesim.DEPLOY_REASONS[result[1]] != "OK":
                return {"accepted": accepted, "failure": {"tick": tick, "reason": royalesim.DEPLOY_REASONS[result[1]], "kind": event["kind"]}}
            accepted += 1
    battle.step([], 6200)
    final = json.loads(battle.state_json())
    source = payload["battle"]
    simulated_crowns = [p["crowns"] for p in final["players"]]
    recorded_crowns = [source[side]["crowns"] for side in ("team", "opponent")]
    hp_errors = []
    for team, side in enumerate(("team", "opponent")):
        recorded = source[side]["players"][0]["source_final_tower_hp"]
        observed = final["players"][team]["tower_hp"]
        direct = (recorded["king"], recorded["princess0"], recorded["princess1"])
        swapped = (recorded["king"], recorded["princess1"], recorded["princess0"])
        hp_errors.append(min(
            sum(abs(a - b) for a, b in zip(observed, direct)),
            sum(abs(a - b) for a, b in zip(observed, swapped)),
        ))
    return {
        "accepted": accepted, "failure": None, "last_tick": final["tick"],
        "recorded_crowns": recorded_crowns, "simulated_crowns": simulated_crowns,
        "crowns_match": simulated_crowns == recorded_crowns,
        "tower_hp_absolute_error": hp_errors,
    }


def main():
    selected = selected_rows()
    probe = royalesim.Battle(card_names=None, slot_of_k=[[0, 1, 2], [0, 1, 2]], calibration_overrides={"cards.CARD_TABLE": json.dumps(TABLE)})
    catalogue = {row[0]: row for row in json.loads(probe.catalogue_json())}
    ids = {name: index for index, name in enumerate(catalogue)}
    records = []
    for archetype, row in selected:
        payload = row["payload"]
        candidates = {side: hand_candidates(payload, side) for side in ("team", "opponent")}
        elixir = {side: elixir_audit(payload, side, catalogue) for side in ("team", "opponent")}
        result = {
            "replay_tag": row["replay_tag"], "archetype": archetype,
            "our_side": row["our_side"], "event_count": len(payload["events"]),
            "hand_candidate_counts": {side: len(values) for side, values in candidates.items()},
            "initial_hand_set_counts": {
                side: len({frozenset(order[:4]) for order in values})
                for side, values in candidates.items()
            },
            "hand_uncertain": any(len(values) != 1 for values in candidates.values()),
            "elixir_upper_bound_failures": elixir,
            "board_unverified": True,
            "wait_labels_usable": 0,
            "form_at_play_unverified": True,
            "simulator_attempt": None,
        }
        if all(candidates.values()) and not any(elixir.values()):
            try:
                result["simulator_attempt"] = simulator_attempt(payload, {side: values[0] for side, values in candidates.items()}, ids)
            except (KeyError, ValueError, RuntimeError) as error:
                result["simulator_attempt"] = {"accepted": 0, "failure": {"reason": "setup_error", "detail": str(error)}}
        records.append(result)
        print(archetype, row["replay_tag"], result["hand_candidate_counts"], result["simulator_attempt"], flush=True)
    path = ROOT / "reconstruction_50.json"
    path.write_text(json.dumps(records, indent=2))
    counts = Counter()
    for record in records:
        if any(not n for n in record["hand_candidate_counts"].values()):
            counts["no_compatible_cycle"] += 1
        if any(record["elixir_upper_bound_failures"].values()):
            counts["elixir_upper_bound_failure"] += 1
        attempt = record["simulator_attempt"]
        if attempt:
            counts["simulator_attempted"] += 1
            counts["simulator_all_actions_accepted" if attempt["failure"] is None else "simulator_rejected_action"] += 1
            if attempt["failure"]:
                counts[f"first_failure_{attempt['failure']['reason']}"] += 1
    print(json.dumps(dict(counts), indent=2))


if __name__ == "__main__":
    main()
