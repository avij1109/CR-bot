"""Decision-sensitive seeded RoyaleSim fixtures for the corrected deck."""

import json
from pathlib import Path

import royalesim


TABLE = "client160635007_20261103"
SCALE = royalesim.SUBTILE_PER_MILLITILE
OUR = ["Graveyard", "Poison", "Knight", "IceWizard", "FirespiritHut", "Skeletons", "GoblinHut", "BarbLog"]
OUR_FORMS = [0, 0, 1, 2, 1, 0, 0, 0]
RED = ["Knight", "Archer", "Goblins", "Giant", "Musketeer", "Fireball", "Arrows", "Skeletons"]


def get_state(battle):
    return json.loads(battle.state_json())


def setup(blue, red, forms, *, seed=1, start_tick=0, unit_spawns=None, unit_deploy_ticks=None, evo_counts=None, delay=0):
    battle = royalesim.Battle(card_names=None, slot_of_k=[[0, 1, 2], [0, 1, 2]], calibration_overrides={"cards.CARD_TABLE": json.dumps(TABLE)})
    names = {row[0]: i for i, row in enumerate(json.loads(battle.catalogue_json()))}
    battle.set_command_delay_ticks(delay, delay)
    battle.reset(
        seed=seed, decks=[[names[name] for name in blue], [names[name] for name in red]],
        forms=[forms, [0] * 8], shuffle=0, start_tick=start_tick,
        elixir_milli=[10000, 10000], tower_hp=None, spawns=[],
        unit_spawns=[(name, team, x * SCALE, y * SCALE, -1, -1, form) for name, team, x, y, form in (unit_spawns or [])],
        unit_deploy_ticks=unit_deploy_ticks, evo_counts=evo_counts,
    )
    return battle, names


def play(battle, team, name, names, x, y):
    state = get_state(battle)
    slot = state["players"][team]["hand"].index(names[name])
    result = battle.step([(team, slot, x * SCALE, y * SCALE)], 1)[0]
    assert royalesim.DEPLOY_REASONS[result[1]] == "OK", (name, result)
    return result


def evo_knight_damage():
    results = {}
    for form in (0, 1):
        battle, ids = setup(
            OUR, RED, [0, 0, form, 2, 1, 0, 0, 0], seed=7, start_tick=100,
            unit_spawns=[("Knight", 0, 9000, 10000, form), ("Knight", 1, 9000, 11150, 0)],
            unit_deploy_ticks=[20, 0],
        )
        unit_types = json.loads(battle.unit_types_json())
        losses = []
        previous_hp = None
        for _ in range(90):
            current = get_state(battle)
            unit = next(e for e in current["entities"] if e[1] == 0 and e[3] == ids["Knight"])
            if previous_hp is not None and unit[7] < previous_hp:
                losses.append({"tick": current["tick"], "damage": previous_hp - unit[7], "deploy_ticks": unit[11], "attack_phase": unit[16]})
            previous_hp = unit[7]
            battle.step([], 1)
        assert unit_types[unit[27]] == ("Knight_EV1" if form else "Knight")
        results["evolved" if form else "base"] = losses
    assert results["base"][0]["damage"] == 202, results
    assert results["evolved"][0]["damage"] == 80 and results["evolved"][0]["deploy_ticks"] > 0, results
    assert any(row["damage"] == 202 and row["attack_phase"] != 0 for row in results["evolved"]), results
    return {"evidence": "upstream conformance: tests/evo_knight.rs (60% reduction while idle and deploying)", "losses": results}


def hog_hut(hut_at):
    blue = ["GoblinHut"] + [card for card in OUR if card != "GoblinHut"]
    forms = [0] + [OUR_FORMS[OUR.index(card)] for card in blue[1:]]
    red = ["HogRider", "Fireball", "Goblins", "Cannon", "Knight", "Skeletons", "Arrows", "Musketeer"]
    battle, ids = setup(blue, red, forms)
    battle.step([], 100)
    play(battle, 0, "GoblinHut", ids, *hut_at)
    battle.step([], 39)
    play(battle, 1, "HogRider", ids, 3500, 23500)
    path, target_changes, hits = [], [], []
    last_target = None
    last_hp = get_state(battle)["players"][0]["tower_hp"][:]
    while get_state(battle)["tick"] <= 400:
        current = get_state(battle)
        hog = next((e for e in current["entities"] if e[1] == 1 and e[3] == ids["HogRider"]), None)
        if hog:
            if current["tick"] % 20 == 0:
                path.append([current["tick"], hog[5] // SCALE, hog[6] // SCALE])
            if hog[15] != last_target:
                target = next((e for e in current["entities"] if e[0] == hog[15]), None)
                target_changes.append([current["tick"], "hut" if target and target[3] == ids["GoblinHut"] else "tower" if target and target[4] >= 0 else "none"])
                last_target = hog[15]
        hp = current["players"][0]["tower_hp"]
        if hp != last_hp:
            hits.append([current["tick"], sum(a - b for a, b in zip(last_hp, hp))])
            last_hp = hp[:]
        battle.step([], 1)
    current = get_state(battle)
    by_id = {card_id: name for name, card_id in ids.items()}
    unit_types = json.loads(battle.unit_types_json())
    defenders = [
        {"uid": e[0], "source_card": by_id[e[3]], "unit_type": unit_types[e[27]], "hp": e[7]}
        for e in current["entities"] if e[1] == 0 and e[3] >= 0
    ]
    return {"placement": hut_at, "hog_path": path, "hog_targets": target_changes, "tower_hits": hits, "surviving_defenders_at_401": defenders}


def hog_comparison():
    pull = hog_hut((3500, 11000))
    miss = hog_hut((9000, 7000))
    assert any(label == "hut" for _, label in pull["hog_targets"]), pull
    assert not any(label == "hut" for _, label in miss["hog_targets"]), miss
    assert not pull["tower_hits"] and miss["tower_hits"], (pull, miss)
    return {"evidence": "simulator observation; no usable real recording of these placements", "pulled": pull, "unpulled": miss}


def graveyard_case(seed, knight_tick):
    blue = ["Knight", "Graveyard"] + [card for card in OUR if card not in ("Knight", "Graveyard")]
    forms = [1, 0] + [OUR_FORMS[OUR.index(card)] for card in blue[2:]]
    counts = [[2] + [0] * 7, [0] * 8]
    battle, ids = setup(blue, RED, forms, seed=seed, evo_counts=counts)
    unit_types = json.loads(battle.unit_types_json())
    battle.step([], 100)
    damage, target_counts = {"skeleton": 0, "knight": 0}, {"knight": 0, "skeleton": 0, "other": 0}
    target_changes = []
    last_target = None
    prev_hp = get_state(battle)["players"][1]["tower_hp"][2]
    evo_seen = False
    while get_state(battle)["tick"] <= 350:
        tick = get_state(battle)["tick"]
        if tick == knight_tick:
            play(battle, 0, "Knight", ids, 14500, 14500)
        elif tick == 200:
            play(battle, 0, "Graveyard", ids, 14500, 25500)
        else:
            battle.step([], 1)
        current = get_state(battle)
        units = {e[0]: e for e in current["entities"]}
        evo_seen |= any(e[1] == 0 and e[3] == ids["Knight"] and unit_types[e[27]] == "Knight_EV1" for e in units.values())
        tower = next((e for e in units.values() if e[1] == 1 and e[4] == 2), None)
        if tower and tower[15] in units:
            target = units[tower[15]]
            label = "knight" if target[3] == ids["Knight"] else "skeleton" if target[3] == ids["Graveyard"] else "other"
            target_counts[label] += 1
            if label != last_target:
                target_changes.append([current["tick"], label])
                last_target = label
        elif last_target is not None:
            target_changes.append([current["tick"], "none"])
            last_target = None
        hp = current["players"][1]["tower_hp"][2]
        loss = prev_hp - hp
        if loss > 0:
            options = [(k, (loss - 202 * k) // 81) for k in range(4) if loss >= 202 * k and (loss - 202 * k) % 81 == 0]
            assert options, (tick, loss)
            knight_hits, skeleton_hits = options[0]
            damage["knight"] += knight_hits * 202
            damage["skeleton"] += skeleton_hits * 81
        prev_hp = hp
    assert evo_seen
    return {"seed": seed, "knight_tick": knight_tick, "tower_targets_ticks": target_counts, "tower_target_changes": target_changes, "tower_damage_through_351": damage}


def graveyard_comparison():
    rows = []
    for seed in (1, 2, 3):
        early = graveyard_case(seed, 100)
        late = graveyard_case(seed, 220)
        assert early["tower_damage_through_351"]["skeleton"] > late["tower_damage_through_351"]["skeleton"], (early, late)
        rows.append({"seed": seed, "evo_knight_first": early, "evo_knight_late": late})
    return {"evidence": "simulator observation; replay lacks tower target and skeleton hit frames", "seeds": rows}


def hero_ice_wizard():
    blue = ["IceWizard"] + [card for card in OUR if card != "IceWizard"]
    forms = [2] + [OUR_FORMS[OUR.index(card)] for card in blue[1:]]
    battle, ids = setup(blue, RED, forms)
    unit_types = json.loads(battle.unit_types_json())
    battle.step([], 100)
    play(battle, 0, "IceWizard", ids, 9000, 11000)
    battle.step([], 20)
    play(battle, 1, "Knight", ids, 9000, 21000)
    battle.step([], 58)
    assert get_state(battle)["tick"] == 180
    press = battle.step([(0, royalesim.HAND_SIZE, 0, 0)], 1)[0]
    assert royalesim.DEPLOY_REASONS[press[1]] == "OK"
    cube_tick = freeze_tick = None
    for _ in range(50):
        current = get_state(battle)
        for e in current["entities"]:
            if unit_types[e[27]] == "IceWizardHero_IceCube" and cube_tick is None:
                cube_tick = current["tick"]
            if e[1] == 1 and e[3] == ids["Knight"] and any("Freeze" in buff[0] for buff in e[19]) and freeze_tick is None:
                freeze_tick = current["tick"]
        battle.step([], 1)
    assert cube_tick is not None and freeze_tick is not None, (cube_tick, freeze_tick)
    return {"evidence": "simulator observation; upstream tests/hero_ice_wizard.rs covers freeze behavior", "press_tick": 180, "cube_tick": cube_tick, "freeze_tick": freeze_tick}


def evo_furnace():
    blue = ["FirespiritHut"] + [card for card in OUR if card != "FirespiritHut"]
    forms = [1] + [OUR_FORMS[OUR.index(card)] for card in blue[1:]]
    red = ["Golem"] + [card for card in RED if card != "Giant"]
    battle, ids = setup(blue, red, forms, start_tick=100, unit_spawns=[("FirespiritHut", 0, 9000, 10000, 1), ("Golem", 1, 9000, 18000, 0)])
    unit_types = json.loads(battle.unit_types_json())
    seen, spirit_ticks, attack_start = set(), [], None
    for _ in range(240):
        current = get_state(battle)
        for e in current["entities"]:
            kind = unit_types[e[27]]
            if kind == "Furnace_EV1" and e[16] and attack_start is None:
                attack_start = current["tick"]
            if e[3] == ids["FirespiritHut"] and kind == "FireSpirits" and e[0] not in seen:
                spirit_ticks.append(current["tick"])
                seen.add(e[0])
        battle.step([], 1)
    assert attack_start == 119 and spirit_ticks[:3] == [141, 188, 236], (attack_start, spirit_ticks)
    return {"evidence": "upstream conformance: tests/evo_furnace.rs quick spawn at attack start +22, then +47/+48", "attack_start": attack_start, "spirit_ticks": spirit_ticks[:5]}


def main():
    results = {
        "evo_knight_damage": evo_knight_damage(),
        "hog_hut": hog_comparison(),
        "evo_knight_graveyard": graveyard_comparison(),
        "hero_ice_wizard": hero_ice_wizard(),
        "evo_furnace": evo_furnace(),
        "real_replay_comparison": "unverified: available IL_Replay_1115 actions contain no continuous path, tower target, or hit frames",
    }
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/simulator_fixtures.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
