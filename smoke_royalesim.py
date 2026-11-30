"""Seeded, headless RoyaleSim deck and command-delay smoke test."""

import importlib.metadata
import json

import royalesim


SEED = 42
SUBMISSION_TICK = 100
DELAYS = (0, 5, 30)
CARD_TABLE = "client160635007_20261103"
# RoyaleSim catalogue names for the requested in-game cards, in deck order.
DECK = (
    ("Graveyard", "Graveyard", 0),
    ("Poison", "Poison", 0),
    ("Evo Knight", "Knight", 1),
    ("Hero Ice Wizard", "IceWizard", 2),
    ("Evo Furnace", "FirespiritHut", 1),
    ("Skeletons", "Skeletons", 0),
    ("Goblin Hut", "GoblinHut", 0),
    ("Barbarian Barrel", "BarbLog", 0),
)


def state(battle):
    return json.loads(battle.state_json())


def run_case(delay, card_ids, forms, knight_id, *, evolved=False):
    battle = royalesim.Battle(
        card_names=None,
        slot_of_k=[[0, 1, 2], [0, 1, 2]],
        calibration_overrides={"cards.CARD_TABLE": json.dumps(CARD_TABLE)},
    )
    battle.set_command_delay_ticks(delay, delay)
    battle.reset(
        seed=SEED,
        decks=[card_ids, card_ids],
        forms=[forms, forms],
        evo_counts=([
            [2 if evolved and card_id == knight_id else 0 for card_id in card_ids],
            [0] * 8,
        ] if evolved else None),
        shuffle=0,
        start_tick=0,
        elixir_milli=[10000, 10000],
        tower_hp=None,
        spawns=[],
    )
    assert battle.card_table().startswith("cards-160635007-20261103"), battle.card_table()
    for player in state(battle)["players"]:
        assert player["deck"] == card_ids, player["deck"]
        assert player["forms"] == forms, player["forms"]
    if evolved:
        assert any(row[0] == knight_id and row[2] == 1 for row in state(battle)["players"][0]["evo"])

    battle.step([], SUBMISSION_TICK)
    assert state(battle)["tick"] == SUBMISSION_TICK
    hand = state(battle)["players"][0]["hand"]
    slot = hand.index(knight_id)
    scale = royalesim.SUBTILE_PER_MILLITILE
    x, y = 9000 * scale, 10000 * scale
    assert royalesim.DEPLOY_REASONS[battle.check_deploy(0, slot, x, y)] == "OK"
    response = battle.step([(0, slot, x, y)], 1)
    assert len(response) == 1, response
    card_id, reason, submitted, _, _ = response[0]
    assert card_id == knight_id and royalesim.DEPLOY_REASONS[reason] == "OK", response
    assert submitted == SUBMISSION_TICK, response

    execution_tick = SUBMISSION_TICK if delay == 0 else None
    appearance_tick = ready_tick = None
    initial_deploy_ticks = None
    spawned_unit_type = None
    unit_types = json.loads(battle.unit_types_json())
    while state(battle)["tick"] <= SUBMISSION_TICK + delay + 30:
        current = state(battle)
        knights = [
            dict(zip(royalesim.ENTITY_FIELDS, row))
            for row in current["entities"]
            if row[1] == 0 and row[3] == knight_id and row[4] == -1
        ]
        assert len(knights) <= 1, knights
        if knights:
            if appearance_tick is None:
                appearance_tick = current["tick"]
                initial_deploy_ticks = knights[0]["deploy_ticks"]
                spawned_unit_type = unit_types[knights[0]["unit_type"]]
            if knights[0]["deploy_ticks"] == 0:
                ready_tick = current["tick"]
                break
        battle.step([], 1)
        for tick, team, kind, what, run_reason in battle.step_commands_run():
            if team == 0 and kind == "deploy" and what == knight_id:
                assert royalesim.DEPLOY_REASONS[run_reason] == "OK"
                assert execution_tick is None
                execution_tick = tick

    assert execution_tick == SUBMISSION_TICK + delay, execution_tick
    assert appearance_tick == execution_tick + 1, appearance_tick
    assert initial_deploy_ticks == 19, initial_deploy_ticks
    assert ready_tick == execution_tick + 20, ready_tick
    assert spawned_unit_type == ("Knight_EV1" if evolved else "Knight"), spawned_unit_type

    battle.step([], 6200)
    final = state(battle)
    assert final["game_over"], final["tick"]
    return {
        "delay": delay,
        "submission_tick": submitted,
        "execution_tick": execution_tick,
        "spawn_tick": appearance_tick,
        "knight_ready_tick": ready_tick,
        "final_tick": final["tick"],
        "winner": final["winner"],
        "unit_type": spawned_unit_type,
    }


def main():
    version = importlib.metadata.version("royalesim")
    assert version == "0.1.59", version
    probe = royalesim.Battle(
        card_names=None,
        slot_of_k=[[0, 1, 2], [0, 1, 2]],
        calibration_overrides={"cards.CARD_TABLE": json.dumps(CARD_TABLE)},
    )
    catalogue = {row[0]: index for index, row in enumerate(json.loads(probe.catalogue_json()))}
    missing = [name for _, name, _ in DECK if name not in catalogue]
    assert not missing, f"Missing catalogue cards: {missing}"
    card_ids = [catalogue[name] for _, name, _ in DECK]
    assert len(set(card_ids)) == 8
    forms = [form for _, _, form in DECK]
    knight_id = catalogue["Knight"]
    # Keep the original base-Knight timing regression with only Knight's form changed.
    base_forms = forms.copy()
    base_forms[card_ids.index(knight_id)] = 0
    cases = [run_case(delay, card_ids, base_forms, knight_id) for delay in DELAYS]
    for case in cases[1:]:
        assert case["spawn_tick"] - cases[0]["spawn_tick"] == case["delay"]
    evolved_case = run_case(0, card_ids, forms, knight_id, evolved=True)
    print(f"RoyaleSim {version} | card table: {CARD_TABLE} | seed {SEED}")
    print("Loaded deck (0=base, 1=evolution, 2=hero):")
    for label, name, form in DECK:
        print(f"  {label}: {name}, form={form}, id={catalogue[name]}")
    for case in cases + [evolved_case]:
        print(
            f"{case['unit_type']} delay={case['delay']}: submitted={case['submission_tick']}, "
            f"executed={case['execution_tick']}, spawned={case['spawn_tick']}, "
            f"Knight ready={case['knight_ready_tick']}, "
            f"match ended={case['final_tick']}, winner={case['winner']}"
        )
    print("PASS: all deck forms, legal play, delay, deployment time, and match completion")


if __name__ == "__main__":
    main()
