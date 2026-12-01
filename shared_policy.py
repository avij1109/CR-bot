"""One visible-state scorer for every legal deck action on a 1,000-unit grid."""

import json
import numpy as np
import royalesim

from benchmark import OUR, SCALE


ACTION_GRID = tuple((x * SCALE, y * SCALE) for x in range(0, 18001, 1000) for y in range(0, 32001, 1000))
FEATURE_SCHEMA = "shared_tile_grid_v1"
CARD_NAMES = tuple(name for name, _ in OUR)


def legal_actions(battle, team=0):
    """Enumerate wait and every legal grid play for the current hand."""
    assert team == 0
    hand = json.loads(battle.state_json())["players"][team]["hand"]
    actions = [None]
    for slot, card in enumerate(hand):
        if card < 0:
            continue
        for x, y in ACTION_GRID:
            command = (team, slot, x, y)
            if battle.check_deploy(*command) == 0:
                actions.append(command)
    ability = (team, royalesim.HAND_SIZE, 0, 0)
    if battle.check_deploy(*ability) == 0:
        actions.append(ability)
    return actions


def feature_matrix(obs, actions, catalogue):
    """Card identity and reusable spatial relations; never reads hidden state."""
    count = len(actions)
    rows = np.zeros((count, 37), dtype=np.float32)
    entities = obs["entities"]
    enemies = np.array([(e[4], e[5]) for e in entities if e[1] == 1 and e[2] >= 0 and e[3] == -1], dtype=np.float32).reshape(-1, 2) / SCALE
    allies = np.array([(e[4], e[5]) for e in entities if e[1] == 0 and e[2] >= 0 and e[3] == -1], dtype=np.float32).reshape(-1, 2) / SCALE
    closest_enemy = enemies[np.argmin(enemies[:, 1])] if len(enemies) else np.array([9000, 25500], dtype=np.float32)
    closest_ally = allies[np.argmax(allies[:, 1])] if len(allies) else np.array([9000, 6500], dtype=np.float32)
    interval = obs["opponent_elixir_interval"]
    base = [
        obs["tick"] / 6000, obs["our_elixir_milli"] / 10000,
        sum(obs["our_tower_hp"]) / 12000, sum(obs["opponent_tower_hp"]) / 12000,
        min(len(enemies), 20) / 20, min(len(allies), 20) / 20,
        closest_enemy[0] / 18000, closest_enemy[1] / 32000,
        (interval[0] + interval[1]) / 20000, (interval[1] - interval[0]) / 10000,
    ]
    rows[:, :10] = base
    card_ids = {name: next(card_id for card_id, row in catalogue.items() if row[0] == name) for name in CARD_NAMES}
    forms = dict(zip(obs["our_deck"], obs["our_forms"]))
    xs = np.zeros(count, dtype=np.float32)
    ys = np.zeros(count, dtype=np.float32)
    for index, action in enumerate(actions):
        if action is None:
            rows[index, 10] = 1
            continue
        if action[1] >= royalesim.HAND_SIZE:
            rows[index, 11] = 1
            continue
        card = obs["our_hand"][action[1]]
        rows[index, 12 + CARD_NAMES.index(catalogue[card][0])] = 1
        rows[index, 20] = catalogue[card][2] / 10
        rows[index, 21] = forms[card] / 2
        xs[index], ys[index] = action[2] / SCALE, action[3] / SCALE
    rows[:, 22] = xs / 18000
    rows[:, 23] = ys / 32000
    rows[:, 24] = (xs - closest_enemy[0]) / 18000
    rows[:, 25] = (ys - closest_enemy[1]) / 32000
    rows[:, 26] = np.abs(xs - closest_enemy[0]) / 18000
    rows[:, 27] = np.abs(ys - closest_enemy[1]) / 32000
    rows[:, 28] = (xs - closest_ally[0]) / 18000
    rows[:, 29] = (ys - closest_ally[1]) / 32000
    rows[:, 30] = np.minimum(np.abs(xs - 3500), np.abs(xs - 14500)) / 18000
    rows[:, 31] = np.abs(xs - 9000) / 18000
    rows[:, 32] = np.minimum(np.abs(ys - 6500), np.abs(ys - 3000)) / 32000
    rows[:, 33] = np.minimum(np.abs(ys - 25500), np.abs(ys - 29000)) / 32000
    rows[:, 34] = ((xs < 9000) == (closest_enemy[0] < 9000)).astype(np.float32)
    rows[:, 35] = np.sqrt(((xs - closest_enemy[0]) / 18000) ** 2 + ((ys - closest_enemy[1]) / 32000) ** 2)
    rows[:, 36] = np.sqrt(((xs - closest_ally[0]) / 18000) ** 2 + ((ys - closest_ally[1]) / 32000) ** 2)
    rows[:1, 22:] = 0  # Wait has no placement geometry.
    for index, action in enumerate(actions):
        if action is not None and action[1] >= royalesim.HAND_SIZE:
            rows[index, 22:] = 0
    return rows


class SharedPolicy:
    def __init__(self, model, *, margin=0.0):
        self.model = model
        self.margin = margin
        self.decisions = 0
        self.plays = 0
        self.waits_with_legal_play = 0

    def choose(self, battle, team, catalogue, rng, observation=None):
        assert team == 0 and observation is not None
        actions = legal_actions(battle, team)
        values = self.model.predict(feature_matrix(observation, actions, catalogue))
        best = int(np.argmax(values))
        chosen = actions[best] if best and values[best] > values[0] + self.margin else None
        self.decisions += 1
        self.plays += chosen is not None
        self.waits_with_legal_play += chosen is None and len(actions) > 1
        return chosen
