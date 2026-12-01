"""Shared policy action-space and feature contract."""

import unittest

import numpy as np
import royalesim

from benchmark import make_battle, state
from shared_policy import ACTION_GRID, feature_matrix, legal_actions
from visible_tracker import VisibleTracker


class SharedPolicyTests(unittest.TestCase):
    def test_every_legal_grid_action_and_wait_are_present(self):
        battle, _, catalogue = make_battle(9, "hog")
        battle.step([], 100)
        actions = legal_actions(battle)
        self.assertIsNone(actions[0])
        self.assertEqual(len(actions), len(set(actions)))
        hand = state(battle)["players"][0]["hand"]
        expected = {None}
        for slot, card in enumerate(hand):
            if card >= 0:
                expected.update((0, slot, x, y) for x, y in ACTION_GRID if battle.check_deploy(0, slot, x, y) == 0)
        ability = (0, royalesim.HAND_SIZE, 0, 0)
        if battle.check_deploy(*ability) == 0:
            expected.add(ability)
        self.assertEqual(set(actions), expected)

    def test_card_and_placement_can_change_features(self):
        battle, _, catalogue = make_battle(9, "hog")
        battle.step([], 100)
        tracker = VisibleTracker(0, {i: row[2] for i, row in catalogue.items()})
        obs = tracker.observation(state(battle), battle.hidden_uids())
        actions = legal_actions(battle)
        matrix = feature_matrix(obs, actions, catalogue)
        self.assertEqual(matrix.shape, (len(actions), 37))
        self.assertEqual(matrix[0, 10], 1)
        slots = {action[1] for action in actions[1:] if action[1] < royalesim.HAND_SIZE}
        self.assertGreaterEqual(len(slots), 2)
        first = next(iter(slots))
        same_card = [i for i, action in enumerate(actions) if action is not None and action[1] == first]
        self.assertFalse(np.array_equal(matrix[same_card[0]], matrix[same_card[-1]]))
        other = next(i for i, action in enumerate(actions) if action is not None and action[1] != first and action[1] < royalesim.HAND_SIZE)
        self.assertFalse(np.array_equal(matrix[same_card[0], 12:20], matrix[other, 12:20]))


if __name__ == "__main__":
    unittest.main()
