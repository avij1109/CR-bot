"""Visible-state tracker invariants."""

import json
import unittest

import royalesim

from visible_tracker import VisibleTracker


def battle(red_deck):
    b = royalesim.Battle(
        card_names=None, slot_of_k=[[0, 1, 2], [0, 1, 2]],
        calibration_overrides={"cards.CARD_TABLE": json.dumps("client160635007_20261103")},
    )
    blue = [118, 117, 0, 23, 103, 10, 94, 123]
    b.reset(seed=5, decks=[blue, red_deck], forms=[[0, 0, 1, 2, 1, 0, 0, 0], [0] * 8], shuffle=0, start_tick=0, elixir_milli=[5000, 5000], tower_hp=None, spawns=[])
    b.step([], 500)
    return json.loads(b.state_json())


class TrackerTests(unittest.TestCase):
    def test_hidden_opponent_hand_does_not_change_observation(self):
        first = battle([117, 0, 1, 2, 3, 4, 5, 6])
        second = battle([0, 1, 2, 3, 117, 4, 5, 6])
        self.assertNotEqual(first["players"][1]["hand"], second["players"][1]["hand"])
        tracker = VisibleTracker(0, {117: 4, 0: 3}, {"poison_deck": {117, 0}})
        self.assertEqual(tracker.observation(first), tracker.observation(second))

    def test_poison_recently_spent_changes_cycle_belief(self):
        board = battle([117, 0, 1, 2, 3, 4, 5, 6])
        recent = VisibleTracker(0, {117: 4, 0: 3, 1: 3, 2: 4, 3: 5, 4: 4})
        available = VisibleTracker(0, recent.card_costs)
        for tracker in (recent, available):
            tracker.record_play(100, 1, 117)
        recent.record_play(200, 1, 0)
        for i, card in enumerate((0, 1, 2, 3), start=1):
            available.record_play(100 + 60 * i, 1, card)
        self.assertTrue(recent.observation(board)["opponent_cycle"][117]["definitely_out_of_hand"])
        self.assertTrue(available.observation(board)["opponent_cycle"][117]["possibly_available"])
        self.assertIn("unknown", available.observation(board)["matchup_candidates"])

    def test_unknown_ability_widens_elixir_range(self):
        board = battle([117, 0, 1, 2, 3, 4, 5, 6])
        tracker = VisibleTracker(0, {117: 4})
        tracker.record_play(100, 1, 117)
        before = tracker.observation(board)["opponent_elixir_interval"]
        tracker.record_ability(300, 1)
        after = tracker.observation(board)["opponent_elixir_interval"]
        self.assertLess(after[0], before[0])
        self.assertGreaterEqual(after[1], before[1])
        self.assertGreater(after[1] - after[0], before[1] - before[0])


if __name__ == "__main__":
    unittest.main()
