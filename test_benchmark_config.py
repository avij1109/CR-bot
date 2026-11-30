"""Benchmark deck and legal-action contract."""

import unittest

import royalesim

from benchmark import MATCHUPS, OUR, candidate_actions, make_battle, state


class BenchmarkConfigTests(unittest.TestCase):
    def test_corrected_forms_and_matchups_load(self):
        for matchup in MATCHUPS:
            battle, ids, _ = make_battle(9, matchup)
            player = state(battle)["players"][0]
            loaded = {card_id: form for card_id, form in zip(player["deck"], player["forms"])}
            expected = {ids[name]: form for name, form in OUR}
            self.assertEqual(loaded, expected)
            self.assertEqual(loaded[ids["Knight"]], 1)
            self.assertEqual(loaded[ids["Skeletons"]], 0)

    def test_candidate_mask_accepts_every_offered_action(self):
        battle, _, catalogue = make_battle(9, "hog")
        battle.step([], 100)
        options = candidate_actions(battle, 0, catalogue)
        self.assertTrue(options)
        for command in options:
            self.assertEqual(royalesim.DEPLOY_REASONS[battle.check_deploy(*command)], "OK")


if __name__ == "__main__":
    unittest.main()
