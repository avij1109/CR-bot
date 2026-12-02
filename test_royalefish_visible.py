"""Focused checks for RoyaleFish's player-visible simulator adapter."""
import copy
import json
import random
import unittest

import numpy as np
import torch

import royalefish_pilot as R
from visible_tracker import VisibleTracker


class VisibleInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.net, cls.tau = R.load_model(R.UPSTREAM / "models" / "C-furnace-graveyard-v862.pt")

    def tracker(self, seat, catalogue):
        return VisibleTracker(seat, {i: row[2] for i, row in catalogue.items()})

    def test_modes_agree_when_all_inputs_are_public(self):
        for seat in (0, 1):
            with self.subTest(seat=seat):
                b, catalogue, _ = R.make_battle(2501, "mirror", seat, 30)
                obs = R.own_observation(self.tracker(seat, catalogue), b, seat)
                privileged = R.RoyalefishPolicy(self.net, self.tau, 30).encode(b, seat)
                visible = R.VisibleRoyalefishPolicy(self.net, self.tau, 30).encode(b, seat, obs)
                for a, z in zip(privileged[:4], visible[:4]):
                    np.testing.assert_array_equal(a, z)
                self.assertEqual(privileged[4], visible[4])

    def test_observed_delayed_play_recovers_chronological_history(self):
        for seat in (0, 1):
            with self.subTest(seat=seat):
                b, catalogue, ids = R.make_battle(2501, "mirror", seat, 30)
                b.step([], 140)
                obs = R.own_observation(self.tracker(seat, catalogue), b, seat)
                privileged = R.RoyalefishPolicy(self.net, self.tau, 30)
                visible = R.VisibleRoyalefishPolicy(self.net, self.tau, 30)
                privileged.record(100, 1 - seat, "Poison", 0, 3500, 25500)
                privileged.record(110, seat, "Skeletons", 0, 9000, 10000)
                visible.record_own(110, seat, "Skeletons", 0, 9000, 10000)
                visible.record_enemy_visible(130, 1 - seat, ids["Poison"], "Poison", 3500, 25500)
                np.testing.assert_array_equal(privileged.encode(b, seat)[3], visible.encode(b, seat, obs)[3])

    def test_real_hidden_tesla_is_removed_on_both_seats(self):
        for seat in (0, 1):
            with self.subTest(seat=seat):
                opponent = 1 - seat
                for seed in range(40, 80):
                    b, catalogue, ids = R.make_battle(seed, "tesla_variant", seat, 30)
                    b.step([], 100)
                    hand = R.state(b)["players"][opponent]["hand"]
                    if ids["Tesla"] in hand:
                        break
                else:
                    self.fail("no seeded opening Tesla")
                slot = hand.index(ids["Tesla"])
                command = None
                for x in range(500, 18000, 1000):
                    for y in range(500 if opponent == 0 else 17000,
                                   16000 if opponent == 0 else 32000, 1000):
                        candidate = (opponent, slot, x * R.SCALE, y * R.SCALE)
                        if b.check_deploy(*candidate) == 0:
                            command = candidate
                            break
                    if command:
                        break
                self.assertIsNotNone(command)
                self.assertEqual(b.step([command], 1)[0][1], 0)
                for _ in range(150):
                    b.step([], 1)
                    b.step_commands_run()
                    if any(e[R.EF["card_id"]] == ids["Tesla"] and
                           e[R.EF["uid"]] in b.hidden_uids() for e in R.state(b)["entities"]):
                        break
                else:
                    self.fail("Tesla never became hidden")
                obs = R.own_observation(self.tracker(seat, catalogue), b, seat)
                visible = R.VisibleRoyalefishPolicy(self.net, self.tau, 30)
                encoded = visible.encode(b, seat, obs)[0]
                self.assertGreater(visible.filtered_opponent_entities, 0)
                self.assertNotIn(R.P.VID["Tesla"], encoded[:, 0])
                self.assertIn(R.P.VID["Tesla"], R.RoyalefishPolicy(self.net, self.tau, 30).encode(b, seat)[0][:, 0])

    def test_hidden_opponent_changes_leave_inputs_identical_on_both_seats(self):
        for seat in (0, 1):
            with self.subTest(seat=seat):
                b, catalogue, ids = R.make_battle(2501, "mirror", seat, 30)
                tracker = self.tracker(seat, catalogue)
                obs = R.own_observation(tracker, b, seat)
                base = R.state(b)
                changed = copy.deepcopy(base)
                opponent = changed["players"][1 - seat]
                opponent["hand"] = list(reversed(opponent["hand"]))
                opponent["next_card"] = ids["Poison"]
                opponent["elixir_milli"] = 0
                opponent["abilities"] = [[1, 1, 2, ids["IceWizard"], 0]]
                opponent["evo"] = []
                opponent["tower_hp"] = [1, 1, 1]
                hidden = list(changed["entities"][0])
                hidden[R.EF["uid"]] = 999999
                hidden[R.EF["team"]] = 1 - seat
                hidden[R.EF["card_id"]] = ids["Knight"]
                hidden[R.EF["hp"]] = 999
                changed["entities"].append(hidden)
                visible = R.VisibleRoyalefishPolicy(self.net, self.tau, 30)
                visible.record_own(80, seat, "Skeletons", 0, 9000, 10000 if seat == 0 else 22000)
                visible.record_enemy_visible(90, 1 - seat, ids["Poison"], "Poison", 3500, 25500 if seat == 0 else 6500)
                before = visible.encode(b, seat, obs, raw_state=base)
                after = visible.encode(b, seat, obs, raw_state=changed)
                for a, z in zip(before[:4], after[:4]):
                    np.testing.assert_array_equal(a, z)
                self.assertEqual(before[4], after[4])
                privileged = R.RoyalefishPolicy(self.net, self.tau, 30)
                # The original path reads the unmodified live state; the
                # encoder unit test above is sensitive to its G[19] source.
                self.assertEqual(privileged.encode(b, seat)[1].shape, (25,))

    def test_wait_legal_play_and_exact_forms(self):
        found = False
        for seed in range(2501, 2521):
            b, catalogue, _ = R.make_battle(seed, "hog", 0, 30)
            tracker = self.tracker(0, catalogue)
            obs = R.own_observation(tracker, b, 0)
            self.assertEqual(sorted(zip((catalogue[c][0] for c in R.state(b)["players"][0]["deck"]),
                                        R.state(b)["players"][0]["forms"])), sorted(R.OUR))
            b.step([], 100)
            obs = R.own_observation(tracker, b, 0)
            wait_policy = R.VisibleRoyalefishPolicy(self.net, 1.0, 30)
            self.assertIsNone(wait_policy.choose(b, 0, catalogue, random.Random(seed), obs))
            play_policy = R.VisibleRoyalefishPolicy(self.net, 0.0, 30)
            action = play_policy.choose(b, 0, catalogue, random.Random(seed), obs)
            if action is not None and b.check_deploy(*action) == 0:
                response = b.step([action], 1)
                self.assertEqual(response[0][1], 0)
                found = True
                break
        self.assertTrue(found, "no legal model play found in 20 seeded starts")

    def test_opponent_hero_bits_follow_visible_spawn_and_ability(self):
        for seat in (0, 1):
            with self.subTest(seat=seat):
                b, catalogue, ids = R.make_battle(2501, "mirror", seat, 30)
                tracker = self.tracker(seat, catalogue)
                visible = R.VisibleRoyalefishPolicy(self.net, self.tau, 30)
                opponent = 1 - seat
                # Hero may begin outside the random opening hand; use the
                # simulator's public card data with a fixed opening order.
                b2 = R.royalesim.Battle(card_names=None, slot_of_k=[[0,1,2]] * 2,
                    calibration_overrides={"cards.CARD_TABLE": json.dumps(R.TABLE)})
                deck = [ids[n] for n, _ in R.OUR]
                forms = [f for _, f in R.OUR]
                b2.set_command_delay_ticks(30, 30)
                b2.reset(42, [deck,deck], 0, 0, [10000,10000], None, [], forms=[forms,forms])
                b2.step([], 100)
                slot = R.state(b2)["players"][opponent]["hand"].index(ids["IceWizard"])
                y = 10000 if opponent == 0 else 22000
                b2.step([(opponent,slot,9000*R.SCALE,y*R.SCALE)],1)
                for _ in range(31):
                    b2.step([],1)
                    b2.step_commands_run()
                for e in R.state(b2)["entities"]:
                    if e[1] == opponent and e[3] == ids["IceWizard"]:
                        visible.observe_spawn(e, R.state(b2)["tick"], seat)
                before = visible.encode(b2, seat, R.own_observation(tracker,b2,seat))[1]
                self.assertEqual(tuple(before[19:21]), (1.0, 0.0))
                b2.step([],30)
                b2.step([(opponent,4,0,0)],1)
                for _ in range(31):
                    b2.step([],1)
                    for event in b2.step_commands_run():
                        if event[2] == "ability" and event[4] == 0:
                            visible.observe_ability(b2, opponent, seat)
                after = visible.encode(b2, seat, R.own_observation(tracker,b2,seat))[1]
                self.assertEqual(tuple(after[19:21]), (0.0, 1.0))
                for _ in range(1000):
                    if not any(e[1] == opponent and e[3] == ids["IceWizard"]
                               for e in R.state(b2)["entities"]):
                        break
                    b2.step([], 1)
                else:
                    self.fail("Hero did not leave the board within 1000 ticks")
                gone = visible.encode(b2, seat, R.own_observation(tracker,b2,seat))[1]
                self.assertEqual(tuple(gone[19:21]), (0.0, 0.0))
                self.assertEqual(tuple(R.RoyalefishPolicy(self.net, self.tau, 30).encode(b2,seat)[1][19:21]),
                                 (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
