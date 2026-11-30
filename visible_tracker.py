"""Conservative visible-state features for a single RoyaleSim seat."""

from dataclasses import dataclass, field
import math


@dataclass
class VisibleTracker:
    our_team: int
    card_costs: dict[int, int]
    archetypes: dict[str, set[int]] = field(default_factory=dict)
    opponent_plays: list[tuple[int, int]] = field(default_factory=list)
    our_plays: list[tuple[int, int]] = field(default_factory=list)
    opponent_abilities: list[tuple[int, int | None]] = field(default_factory=list)

    def record_play(self, tick: int, team: int, card_id: int):
        (self.our_plays if team == self.our_team else self.opponent_plays).append((tick, card_id))

    def record_ability(self, tick: int, team: int, cost: int | None = None):
        if team != self.our_team:
            self.opponent_abilities.append((tick, cost))

    @staticmethod
    def _regenerate(low: float, high: float, start: int, end: int):
        for tick in range(start, end):
            rate = 1 if tick < 2400 else 2 if tick < 4800 else 3
            amount = 1000.0 * rate / 56.0
            low, high = min(10000.0, low + amount), min(10000.0, high + amount)
        return low, high

    def opponent_elixir_interval(self, tick: int):
        # Initial elixir and any unseen elixir changes are uncertain. The
        # interval stays wide; it never reads the simulator's opponent mana.
        low, high, previous = 5000.0, 10000.0, 0
        spends = [(played_at, self.card_costs.get(card)) for played_at, card in self.opponent_plays]
        spends += self.opponent_abilities
        for played_at, cost in sorted(spends, key=lambda item: item[0]):
            if played_at > tick:
                break
            low, high = self._regenerate(low, high, previous, played_at)
            if cost is None:
                low, high = 0.0, 10000.0
            else:
                low, high = max(0.0, low - cost * 1000), max(0.0, high - cost * 1000)
            previous = played_at
        low, high = self._regenerate(low, high, previous, tick)
        return [max(0, math.floor(low) - 1), min(10000, math.ceil(high) + 1)]

    def observation(self, state: dict, hidden_uids=()):
        tick = state["tick"]
        own = state["players"][self.our_team]
        other = state["players"][1 - self.our_team]
        hidden = set(hidden_uids)
        visible_entities = []
        for row in state["entities"]:
            if row[0] in hidden and row[1] != self.our_team:
                continue
            # Only fields visible on the board. In particular, no opponent
            # hand, deck, forms, elixir, next card, or queued commands.
            visible_entities.append((row[0], row[1], row[3], row[4], row[5], row[6], row[7], row[11]))
        seen = {card for _, card in self.opponent_plays}
        possible_matchups = [name for name, cards in self.archetypes.items() if seen <= cards]
        possible_matchups.append("unknown")
        cycle = {}
        for card in seen:
            last = max(i for i, (_, played) in enumerate(self.opponent_plays) if played == card)
            since = len(self.opponent_plays) - last - 1
            cycle[card] = {
                "other_plays_since": since,
                "definitely_out_of_hand": since < 4,
                "possibly_available": since >= 4,
            }
        our_cycle = {}
        for card in set(card for _, card in self.our_plays):
            last = max(i for i, (_, played) in enumerate(self.our_plays) if played == card)
            our_cycle[card] = len(self.our_plays) - last - 1
        return {
            "tick": tick,
            "our_hand": tuple(own["hand"]),
            "our_next_card": own["next_card"],
            "our_elixir_milli": own["elixir_milli"],
            "our_deck": tuple(own["deck"]),
            "our_forms": tuple(own["forms"]),
            "our_evolution_counts": tuple(tuple(row) for row in own["evo"]),
            "our_abilities": tuple(tuple(row) for row in own["abilities"]),
            "our_cycle_plays_since": our_cycle,
            "our_tower_hp": tuple(own["tower_hp"]),
            "opponent_tower_hp": tuple(other["tower_hp"]),
            "entities": tuple(visible_entities),
            "opponent_seen_cards": tuple(sorted(seen)),
            "opponent_cycle": cycle,
            "opponent_elixir_interval": self.opponent_elixir_interval(tick),
            "matchup_candidates": tuple(possible_matchups),
        }
