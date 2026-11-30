"""Count exact corrected-deck matches in the pinned replay shards."""

from collections import Counter
import json
from pathlib import Path

import duckdb


ROOT = Path("artifacts/il_replay_1115")
WANTED = frozenset(
    {
        "graveyard", "poison", "knight-ev1", "ice-wizard-hero",
        "furnace-ev1", "skeletons", "goblin-hut", "barbarian-barrel",
    }
)


def exact_side(payload):
    found = []
    for side in ("team", "opponent"):
        deck = payload["battle"][side]["players"][0]["deck"]
        if frozenset(card["card_key"] for card in deck) == WANTED and len(deck) == 8:
            found.append(side)
    return found


def main():
    shards = sorted((ROOT / "replays").glob("*.parquet"))
    assert len(shards) == 32, f"Expected 32 pinned replay shards; found {len(shards)}"
    totals = Counter()
    opponents = Counter()
    selected = ROOT / "exact_matches.jsonl"
    connection = duckdb.connect()
    connection.execute("SET threads=4")
    with selected.open("w") as output:
        for shard in shards:
            rows = connection.execute(
                "SELECT replay_tag, ranked_league, payload_json FROM read_parquet(?)",
                [str(shard)],
            ).fetchall()
            totals["scanned"] += len(rows)
            for tag, league, raw in rows:
                payload = json.loads(raw)
                sides = exact_side(payload)
                if not sides:
                    continue
                totals["matches"] += 1
                for side in sides:
                    totals[f"side_{side}"] += 1
                    other = "opponent" if side == "team" else "team"
                    other_deck = payload["battle"][other]["players"][0]["deck"]
                    opponents[tuple(sorted(card["card_key"] for card in other_deck))] += 1
                    output.write(json.dumps({"replay_tag": tag, "league": league, "our_side": side, "payload": payload}, separators=(",", ":")) + "\n")
            print(shard.name, len(rows), "rows; cumulative exact", totals["matches"], flush=True)
    summary = {
        "dataset_revision": "90273c9116825a50c9f4bea0b643368cb77bff56",
        "wanted_deck": sorted(WANTED),
        "counts": dict(totals),
        "top_opponents": [{"cards": list(deck), "matches": n} for deck, n in opponents.most_common(15)],
    }
    (ROOT / "scan_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["counts"], indent=2))


if __name__ == "__main__":
    main()
