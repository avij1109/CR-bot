"""Combine disjoint fixed-seed match reports after an extended evaluation."""

import json
from pathlib import Path

from benchmark import MATCHUPS, report_matches


def main():
    root = Path("artifacts")
    names = ("two_stage", "teacher_search")
    combined = {}
    seed_sets = {}
    for name in names:
        rows = []
        for suffix in ("", "_ext103_107"):
            rows += json.loads((root / f"benchmark_{name}{suffix}.json").read_text())
        keys = [(row["matchup"], row["seed"]) for row in rows]
        assert len(keys) == len(set(keys)), f"duplicate match in {name}"
        seed_sets[name] = set(keys)
        combined[name] = report_matches(rows, root / f"benchmark_{name}_combined.json")
    expected = {(matchup, seed) for matchup in MATCHUPS for seed in range(101, 108)}
    assert all(keys == expected for keys in seed_sets.values()), "unmatched held-out seeds"
    (root / "benchmark_combined_summary.json").write_text(json.dumps(combined, indent=2))
    print(json.dumps(combined, indent=2))


if __name__ == "__main__":
    main()
