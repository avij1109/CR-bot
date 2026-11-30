"""Compare two search settings in mirror matches with sides swapped."""

import argparse
import json
from pathlib import Path

from benchmark import SearchPolicy, run_match


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-horizon", type=int, default=180)
    parser.add_argument("--candidate-positions", type=int, default=3)
    parser.add_argument("--tag", default="long")
    args = parser.parse_args()
    results = []
    for seed in (101, 103):
        for blue_setting in ("baseline", "candidate"):
            blue = SearchPolicy(120, 2) if blue_setting == "baseline" else SearchPolicy(args.candidate_horizon, args.candidate_positions)
            red = SearchPolicy(args.candidate_horizon, args.candidate_positions) if blue_setting == "baseline" else SearchPolicy(120, 2)
            row = run_match(seed, "mirror", blue, red)
            results.append({"blue_setting": blue_setting, **{key: value for key, value in row.items() if key not in ("examples", "trace")}})
            print(seed, "blue", blue_setting, "winner", row["winner"], "hp_diff", row["tower_hp_difference"], flush=True)
    Path(f"artifacts/search_calibration_{args.tag}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
