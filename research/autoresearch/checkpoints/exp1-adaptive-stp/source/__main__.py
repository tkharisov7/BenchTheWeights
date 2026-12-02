"""Self-contained scalar-only ZO archive for Experiment 1 arm: adaptive_stp."""
import argparse
import json

from scalar_zo import MAX_PASSES_HARD, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=("moment", "scalar-adaptive-stp"),
        default="moment",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-passes", type=int, default=MAX_PASSES_HARD)
    args = parser.parse_args()
    from public_api import Rhine

    api = Rhine()
    outcome = run(api, arm='adaptive_stp', seed=args.seed, max_passes=min(MAX_PASSES_HARD, args.max_passes))
    print(json.dumps(outcome))


if __name__ == "__main__":
    main()
