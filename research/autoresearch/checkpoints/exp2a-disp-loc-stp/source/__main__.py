"""Self-contained archive for Experiment 2A: Dispersion-Contrast MAD Localization + Fixed STP."""
import argparse
import json

from localized_zo import run
from scalar_zo import MAX_PASSES_HARD


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=("moment", "localized-disp-mad-stp"),
        default="moment",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-passes", type=int, default=MAX_PASSES_HARD)
    args = parser.parse_args()
    from public_api import Rhine

    api = Rhine()
    outcome = run(api, seed=args.seed, max_passes=min(MAX_PASSES_HARD, args.max_passes))
    print(json.dumps(outcome))


if __name__ == "__main__":
    main()
