"""Entry point for Round 00075 candidate archive (candidates/round-00075.pyz)."""

import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=("moment", "round-00075", "adaptive", "joint", "hybrid-v2", "head-poem-v2", "v2"),
        default="moment",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-passes", type=int, default=49)
    args = parser.parse_args()
    from public_api import Rhine

    api = Rhine()
    if args.method in ("moment", "round-00075"):
        from round_00075_staged_sym import (
            ENABLE_ACTIVATION_WEIGHTED_RANKING,
            ENABLE_PROVISIONAL_STAGING,
            run_round_00075,
        )

        result = run_round_00075(
            api,
            seed=args.seed,
            max_passes=min(49, args.max_passes),
            enable_provisional_staging=ENABLE_PROVISIONAL_STAGING,
            enable_activation_weighted_ranking=ENABLE_ACTIVATION_WEIGHTED_RANKING,
        )
        print(json.dumps(result))
        return

    import sys

    from entry import main as parent_main

    sys.argv = [
        sys.argv[0],
        "--method",
        args.method,
        "--seed",
        str(args.seed),
        "--max-passes",
        str(args.max_passes),
    ]
    parent_main()


if __name__ == "__main__":
    main()
