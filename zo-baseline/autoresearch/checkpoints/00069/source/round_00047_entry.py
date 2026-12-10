"""Entry point for Round 00047 candidate archive (candidates/round-00047.pyz)."""

import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=(
            "moment",
            "round-00047",
            "adaptive",
            "joint",
            "hybrid-v2",
            "head-poem-v2",
            "v2",
        ),
        default="moment",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-passes", type=int, default=49)
    args = parser.parse_args()
    from public_api import Rhine

    api = Rhine()
    if args.method in ("moment", "round-00047"):
        from round_00047_fwsp_dse import run_round_00047

        result = run_round_00047(api, seed=args.seed, max_passes=min(49, args.max_passes))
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
