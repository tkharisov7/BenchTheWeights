"""Entry point for Round 00046 candidate archive (candidates/round-00046.pyz)."""

import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=("moment", "round-00046", "adaptive", "joint", "hybrid-v2", "head-poem-v2", "v2"),
        default="moment",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-passes", type=int, default=49)
    args = parser.parse_args()
    from public_api import Rhine

    api = Rhine()
    if args.method in ("moment", "round-00046"):
        from round_00046_zoar import run_round_00046

        result = run_round_00046(api, seed=args.seed, max_passes=min(49, args.max_passes))
        print(json.dumps(result))
        return

    if args.method == "adaptive":
        from adaptive import run

        result = run(api, args.seed, min(49, args.max_passes))
    elif args.method == "joint":
        from joint import run

        result = run(api, args.seed, min(49, args.max_passes))
    else:
        if args.method != "v2" and api.info["objective"] == "classification":
            from experiment import head_layout

            try:
                head_layout(api.info)
            except ValueError:
                args.method = "v2"
        else:
            args.method = "v2"
        if args.method == "v2":
            from solve import run

            result = run(api, "zo", args.seed, min(49, args.max_passes), api.trace_path(), "two_se")[0]
        elif args.method == "hybrid-v2":
            from hybrid import run_hybrid

            args.method = "hybrid"
            result = run_hybrid(api, args)
        else:
            from experiment import run_head

            args.method = "head-poem"
            result = run_head(api, args)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
