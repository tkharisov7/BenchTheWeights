"""Run a single research baseline in a fresh Bench the Weights episode."""
import argparse
import json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=("adaptive", "moment", "joint", "hybrid-v2", "head-poem-v2", "v2"), default="joint")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--max-passes", type=int, default=50)
    args = p.parse_args()
    from public_api import Rhine

    api = Rhine()
    if args.method == "moment":
        from adaptive import run
        from moment_repair import moments
        result = run(api, args.seed, args.max_passes, moments)
    elif args.method == "adaptive":
        from adaptive import run
        result = run(api, args.seed, args.max_passes)
    elif args.method == "joint":
        from joint import run
        result = run(api, args.seed, args.max_passes)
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
            result = run(api, "zo", args.seed, args.max_passes, api.trace_path(), "two_se")[0]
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

