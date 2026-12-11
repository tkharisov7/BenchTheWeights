"""Check the task-30 CPU development replay of R81 and R394's two initial reads."""

import argparse
import json
from pathlib import Path


R81 = "1008f949cbdaf25fedbc82f4c7a760a97d1cc4ca0c78ff160bfc35445ad0aa57"
R394 = "d08bd33efdb84fc99006d5ed669c3cc318184036a42ebe614c1ce89e06bc3343"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def records(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def forwards(directory):
    return [
        (row["request"]["request"], row["request"].get("custom_inputs"))
        for row in records(directory / "tool_log.jsonl")
        if row["command"] == "forward" and row["ok"] is True
    ]


def load_run(directory):
    result = json.loads((directory / "development.json").read_text())
    require(
        (result["status"], result["task_id"], result["method"], result["seed"])
        == ("ok", "preview/task-30", "moment", 1),
        f"{directory} must contain a completed task-30 moment run with seed 1",
    )
    holdout = result["development_holdout"]
    require(holdout["protocol"] == "btw42-common-dev-v1", f"{directory} used a different development protocol")
    requests = forwards(directory)
    require(len(requests) == result["forward_passes"] == 49, f"{directory} lacks 49 charged forwards")
    studies = [
        row for row in records(directory / "killreal_trajectory.jsonl")
        if row["event"] == "btw42_study"
    ]
    return result["experiment_sha256"], holdout, requests, studies


def check(control_path, frozen_path, abstain_path, archived_path):
    control, frozen, abstain = map(load_run, (control_path, frozen_path, abstain_path))
    require((control[0], frozen[0]) == (R81, R394), "Expected the exact R81 and R394 archives")
    require(abstain[0] not in (R81, R394), "Expected a separate diagnostic archive")
    require(
        len({tuple(run[1][field] for field in ("split_sha256", "support", "heldout", "before"))
             for run in (control, frozen, abstain)}) == 1,
        "The three runs must use the same development split and starting score",
    )
    for run, reason in ((frozen, "provisional_contrast_not_supported"),
                        (abstain, "diagnostic_two_reads_then_abstain")):
        studies = run[3]
        require(len(studies) == 1, "Expected one candidate study attestation")
        study = studies[0]
        require(study["eligibility_reason"] == reason and study["proposed"] is False and study["confirmed"] is False,
                f"Expected an abstention with reason {reason}")
    require(frozen[2] == abstain[2], "Frozen and diagnostic runs issued different charged requests")
    if archived_path is not None:
        require(len(archived := forwards(archived_path)) >= 2 and frozen[2][:2] == archived[:2],
                "The two initial requests differ from the archived R394 run")
    require(control[2][0] != frozen[2][0], "Expected the two reads to alter the first request")
    require(frozen[1] == abstain[1], "Frozen and diagnostic runs produced different held-out results")
    require(control[1]["signed_patch_sha256"] != abstain[1]["signed_patch_sha256"],
            "Expected the two reads to alter the final patch")
    delta = abstain[1]["after"] - control[1]["after"]
    require(delta < 0, "Expected lower held-out score after the two reads")
    for label, run in zip(("R81", "R394", "Two reads then abstain"), (control, frozen, abstain)):
        print(f"{label}  score {run[1]['after']:.10f}  calls {len(run[2])}  patch SHA-256 {run[1]['signed_patch_sha256']}")
    print(f"Frozen and diagnostic requests, patch, and held-out score match. Score delta {100 * delta:+.5f} pp.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path, help="R81 task-30 CPU development output directory")
    parser.add_argument("frozen", type=Path, help="Frozen R394 task-30 CPU development output directory")
    parser.add_argument("abstain", type=Path, help="Two-read abstention variant task-30 CPU output directory")
    parser.add_argument("--archived", type=Path, help="Optional originally recorded R394 development trial directory")
    args = parser.parse_args()
    try:
        check(args.control, args.frozen, args.abstain, args.archived)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"Replay check failed: {exc}\n")


if __name__ == "__main__":
    main()
