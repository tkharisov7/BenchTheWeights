"""Replay the R322 cancellation rejection and screen one forced pair on development only."""

import argparse
import json
import math
from pathlib import Path
from zipfile import ZipFile

from author_native import package
from btw42_activation import run as matched_development
from btw42_behavior import trace_rows
from btw42_shared_build import R81_SHA
from check_native_live import deployment, freeze_plan, live_worker
import overnight as n


ORIGINAL = "a971dfb0fee4e7e5d5a5c2e10e5fa68ff0317d79836774918fd729a1b0615281"
TASK = "task-30"
REJECT = "        return 'no_common_direction_cancellation', None\n"
INTERVENTION = """        # Diagnostic only: attenuate both channels while exactly preserving their weight-implied direction.
        replacement = w.copy()
        replacement[row, pos] *= .5
        replacement[row, neg] *= .5
        print(json.dumps(dict(event='r322_forced_pair', tensor=name, row=row, columns=[pos, neg],
                              measured_slope=k, in_slope_range=.5 <= k <= 2,
                              cancellation_fraction=abs(p + k * n) / max(p, -k * n),
                              weight_implied_slope=-p / n, changed_entries=2), allow_nan=False), file=sys.stderr)
        return 'r322_forced_static_direction', {name: replacement}
"""


def build(parent, historical, output):
    if n.sha(parent) != R81_SHA or n.sha(historical) != ORIGINAL:
        raise n.InvalidTrial("R322 diagnostic requires the frozen R81 and R322 archives")
    if output.resolve() in {parent.resolve(), historical.resolve()}:
        raise n.InvalidTrial("The derived archive must not replace a frozen input")
    with ZipFile(historical) as archive:
        source = archive.read("_btw_feature_00322.py").decode()
    if source.count(REJECT) != 1:
        raise n.InvalidTrial("The R322 cancellation branch changed")
    package(parent, output, R81_SHA, "round-90322", source.replace(REJECT, INTERVENTION))
    return n.sha(output)


def run(folder):
    settings, _, runtime = deployment(while_paused=True)
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "forced-r322.pyz"
    digest = build(n.archive_path(R81_SHA), n.archive_path(ORIGINAL), archive)
    plan = dict(candidate=digest, historical=ORIGINAL, comparator=R81_SHA, task=TASK,
                seed=1, budget=49, runtime=runtime, revision=n.REVISION)
    freeze_plan(folder, plan)
    if n.freeze_control(archive) != digest:
        raise n.InvalidTrial("The forced archive changed after preregistration")
    worker = live_worker(folder, settings["gpus"], runtime, while_paused=True)
    for arm in ("natural", "forced"):
        (folder / arm).mkdir(exist_ok=True)
    historical = matched_development(n, worker, folder / "natural", ORIGINAL, R81_SHA, TASK)
    forced = matched_development(n, worker, folder / "forced", digest, R81_SHA, TASK)
    if historical["candidate"]["identity"]["reserved"] != forced["candidate"]["identity"]["reserved"]:
        raise n.InvalidTrial("Natural and forced episodes reserved different development examples")
    trial = n.score_path(digest, "common-development", runtime) / f"{TASK}-s1-moment"
    output = (trial / "solver_output.txt").read_text()
    details = [json.loads(line) for line in output.splitlines() if line.startswith('{"event": "r322_forced_pair"')]
    screens = [row for row in trace_rows(trial / "killreal_trajectory.jsonl")
               if row.get("event") == "screen" and row.get("proposal") == "specialist: r322_forced_static_direction"]
    candidate = forced["candidate"]
    evidence = candidate["verified_scored_edit_sha256"]
    if (len(details) != 1 or len(screens) != 1 or screens[0]["edited"] != 2
            or not all(math.isfinite(screens[0][key]) for key in ("gain", "se"))
            or candidate["proposal_scored"] is not True or not evidence or evidence != candidate["proposal_sha256"]):
        raise n.InvalidTrial("The verifier did not attest one finite paired score on the two forced entries")
    report = dict(plan=plan, natural=historical, forced=forced,
                  natural_guard=details[0], forced_screen=screens[0])
    n.write(folder / "report.json", report)
    print(folder / "report.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder.resolve())
