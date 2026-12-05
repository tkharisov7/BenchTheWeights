"""Bounded paired development replay of the R81 quadratic stage-two experiment."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import overnight as n
from btw42_activation import run as matched_development
from btw42_behavior import charged_requests, trace_rows
from btw42_shared_build import R81_SHA
from check_native_live import deployment, freeze_plan, live_worker
from specialist_context import intact_control


TASKS = ("task-20", "task-17", "task-08")
INTACT = dict(task="task-17", split_seed=43170, solver_seed=1, budget=49,
              fault="clean", protocol="btw42-intact-dev-v1")


def trace_summary(trial):
    rows = list(trace_rows(trial / "killreal_trajectory.jsonl"))
    def event(name):
        return next((r for r in reversed(rows) if r.get("event") == name), None)

    coverage = event("coverage_summary")
    finish = event("finish")
    if not coverage or not finish:
        raise n.InvalidTrial("Incomplete R81 trace in " + str(trial))
    return dict(stage2_start=event("symps_stage2_start"), quadratic=event("quadratic_stage2"),
                stage2_accepted=coverage["stage2_accepted"], locked_confirmed=coverage["locked_confirmed"],
                winning_proposal=coverage["winning_proposal"], confirmation=event("locked_confirmation"),
                edited_params=finish["edited_params"])


def run(archive, folder):
    settings, signed_runtime, runtime = deployment(while_paused=True)
    if n.sha(n.archive_path(R81_SHA)) != R81_SHA:
        raise n.InvalidTrial("R81 comparator digest mismatch")
    n.validate_archive(archive)
    candidate = n.freeze_control(archive)
    if candidate == R81_SHA:
        raise n.InvalidTrial("Candidate is identical to the frozen comparator")
    folder.mkdir(parents=True, exist_ok=True)
    plan = dict(candidate=candidate, comparator=R81_SHA, tasks=list(TASKS), intact=INTACT,
                signed_runtime=signed_runtime, evaluator=settings["evaluator_key"], runtime=runtime,
                revision=n.REVISION, gpus=settings["gpus"], seed=1, budget=49)
    freeze_plan(folder, plan)
    worker = live_worker(folder, settings["gpus"], runtime, while_paused=True)
    # Batch first so the guarded evaluator can distribute the tasks over its two GPUs.
    roots = {a: worker.bench(a, TASKS, (1,), True, common=True) for a in (R81_SHA, candidate)}
    rows = {}
    for task in TASKS:
        metadata = n.read(n.EVALUATOR / "cache/hf-tasks" / n.REVISION / task / "task.json")
        with TemporaryDirectory(dir=folder) as scratch:
            result = matched_development(n, worker, Path(scratch), candidate, R81_SHA, task)
        row = dict(metric=metadata["metric"], delta_recovery_pp=100 * result["delta"],
                   reserved=result["candidate"]["identity"]["reserved"])
        for arm, digest in (("incumbent", R81_SHA), ("candidate", candidate)):
            item = result[arm]
            trial = roots[digest] / (task + "-s1-moment")
            record = n.read(trial / "development.json")
            row[arm] = dict(recovery=item["recovery"], solved=item["recovery"] >= .75,
                            received=item["received"], repaired=item["repaired"],
                            calls=item["calls"], final_edit_sha256=item["final_edit_sha256"],
                            record_sha256=n.sha(trial / "development.json"), **trace_summary(trial))
            if row[arm]["edited_params"] != record["edited_params"]:
                raise n.InvalidTrial("Trace edits disagree with the evaluator on " + task)
        row["matched_requests"] = result["candidate"].get("matches_parent_requests")
        row["same_final_edit"] = row["candidate"]["final_edit_sha256"] == row["incumbent"]["final_edit_sha256"]
        rows[task] = row
    intact = intact_control(n, worker, folder, candidate, R81_SHA, dict(intact=INTACT))
    requests = []
    for arm, digest in (("comparator", R81_SHA), ("candidate", candidate)):
        root = folder / "specialist-intact" / digest
        metrics = next(reversed(sorted(root.glob("*/metrics.json"))))
        intact[arm]["record_sha256"] = n.sha(metrics)
        trace = trace_summary(metrics.parent)
        if trace["edited_params"] != intact[arm]["edited_params"]:
            raise n.InvalidTrial("Intact trace edits disagree with the evaluator")
        intact[arm].update(trace)
        requests.append(charged_requests(metrics.parent / "tool_log.jsonl", intact[arm]["calls"]))
    intact["matched_requests"] = requests[0] == requests[1] if None not in requests else None
    fallback = rows[TASKS[-1]]
    event = fallback["candidate"]["quadratic"] or {}
    fallback_ok = (event.get("branch") == "fallback" and fallback["matched_requests"] is True
                   and fallback["same_final_edit"] and fallback["delta_recovery_pp"] == 0
                   and fallback["candidate"]["calls"] == fallback["incumbent"]["calls"]
                   and fallback["candidate"]["locked_confirmed"] == fallback["incumbent"]["locked_confirmed"])
    report = dict(plan=plan, development=rows, exact_low_budget_fallback=fallback_ok, intact=intact)
    n.write(folder / "report.json", report)
    print(folder / "report.json", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    report = run(args.archive.resolve(), args.folder.resolve())
    if not report["exact_low_budget_fallback"]:
        raise SystemExit("Low-budget fallback differed from frozen R81. See report.json.")
    if not report["intact"]["passes"]:
        raise SystemExit("Intact control failed. See report.json.")
