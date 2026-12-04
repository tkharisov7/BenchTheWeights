"""Preregister one matched specialist episode without touching the sealed split."""

from inspect import signature
import re

import btw42_behavior as behavior


CONTROL_TRACE = "control" in signature(behavior.episode).parameters


def sealed_failure(folder, failure):
    """Distinguish the known manifest capacity limit from runner failures."""
    detail = str(failure)
    match = re.search(r"\b(manifest-[0-9]+\.log)\b", detail)
    if match:
        log = folder / match[1]
        if log.is_file():
            for line in reversed(log.read_text().splitlines()):
                if line.startswith("ExhaustedSplit: "):
                    return dict(status="coverage-unavailable", phase="manifest", log=match[1],
                                reason=line.removeprefix("ExhaustedSplit: "))
    return dict(status="runner-error", phase="specialist", reason=detail)


def run(n, worker, folder, digest, comparator, focus):
    if focus not in n.ALL_TASKS or not worker.runtime:
        raise n.InvalidTrial("Expected a preregistered common-development task")
    task_file = n.EVALUATOR / "cache/hf-tasks" / n.REVISION / focus / "task.json"
    meta = n.read(task_file)
    gap = meta["test_score_original_network"] - meta["test_score_given_network"]
    if not gap > 0:
        raise n.InvalidTrial("Invalid pinned development recovery denominator")
    plan = dict(task=focus, candidate=digest, comparator=comparator, revision=n.REVISION,
                runtime=worker.runtime, corruption=n.sha(task_file), seed=1,
                budget=min(49, meta["limits"]["max_forward_passes"]), protocol="btw42-common-dev-v1")
    plan_path = folder / "specialist-development-plan.json"
    log = folder / "specialist-development.json"
    if plan_path.is_file():
        if n.read(plan_path) != plan:
            raise n.InvalidTrial("The frozen specialist development episode changed")
    else:
        n.write(plan_path, plan)
    if log.is_file():
        result = n.read(log)
        if result["plan"] != plan:
            raise n.InvalidTrial("Specialist result does not match the frozen episode")
        return result

    def episode(archive, control=None):
        dev = worker.bench(archive, (focus,), (1,), True, common=True)
        trial = dev / f"{focus}-s1-moment"
        record = n.read(trial / "development.json")
        n.check_trial(record, archive)
        held = record["development_holdout"]
        if (record["status"] != "ok" or record["seed"] != plan["seed"]
                or record["method"] != "moment" or record["task_id"] != f"preview/{focus}"
                or held["protocol"] != plan["protocol"] or record["forward_passes"] > plan["budget"]):
            raise n.InvalidTrial("Invalid specialist development episode")
        identity = dict(archive=archive, task=focus, revision=plan["revision"],
                        runtime=plan["runtime"], corruption=plan["corruption"], seed=1,
                        budget=plan["budget"], reserved=held["split_sha256"])
        compare = {"control":control} if CONTROL_TRACE else {}
        item = behavior.episode(identity, record, trial / "killreal_trajectory.jsonl",
                                n.study_event(trial, record), **compare)
        item["recovery"] = (held["after"] - held["before"]) / gap
        return item, trial

    worker.status("specialist-common-development", task=focus, candidate=digest[:12])
    base, control = episode(comparator)
    candidate, _ = episode(digest, control)
    if (base["identity"]["reserved"], base["received"]) != (candidate["identity"]["reserved"], candidate["received"]):
        raise n.InvalidTrial("The specialist received a different split or starting model score")
    same_policy = (all(base[k] == candidate[k] for k in ("repaired", "final_edit_sha256", "calls"))
                   and candidate.get("matches_parent_requests") is not False)
    tested = candidate["hypothesis_tested"]
    fallback = (candidate["eligible"] is False and candidate["reported_solver"] == f"parent-{comparator[:12]}"
                and same_policy and not candidate.get("first_intervention"))
    status = ("mechanism-tested" if tested is True else "fallback-only"
              if tested is False and fallback else "behavior-changed"
              if not same_policy or candidate.get("first_intervention") else "not-tested"
              if tested is False else "unknown")
    result = dict(plan=plan, status=status, incumbent=base, candidate=candidate,
                  same_policy=same_policy, delta=candidate["recovery"] - base["recovery"])
    n.write(log, result)
    return result
