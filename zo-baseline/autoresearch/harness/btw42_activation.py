"""Preregister one matched specialist episode without touching the sealed split."""

from inspect import signature
import math
import re

import btw42_behavior as behavior


CONTROL_TRACE = "control" in signature(behavior.episode).parameters


def checked_development(n, record, archive, task, seed, budget):
    def fingerprint(value):
        return isinstance(value,str) and re.fullmatch(r"[0-9a-f]{64}",value)

    if (not isinstance(record,dict) or record.get("status")!="ok" or record.get("experiment_sha256")!=archive
            or record.get("task_id")!=f"preview/{task}" or type(record.get("seed")) is not int
            or record["seed"]!=seed or record.get("method")!="moment"
            or type(record.get("forward_passes")) is not int or not 0<=record["forward_passes"]<=budget
            or type(record.get("edited_params")) is not int or record["edited_params"]<0
            or type(record.get("rejected_requests")) is not int or record["rejected_requests"]!=0):
        raise n.InvalidTrial(f"Invalid common-development record identity for {task}, seed {seed}")
    held=record.get("development_holdout")
    if (not isinstance(held,dict) or held.get("protocol")!="btw42-common-dev-v1"
            or any(type(held.get(k)) is not int or held[k]<1 for k in ("support","heldout"))
            or not all(fingerprint(held.get(k)) for k in ("split_sha256","signed_patch_sha256"))
            or any(type(held.get(k)) not in (float,int) or not -math.inf<held[k]<math.inf for k in ("before","after"))
            or not record["edited_params"] and held["before"]!=held["after"]):
        raise n.InvalidTrial(f"Invalid common-development holdout for {task}, seed {seed}")
    return held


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
        held = checked_development(n,record,archive,focus,plan["seed"],plan["budget"])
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
