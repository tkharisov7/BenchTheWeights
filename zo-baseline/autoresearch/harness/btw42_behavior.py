"""Keep incumbent bytes in candidates and record what actually ran."""

import ast
from collections import Counter
from hashlib import sha256
import json
from itertools import zip_longest
from zipfile import ZipFile

from btw42_edit_evidence import digest, scored_edit_digests

from btw42_shared_build import R81_SHA, members as shared_members


def contract(parent, name):
    return f"_btw_parent_{parent[:12]}", f"_btw_feature_{name[6:]}"


def entry(parent_module, feature_module, *, shared=False):
    hook = (
        "def _shared(probe):\n"
        "    from _btw_shared_episode import shared_episode\n"
        "    return shared_episode(fallback, probe)\n\n"
        "fallback.shared_episode = _shared\n\n"
        if shared else ""
    )
    return (
        "from runpy import run_module\n\n"
        "FEATURE_ENABLED = True\n\n"
        "def fallback():\n"
        f"    run_module({parent_module!r}, run_name='__main__')\n\n"
        + hook +
        "if __name__ == '__main__':\n"
        "    if FEATURE_ENABLED:\n"
        f"        from {feature_module} import main\n"
        "        main(fallback)\n"
        "    else:\n"
        "        fallback()\n"
    ).encode()


def verify_parent(parent, candidate, parent_module, feature_module):
    with ZipFile(parent) as old, ZipFile(candidate) as new:
        try:
            for name in old.namelist():
                target = parent_module+".py" if name=="__main__.py" else name
                if old.read(name)!=new.read(target):
                    raise ValueError(f"Frozen incumbent module changed: {name}")
            wrapper = new.read("__main__.py")
            if wrapper == entry(parent_module, feature_module, shared=True):
                if sha256(parent.read_bytes()).hexdigest() != R81_SHA:
                    raise ValueError("Shared episode requires the exact supported R81 parent")
                if any(new.read(name) != content for name, content in shared_members(old.read).items()):
                    raise ValueError("The deterministic shared-episode runtime changed")
            elif wrapper != entry(parent_module, feature_module):
                raise ValueError("The required deterministic feature-off wrapper changed")
            source=ast.parse(new.read(feature_module+".py"))
            if not any(isinstance(f,ast.FunctionDef) and f.name=="main" and len(f.args.args)==1
                       for f in source.body):
                raise ValueError("Expected feature main(fallback)")
        except KeyError as exc:
            raise ValueError(f"Missing incumbent or feature entry: {exc}") from exc


def trace_rows(path):
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        try:
            row=json.loads(line)
        except ValueError:
            continue
        if isinstance(row,dict):
            yield row


def charged_requests(path, count):
    # Only observable request fields. The oracle does not log custom input values.
    if not path.is_file():
        return None
    requests=[(r["request"].get("request"),r["request"].get("custom_inputs"))
              for r in trace_rows(path)
              if r.get("command")=="forward" and r.get("ok") is True and isinstance(r.get("request"),dict)]
    return requests if len(requests)==count and all(isinstance(req,dict) for req,_ in requests) else None


def parent_comparison(record, trajectory, control):
    if control is None or not (control/"development.json").is_file():
        return None,None,None,None
    parent=json.loads((control/"development.json").read_text())
    held,baseline=record["development_holdout"],parent["development_holdout"]
    if (any(record.get(k)!=parent.get(k) for k in ("method","task_id","seed"))
            or held.get("split_sha256")!=baseline.get("split_sha256") or held["before"]!=baseline["before"]):
        raise ValueError("Intervention comparison has mismatched development episodes")
    match=(held["signed_patch_sha256"]==baseline["signed_patch_sha256"] and held["after"]==baseline["after"]
           and record["forward_passes"]==parent["forward_passes"])
    own=charged_requests(trajectory.with_name("tool_log.jsonl"),record["forward_passes"])
    ref=charged_requests(control/"tool_log.jsonl",parent["forward_passes"])
    match_requests=divergence=None
    if own is not None and ref is not None:
        match_requests=own==ref
        for i,(a,b) in enumerate(zip_longest(own,ref)):
            if a!=b:
                divergence={"source":"evaluator","stage":"forward_request","calls_before":i}
                break
    return parent.get("experiment_sha256"),match,match_requests,divergence


def confirmed_proposal(reported, claimed, scored, final):
    """A confirmation refers to the nominated edit only when its bytes survived to the verifier."""
    if reported is False or (digest(claimed) and digest(final) and claimed != final):
        return False
    if reported is True and digest(claimed) and claimed == scored == final:
        return True
    return None


def evidence_outcome(row):
    outcome = row["mechanism_outcome"]
    if (outcome == "unknown" and row.get("proposed") is False and row.get("screened") is False
            and row.get("hypothesis_tested") is False and row.get("matches_parent_result") is True
            and row.get("matches_parent_requests") is True and "first_intervention" in row
            and row["first_intervention"] is None and not row.get("verified_scored_edit_sha256")
            and row.get("different_proposal_scored") is not True):
        return "untested"
    return outcome


def screen_counts(folder, tasks, counts):
    """Correct older unknown labels only for a corroborated, matching frozen panel."""
    behavior, manifest = folder / "behavior.json", folder / "candidate.json"
    if not counts.get("unknown") or not behavior.is_file() or not manifest.is_file():
        return counts
    episodes = json.loads(behavior.read_text())
    archive = json.loads(manifest.read_text()).get("candidate_sha256")
    rows = []
    for task in tasks:
        row = episodes.get(task, {})
        identity = row.get("identity", {})
        if not archive or (identity.get("archive"), identity.get("task"), identity.get("seed")) != (archive, task, 1):
            return counts
        rows.append(row)
    if Counter(r.get("mechanism_outcome") for r in rows) != counts:
        return counts
    return dict(Counter(evidence_outcome(row) for row in rows))


def episode(identity, record, trajectory, event, *, control=None):
    summary={}
    first_report=None
    budget=identity.get("budget")
    for row in trace_rows(trajectory):
        if row.get("event")=="coverage_summary":
            summary=row
        if row.get("event")=="btw42_study":
            event={**event,**row}
        if row.get("event")=="btw42_intervention" and first_report is None:
            at,stage=row.get("calls_before"),row.get("stage")
            if type(at) is int and 0<=at<=record["forward_passes"] and isinstance(stage,str) and stage:
                first_report=dict(source="candidate_reported",stage=stage,calls_before=at)
                if row.get("runtime_callable"):
                    first_report["callable"]=row["runtime_callable"]
    held=record["development_holdout"]
    confirmed=event.get("confirmed",event.get("accepted",summary.get("locked_confirmed")))
    selected=event.get("selected_component")
    screened=event.get("proposal_scored",event.get("screened",event.get("evaluated")))
    proposed=event.get("proposed")
    if proposed is None and event.get("status") in ("no_proposal","ineligible"):
        proposed=False
    won=event.get("won",True if selected else None)
    call=event.get("runtime_callable") or (first_report or {}).get("callable")
    solver=event.get("runtime_solver")
    parent,match,match_requests,divergence=parent_comparison(record,trajectory,control)
    fallback=bool(isinstance(parent,str) and solver==f"parent-{parent[:12]}")
    same_nominee=event.get("same_nominee")
    ranking=event.get("ranking_changed",True if same_nominee is False else None)
    different=event.get("different_proposal_scored")
    if same_nominee is True:
        different=False
    elif different is None and same_nominee is False and screened is True:
        different=not same_nominee
    own_edits=scored_edit_digests(trajectory.parent,held["signed_patch_sha256"])
    claim=event.get("proposal_sha256")
    verified=claim if isinstance(claim,str) and claim in own_edits else None
    baseline_edits=frozenset()
    consequential=False
    if parent is not None:
        baseline=json.loads((control/"development.json").read_text())["development_holdout"]
        baseline_edits=scored_edit_digests(control,baseline["signed_patch_sha256"])|{baseline["signed_patch_sha256"]}
        consequential=(held["signed_patch_sha256"]!=baseline["signed_patch_sha256"]
                       or held["after"]!=baseline["after"])
    distinct=(verified is not None and verified not in baseline_edits and different is not False)
    tested=True if distinct else False if proposed is False or screened is False or different is False else None
    consequential=consequential or (parent is not None and distinct)
    first=min((x for x in (divergence,first_report) if x is not None),
              key=lambda x:x["calls_before"],default=None)
    if first is not None:
        first=dict(first,remaining_calls=budget-first["calls_before"] if type(budget) is int else None)
    if tested is True:
        outcome="tested_lost" if won is False else "tested"
    elif consequential or match is False or divergence is not None:
        outcome="behavior_changed"
    elif match is match_requests is True and (different is False or fallback and tested is False and first is None):
        outcome="untested"
    else:
        outcome="unknown"
    attestation=record.get("study_patch_attestation") or {}
    execution=dict(archive_sha256=record.get("experiment_sha256"),
                   entry_callable=identity.get("entry_callable","__main__"),
                   reported_solver=solver,reported_callable=call,
                   matched_parent_archive_sha256=parent if fallback and match is match_requests is True else None)
    row = dict(identity=identity, entry="__main__.py", method=record["method"],
                reported_solver=solver, execution=execution, eligible=event.get("eligible"),
                eligibility_reason=event.get("eligibility_reason",event.get("status")),
                proposed=proposed, screened=screened, proposal_scored=tested, won=won,
                verified_scored_edit_sha256=verified, consequential_intervention=consequential,
                screening_decision=event.get("screening_decision",
                                             ("selected" if won else "rejected") if tested is True and type(won) is bool else None),
                ranking_changed=ranking, different_proposal_scored=different,
                confirmed=confirmed_proposal(confirmed,claim,verified,held["signed_patch_sha256"]),
                proposal_sha256=claim,
                final_edit_sha256=held["signed_patch_sha256"], claimed_patch_verified=attestation.get("matches"),
                hypothesis_tested=tested, mechanism_outcome=outcome, first_intervention=first,
                matches_parent_result=match,matches_parent_requests=match_requests,
                calls=record["forward_passes"], received=held["before"], repaired=held["after"])
    row["mechanism_outcome"] = evidence_outcome(row)
    return row
