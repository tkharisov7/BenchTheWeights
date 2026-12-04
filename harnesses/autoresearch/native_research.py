"""Design briefs and matched development feedback for native Codex cohorts."""

from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

from atomic_replace import replace


LANES = (
    ("incumbent-extension", ("task-10",), "Ablate or extend exactly one measured parent repair stage. Preserve feature-off parity."),
    ("specialist", ("task-05", "task-06"), "Adapt the documented producer-to-consumer diagnosis to a compatible repair. Name a fresh fault and intact control, and predict an edit that the supervisor can observe."),
    ("independent-mechanism", ("task-31",), "Choose a different repair operator. Do not submit another ranking or trigger variant without a different screened edit."),
)
TRACE = dict(source="https://arxiv.org/html/2611.37936v1#S5.F13", agent="GPT-6.2 Astra",
             event="Reconsidered the apparently faulty producer, localized the consuming stage, then verified its edit with an independent signal from the next block.")


def briefing(n, wave_dir):
    older = sorted(p for p in wave_dir.parent.glob("wave-*/shortlist.json") if p.parent < wave_dir)
    if not older:
        return {"recent":[],"routing_diagnosis":None}
    previous = older[-1].parent
    roster = n.read(previous/"intake.json")["members"]
    reasons = Counter()
    scored = trials = 0
    recent, retained = [], []
    for name in roster:
        folder = n.STATE/name
        behavior = folder/"behavior.json"
        if behavior.is_file():
            for event in n.read(behavior).values():
                trials += 1
                scored += int(event.get("proposal_scored") is True and event.get("different_proposal_scored") is not False)
                if reason := event.get("eligibility_reason"):
                    if isinstance(reason,str):
                        reasons[reason[:80]] += 1
        check = folder/"specialist-development.json"
        if check.is_file():
            episode = n.read(check)
            candidate = episode["candidate"]
            scored += int(candidate.get("proposal_scored") is True and candidate.get("different_proposal_scored") is not False)
            recent.append(dict(source_round=name,dev_case=episode["plan"]["task"],delta=episode["delta"],
                               status=episode["status"],proposal_scored=candidate.get("proposal_scored")))
        if (composition:=folder/"composition-evidence.json").is_file():
            evidence = n.read(composition)
            if evidence.get("reproducible_development_gain") is True:
                retained.append(evidence)
    note = None if scored or not trials else dict(previous=previous.name, development_results=trials,
        scored_distinct_proposals=0, main_reasons=dict(reasons.most_common(5)),
        action="Diagnose a compatible no-proposal branch before proposing another router. Require an edit to reach screening.")
    if note is not None:
        n.write(wave_dir/"routing-diagnosis.json",note)
    return dict(recent=recent,retained_for_composition=retained,routing_diagnosis=note)


def assignment(slot, prior, specialist):
    lane, cases, direction = LANES[slot-1]
    diagnostic = prior["routing_diagnosis"]
    if diagnostic and slot==1:
        direction = diagnostic["action"] + " " + direction
    brief=dict(lane=lane,targets=list(cases),compatible_cases=list(cases),intervention=direction,
               require_trace=(lane=="specialist"),call_limit=49)
    if brief["require_trace"]:
        brief.update(targets=specialist["cases"],compatible_cases=specialist["cases"],
                     intervention=specialist.get("intervention",direction), specialist_context=specialist)
    return brief


def author_evidence(prior, specialist):
    rows = [dict(round=item["source_round"],task=item["dev_case"],policy_delta_pp=100*item["delta"],
                 status=item["status"],proposal_scored=item["proposal_scored"]) for item in prior["recent"]]
    if diagnostic:=prior["routing_diagnosis"]:
        rows.append(dict(stage="routing-diagnosis",lesson=diagnostic["action"],
                         reason=", ".join(f"{key} ({count})" for key,count in diagnostic["main_reasons"].items())))
    rows.extend(dict(hypothesis="Composition follow-up only after intact control",source=item["candidate"],
                     compatible_case=", ".join(item["cases"]),paired_gain_pp=100*min(item["deltas"]))
                for item in prior.get("retained_for_composition",[]))
    if specialist:
        rows.append(specialist.get("trace") or dict(
            source=TRACE["source"],mechanism=TRACE["agent"],observed_trace_event=TRACE["event"]))
    return rows


def author_receipt(n,worker,folder,parent,stage,prior):
    from author_native import AuthorFailure, author

    for path in sorted(folder.glob("native-author/*/receipt.json")):
        try:
            data=n.read(path)
        except (OSError,ValueError):
            continue
        if isinstance(data,dict) and data.get("status")=="authored":
            return path
    evidence=author_evidence(prior,stage.get("specialist_context"))
    while True:
        worker.wait_for_quota()
        worker.status("designing", candidate=f"{folder.name}.pyz", author="native-codex-exec")
        try:
            return author(worker.command,folder,n.archive_path(parent),parent,folder.name,stage,evidence).receipt
        except AuthorFailure as exc:
            if not exc.quota:
                raise n.InvalidTrial(f"Native author did not deliver a proposal: {exc}") from exc
            n.write(n.STATE/"codex-quota.json",{"retry_at":(datetime.now().astimezone()+timedelta(minutes=15)).isoformat(),
                                               "round":folder.name})


def selected_artifacts(n,folder,parent,selection,chosen,receipt=None):
    if chosen is None:
        chosen=dict(round=folder.name,parent=parent,receipt=str(receipt.relative_to(folder)),
                    receipt_sha256=n.sha(receipt),archive_sha256=n.read(receipt)["archive_sha256"],
                    proposal_sha256=n.sha(receipt.with_name("proposal.md")))
    relative=Path(chosen["receipt"])
    if (chosen.get("parent")!=parent or chosen.get("round")!=folder.name or relative.is_absolute()
            or relative.parts[:1]!=("native-author",) or ".." in relative.parts
            or len(relative.parts)!=3 or relative.name!="receipt.json"):
        raise n.InvalidTrial("The selected native receipt does not match the pending round")
    receipt=folder/relative
    data=n.read(receipt)
    archive,proposal=receipt.with_name("solver.pyz"),receipt.with_name("proposal.md")
    if (data.get("status")!="authored" or data.get("round")!=folder.name or data.get("parent_sha256")!=parent
            or data.get("archive_sha256")!=chosen["archive_sha256"] or n.sha(receipt)!=chosen["receipt_sha256"]
            or n.sha(archive)!=chosen["archive_sha256"] or n.sha(proposal)!=chosen["proposal_sha256"]
            or data.get("proposal_sha256",chosen["proposal_sha256"])!=chosen["proposal_sha256"]):
        raise n.InvalidTrial("The selected native candidate or receipt changed")
    if not selection.is_file():
        n.write(selection,chosen)
    return chosen,archive,proposal


def design(n, worker, folder, parent, stage, prior):
    with (folder/"design.lock").open("ab") as lock:
        worker.acquire_lock(lock)
        frozen=folder/"candidate.json"
        pending=folder/"checkpoint-pending.json"
        selection=folder/"native-author-selection.json"
        chosen=n.read(selection) if selection.is_file() else None
        if frozen.is_file() or pending.is_file():
            state=n.read(frozen if frozen.is_file() else pending)
            digest=state.get("candidate_sha256",state.get("digest"))
            if chosen and (digest!=chosen.get("archive_sha256") or chosen.get("parent")!=parent):
                raise n.InvalidTrial("Checkpoint disagrees with the selected native archive")
            return n.checkpoint_candidate(folder,parent)["candidate_sha256"]
        receipt=None if chosen else author_receipt(n,worker,folder,parent,stage,prior)
        chosen,archive,proposal=selected_artifacts(n,folder,parent,selection,chosen,receipt)
        for src,dest in ((archive,n.CANDIDATES/f"{folder.name}.pyz"),(proposal,n.RESEARCH/f"{folder.name}.md")):
            if dest.exists() or dest.is_symlink():
                if dest.is_symlink() or n.sha(dest)!=n.sha(src):
                    raise n.InvalidTrial(f"Unexpected prior workspace artifact: {dest.name}")
            else:
                replace(dest,src.read_bytes(),0o600)
        row=n.read(folder/"round.json")
        row["authoring"]=dict(engine="native-codex-exec",receipt_sha256=chosen["receipt_sha256"])
        n.write(folder/"round.json",row)
        digest=n.checkpoint_candidate(folder,parent)["candidate_sha256"]
        if digest!=chosen["archive_sha256"]:
            raise n.InvalidTrial("Checkpoint did not publish the selected native archive")
        return digest


def specialist_check(n,worker,folder,digest,comparator,specialist):
    from btw42_activation import run
    from specialist_context import intact_control

    cases=specialist["cases"]
    primary = run(n,worker,folder,digest,comparator,cases[0])
    def measured_win(row):
        c = row["candidate"]
        return row["delta"]>0 and c.get("proposal_scored") is True and c.get("confirmed") is True

    if measured_win(primary):
        transfer = folder/"specialist-transfer"
        transfer.mkdir(mode=0o700,exist_ok=True)
        second = run(n,worker,transfer,digest,comparator,cases[1])
        replicated=measured_win(second)
        intact=intact_control(n,worker,folder,digest,comparator,specialist if "intact" in specialist else cases[0]) if replicated else None
        n.write(folder/"composition-evidence.json",dict(candidate=digest,parent=comparator,
            replicated_targeted_gain=replicated,reproducible_development_gain=replicated and intact["passes"] is True,
            intact_control=intact,cases=list(cases),deltas=[primary["delta"],second["delta"]]))
    return primary
