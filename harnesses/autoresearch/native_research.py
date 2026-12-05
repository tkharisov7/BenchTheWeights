"""Design briefs and matched development feedback for native Codex cohorts."""

from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

from atomic_replace import replace
from btw42_behavior import confirmed_proposal
from btw42_screen import DOMAIN_TASKS


LANES = (
    ("incumbent-extension", ("task-10",), "Ablate or extend exactly one measured parent repair stage. Preserve feature-off parity."),
    ("specialist", ("task-05", "task-06"), "Adapt the documented producer-to-consumer diagnosis to a compatible repair. Name a fresh fault and intact control, and predict an edit that the supervisor can observe."),
    ("independent-mechanism", ("task-31",), "Choose a different repair operator. Do not submit another ranking or trigger variant without a different screened edit."),
)
TRACE = dict(source="https://arxiv.org/html/2611.37936v1#S5.F13", agent="GPT-6.2 Astra",
             event="Reconsidered the apparently faulty producer, localized the consuming stage, then verified its edit with an independent signal from the next block.")
TARGET_REASONS = frozenset({
    "unsupported_architecture", "insufficient_shared_calls", "insufficient_edit_budget",
    "invalid_fit_partition", "no_opposed_linear_coefficients", "missing_first_interface",
    "inactive_common_direction", "no_common_direction_cancellation", "provisional_contrast_not_supported",
    "companion_not_representable", "rounded_pair_breaks_first_invariant",
    "insufficient_calls_for_replication_and_screen", "frozen_pair_not_replicated", "probe_budget_stop",
})
TARGET_SCREENS = frozenset({"selected", "lost", "rejected", "invalid", "not_screened", "budget_stop",
                            "empty_or_out_of_budget"})


def independent_focus(wave, development_cases):
    """Rotate domains and cover every task, starting with named development architectures."""
    cycle, index = divmod(wave - 1, len(DOMAIN_TASKS))
    domain = tuple(DOMAIN_TASKS)[index]
    tasks = sorted(DOMAIN_TASKS[domain], key=lambda task: task not in development_cases)
    task = tasks[cycle % len(tasks)]
    return dict(domain=domain, task=task, family=development_cases.get(task, {}).get("family"))


def screen_feedback(n, folder, shortlist):
    # Both the deltas and the intervention counts were frozen at the seven-task screen.
    # behavior.json may subsequently be replaced by a 42-task development run.
    quick = folder / "quick.json"
    if folder.name not in shortlist.get("eligible", []) or not quick.is_file():
        return None
    score = n.read(quick)
    note = folder / "proposal.md"
    title = ""
    if note.is_file():
        with note.open() as stream:
            title = stream.readline(1500).lstrip("# ").strip()
    deltas = [f"{domain} ({case['task']}) {100 * case['delta']:+.2f} pp"
              for domain, case in score["domains"].items()]
    counts = shortlist.get("interventions", {}).get(folder.name, {})
    return dict(round=folder.name, stage="seven-domain development", hypothesis=title,
                quick_delta_pp=100 * score["delta"], outcome=", ".join(f"{v} {k}" for k, v in sorted(counts.items())),
                lesson=", ".join(deltas))


def briefing(n, wave_dir, *, include_screen_feedback=False):
    older = sorted(p for p in wave_dir.parent.glob("wave-*/shortlist.json") if p.parent < wave_dir)
    if not older:
        return {"recent":[],"routing_diagnosis":None}
    previous = older[-1].parent
    roster = n.read(previous/"intake.json")["members"]
    reasons = Counter()
    scored = trials = 0
    recent, retained, screens = [], [], []
    shortlist = n.read(previous / "shortlist.json") if include_screen_feedback else {}
    screen_plan = previous / "screen-plan.json"
    panel = set(n.read(screen_plan)["panel"].values()) if include_screen_feedback and screen_plan.is_file() else None
    for name in roster:
        folder = n.STATE/name
        if include_screen_feedback:
            summary = screen_feedback(n, folder, shortlist)
            if summary is not None:
                screens.append(summary)
        behavior = folder/"behavior.json"
        if behavior.is_file():
            for task, event in n.read(behavior).items():
                if panel is not None and task not in panel:
                    continue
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
                               status=episode["status"],proposal_scored=candidate.get("proposal_scored"),
                               eligibility_reason=candidate.get("eligibility_reason"),
                               screening_decision=candidate.get("screening_decision")))
        if (composition:=folder/"composition-evidence.json").is_file() and check.is_file():
            evidence = n.read(composition)
            transfer = folder / "specialist-transfer/specialist-development.json"
            if (evidence.get("reproducible_development_gain") is True
                    and (evidence.get("intact_control") or {}).get("passes") is True and measured_win(episode)
                    and transfer.is_file() and measured_win(n.read(transfer))):
                retained.append(evidence)
    note = None if scored or not trials else dict(previous=previous.name, development_results=trials,
        scored_distinct_proposals=0, main_reasons=dict(reasons.most_common(5)),
        action="Diagnose a compatible no-proposal branch before proposing another router. Require an edit to reach screening.")
    if note is not None:
        n.write(wave_dir/"routing-diagnosis.json",note)
    return dict(recent=recent,retained_for_composition=retained,routing_diagnosis=note,screen_feedback=screens)


def assignment(slot, prior, specialist, independent=None):
    lane, cases, direction = LANES[slot-1]
    diagnostic = prior["routing_diagnosis"]
    if diagnostic and slot==1:
        direction = diagnostic["action"] + " " + direction
    brief=dict(lane=lane,targets=list(cases),compatible_cases=list(cases),intervention=direction,
               require_trace=(lane=="specialist"),call_limit=49)
    if lane == "independent-mechanism" and independent:
        example = independent.get("family") or independent["task"]
        brief.update(targets=[independent["task"]], compatible_cases=[independent["task"]],
                     intervention=(f"Design a distinct repair for the {independent['domain']} domain, using "
                                   f"{example} as a development example. Describe how the edit "
                                   "differs from the preceding wave's proposals and how the solver would recognize "
                                   "a compatible case from observable tensors. Never route on task IDs."))
    if brief["require_trace"]:
        brief.update(targets=specialist["cases"],compatible_cases=specialist["cases"],
                     intervention=specialist.get("intervention",direction), specialist_context=specialist)
    return brief


def author_evidence(prior, specialist):
    rows = []
    for item in prior["recent"]:
        row = dict(round=item["source_round"], task=item["dev_case"], policy_delta_pp=100*item["delta"],
                   stage="targeted specialist development", status=item["status"], proposal_scored=item["proposal_scored"])
        # Candidate-defined labels are not free text in an author brief.
        for key, allowed in (("eligibility_reason", TARGET_REASONS), ("screening_decision", TARGET_SCREENS)):
            if isinstance(value := item.get(key), str) and value in allowed:
                row[key] = value
        rows.append(row)
    if diagnostic:=prior["routing_diagnosis"]:
        rows.append(dict(stage="routing-diagnosis",lesson=diagnostic["action"],
                         reason=", ".join(f"{key} ({count})" for key,count in diagnostic["main_reasons"].items())))
    rows.extend(dict(hypothesis="Composition follow-up only after intact control",source=item["candidate"],
                     compatible_case=", ".join(item["cases"]),paired_gain_pp=100*min(item["deltas"]))
                for item in prior.get("retained_for_composition",[]))
    if specialist:
        rows.append(specialist.get("trace") or dict(
            source=TRACE["source"],mechanism=TRACE["agent"],observed_trace_event=TRACE["event"]))
    rows.extend(prior.get("screen_feedback", []))
    return rows


def freeze_assignment(n, folder, stage):
    path = folder / "study-plan.json"
    with (n.STATE / "queue.lock").open("ab") as lock:
        n.fcntl.flock(lock, n.fcntl.LOCK_EX)
        if path.is_file():
            return n.read(path)
        selection = n.selected_conversation() or {}
        guidance = selection.get("instructions", {}).get(folder.name)
        if guidance:
            stage = {**stage, "operator_guidance": guidance}
        n.write(path, stage)
        return stage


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


def measured_win(row):
    c = row["candidate"]
    # Earlier cached episodes can carry a parent confirmation in the specialist field.
    return (row["delta"] > 0 and c.get("proposal_scored") is True
            and c.get("won") is not False
            and confirmed_proposal(c.get("confirmed"), c.get("proposal_sha256"),
                                   c.get("verified_scored_edit_sha256"), c.get("final_edit_sha256")) is True)


def specialist_check(n,worker,folder,digest,comparator,specialist):
    from btw42_activation import run
    from specialist_context import intact_control

    cases=specialist["cases"]
    primary = run(n,worker,folder,digest,comparator,cases[0])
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
