"""Design briefs and matched development feedback for native Codex cohorts."""

from collections import Counter
from datetime import datetime, timedelta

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


def assignment(slot, prior):
    lane, cases, direction = LANES[slot-1]
    diagnostic = prior["routing_diagnosis"]
    if diagnostic and slot==1:
        direction = diagnostic["action"] + " " + direction
    return dict(lane=lane,targets=list(cases),compatible_cases=list(cases),intervention=direction,
                require_trace=(lane=="specialist"),call_limit=49)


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
        rows.append(dict(source=TRACE["source"],mechanism=TRACE["agent"],observed_trace_event=TRACE["event"]))
    return rows


def design(n, worker, folder, parent, stage, prior):
    from author_native import AuthorFailure, author

    with (folder/"design.lock").open("ab") as lock:
        worker.acquire_lock(lock)
        frozen = folder/"candidate.json"
        if frozen.is_file():
            return n.read(frozen)["candidate_sha256"]
        if (folder/"checkpoint-pending.json").is_file():
            return n.checkpoint_candidate(folder,parent)["candidate_sha256"]
        evidence = author_evidence(prior,stage["require_trace"])
        while True:
            worker.wait_for_quota()
            worker.status("designing", candidate=f"{folder.name}.pyz", author="native-codex-exec")
            try:
                designed = author(worker.command,folder,n.archive_path(parent),parent,folder.name,stage,evidence)
                break
            except AuthorFailure as exc:
                if not exc.quota:
                    raise n.InvalidTrial(f"Native author did not deliver a proposal: {exc}") from exc
                n.write(n.STATE/"codex-quota.json",{"retry_at":(datetime.now().astimezone()+timedelta(minutes=15)).isoformat(),
                                                   "round":folder.name})
        for src,dest in ((designed.archive,n.CANDIDATES/f"{folder.name}.pyz"),
                         (designed.proposal,n.RESEARCH/f"{folder.name}.md")):
            if src.resolve()!=dest.resolve():
                if dest.exists() and n.sha(dest)!=n.sha(src):
                    raise n.InvalidTrial(f"Unexpected prior workspace artifact: {dest.name}")
                replace(dest,src.read_bytes(),0o600)
        row = n.read(folder/"round.json")
        row["authoring"] = dict(engine="native-codex-exec",receipt_sha256=n.sha(designed.receipt))
        n.write(folder/"round.json",row)
        return n.checkpoint_candidate(folder,parent)["candidate_sha256"]


def specialist_check(n,worker,folder,digest,comparator,cases):
    from btw42_activation import run

    primary = run(n,worker,folder,digest,comparator,cases[0])
    def measured_win(row):
        c = row["candidate"]
        return row["delta"]>0 and c.get("proposal_scored") is True and c.get("confirmed") is True

    if measured_win(primary):
        transfer = folder/"specialist-transfer"
        transfer.mkdir(mode=0o700,exist_ok=True)
        second = run(n,worker,transfer,digest,comparator,cases[1])
        n.write(folder/"composition-evidence.json",dict(candidate=digest,parent=comparator,
            reproducible_development_gain=measured_win(second),cases=list(cases),deltas=[primary["delta"],second["delta"]],
            next_step="intact control before any composition trial"))
    return primary
