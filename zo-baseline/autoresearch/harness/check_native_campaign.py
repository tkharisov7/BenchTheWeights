"""Check the native intake, development-only packet, and specialist feedback."""

from pathlib import Path
from tempfile import TemporaryDirectory

from home_scratch import configure_home_scratch
from types import SimpleNamespace
from unittest.mock import patch

import btw42_activation as activation
import btw42_campaign as campaign
import author_native
import native_research as research
import overnight as n
import specialist_context


with TemporaryDirectory(dir=configure_home_scratch()) as tmp:
    state = Path(tmp)
    previous = state/"domain-waves/wave-00013"
    previous.mkdir(parents=True)
    old = {"wave":13,"members":["round-00252"]}
    n.write(previous/"intake.json",old)
    panel = {domain: tasks[0] for domain, tasks in campaign.screen.DOMAIN_TASKS.items()}
    n.write(previous/"screen-plan.json",{"panel":panel})
    n.write(previous/"shortlist.json",{"finalist":None,"eligible":["round-00252"],
            "interventions":{"round-00252":{"untested":7}}})
    prior = state/"round-00252"
    prior.mkdir()
    n.write(prior/"behavior.json",{"task-05":{"proposal_scored":False,"eligibility_reason":"unsupported_architecture"},
                                  "task-42":{"proposal_scored":True,"eligibility_reason":"outside-screen-sentinel"}})
    target_path = prior/"specialist-development.json"
    untested = dict(delta=0, plan={"task":"task-30"}, status="behavior-changed",
                    candidate=dict(proposal_scored=False, eligibility_reason="no_common_direction_cancellation",
                                   screening_decision="not_screened"))
    n.write(target_path, untested)
    before = dict.fromkeys(panel.values(), 0.)
    quick = campaign.screen.paired_screen(panel,before,{**before,panel["science"]:.1})
    n.write(prior/"quick.json",quick)
    (prior/"proposal.md").write_text("# Downstream-centering proposal\nignored note body\n")
    n.write(prior/"decision.json",{"disposition":"discard","full":{"sealed-test-sentinel":True}})
    for form,start in (("behavior-policy",9),("shortlist-policy",11),("r81-wave-policy",3),("native-author-policy",14)):
        n.write(state/f"{form}.json",{"first_wave":start})
    current = state/"round-00258"
    current.mkdir()
    with (patch.object(n,"STATE",state),patch.object(n,"incumbent",return_value=("a"*64,"round-00188"))):
        assert campaign.intake(n,prior,{"first_wave":2,"recovery":[]})==(previous,old)
        where, plan = campaign.intake(n,current,{"first_wave":2,"recovery":[]})
        assert plan["wave"]==14 and plan["native_author"] and plan["intervention_policy"]
        assert plan["members"]==["round-00258","round-00259","round-00260"]
        assert "independent_focus" not in old
        focus = plan["independent_focus"]
        cases = n.read(n.DEV_PANEL)["cases"]
        cycle = [research.independent_focus(wave,cases) for wave in range(14,21)]
        assert {row["domain"] for row in cycle} == set(campaign.screen.DOMAIN_TASKS)
        assert all(cases.get(row["task"], {}).get("family") == row["family"] for row in cycle)
        domains = campaign.screen.DOMAIN_TASKS
        all_focus = {research.independent_focus(w, cases)["task"]
                     for w in range(1, 1 + len(domains) * max(map(len, domains.values())))}
        assert all_focus == {task for tasks in domains.values() for task in tasks}
        assert campaign.intake(n,current,{"first_wave":2,"recovery":[]})[1]["independent_focus"] == focus
        packet = research.briefing(n,where,include_screen_feedback=True)
        assert packet["routing_diagnosis"]["main_reasons"]=={"unsupported_architecture":1}
        assert (where/"routing-diagnosis.json").is_file() and "sealed-test-sentinel" not in str(packet)
        assert research.assignment(3,packet,plan["specialist"])["targets"] == ["task-31"]
        briefs = [research.assignment(i,packet,plan["specialist"],focus) for i in (1,2,3)]
        selection = state/"selected-conversation.json"
        n.write(selection,dict(first_round=current.name,instructions={}))
        target = n.queue_hint("Preregister a quadratic refinement comparison.")
        assert target == "round-00261" and target not in plan["members"]
        assert not (state/plan["members"][1]).exists()
        assert n.queue_hint("Add the matched control.") == target
        guided = state/target
        guided.mkdir()
        frozen_brief = research.freeze_assignment(n, guided, briefs[1])
        message = n.read(selection)["instructions"][target]
        assert frozen_brief == {**briefs[1], "operator_guidance":message}
        n.write(selection,dict(first_round=current.name,instructions={target:"different after restart"}))
        assert research.freeze_assignment(n, guided, briefs[2]) == frozen_brief
        assert research.freeze_assignment(n, current, briefs[0]) == briefs[0]
        assert briefs[2]["targets"] == [focus["task"]]
        assert (focus["family"] or focus["task"]) in briefs[2]["intervention"]
        assert len({b["lane"] for b in briefs})==3
        assert briefs[1]["require_trace"] and briefs[1]["compatible_cases"]==plan["specialist"]["cases"]
        assert "Diagnose" in briefs[0]["intervention"] and all(b["call_limit"]==49 for b in briefs)
        allowed = author_native.evidence_packet(research.author_evidence(packet,plan["specialist"]))
        assert {entry.get("stage") for entry in allowed} >= {"routing-diagnosis"}
        assert any(entry.get("observed_trace_event") for entry in allowed)
        targeted, = [row for row in allowed if row.get("stage") == "targeted specialist development"]
        assert targeted["status"] == "behavior-changed" and targeted["proposal_scored"] is False
        assert targeted["eligibility_reason"] == "no_common_direction_cancellation"
        assert targeted["screening_decision"] == "not_screened"
        n.write(target_path, {**untested, "candidate":{**untested["candidate"],
               "eligibility_reason":"no provisional coefficient with a discovery mean anchor"}})
        replay = author_native.evidence_packet(research.author_evidence(research.briefing(n,where), None))
        assert replay[0]["eligibility_reason"] == "no_discovery_mean_anchor"
        assert replay[0]["eligibility_reason"] in briefs[1]["eligibility_reason_codes"]
        n.write(target_path, {**untested, "candidate":{"proposal_scored":False,
               "eligibility_reason":"sealed-test-sentinel", "screening_decision":"untrusted_tag"}})
        unknown = author_native.evidence_packet(research.author_evidence(research.briefing(n,where), None))
        assert "sealed-test-sentinel" not in str(unknown) and "untrusted_tag" not in str(unknown)
        assert unknown[0]["eligibility_reason"] == "unclassified_reason"
        n.write(target_path, untested)
        for lane_specialist in (plan["specialist"],None):
            evidence = author_native.evidence_packet(research.author_evidence(packet,lane_specialist))
            prior_screen, = [row for row in evidence if row.get("stage") == "seven-domain development"]
            assert prior_screen["round"] == prior.name and prior_screen["hypothesis"] == "Downstream-centering proposal"
            assert prior_screen["quick_delta_pp"] == 100 * quick["delta"] and prior_screen["outcome"] == "7 untested"
            assert f"science ({panel['science']}) +10.00 pp" in prior_screen["lesson"]
            assert all(marker not in str(evidence) for marker in ("sealed-test-sentinel","outside-screen-sentinel","ignored note body"))
        specialist = state/plan["specialist"]["round"]
        specialist.mkdir(exist_ok=True)
        worker = SimpleNamespace()
        failed = dict(delta=0,candidate=dict(proposal_scored=False,confirmed=False))
        with patch.object(activation,"run",return_value=failed) as run:
            assert research.specialist_check(n,worker,specialist,"b"*64,"a"*64,plan["specialist"])==failed
            assert run.call_count==1 and not (specialist/"composition-evidence.json").is_file()
        patch_hash = "c"*64
        winner = dict(delta=.1,candidate=dict(proposal_scored=True,confirmed=True,proposal_sha256=patch_hash,
                                              verified_scored_edit_sha256=patch_hash,final_edit_sha256=patch_hash))
        stale = dict(winner, candidate=dict(winner["candidate"],final_edit_sha256="d"*64))
        with patch.object(activation,"run",return_value=stale) as run:
            research.specialist_check(n,worker,specialist,"b"*64,"a"*64,plan["specialist"])
            assert run.call_count==1 and not (specialist/"composition-evidence.json").is_file()
        with (patch.object(activation,"run",return_value=winner) as run,
              patch.object(specialist_context,"intact_control",return_value={"passes":True}) as intact):
            research.specialist_check(n,worker,specialist,"b"*64,"a"*64,plan["specialist"])
            assert [call.args[-1] for call in run.call_args_list]==plan["specialist"]["cases"]
            intact.assert_called_once_with(n,worker,specialist,"b"*64,"a"*64,plan["specialist"])
            assert n.read(specialist/"composition-evidence.json")["reproducible_development_gain"]
        # A previously retained pair is eligible for future authors only with the paired evidence.
        composition = n.read(specialist/"composition-evidence.json")
        n.write(prior/"composition-evidence.json", composition)
        n.write(prior/"specialist-development.json", dict(winner,plan={"task":"task-05"},status="mechanism-tested"))
        transfer = prior/"specialist-transfer"
        transfer.mkdir()
        n.write(transfer/"specialist-development.json", stale)
        assert research.briefing(n,where)["retained_for_composition"] == []
        n.write(transfer/"specialist-development.json", winner)
        assert research.briefing(n,where)["retained_for_composition"] == [composition]
        for p in (state/"candidates",state/"research"):
            p.mkdir()
        design_worker = SimpleNamespace(acquire_lock=lambda _:None,wait_for_quota=lambda:None,
                                        status=lambda *_,**__:None,command=lambda *_,**__:None)
        durable = ("receipt.json","native-author-selection.json",".pyz",".md","round.json",
                   "checkpoint-pending.json","candidate.json")
        for i,point in enumerate(durable,300):
            round_dir=state/f"round-{i:05}"
            round_dir.mkdir()
            n.write(round_dir/"round.json",{"round":round_dir.name})
            home=round_dir/"native-author"/"timestamp"
            home.mkdir(parents=True)
            archive,note,receipt=(home/name for name in ("solver.pyz","proposal.md","receipt.json"))
            write,replace=n.write,research.replace
            parent="a"*64
            def stop(path):
                if path.name==point or path.suffix==point:
                    raise n.Paused(point)
            def write_then_stop(path,value):
                write(path,value)
                stop(path)
            def replace_then_stop(path,data,mode):
                replace(path,data,mode)
                stop(path)
            def authored(*_):
                archive.write_text("candidate build #1")
                note.write_text("candidate note #1")
                n.write(receipt,dict(status="authored",round=round_dir.name,parent_sha256=parent,archive_sha256=n.sha(archive)))
                return author_native.AuthorResult(archive,note,receipt)
            def checkpoint(folder,anchor):
                assert (folder,anchor)==(round_dir,parent)
                actual=n.sha(n.CANDIDATES/f"{round_dir.name}.pyz")
                pending,frozen=folder/"checkpoint-pending.json",folder/"candidate.json"
                if not frozen.exists():
                    if not pending.exists():
                        n.write(pending,{"digest":actual})
                    n.write(frozen,{"candidate_sha256":actual})
                return n.read(frozen)
            with (patch.multiple(n,CANDIDATES=state/"candidates",RESEARCH=state/"research"),
                  patch.object(author_native,"author",side_effect=authored) as author,
                  patch.object(n,"checkpoint_candidate",side_effect=checkpoint)):
                with patch.object(n,"write",side_effect=write_then_stop),patch.object(research,"replace",side_effect=replace_then_stop):
                    try:
                        research.design(n,design_worker,round_dir,parent,briefs[1],packet)
                    except n.Paused as exc:
                        assert str(exc)==point
                    else:
                        raise AssertionError(f"Did not interrupt after {point}")
                digest=research.design(n,design_worker,round_dir,parent,briefs[1],packet)
                assert digest==n.sha(archive)==n.read(round_dir/"candidate.json")["candidate_sha256"]
                assert n.sha(n.RESEARCH/f"{round_dir.name}.md")==n.sha(note)
                assert n.read(round_dir/"native-author-selection.json")["archive_sha256"]==digest
                assert author.call_count==1 and author_native.evidence_packet(author.call_args.args[-1])==allowed
print("Frozen intake unchanged; new cohort has three distinct briefs, no signed feedback, and paired specialist retention.")
