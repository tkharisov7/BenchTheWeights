"""Check the native intake, development-only packet, and specialist feedback."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import btw42_activation as activation
import btw42_campaign as campaign
import author_native
import native_research as research
import overnight as n
import specialist_context


with TemporaryDirectory() as tmp:
    state = Path(tmp)
    previous = state/"domain-waves/wave-00013"
    previous.mkdir(parents=True)
    old = {"wave":13,"members":["round-00252"]}
    n.write(previous/"intake.json",old)
    n.write(previous/"shortlist.json",{"finalist":None})
    prior = state/"round-00252"
    prior.mkdir()
    n.write(prior/"behavior.json",{"task-05":{"proposal_scored":False,"eligibility_reason":"unsupported_architecture"}})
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
        packet = research.briefing(n,where)
        assert packet["routing_diagnosis"]["main_reasons"]=={"unsupported_architecture":1}
        assert (where/"routing-diagnosis.json").is_file() and "sealed-test-sentinel" not in str(packet)
        briefs = [research.assignment(i,packet,plan["specialist"]) for i in (1,2,3)]
        assert len({b["lane"] for b in briefs})==3
        assert briefs[1]["require_trace"] and briefs[1]["compatible_cases"]==plan["specialist"]["cases"]
        assert "Diagnose" in briefs[0]["intervention"] and all(b["call_limit"]==49 for b in briefs)
        allowed = author_native.evidence_packet(research.author_evidence(packet,plan["specialist"]))
        assert {entry.get("stage") for entry in allowed} >= {"routing-diagnosis"}
        assert any(entry.get("observed_trace_event") for entry in allowed)
        specialist = state/plan["specialist"]["round"]
        specialist.mkdir()
        worker = SimpleNamespace()
        failed = dict(delta=0,candidate=dict(proposal_scored=False,confirmed=False))
        with patch.object(activation,"run",return_value=failed) as run:
            assert research.specialist_check(n,worker,specialist,"b"*64,"a"*64,plan["specialist"])==failed
            assert run.call_count==1 and not (specialist/"composition-evidence.json").is_file()
        winner = dict(delta=.1,candidate=dict(proposal_scored=True,confirmed=True))
        with (patch.object(activation,"run",return_value=winner) as run,
              patch.object(specialist_context,"intact_control",return_value={"passes":True}) as intact):
            research.specialist_check(n,worker,specialist,"b"*64,"a"*64,plan["specialist"])
            assert [call.args[-1] for call in run.call_args_list]==plan["specialist"]["cases"]
            intact.assert_called_once_with(n,worker,specialist,"b"*64,"a"*64,plan["specialist"])
            assert n.read(specialist/"composition-evidence.json")["reproducible_development_gain"]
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
