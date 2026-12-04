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
        briefs = [research.assignment(i,packet) for i in (1,2,3)]
        assert len({b["lane"] for b in briefs})==3
        assert briefs[1]["require_trace"] and briefs[1]["compatible_cases"]==plan["specialist"]["cases"]
        assert "Diagnose" in briefs[0]["intervention"] and all(b["call_limit"]==49 for b in briefs)
        allowed = author_native.evidence_packet(research.author_evidence(packet,True))
        assert {entry.get("stage") for entry in allowed} >= {"routing-diagnosis"}
        assert any(entry.get("observed_trace_event") for entry in allowed)
        specialist = state/plan["specialist"]["round"]
        specialist.mkdir()
        worker = SimpleNamespace()
        failed = dict(delta=0,candidate=dict(proposal_scored=False,confirmed=False))
        with patch.object(activation,"run",return_value=failed) as run:
            assert research.specialist_check(n,worker,specialist,"b"*64,"a"*64,plan["specialist"]["cases"])==failed
            assert run.call_count==1 and not (specialist/"composition-evidence.json").is_file()
        winner = dict(delta=.1,candidate=dict(proposal_scored=True,confirmed=True))
        with patch.object(activation,"run",return_value=winner) as run:
            research.specialist_check(n,worker,specialist,"b"*64,"a"*64,plan["specialist"]["cases"])
            assert [call.args[-1] for call in run.call_args_list]==["task-05","task-06"]
            assert n.read(specialist/"composition-evidence.json")["reproducible_development_gain"]
        for p in (state/"candidates",state/"research"):
            p.mkdir()
        n.write(current/"round.json",{"round":current.name})
        archive,note,receipt = (state/name for name in ("sample.pyz","sample.md","receipt.json"))
        for path in (archive,note,receipt):
            path.write_text(path.name)
        design_worker = SimpleNamespace(acquire_lock=lambda _:None,wait_for_quota=lambda:None,
                                        status=lambda *_,**__:None,command=lambda *_,**__:None)
        with (patch.multiple(n,CANDIDATES=state/"candidates",RESEARCH=state/"research"),
              patch.object(author_native,"author",return_value=author_native.AuthorResult(archive,note,receipt)) as author,
              patch.object(n,"checkpoint_candidate",return_value={"candidate_sha256":"b"*64}) as checkpoint):
            assert research.design(n,design_worker,current,"a"*64,briefs[1],packet)=="b"*64
            checkpoint.assert_called_once_with(current,"a"*64)
            assert author_native.evidence_packet(author.call_args.args[-1])==allowed
            assert n.sha(n.CANDIDATES/f"{current.name}.pyz")==n.sha(archive)
            assert n.sha(n.RESEARCH/f"{current.name}.md")==n.sha(note)
print("Frozen intake unchanged; new cohort has three distinct briefs, no signed feedback, and paired specialist retention.")
