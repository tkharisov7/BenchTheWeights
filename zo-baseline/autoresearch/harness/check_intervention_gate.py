"""A same-nominee report must not schedule an ordinary 42-task run."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from home_scratch import configure_home_scratch

import btw42_behavior as behavior
import btw42_campaign as campaign
import btw42_wave_policy as policy
import overnight as n


with TemporaryDirectory(dir=configure_home_scratch()) as tmp:
    root=Path(tmp)
    parent,candidate="a"*64,"b"*64
    nominee,other="c"*64,"d"*64
    rows=[]
    for i in range(7):
        control,probe=root/f"control-{i}",root/f"candidate-{i}"
        control.mkdir()
        probe.mkdir()
        base=dict(method="moment",task_id=f"preview/task-{i+1:02}",seed=1,forward_passes=1,
                  development_holdout=dict(split_sha256="e"*64,signed_patch_sha256=nominee,before=.1,after=.1))
        paired=dict(command="forward",ok=True,active_edit_sha256=nominee,usage=dict(edited_params=1),
                    request=dict(request=dict(type="evaluate",model="both"),
                                 summary=dict(paired=dict(difference_edited_minus_original=.0))))
        for digest,dest in ((parent,control),(candidate,probe)):
            n.write(dest/"development.json",dict(base,experiment_sha256=digest))
            # The evaluator uses one JSON row per line.
            (dest/"tool_log.jsonl").write_text(json.dumps(paired)+"\n")
        event=dict(runtime_solver=f"parent-{parent[:12]}",proposed=False,screened=False)
        if i==0:
            event.update(proposed=True,screened=True,same_nominee=True,proposal_sha256=nominee)
        if i==1:
            event["runtime_solver"] = "r81-shared-episode"
        row=behavior.episode({"budget":49},base,probe/"killreal_trajectory.jsonl",event,control=control)
        assert row["hypothesis_tested"] is False and row["mechanism_outcome"]=="untested",row
        rows.append(row)
    tie=dict(passes=False,delta=0.,solve_rate_delta=0.)
    name="round-00258"
    ordinary={name:tie} if campaign.ordinary_eligible(tie,any(r["consequential_intervention"] for r in rows)) else {}
    choice=campaign.screen.shortlist(ordinary)
    assert choice["finalist"] is None
    assert policy.pick_signed(policy.schedule(10,3),choice,{name:tie},{name:candidate},set(),"a"*64)==(name,"uniform valid rejection")

    event.update(proposed=True,screened=True,proposal_sha256=other,confirmed=True)
    unrelated=behavior.episode({},base,probe/"killreal_trajectory.jsonl",event,control=control)
    assert unrelated["proposal_scored"] is None and unrelated["consequential_intervention"] is False
    (probe/"tool_log.jsonl").write_text(json.dumps(dict(paired,active_edit_sha256=other))+"\n")
    distinct=behavior.episode({},base,probe/"killreal_trajectory.jsonl",event,control=control)
    assert distinct["verified_scored_edit_sha256"]==other and distinct["consequential_intervention"] is True
    assert distinct["hypothesis_tested"] is True and distinct["confirmed"] is False
    saved = dict(base, development_holdout=dict(base["development_holdout"], signed_patch_sha256=other))
    assert behavior.episode({},saved,probe/"killreal_trajectory.jsonl",event,control=control)["confirmed"] is True
    (probe/"tool_log.jsonl").unlink()
    assert behavior.episode({},saved,probe/"killreal_trajectory.jsonl",event,control=control)["confirmed"] is None
    abstention = dict(runtime_solver="r81-shared-episode", proposed=False, screened=False)
    assert behavior.episode({},base,probe/"killreal_trajectory.jsonl",abstention,control=control)["mechanism_outcome"] == "unknown"
print("Same nominee and unrelated comparisons are not eligible, distinct edits qualify, and scheduled rejection audits remain.")
