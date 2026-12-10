"""Focused no-model/no-GPU test for the frozen controller comparison contract."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from home_scratch import configure_home_scratch
from unittest.mock import patch

import controller_pilot as pilot
from btw42_edit_evidence import credited_edit, scored_edit_digests


def frozen_plan(root):
    n = pilot.n
    state = root / "state"
    wave = state / "domain-waves/wave-00012"
    evaluator = root / "evaluator"
    source = root / "solver.pyz"
    n.write(source, {"synthetic": True})
    parent = n.sha(source)
    wave.mkdir(parents=True)
    n.write(wave / "screen-plan.json", dict(comparator=parent, panel={"language": "task-30"}))
    n.write(wave / "frozen.json", dict(dev_runtime="development", signed_runtime="signed"))
    metadata = evaluator / "cache/hf-tasks" / n.REVISION / "task-30"
    metadata.mkdir(parents=True)
    n.write(metadata / "task.json", {})
    for name in ("benchmark_common.py", "run_common.py", "transfer_specialist.py", "fresh_panel_specialist.py"):
        (evaluator / name).touch()
    with patch.multiple(n, STATE=state, EVALUATOR=evaluator, BENCHMARK=evaluator / "benchmark.py",
                        TRANSFER=evaluator / "transfer.py"), patch.object(pilot, "BASELINE", parent), \
            patch.object(n, "archive_path", return_value=source):
        plan = pilot.make_plan(2, 30, smoke=True)
        pilot.preflight(plan)
        assert plan["runtime"] == plan["evaluator"] != "development"
        (evaluator / "run_common.py").write_text("# new evaluator version\n")
        assert pilot.make_plan(2, 30, smoke=True)["runtime"] != plan["runtime"]
        try:
            pilot.preflight(plan)
        except ValueError as exc:
            assert "changed after freeze" in str(exc)
        else:
            raise AssertionError("Pilot reused a cache after the scoped development evaluator changed")
        (state / "stop").touch()
        live = pilot.make_plan(1, 30)
        try:
            pilot.preflight(live)
        except n.Paused:
            pass
        else:
            raise AssertionError("Live pilot ignored the current campaign pause")
        return plan


with TemporaryDirectory(dir=configure_home_scratch()) as tmp:
    root = Path(tmp)
    plan = frozen_plan(root)
    pilot.n.write(root/"plan.json", plan)
    pilot.n.write(root/"development-evidence.json", [])
    for controller in ("native","shinka"):
        for _ in range(2):
            token = pilot.make_author(root, controller, plan)
            candidate = root / "candidate.py"
            candidate.write_text(pilot.program(token))
            assert pilot.read_program(candidate)==token
            result = pilot.evaluate(root, controller, token, plan)
            assert pilot.evaluate(root, controller, token, plan)==result
        try:
            pilot.make_author(root, controller, plan)
        except ValueError as exc:
            assert "budget" in str(exc)
        else:
            raise AssertionError("Author exceeded the frozen attempt cap")
    report = pilot.summarize(root,plan)
    assert all(arm["author_attempts"]==2 and arm["evaluated"]==2 and arm["mechanisms_scored"]==1
               and arm["distinct_scored_sources"]==1 and arm["distinct_verified_scored_edits"]==1 and arm["scored_author_labels"]==2
               and arm["paired_fresh_wins"]==1 and arm["gpu_hours_per_win"]==.02 for arm in report["arms"].values())
    candidate.write_text(pilot.program(token)+"open('maybe-private').read()")
    try:
        pilot.read_program(candidate)
    except ValueError:
        pass
    else:
        raise AssertionError("Untrusted candidate source crossed the receipt boundary")
    proposed, final = "a" * 64, "b" * 64
    forged = dict(hypothesis_tested=True, proposal_sha256=proposed, final_edit_sha256=final, claimed_patch_verified=False)
    evaluation = dict(command="forward",ok=True,request=dict(request=dict(type="evaluate",model="both"),
                      summary=dict(paired={"difference_edited_minus_original":0.1})),usage=dict(edited_params=2))

    def tool_log(*rows):
        (root / "tool_log.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    tool_log(evaluation)
    assert credited_edit(forged, root) is None  # An unrelated paired call proves nothing about the claim.
    authentic = dict(forged, proposal_sha256=final)
    assert credited_edit(authentic, root) == final  # Legacy terminal state is provably unchanged.
    mutation = dict(command="drop_edit", ok=True)
    tool_log(evaluation, mutation)
    assert credited_edit(authentic, root) is None  # Cannot backfill a digest across mutations.
    tool_log(dict(evaluation, active_edit_sha256=proposed), mutation)
    assert credited_edit(forged, root) == proposed  # Trusted per-call digest also proves a reverted edit.
    assert credited_edit(dict(forged, different_proposal_scored=False), root) is None
    tool_log(dict(evaluation, active_edit_sha256=proposed))
    assert not credited_edit(authentic, root)  # Explicit per-call proof overrides terminal inference.
    tool_log(dict(evaluation, active_edit_sha256=proposed, usage={"edited_params": 0}))
    assert not scored_edit_digests(root, proposed)
    for model in ("edited", "original"):
        tool_log(dict(evaluation, active_edit_sha256=proposed, request=dict(request=dict(type="evaluate", model=model),
                      summary={model: {"score": 0.5}})))
        assert (credited_edit(forged, root) == proposed) == (model == "edited")

    paths = {key: str(root / key) for key in pilot.DEPLOYMENT_ENV}
    with patch.dict(os.environ, dict(paths, PYTHONPATH="untrusted", OPENAI_API_KEY="dummy", BTW_UNRELATED="dummy"), clear=True):
        child = pilot.shinka_child_env(root)
        evaluator = pilot.evaluator_env()
        assert all(child[key] == evaluator[key] == value for key, value in paths.items())
        assert child["BTW_PILOT_TRIAL"] == str(root) and child["OPENAI_API_KEY"] == "dummy"
        assert "PYTHONPATH" not in child and "BTW_UNRELATED" not in child and "OPENAI_API_KEY" not in evaluator

    transfer_plan = dict(plan, fresh=[["task-30", "permute-sign", 1]])
    pilot.n.write(root / "fresh.json", {})
    out = root / "transfer" / proposed / "task-30-permute-sign"
    out.mkdir(parents=True)  # Interrupted trial with no verifier output.
    (out / "partial").touch()

    class Worker:
        def command(self, args, log, *, env, gpu):
            assert Path(args[-2]) == out and log.parent == out.parent and not out.exists()
            assert gpu and env["CUDA_VISIBLE_DEVICES"] == "0"
            out.mkdir()  # The evaluator owns creation; a precreated path would fail.
            pilot.n.write(out / "metrics.json", dict(experiment_sha256=proposed, forward_passes=0, task="task-30",
                fault="permute-sign", method="moment", solver_seed=1, seed=1, hidden_examples=64, edit_fraction=0,
                panel_sha256=pilot.n.sha(root / "fresh.json"), valid_submission=1, determinism_ok=True,
                clean_score=1, corrupted_score=.1, repaired_score=.1, authenticated_edit_sha256=final))

    assert pilot.fresh_observe(Worker(), root, transfer_plan, proposed)["task-30-permute-sign"]["credited_edit"] is None
    assert len(list(out.parent.glob("*-trial-*/partial"))) == 1
print("Matched budgets, path propagation, digest binding, deduplication, transfer retry, and paused live guard verified.")
