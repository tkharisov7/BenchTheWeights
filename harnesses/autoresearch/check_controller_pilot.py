"""Focused no-model/no-GPU test for the frozen controller comparison contract."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import controller_pilot as pilot
from btw42_screen import DOMAIN_TASKS


with TemporaryDirectory() as tmp, ExitStack() as stack:
    root = Path(tmp)
    state, evaluator = root / "state", root / "evaluator"
    wave = state / "domain-waves/wave-00012"
    wave.mkdir(parents=True)
    (state / "stop").touch()
    archive = root / "reference.pyz"
    archive.write_bytes(b"synthetic parent archive")
    baseline = pilot.n.sha(archive)
    panel = {domain: tasks[0] for domain,tasks in DOMAIN_TASKS.items()}
    pilot.n.write(wave / "screen-plan.json", dict(comparator=baseline, panel=panel))
    pilot.n.write(wave / "frozen.json", dict(dev_runtime="fixture-dev", signed_runtime="fixture-signed"))
    for task in panel.values():
        meta = evaluator / "cache/hf-tasks" / pilot.n.REVISION / task / "task.json"
        meta.parent.mkdir(parents=True)
        meta.write_text("{}")
    bench, transfer = evaluator / "benchmark.py", evaluator / "transfer.py"
    for path in (bench.with_name("benchmark_common.py"), transfer.with_name("run_common.py"),
                 transfer.with_name("transfer_specialist.py"), transfer.with_name("fresh_panel_specialist.py")):
        path.write_text("# synthetic verifier fingerprint\n")
    stack.enter_context(patch.multiple(pilot.n, STATE=state, EVALUATOR=evaluator, BENCHMARK=bench, TRANSFER=transfer))
    stack.enter_context(patch.object(pilot.n,"archive_path",return_value=archive))
    stack.enter_context(patch.object(pilot,"BASELINE",baseline))
    plan = pilot.make_plan(2, 30, smoke=True)
    pilot.preflight(plan)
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
               and arm["paired_fresh_wins"]==1 and arm["gpu_hours_per_win"]==.02 for arm in report["arms"].values())
    candidate.write_text(pilot.program(token)+"open('maybe-private').read()")
    try:
        pilot.read_program(candidate)
    except ValueError:
        pass
    else:
        raise AssertionError("Untrusted candidate source crossed the receipt boundary")
    forged = dict(hypothesis_tested=True, proposal_sha256="a"*64, claimed_patch_verified=False)
    evaluation = dict(command="forward",ok=True,request=dict(request=dict(type="evaluate",model="both"),
                      summary=dict(paired={"difference_edited_minus_original":0.1})),usage=dict(edited_params=2))
    with patch.object(pilot.behavior,"trace_rows", return_value=[evaluation]):
        assert pilot.tested(forged,root)
        evaluation["usage"]["edited_params"] = 0
        assert not pilot.tested(forged,root)
    if (pilot.n.STATE/"stop").is_file():
        live = pilot.make_plan(1,30)
        try:
            pilot.preflight(live)
        except pilot.n.Paused:
            pass
        else:
            raise AssertionError("Live pilot ignored the current campaign pause")
print("Matched budgets, per-case deduplication, oracle evidence, and paused live guard verified.")
