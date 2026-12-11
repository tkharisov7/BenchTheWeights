"""Verify the two-generation author handoff and clean-control evaluation identity."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from home_scratch import configure_home_scratch
from types import SimpleNamespace
from zipfile import ZipFile

import author_native as author
from native_workflow import capsule_commit, git
import specialist_context as specialist
from unittest.mock import patch


def generation_check(root):
    repository, first = root/"capsules.git", root/"base.pyz"
    git(repository,"init","--bare","--template=",str(repository))
    with ZipFile(first,"w") as archive:
        archive.writestr("__main__.py", "print('base')\n")
        archive.writestr("_btw_feature_00999.py", "# unreferenced body sentinel\n")

    def freeze(archive):
        key = author.digest(archive)
        commit = capsule_commit(repository, root, archive.read_bytes(), "private capsule note sentinel\n", "fixture")
        git(repository,"update-ref",f"refs/tags/archive-{key}",commit)
        return key

    sources = ["def draft_local_repair():\n    return 'parent-piece-A'\n\ndef main(fallback):\n    return fallback()\n",
               "def extend_previous_generation():\n    return 'child-piece-B'\n\ndef main(fallback):\n    return fallback()\n"]
    launch_count = 0

    def fake(args, log, *, cwd, env, timeout, check, stdin):
        nonlocal launch_count
        prompt = stdin.read()
        assert all(word not in prompt for word in ("private capsule note sentinel", "signed payload sentinel",
                                                   "unreferenced body sentinel", "unopened split sentinel"))
        if launch_count == 1:
            assert "--- _btw_feature_00301.py (complete active parent feature) ---" in prompt
            assert sources[0] in prompt
        else:
            assert sources[0] not in prompt
        answer = dict(mechanism="new local repair", primary_source=specialist.PAPER,
                      observed_trace_event="one public observation", predicted_trigger="shape invariant",
                      intact_control="keep an intact checkpoint unchanged", call_allocation="no calls in fixture",
                      falsifier="wrong edit digest", local_test="feature and fallback", max_calls=0,
                      compatible_cases=["task-30"], feature_source=sources[launch_count])
        Path(args[args.index("--output-last-message")+1]).write_text(json.dumps(answer))
        log.write_text('{"type":"thread.started","thread_id":"fixture"}\n{"type":"turn.completed","usage":{}}\n')
        launch_count += 1
        return 0

    assignment = dict(lane="specialist", compatible_cases=["task-30"],
                      specialist_context={"intact":{"split_seed":"unopened split sentinel"}})
    with patch.object(author, "SOURCE_REPO", repository):
        current = first
        for number in (301,302):
            name = f"round-{number:05d}"
            result = author.author(fake, root/name, current, freeze(current), name, assignment,
                                   [{"signed":"signed payload sentinel"}])
            current = result.archive
    assert launch_count == 2
    followup = author.prompt_for(current, "round-00303", assignment, [], "_btw_feature_00303")
    assert sources[1] in followup and sources[0] not in followup


def intact_check(root):
    plan = specialist.plan(2)
    assert len({specialist.plan(i)["trace"]["mechanism"] for i in (1,2,3)}) == 3
    assert len({tuple(specialist.plan(i)["cases"]) for i in (1,2,3)}) == 3
    assert specialist.plan(4)["cases"] == specialist.plan(1)["cases"]
    assert specialist.plan(4)["intact"]["split_seed"] != specialist.plan(1)["intact"]["split_seed"]
    candidate, comparator = "d"*64, "c"*64
    launches = []
    score = .8

    def write(path, data):
        path.write_text(json.dumps(data))

    def reject_wrong_archive(row, digest):
        assert row["experiment_sha256"] == digest and row["forward_passes"] <= 49

    for name in ("transfer_specialist.py", "fresh_panel_specialist.py"):
        (root/name).write_text("# fixture evaluator\n")
    admitted = []
    n = SimpleNamespace(ALL_TASKS=tuple(plan["cases"]), wave_gpu_class=lambda devices: admitted.append(devices), REVISION="revision", PYTHON="python", TRANSFER=root/"transfer.py",
                        read=lambda path: json.loads(path.read_text()), write=write,
                        sha=lambda path: sha256(path.read_bytes()).hexdigest(), eval_env=dict,
                        check_trial=reject_wrong_archive, InvalidTrial=ValueError)

    def command(args, log, **options):
        launches.append(args[2])
        root = args[3]
        if args[2] == "freeze":
            n.write(root/"split.json", dict(plan_sha256=n.sha(root/"plan.json")))
            return
        digest, output, gpu = args[4:]
        assert options["gpu"] and gpu == options["env"]["CUDA_VISIBLE_DEVICES"] == ("2" if digest == comparator else "0")
        spec = n.read(root/"plan.json")
        output.mkdir()
        row = dict(experiment_sha256=digest, panel_sha256=n.sha(root/"split.json"), task=spec["task"],
                   fault="clean", solver_seed=spec["solver_seed"], seed=spec["split_seed"], hidden_examples=64,
                   method="moment", valid_submission=1, determinism_ok=True, edit_fraction=.0001,
                   fault_parameters=0, clean_score=.8, corrupted_score=.8,
                   repaired_score=score if digest==candidate else .8, edited_params=10 if digest==candidate else 0,
                   objective="accuracy", forward_passes=3)
        n.write(output/"metrics.json", row)

    worker = SimpleNamespace(runtime="same runtime", gpus=["2","0","1"], command=command, status=lambda *a,**k: None)
    paired = specialist.intact_control(n,worker,root,candidate,comparator,plan)
    assert admitted == [worker.gpus]
    assert paired["passes"] and paired["comparator"]["abstained"] and not paired["candidate"]["abstained"]
    assert specialist.intact_control(n,worker,root,candidate,comparator,plan) == paired
    assert launches == ["freeze","episode","episode"]
    output = next((root/"specialist-intact"/candidate).glob("*/metrics.json"))
    row = n.read(output)
    n.write(output,dict(row,repaired_score=.7))
    assert not specialist.intact_control(n,worker,root,candidate,comparator,plan)["passes"]
    n.write(output,dict(row,panel_sha256="different split"))
    try:
        specialist.intact_control(n,worker,root,candidate,comparator,plan)
    except ValueError as failure:
        assert "Invalid intact development scorer result" in str(failure)
    else:
        raise AssertionError("Intact results from a different split must be rejected")

    # The runner's reserved-arm flag must never select the official test.pt.
    assets = root/"assets"
    split, task = root/"specialist-intact", plan["focus"]
    source = assets/task
    source.mkdir(parents=True)
    (source/"dev.pt").write_text("development fixture")
    visible, reserved = {"ids":["v"]}, {"ids":["r"]}
    n.write(split/"split.json", dict(plan_sha256=n.sha(split/"plan.json"), dev_sha256=n.sha(source/"dev.pt"),
                                     visible=visible, reserved=reserved))
    n.archive_path = lambda digest: root/digest
    dev_flags = []

    def select(folder, case, hidden, prepare, spec):
        dev_flags.append(hidden)
        return spec

    def clean(case, method, output, seed, archive, panel):
        assert case.task == task and case.fault == "clean" and archive == root/candidate
        assert t.randomized_split(source,case,False,None,panel["development"]) == visible
        assert t.randomized_split(source,case,True,None,panel["test"]) == reserved

    t = SimpleNamespace(ASSETS=assets, randomized_split=select, run_case=clean,
                        Case=lambda task, family, stage, fault, seed: SimpleNamespace(task=task,fault=fault))
    guard = SimpleNamespace(GpuGuard=lambda gpu: SimpleNamespace(wait=dict))
    with (patch.object(specialist, "evaluator", return_value=t), patch.dict(sys.modules, gpu_guard=guard),
          patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0")):
        try:
            specialist.episode(n, split, candidate, root/"fake-output", "4")
        except ValueError:
            pass
        else:
            raise AssertionError("Scorer accepted a GPU outside the worker selection")
        specialist.episode(n, split, candidate, root/"fake-output", "0")
        assert admitted[-1] == ["0"]
    assert dev_flags == [False,False]


if __name__ == "__main__":
    with TemporaryDirectory(dir=configure_home_scratch()) as directory:
        root = Path(directory)
        generation_check(root)
        intact_check(root)
    print("Two tool-free generations and a pinned, restartable intact control passed.")
