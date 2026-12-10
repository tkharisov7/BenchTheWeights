"""Run one specialist check on mocked, strictly development-only evaluator output."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from home_scratch import configure_home_scratch
from types import SimpleNamespace

from btw42_activation import run, sealed_failure


with TemporaryDirectory(dir=configure_home_scratch()) as tmp:
    root = Path(tmp)
    task, revision = "task-20", "pinned"
    metadata = root / "cache/hf-tasks" / revision / task / "task.json"
    metadata.parent.mkdir(parents=True)
    write = lambda p, data: p.write_text(json.dumps(data))
    read = lambda p: json.loads(p.read_text())
    write(metadata, dict(test_score_original_network=2, test_score_given_network=0,
                         limits={"max_forward_passes":49}))
    runtime, seed = "runtime", 1
    old, new = "0" * 64, "1" * 64
    for archive, changed in ((old, False), (new, True)):
        target = root / archive / f"{task}-s1-moment"
        target.mkdir(parents=True)
        write(target / "development.json", dict(
            status="ok", task_id=f"preview/{task}", method="moment", seed=seed, forward_passes=5,
            rejected_requests=0,edited_params=1,
            experiment_sha256=archive, development_holdout=dict(
                protocol="btw42-common-dev-v1", before=0, after=int(changed), split_sha256="2" * 64,
                signed_patch_sha256=("3" if changed else "4") * 64,support=160,heldout=64)))
        write(target / "killreal_trajectory.jsonl",
              dict(event="btw42_study", eligible=changed, proposed=changed, screened=changed,proposal_sha256="3"*64))
        write(target/"tool_log.jsonl",dict(command="forward",ok=True,active_edit_sha256=("3" if changed else "4")*64,
              request=dict(request=dict(type="evaluate",model="both"),
                           summary=dict(paired=dict(difference_edited_minus_original=.1))),usage=dict(edited_params=1)))
    calls = []

    def bench(archive, tasks, seeds, dev, *, common):
        assert (root / "specialist-development-plan.json").is_file()
        assert tasks == (task,) and seeds == (seed,) and dev is common is True
        calls.append(archive)
        return root / archive

    n = SimpleNamespace(ALL_TASKS=(task,), EVALUATOR=root, REVISION=revision, read=read, write=write,
                        sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest(), InvalidTrial=ValueError,
                        study_event=lambda *args: {}, check_trial=lambda *args: None)
    worker = SimpleNamespace(runtime=runtime, bench=bench, status=lambda *args, **kwargs: None)
    report = run(n, worker, root, new, old, task)
    assert report["status"] == "mechanism-tested" and report["delta"] == .5 and not report["same_policy"]
    assert run(n, worker, root, new, old, task) == report and calls == [old, new]
    manifest_log = root / "manifest-17.log"
    manifest_log.write_text("ExhaustedSplit: Need 1 disjoint transfer families, found 0\n")
    assert sealed_failure(root, "Exit 1 in manifest-17.log")["status"] == "coverage-unavailable"
    assert sealed_failure(root, "Exit 1 in manifest-42.log")["status"] == "runner-error"
    print("Matched specialist preregistration, activation, cached retry, and exhausted split checks passed.")
