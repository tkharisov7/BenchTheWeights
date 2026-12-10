"""Exercise shadow-run packaging, development-only dispatch and restart with frozen R81."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from home_scratch import configure_home_scratch
from unittest.mock import patch

import check_native_live as live
import overnight as n
from btw42_shared_build import R81_SHA


def rejected(action, reason):
    try:
        action()
    except n.InvalidTrial as exc:
        assert reason in str(exc), str(exc)
    else:
        raise AssertionError(reason)


def check(parent):
    assert n.sha(parent) == R81_SHA
    with TemporaryDirectory(dir=configure_home_scratch()) as tmp:
        root = Path(tmp)
        folder = root / "shadow"
        folder.mkdir()
        metadata = root / "cache/hf-tasks" / n.REVISION / "task-05/task.json"
        metadata.parent.mkdir(parents=True)
        n.write(metadata, dict(test_score_original_network=1., test_score_given_network=0.,
                               limits=dict(max_forward_passes=50)))
        n.write(root / "native-author-policy.json",
                dict(gpus=["0","4"], signed_runtime="signed-env", evaluator_key="dev-key"))
        n.write(root / "r81-wave-policy.json", dict(evaluator_key="dev-key", existing_dev_runtime="dev-env"))
        archives = root / "archives"
        archives.mkdir()
        generated = []
        def archive(digest):
            return parent if digest == R81_SHA else archives / digest
        def bench(worker, digest, tasks, seeds, dev, *, common):
            assert (tasks, seeds, dev, common) == (("task-05",), (1,), True, True)
            assert worker.runtime == "dev-env" and worker.gpus == ["0","4"]
            assert worker.status_path == folder / "status.json"
            plan = n.read(folder / "plan.json")
            assert digest in (plan["parent"], plan["candidate"]) and n.sha(archive(digest)) == digest
            target = root / "evaluations" / digest
            trial = target / "task-05-s1-moment"
            if not trial.is_dir():
                trial.mkdir(parents=True)
                generated.append(digest)
                changed = digest != R81_SHA
                n.write(trial / "development.json",dict(status="ok", task_id="preview/task-05", method="moment",
                    seed=1, experiment_sha256=digest, rejected_requests=0, forward_passes=3 + int(changed),
                    edited_params=1, development_holdout=dict(protocol="btw42-common-dev-v1",support=160,heldout=64,
                    before=0., after=.5 if changed else .25, split_sha256="2"*64,
                    signed_patch_sha256=("3" if changed else "4")*64)))
            return target
        with (patch.multiple(n, STATE=root, EVALUATOR=root, archive_path=archive),
              patch.object(n, "service_active", return_value=True),
              patch.object(n, "wave_cache_runtime", return_value="signed-env"),
              patch.object(live, "evaluator_key", return_value="dev-key"),
              patch.object(live.NextLeaseWorker, "bench", bench),
              patch.object(live, "author", side_effect=AssertionError("unexpected Codex invocation"))):
            (root / "stop").touch()
            rejected(lambda:live.dispatch(folder,True), "Resume the campaign")
            rejected(lambda:live.dispatch(folder,False,True), "requires --linear-head-control")
            rejected(lambda:live.dispatch(folder,True,True), "inactive campaign")
            with patch.object(n, "service_active", return_value=False):
                live.dispatch(folder,True,True)
            assert (root / "stop").is_file() and generated == [R81_SHA,n.read(folder/"plan.json")["candidate"]]
            (root / "stop").unlink()
            live.dispatch(folder,True)
            plan, report = n.read(folder / "plan.json"), n.read(folder / "report.json")
            assert plan["parent"] == R81_SHA and generated == [R81_SHA, plan["candidate"]]
            assert report["policy_delta_pp"] == 25 and (report["incumbent_calls"],report["candidate_calls"]) == (3,4)
            (folder / "report.json").unlink()
            live.dispatch(folder,True)
            assert n.read(folder / "report.json") == report and len(generated) == 2
            rejected(lambda:live.dispatch(folder,False), "another mode")
            n.write(folder / "report.json",dict(report, policy_delta_pp=999))
            rejected(lambda:live.dispatch(folder,True), "report disagrees")
            n.write(folder / "plan.json",dict(plan, source_sha256="changed"))
            rejected(lambda:live.dispatch(folder,True), "frozen parent or development plan")
            assert len(generated) == 2
    print("Linear-head shadow run exercised the frozen R81, task-05 protocol, pause guard, and checked resume.")


if __name__ == "__main__":
    parent = (Path(sys.argv[1]) if len(sys.argv) > 1 else
              Path(__file__).resolve().parents[1] / "checkpoints/00081/solver.pyz")
    check(parent)
