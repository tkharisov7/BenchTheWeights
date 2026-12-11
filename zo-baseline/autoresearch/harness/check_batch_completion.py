"""Exercise batch completion and public error diagnostics without evaluator data."""

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from home_scratch import configure_home_scratch
from types import SimpleNamespace
from unittest.mock import patch

import overnight as n
import publish


def completed_trial(path, digest, method, task, seed, dev, *, common):
    assert digest == "a" * 64 and method == "moment" and dev and common
    return path.is_file() and json.loads(path.read_text()) == [task, seed]


def check(target, results, solver_error=None):
    tasks = ("task-05", "task-06")
    calls = []

    def launch(args, log, *, gpu, check):
        assert gpu and not check and "--retry-incomplete" in args
        code, written = results[len(calls)]
        calls.append(code)
        if solver_error:
            trial = target / "task-05-s1-moment"
            trial.mkdir(parents=True, exist_ok=True)
            (trial / "solver_output.txt").write_text(
                'Traceback (most recent call last):\n'
                '  File "fixture/baseline.pyz/_btw_feature_00391.py", line 517, in _static_scan\n'
                + solver_error + "\n"
            )
            trial.with_suffix(".log").write_text(
                "subprocess.CalledProcessError: solver returned non-zero exit status 1.\n")
        for task in written:
            path = target / f"{task}-s1-moment/development.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps([task, 1]))
        return code

    evaluator = SimpleNamespace(completed_trial=completed_trial)
    worker = SimpleNamespace(runtime="runtime", command=launch, gpus=["0", "4"])
    with (patch.dict(sys.modules, benchmark_common=evaluator),
          patch.object(n, "score_path", return_value=target),
          patch.object(n, "longest_first", return_value=tasks)):
        try:
            outcome = n.Night.bench(worker, "a" * 64, tasks, (1,), True, common=True)
        except n.BatchFailure as exc:
            outcome = exc
    assert calls == [code for code, _ in results]
    return outcome


with TemporaryDirectory(dir=configure_home_scratch()) as tmp:
    root = Path(tmp)
    scratch = root / "private"
    with patch.dict(os.environ, BTW_EVAL_TMPDIR=str(scratch)):
        assert n.eval_env()["TMPDIR"] == str(scratch) and scratch.stat().st_mode & 0o777 == 0o700
        scratch.chmod(0o755)
        try:
            n.eval_env()
        except n.InvalidTrial as exc:
            assert "private directory" in str(exc)
        else:
            raise AssertionError("Evaluator accepted shared scratch")
    with patch.dict(os.environ, BTW_EVAL_TMPDIR=str(Path.home().parent)):
        try:
            n.eval_env()
        except n.InvalidTrial as exc:
            assert "under the evaluator account home" in str(exc)
        else:
            raise AssertionError("Evaluator accepted scratch outside its home")
    for task, reason in (("task-14", "OSError: Not enough free space to write 134217728 bytes"),
                         ("task-31", "OSError: [Errno 28] No space left on device")):
        trial = root / f"{task}-s1-moment"
        trial.mkdir()
        (trial / "solver_output.txt").write_text("JSONDecodeError: Expecting value\n" + reason)
        trial.with_suffix(".log").write_text("subprocess.CalledProcessError: non-zero exit 1")
    nested = n.BatchFailure("common-development", 1, root / "batch.log", [("task-14", 1), ("task-31", 1)])
    assert nested.retryable
    assert all(row["error_class"] == "scratch-out-of-space" for row in nested.details["unverified"])
    for index, message in enumerate((
        "ValueError: all input arrays must have the same shape",
        "ValueError: operands could not be broadcast together with shapes (32,1000) (32,10)",
        "TypeError: return arrays must be of ArrayType",
    )):
        failure = check(root / f"shape-{index}", [(1, ["task-06"])], solver_error=message)
        assert not failure.retryable
        assert failure.details["unverified"] == [
            dict(task="task-05", seed=1, error_class="candidate-array-error")]
        assert "operating on NumPy arrays" in publish.failure_summary(
            dict(disposition="error", **n.failure_details(failure)))
    assert check(root / "unclassified", [(1, ["task-06"]), (1, [])],
                 solver_error="ValueError: missing environment").retryable
    failed = check(root / "missing", [(0, ["task-06"]), (0, [])])
    assert isinstance(failed, n.BatchFailure)
    entry = dict(disposition="error", **n.failure_details(failed))
    line = publish.failure_summary(entry)
    assert "exited with code 0" in line and "task-05 seed 1" in line and "task-06" not in line
    entry["reason"] = "/private/path/to/traceback"
    assert publish.failure_summary(entry) == line
    entry["batch_failure"]["stage"] = "release"
    assert "1 unverified trial" in publish.failure_summary(entry)
    assert "task-05" not in publish.failure_summary(entry)
    entry["batch_failure"]["unverified"][0]["task"] = "/private/path"
    assert publish.failure_summary(entry) == ""

    bad_citation = {"disposition": "error", "reason": "Native author did not deliver a proposal: Invalid proposal field primary_source"}
    assert "primary source failed validation" in publish.failure_summary(bad_citation)
    assert not publish.failure_summary(dict(bad_citation, reason=bad_citation["reason"] + "/private/trace"))

    recovered = root / "recovered"
    malformed = recovered / "task-05-s1-moment/development.json"
    malformed.parent.mkdir(parents=True)
    malformed.write_text("{")
    assert check(recovered, [(7, ["task-06"]), (0, ["task-05"])]) == recovered
    assert check(recovered, []) == recovered
    failure = check(root / "exit", [(17, ["task-05", "task-06"]), (17, [])])
    assert failure.details == dict(stage="common-development", exit_code=17, unverified=[])

print("Confirmed batch status and per-trial completion, bounded retry, and public-safe diagnostics.")
