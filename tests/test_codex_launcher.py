import json
import os
import subprocess
from pathlib import Path

import pytest


RUN = Path(__file__).resolve().parents[1] / "harnesses/codex/run.sh"


@pytest.mark.parametrize(
    "metrics, attempts, harbor_status, stale, expected, message",
    [
        ([], 1, 17, False, 17, "harbor exited with 17"),
        (["ok"], 1, 17, False, 17, "harbor exited with 17"),
        ([], 1, 0, False, 1, "expected 1 trials, found 0"),
        (["ok"], 2, 0, False, 1, "expected 2 trials, found 1"),
        ([None], 1, 0, False, 1, "no metrics"),
        (["garbled"], 1, 0, False, 1, "invalid metrics"),
        (["nonfinite"], 1, 0, False, 1, "invalid metrics"),
        (["other-task"], 1, 0, False, 1, "different task"),
        (["ok", "missing_submission"], 2, 0, False, 0, "missing_submission"),
        (["ok"], 1, 0, True, 1, "cannot reserve a fresh job directory"),
    ],
)
def test_codex_job_completion(tmp_path, metrics, attempts, harbor_status, stale, expected, message):
    task = tmp_path / "test task"
    (task / "tests").mkdir(parents=True)
    (task / "task.toml").touch()
    (task / "tests/spec.json").write_text(json.dumps({"task_id": "hb-004"}))
    fake = tmp_path / "fake harbor"
    fake.write_text(
        "#!/bin/sh\n"
        'touch launched\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  if [ "$1" = --job-name ]; then job=$2; break; fi\n'
        '  shift\n'
        'done\n'
        'cp -R fixture/. "jobs/$job/"\n'
        'exit "$FAKE_HARBOR_STATUS"\n'
    )
    fake.chmod(0o700)
    fixture = tmp_path / ("jobs/new job" if stale else "fixture")
    fixture.mkdir(parents=True)
    for num, mode in enumerate(metrics):
        verifier = fixture / f"hb-004__{num}/verifier"
        verifier.mkdir(parents=True)
        if mode is None:
            continue
        if mode == "garbled":
            (verifier / "metrics.json").write_text("{")
            continue
        result = {
            "recovery": float("nan") if mode == "nonfinite" else -0.1,
            "repaired_score": 0.3,
            "forward_passes": 2,
            "edit_fraction": 0.01,
            "agent_active_sec": 2.0,
            "status": mode if mode == "missing_submission" else "ok",
            "valid_submission": int(mode != "missing_submission"),
            "task_id": "hb-005" if mode == "other-task" else "hb-004",
        }
        (verifier / "metrics.json").write_text(json.dumps(result))
    run = subprocess.run(
        [str(RUN), "openai", str(task), "fake-model", "xhigh", str(attempts)],
        env={"PATH": os.environ["PATH"], "HARBOR": str(fake), "OPENAI_API_KEY": "test-key",
             "JOB_NAME": "new job", "FAKE_HARBOR_STATUS": str(harbor_status)},
        cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False,
    )
    assert run.returncode == expected, run.stdout
    assert message in run.stdout
    assert (tmp_path / "launched").exists() is not stale
