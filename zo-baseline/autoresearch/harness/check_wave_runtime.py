"""Ensure frozen score identities respond to scorer and input changes only."""

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import boundary
import btw42_campaign as campaign
import btw42_wave_policy as policy
import overnight as n
from home_scratch import configure_home_scratch


def alternative(*args, **kwargs):
    return 0


def must_pause():
    try:
        n.wave_cache_runtime(["4"])
    except n.Paused:
        return
    raise AssertionError("Missing or invalid evaluator inputs did not pause the wave")


with TemporaryDirectory(dir=configure_home_scratch()) as tmp:
    root = Path(tmp)
    evaluator = root / "evaluator"
    evaluator.mkdir()
    (evaluator / "src/benchtheweights").mkdir(parents=True)
    (evaluator / "src/benchtheweights/__init__.py").touch()
    (root / "lib/python3/site-packages/fixture-1.dist-info").mkdir(parents=True)
    for filename in ("benchmark.py", "transfer.py", "run.py", "fresh_panel.py", "transfer_specialist.py",
                     "fresh_panel_specialist.py", "gpu_guard.py", "fresh_admission.py",
                     "fresh_admission_specialist.py", "solver.py", "profile.json", "anchors.json"):
        (root / filename).write_text(filename)
    for task in n.ALL_TASKS:
        target = evaluator / "cache/hf-tasks" / n.REVISION / task
        target.mkdir(parents=True)
        (target / "task.json").write_text(task)

    with (patch.multiple(n, BENCHMARK=root/"benchmark.py", TRANSFER=root/"transfer.py", RUNNER=root,
                         STATE=root, EVALUATOR=evaluator, PYTHON=root/"bin/python", ANCHORS=root/"anchors.json"),
          patch.object(n.subprocess, "check_output", return_value="fixture hardware"),
          patch.object(n, "wave_gpu_class", return_value="fixture GPU")):
        initial = n.wave_cache_runtime(["4"])
        with (patch.object(n, "queue_hint", alternative), patch.object(campaign, "intake", alternative),
              patch.object(campaign.native_research, "author_receipt", alternative),
              patch.object(n.btw42, "assignment", alternative)):
            assert n.wave_cache_runtime(["4"]) == initial
        for module, name in ((n.Night, "full_evaluation"), (policy, "mean_keep"), (campaign, "observe"),
                             (boundary, "sandbox"), (n.btw42, "signed")):
            with patch.object(module, name, alternative):
                assert n.wave_cache_runtime(["4"]) != initial, name
        task_manifest = evaluator / "cache/hf-tasks" / n.REVISION / n.ALL_TASKS[0] / "task.json"
        task_manifest.write_text("different task limits")
        assert n.wave_cache_runtime(["4"]) != initial
        task_manifest.unlink()
        must_pause()
        task_manifest.write_text(n.ALL_TASKS[0])
        assert n.wave_cache_runtime(["4"]) == initial
        compatibility = root / "wave-runtime-compatibility.json"
        for contents in ("{", "[]", '{"previous_runtime": "bad"}'):
            compatibility.write_text(contents)
            must_pause()
        previous = "e" * 64
        n.write(compatibility, dict(runtime=initial, previous_runtime=previous, gpu_class="fixture GPU"))
        assert n.wave_cache_runtime(["4"]) == previous
        with patch.object(policy, "solves_per_seed", alternative):
            assert n.wave_cache_runtime(["4"]) not in (initial, previous)

print("Score changes and missing inputs invalidate the runtime. Author and queue changes preserve it.")


# Exercise the actual start/service path without starting an author, service or GPU job.
with TemporaryDirectory(dir=configure_home_scratch()) as tmp:
    state = Path(tmp)
    (state / "btw42.json").touch()
    saved, stop = state / "service.json", state / "stop"
    device_class = "NVIDIA RTX 4090, 580.1, 8.9, 24564"
    queries = []

    def smi(cmd, **kwargs):
        assert cmd[0:2] == ["nvidia-smi", "-i"] and cmd[3] == "--query-gpu=name,driver_version,compute_cap,memory.total"
        devices = cmd[2].split(",")
        queries.append(devices)
        if "8" in devices:
            raise subprocess.CalledProcessError(6, cmd)
        return "\n".join("other, 580.1, 8.9, 24564" if x == "3" else device_class for x in devices)

    def cli(action, *args):
        with patch.object(sys, "argv", ["btw-autoresearch", action, *args]), redirect_stdout(io.StringIO()):
            n.cli()

    with (patch.object(n, "STATE", state), patch.object(n.subprocess, "check_output", side_effect=smi),
          patch.object(n, "preflight"), patch.object(n, "service_active", return_value=False),
          patch.object(n, "active", return_value=False), patch.object(n.subprocess, "run") as launch,
          patch.object(n.gemini_author, "skill"), patch.object(n.gemini_author, "model", return_value="fixture"),
          patch.object(n, "Night") as worker):
        for explicit, selected in (([], "0"), (["--gpus", "2,0,1"], "2,0,1"), ([], "2,0,1"),
                                   (["--gpus", "1,0,2"], "1,0,2")):
            cli("start", *explicit)
            assert n.read(saved)["gpus"] == selected
            assert set(queries[-1]) == set(selected.split(",")) | {"4"}
            cli("run", "--service")
            worker.assert_called_with(None, selected, None, "gemini")
            worker.return_value.go.assert_called()
        assert launch.call_count == 4
        stop.touch()
        for value in ("3,1", "8", "0,00", "1,01", "2,2", "00", "0,", "", "-1"):
            for action in ("start", "run"):
                with redirect_stderr(io.StringIO()):
                    try:
                        cli(action, "--gpus", value)
                    except SystemExit as exc:
                        assert exc.code == 2
                    else:
                        raise AssertionError((action, value))
                assert launch.call_count == 4 and worker.call_count == 4 and stop.exists()
                assert n.read(saved)["gpus"] == "1,0,2"
        for devices, response in ((["0", "1"], device_class), (["4"], "N/A, 580.1, 8.9, 24564")):
            with patch.object(n.subprocess, "check_output", return_value=response):
                try:
                    n.wave_gpu_class(devices)
                except n.Paused:
                    pass
                else:
                    raise AssertionError("Incomplete GPU hardware data passed admission")

print("Physical GPU selection, persisted order, reference class and startup admission passed.")
