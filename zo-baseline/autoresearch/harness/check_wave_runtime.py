"""Ensure frozen score identities respond to scorer and input changes only."""

from pathlib import Path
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
