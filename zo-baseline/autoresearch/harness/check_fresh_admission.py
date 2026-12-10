"""Offline test that no challenger runs until a sealed panel is valid."""

import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from home_scratch import configure_home_scratch
from types import SimpleNamespace
from unittest.mock import patch

import overnight
from fresh_admission import validate_manifest


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Guard:
    def __init__(self, gpu):
        assert gpu == "4"

    def wait(self, **_):
        return {"CUDA_VISIBLE_DEVICES": "GPU-test", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}

    def retry_oom(self, _):
        raise AssertionError("Mock scorer should not fail")


def run(damage, overlapping=False):
    with TemporaryDirectory(dir=configure_home_scratch()) as temp:
        state = Path(temp)
        folder = state / "round-00001"
        folder.mkdir()
        cases, examples = {}, {}
        for index, name in enumerate(("alpha", "beta"), 1):
            task = f"task-{index:02}"
            examples[task] = {
                split: {"positions": [0], "ids": [fingerprint(task + split)]}
                for split in ("development", "test")
            }
            for j, fault in enumerate(("clean", "mask-noise")):
                cases[f"{name}-{fault}"] = dict(family=name, task=task, fault=fault, fault_seed=10*index+j)
        if overlapping:
            examples["task-01"]["test"] = examples["task-01"]["development"]
        manifest = folder / "fresh-panel.json"
        panel = dict(version=1, solver_seed=1, cases=cases, examples=examples)
        overnight.write(manifest, panel)
        panel_hash = overnight.sha(manifest)
        challenger = fingerprint("challenger")
        calls = []

        def command(args, log, *, env, check):
            assert args[1] == overnight.TRANSFER and env["CUDA_VISIBLE_DEVICES"] == "GPU-test" and not check
            case = args[2]
            spec = cases[case]
            target = args[-1]
            role = target.parent.name
            calls.append(role)
            if role == "candidate":
                assert (folder / "fresh-admission.json").is_file(), "challenger launched without admission"
            gap = float(spec["fault"] != "clean" and spec["family"] in damage) / 5
            digest = challenger if role == "candidate" else overnight.MOMENT_SHA
            target.mkdir()
            overnight.write(target / "metrics.json", dict(
                case=case, family=spec["family"], task=spec["task"], fault=spec["fault"], seed=spec["fault_seed"],
                solver_seed=1, experiment_sha256=digest, panel_sha256=panel_hash, hidden_examples=1,
                forward_passes=1, edit_fraction=0.01, valid_submission=True, determinism_ok=True,
                clean_score=0.5, corrupted_score=0.5-gap, repaired_score=0.5-gap+gap/2,
                recovery=(0.5 if role == "candidate" else 0.0) if gap else None,
                fault_parameters=int(spec["fault"] != "clean"), regressed=False,
            ))
            return 0

        mock = SimpleNamespace(gpus=["4"], round=folder, ensure_time=lambda: None, acquire_lock=lambda _: None,
                               status=lambda *args, **kwargs: None, command=command)
        with patch.object(overnight, "STATE", state), patch.object(overnight, "RUNS", state), \
                patch.dict(sys.modules, {"gpu_guard": SimpleNamespace(GpuGuard=Guard)}):
            if overlapping or len(damage) < 2:
                try:
                    overnight.Night.fresh(mock, overnight.MOMENT_SHA, challenger)
                except ValueError as exc:
                    assert "Fresh panel admission" in str(exc), exc
                else:
                    raise AssertionError("Invalid panel was admitted")
                assert "candidate" not in calls
                assert len(calls) == (0 if overlapping else len(cases))
            else:
                scores = overnight.Night.fresh(mock, overnight.MOMENT_SHA, challenger)
                assert calls == ["parent"] * len(cases) + ["candidate"] * len(cases)
                assert scores["parent"]["delta"] == 0.5 and scores["parent"]["passes"]
                try:
                    validate_manifest(panel, (panel,))
                except ValueError as exc:
                    assert "reused prior sealed test examples" in str(exc)
                else:
                    raise AssertionError("Prior sealed data were reused")
            assert overnight.sha(manifest) == panel_hash


run({"alpha", "beta"})
run({"alpha"})
run({"alpha", "beta"}, overlapping=True)
print("Sealed panel admission, parent-before-challenger, and rejected-panel checks passed.")
