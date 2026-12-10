"""Optional CPU integration test: frozen R81 versus a proposed repair on a public fixture."""

import json
import os
import shlex
import subprocess
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest
from safetensors.torch import save_file

from benchtheweights import models
from benchtheweights.backend.server import Backend, make_handler
from benchtheweights.submission import apply_delta, read_bundle
from benchtheweights.verifier import verify
from test_harness import CLIENT, DATASET_ID, MODEL_ID, episode, problem, spec_for


HARNESS = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def arms(tmp_path_factory):
    with pytest.MonkeyPatch.context() as env:
        env.syspath_prepend(str(HARNESS))
        from author_native import digest, package
        from btw42_shared_build import R81_SHA

        parent = HARNESS.parent / "checkpoints/00081/solver.pyz"
        assert digest(parent) == R81_SHA
        work = tmp_path_factory.mktemp("positive-control")
        child = work / "solver.pyz"
        package(parent, child, R81_SHA, "round-00991", (HARNESS / "controls/linear_head_swap.py").read_text())
    forward = work / "forward"
    cmd = shlex.join([sys.executable, str(CLIENT / "forward_cli.py")])
    forward.write_text(f'#!/bin/sh\nexec {cmd} "$@"\n')
    forward.chmod(0o700)
    return parent, child, forward


def run_arm(archive, forward, case, root, seed, intact):
    from btw42_edit_evidence import scored_edit_digests
    from btw42_shared_episode import patch_digest

    root.mkdir()
    episode_path = episode(case, root, minutes=25, passes=49)
    settings = json.loads(episode_path.read_text())
    settings["limits"]["max_edit_fraction"] = .03
    episode_path.write_text(json.dumps(settings))
    backend = Backend(episode_path, root / "export")
    work = root / "work"
    work.mkdir()
    with ThreadingHTTPServer(("127.0.0.1", 0), make_handler(backend)) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = subprocess.run(
                [sys.executable, str(archive), "--method", "moment", "--seed", str(seed), "--max-passes", "49"],
                env={"PATH": str(forward.parent) + os.pathsep + os.defpath, "PYTHONPATH": str(CLIENT),
                     "WSP_BACKEND": f"http://127.0.0.1:{server.server_port}", "WSP_WORK": str(work),
                     "OPENBLAS_NUM_THREADS": "1", "TMPDIR": os.environ["TMPDIR"]},
                capture_output=True, text=True, timeout=150,
            )
            assert result.returncode == 0, result.stderr
        finally:
            server.shutdown()
            thread.join()
    backend.export(final=True)
    payload, delta = read_bundle(backend.export_dir, settings["hmac_key"])
    assert payload["rejected_requests"] == 0 and payload["forward_passes"] <= 49
    if intact:
        # Recovery's denominator is zero for an intact model. Score its authenticated edit directly.
        model, params = models.load_start(MODEL_ID, case["start"])
        assert apply_delta(params, delta) == payload["edited_params"]
        accuracy = models.score(model, MODEL_ID, models.load_split(DATASET_ID, "hidden"))
        recovery = None
    else:
        row = verify(spec_for(case, backend), backend.export_dir)["details"]
        assert row["valid_submission"] and row["determinism_ok"]
        accuracy, recovery = row["repaired_score"], row["recovery"]
    trace = map(json.loads, (work / "killreal_trajectory.jsonl").read_text().splitlines())
    studies = [event for event in trace if event["event"] == "btw42_study"]
    if studies and studies[-1]["proposal_scored"]:
        names = [key.removesuffix("::idx") for key in delta if key.endswith("::idx")]
        final_digest = patch_digest({name: (delta[name + "::idx"].numpy(), delta[name + "::val"].numpy())
                                     for name in names})
        assert studies[-1]["proposal_sha256"] == final_digest
        assert final_digest in scored_edit_digests(backend.export_dir, final_digest)
    return dict(accuracy=accuracy, recovery=recovery, calls=payload["forward_passes"],
                edits=payload["edited_params"], study=studies[-1] if studies else None)


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("intact", [False, True], ids=["swapped", "intact"])
def test_r81_positive_control(problem, arms, tmp_path, monkeypatch, seed, intact):
    monkeypatch.setenv("BTW_THREADS", "1")
    monkeypatch.syspath_prepend(str(HARNESS))
    case = dict(problem)
    if intact:
        clean = models.editable_parameters(models.build_model(MODEL_ID))
        case["start"] = tmp_path / "intact.safetensors"
        save_file({name: value.detach().contiguous() for name, value in clean.items()}, str(case["start"]))
    parent, child, forward = arms
    base = run_arm(parent, forward, case, tmp_path / "r81", seed, intact)
    probe = run_arm(child, forward, case, tmp_path / "specialist", seed, intact)
    print(f"seed={seed} intact={intact} hidden_accuracy={base['accuracy']:.4f}->{probe['accuracy']:.4f} "
          f"recovery={base['recovery']}->{probe['recovery']} calls={base['calls']}->{probe['calls']}")
    assert probe["accuracy"] == pytest.approx(1.0)
    if intact:
        assert base["accuracy"] == probe["accuracy"] and base["edits"] == probe["edits"] == 0
        assert not probe["study"]["proposed"] and not probe["study"]["proposal_scored"]
    else:
        assert probe["recovery"] > base["recovery"] and probe["recovery"] == pytest.approx(1.0)
        assert probe["study"]["proposal_scored"] and probe["study"]["confirmed"]
        assert probe["study"]["proposal_sha256"] == probe["study"]["saved_digest"]
