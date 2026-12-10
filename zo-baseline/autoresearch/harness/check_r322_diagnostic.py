"""Regression against the natural and derived R322 probes, without an evaluator."""

from pathlib import Path
from tempfile import TemporaryDirectory

from home_scratch import configure_home_scratch
from zipfile import ZipFile

import numpy as np

from r322_diagnostic import ORIGINAL, R81_SHA, build, n


class Probe:
    fit_ids = list(range(16))
    screen_ids = list(range(16, 32))
    edit_limit = 4
    remaining = 3
    weight = np.ones((8, 8), dtype=np.float32)
    weight[0, :2] = [12, -12]

    def __init__(self):
        self.calls = []

    def info(self):
        return dict(total_params=100, tensors=[dict(name="layer.weight", shape=[8, 8])],
                    modules=[dict(name="layer", type="Linear")])

    def original(self, _):
        return self.weight.copy()

    def read(self, request, ids):
        self.calls.append((request, tuple(ids)))
        a = np.zeros((len(ids), 8), dtype=np.float32)
        a[:, 0] = np.arange(len(ids)) - 4
        a[:, 1] = .25 * a[:, 0]
        return {}, {"layer:in": a, "layer:out": a @ self.weight.T}


def feature(archive, name):
    scope = {}
    with ZipFile(archive) as package:
        exec(compile(package.read(name), name, "exec"), scope)
    return scope["probe"]


def check():
    parent, historical = (n.archive_path(x) for x in (R81_SHA, ORIGINAL))
    with TemporaryDirectory(dir=configure_home_scratch()) as temp:
        candidate, rebuild = (Path(temp) / f"{name}.pyz" for name in ("candidate", "rebuild"))
        build(parent, historical, candidate)
        build(parent, historical, rebuild)
        assert candidate.read_bytes() == rebuild.read_bytes()
        natural, forced = Probe(), Probe()
        assert feature(historical, "_btw_feature_00322.py")(natural) == ("no_common_direction_cancellation", None)
        reason, replacement = feature(candidate, "_btw_feature_90322.py")(forced)
        assert reason == "r322_forced_static_direction"
        assert list(replacement) == ["layer.weight"]
        patch = replacement["layer.weight"]
        assert np.count_nonzero(patch != forced.weight) == 2
        assert tuple(patch[0, :2]) == (6, -6) and tuple(forced.weight[0, :2]) == (12, -12)
        assert natural.calls == forced.calls and len(forced.calls) == 1
    assert n.sha(historical) == ORIGINAL
    print("Frozen R322 rejected its natural gate. The diagnostic nominated exactly two entries after the same one read.")


if __name__ == "__main__":
    check()
