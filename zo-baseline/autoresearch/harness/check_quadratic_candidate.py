"""CPU regression for the actual packaged Stage 2, including the frozen fallback."""

import importlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from home_scratch import configure_home_scratch
from types import SimpleNamespace

import numpy as np

from btw42_behavior import contract, verify_parent
from btw42_shared_build import R81_SHA
from quadratic_candidate import GUARDED_NAME, NAME, build


class Episode:
    cap, limit = 49, 20
    screen = (0, 1, 2)
    api = SimpleNamespace(usage=lambda: {"time_remaining_sec": 300})

    def __init__(self, passes):
        self.passes = passes
        self.calls, self.events = [], []
        self.leader, self.best, self.best_se = {}, (0.,), 0.

    def install(self, edits):
        self.edits = edits

    def call(self, request, ids, *, reserve):
        assert request == {"type": "evaluate", "model": "both"} and ids == self.screen
        assert self.passes + reserve < self.cap
        self.passes += 1
        x = np.zeros(3)
        for name, (_, values) in self.edits.items():
            x[int(name)] = float(values[0]) - 1.0
        self.calls.append(tuple(x))
        # Maximum at x[1:3] = (0.30, -0.43), with large cross-coordinate coupling.
        plane = x[[1, 2]]
        optimum = np.array([0.30, -0.43])
        curvature = np.array([[2.0, 1.3], [1.3, 3.0]])
        gain = plane @ curvature @ optimum - 0.5 * plane @ curvature @ plane
        return {"paired": {"difference_edited_minus_original": gain, "standard_error": 0.0001}}, {}

    def log(self, event, **details):
        self.events.append((event, details))


def exercise(feature, r81):
    orig = {str(i): np.ones(1, dtype=np.float32) for i in range(3)}
    blocks = [r81.IndexBlock(str(i), (1,), np.array([0]), str(i), "internal", hint, priority)
              for i, (hint, priority) in enumerate([(0.5, 1), (0.0, 5), (0.2, 5)])]
    adapter = r81.NWSElasticAdapter(blocks, orig, limit=20)
    opts = dict(seed=1, confirm_reserve=1, f_init=0.0, se_init=0.0)
    original = r81._low_dof_eb_nws_search
    assert feature.ranked_axes(adapter, False) == [2, 1]
    ep = Episode(36)
    result = feature.main(lambda: r81._low_dof_eb_nws_search(ep, adapter, **opts))
    assert r81._low_dof_eb_nws_search is original
    np.testing.assert_allclose(result["x"], [0., 0.30, -0.43], atol=2e-6)
    event, details = ep.events[-1]
    assert (event, details["branch"], details["pilot_calls"], details["line_calls"]) == (
        "quadratic_stage2", "quadratic", 7, 5)
    assert ep.passes == 48 and all(x[0] == 0. for x in ep.calls)
    # Same adapter with a populated R81 screen cache. Repeated points cost zero calls.
    cache = {r81.edits_digest({}): (0.0, 0.0)}
    cached = Episode(36)
    repeated = feature.main(lambda: r81._low_dof_eb_nws_search(
        cached, adapter, **opts, shared_se_cache=cache))
    assert r81.edits_digest(result["edits"]) == r81.edits_digest(repeated["edits"])
    assert cached.passes == 47 and cached.events[-1][1]["cache_hits"] == 1
    # A flat objective must leave an existing composed repair exactly as it arrived.
    class FlatEpisode(Episode):
        def call(self, request, ids, *, reserve):
            summary, data = super().call(request, ids, reserve=reserve)
            summary["paired"]["difference_edited_minus_original"] = 0.25
            return summary, data

    base_edits = {"0": (np.array([0], dtype=np.int32), np.array([1.4], dtype=np.float32))}
    composed = r81.NWSElasticAdapter(blocks[1:2], orig, 20, base_ctx=base_edits)
    assert feature.ranked_axes(composed, False) == [0, composed.core_idx]
    assert feature.ranked_axes(composed, True) == [0]
    flat = FlatEpisode(36)
    flat.leader, flat.best = base_edits, (0.25,)
    composed_opts = {**opts, "f_init": 0.25}
    unchanged = feature.main(lambda: r81._low_dof_eb_nws_search(flat, composed, **composed_opts))
    assert r81.edits_digest(unchanged["edits"]) == r81.edits_digest(base_edits)
    assert flat.events[-1][1]["line_calls"] == 0 and flat.passes == 42
    for fallback_adapter, start in [(adapter, 37), (r81.NWSElasticAdapter(blocks[:1], orig, 20), 36)]:
        control, treatment = Episode(start), Episode(start)
        expected = original(control, fallback_adapter, **opts)
        actual = feature.main(lambda: r81._low_dof_eb_nws_search(treatment, fallback_adapter, **opts))
        assert treatment.events[0][1]["branch"] == "fallback"
        assert treatment.calls == control.calls and treatment.events[1:] == control.events
        assert r81.edits_digest(actual["edits"]) == r81.edits_digest(expected["edits"])
        assert actual["gain"] == expected["gain"] and actual["stats"] == expected["stats"]


def guard_regression(v1, v2):
    class TwelveScores(Episode):
        def call(self, request, ids, *, reserve):
            result, data = super().call(request, ids, reserve=reserve)
            index = len(self.calls) - 1
            if index < 7:
                result["paired"]["difference_edited_minus_original"] *= 0.01
            else:
                # The middle edit additionally passes at n=1 but fails at the actual n=12.
                gain, se = [(0.14, 0.06), (0.19965, 0.12), (0.198, 0.08),
                            (0.18717, 0.00010), (0.175, 0.00010)][index - 7]
                result["paired"] = {"difference_edited_minus_original": gain, "standard_error": se}
            return result, data

    r81 = v2.r81
    orig = {str(i): np.ones(1, dtype=np.float32) for i in (1, 2)}
    blocks = [r81.IndexBlock(k, (1,), np.array([0]), k, "internal") for k in orig]
    adapter = r81.NWSElasticAdapter(blocks, orig, 20)
    traces = []
    for feature in (v1, v2):
        ep = TwelveScores(36)
        result = feature.main(lambda: r81._low_dof_eb_nws_search(
            ep, adapter, seed=1, confirm_reserve=1, f_init=0., se_init=0.))
        traces.append((ep, result))
    (old, raw), (new, selected) = traces
    assert old.calls == new.calls and old.passes == new.passes == 48
    assert (raw["gain"], raw["se"]) == (0.19965, 0.12)
    assert (selected["gain"], selected["se"]) == (0.18717, 0.00010)
    expected_edits = adapter.to_edits(np.array(new.calls[10][1:]))
    assert r81.edits_digest(selected["edits"]) == r81.edits_digest(expected_edits)
    fields = dict(has_parent=False, is_composed=False)
    assert r81.screening_guard_accepts(0.198, 0.08, 0., 0., n_queries=1, **fields)
    assert not r81.screening_guard_accepts(0.198, 0.08, 0., 0., n_queries=12, **fields)
    assert not r81.screening_guard_accepts(raw["gain"], raw["se"], 0., 0., n_queries=12, **fields)
    assert r81.screening_guard_accepts(selected["gain"], selected["se"], 0., 0., n_queries=12, **fields)
    event = next(data for name, data in new.events if name == "quadratic_stage2_selection")
    assert (event["n_queries"], event["raw_tag"], event["chosen_tag"]) == (12, "quad_line_1", "quad_line_3")
    # Standalone Stage 2 can run while ep still holds a weak first-stage leader.
    weak = TwelveScores(36)
    weak.leader = {"1": (np.array([0]), np.array([1.05], dtype=np.float32))}
    weak.best, weak.best_se = (0.185,), 0.13
    abstained = v2.main(lambda: r81._low_dof_eb_nws_search(
        weak, adapter, seed=1, confirm_reserve=1, f_init=0., se_init=0.))
    assert weak.calls == new.calls and not abstained["edits"]
    assert next(e for n, e in weak.events if n == "quadratic_stage2_selection")["chosen_tag"] is None


def main():
    parent = Path(__file__).resolve().parents[1] / "checkpoints/00081/solver.pyz"
    with TemporaryDirectory(dir=configure_home_scratch()) as work:
        other = Path(work) / "second.pyz"
        features = []
        for version, name in ((1, NAME), (2, GUARDED_NAME)):
            archive = Path(work) / f"candidate-v{version}.pyz"
            digest = build(parent, archive, version=version)
            assert digest == build(parent, other, version=version)
            if version == 1:
                assert digest == "8dc4c8dd04dd1201379d5dd22e37a75c20cacba94f86c8ad300cacede9e57e7f"
            modules = contract(R81_SHA, name)
            verify_parent(parent, archive, *modules)
            sys.path.insert(0, str(archive))
            try:
                feature = importlib.import_module(modules[1])
                exercise(feature, feature.r81)
                features.append(feature)
            finally:
                sys.path.remove(str(archive))
        guard_regression(*features)
    print("quadratic v1/v2 builds, curvature, calls, cache, fallback, and 12-score guard regression passed")


if __name__ == "__main__":
    main()
