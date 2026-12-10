"""Execute real frozen R81 and the standard packaged wrappers against a small oracle."""

import argparse
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory

from home_scratch import configure_home_scratch
from types import ModuleType
from zipfile import ZipFile

import numpy as np

from author_native import package, digest
from btw42_behavior import contract, verify_parent
from btw42_shared_build import R81_SHA, RUNTIME


FEATURE = '''import numpy as np

def probe(ctx):
    assert ctx.remaining == 3 and ctx.edit_limit == 3
    fit = np.random.default_rng(1).permutation(40)
    ctx.read(dict(type="read", model="original"), (fit[20], fit[-1]))
    assert ctx.remaining == 2 and ctx.usage()["edited_params"] == 0
    {nominate}

def main(fallback):
    return fallback.shared_episode(probe)
'''


def execute(archive, trace):
    sys.path.insert(0, str(archive))
    sys.modules['wsp'] = ModuleType('wsp')
    import calibrated
    import public_api
    import round_00081_stage1_sym as stage
    import round_00081_symps_zo as search

    class Oracle:
        calls = []
        weights = {}
        info = dict(total_params=100, tensors=[dict(name="w", shape=[64])], modules=[], buffers=[],
                    dev_examples=40, objective="rtd")

        def original(self, name):
            assert name == "w"
            return np.zeros(64, dtype=np.float32)

        def usage(self):
            return dict(edited_params=sum(int(np.count_nonzero(x)) for x in self.weights.values()),
                        forward_passes_used=len(self.calls), forward_passes_max=49, max_edit_params=4)

        def save(self, name, array):
            self.weights[name] = array

        def drop(self, name):
            del self.weights[name]

        def forward(self, request):
            gain = float(self.weights.get("w", (0.0,))[0])
            self.calls.append(dict(request=request, gain=gain))
            if request["type"] == "read":
                assert gain == 0
            return dict(usage=self.usage(), paired=dict(difference_edited_minus_original=gain, standard_error=.01),
                        edited={}), {}

        def trace_path(self):
            return trace

    public_api.Rhine = Oracle
    # A single deterministic parent candidate isolates controller, accounting and confirmation behavior.
    calibrated.token_repairs = lambda ep, _: ep.assess("parent", ep.changes({"w": np.eye(1,64)[0]*.25}))
    stage._discover_structural_pairs = lambda ep: {"bn_pairs": []}
    stage.run_weight_symmetry_stage_residual = lambda *a, **k: {}
    search.symps_low_dof_refine = lambda *a, **k: False
    with ZipFile(archive) as former:
        with_hook = RUNTIME in former.namelist()
    if with_hook:
        import _btw_shared_r81_search as shared
        shared.symps_low_dof_refine = search.symps_low_dof_refine
    sys.argv = [str(archive), "--method", "moment", "--seed", "1", "--max-passes", "4"]
    runpy.run_path(str(archive), run_name="__main__")
    print(json.dumps(Oracle.calls))


def check(parent):
    assert digest(parent) == R81_SHA
    sources = dict(off="def main(fallback):\n    fallback()\n",
                   legacy='''from public_api import Rhine
def main(fallback):
    Rhine().forward(dict(type="read", model="original", examples=[1]))
    fallback()
''',
                   discard=FEATURE.format(nominate='return "discarded", None'),
                   scored=FEATURE.format(nominate='return "fixture", dict(w=np.eye(1,64)[0]*.5)'))
    with TemporaryDirectory(dir=configure_home_scratch()) as tmp:
        root = Path(tmp)
        archives = {"parent": parent}
        for i, (role, source) in enumerate(sources.items()):
            name = f"round-{300+i:05d}"
            archive = root / f"{role}.pyz"
            package(parent, archive, R81_SHA, name, source)
            modules = contract(R81_SHA, name)
            verify_parent(parent, archive, *modules)
            archives[role] = archive
        repeated = root / "again.pyz"
        package(parent, repeated, R81_SHA, "round-00300", sources["off"])
        assert repeated.read_bytes() == archives["off"].read_bytes()

        def run(role):
            trace = root / f"{role}.jsonl"
            result = subprocess.run([sys.executable, __file__, "--execute", archives[role], trace],
                                    text=True, capture_output=True)
            if role == "legacy":
                assert result.returncode and "ValueError: Start a fresh episode" in result.stderr, result.stderr
                return
            assert not result.returncode, result.stderr
            output, calls = map(json.loads, result.stdout.splitlines())
            return output, calls, [json.loads(line) for line in trace.read_text().splitlines()]

        reference, reference_calls, reference_trace = run("parent")
        assert reference == dict(accepted=True, forwards=2, edited_params=1)
        off, off_calls, off_trace = run("off")
        assert (off, off_calls, off_trace) == (reference, reference_calls, reference_trace)
        run("legacy")
        for role, gain, count in (("discard", .25, 3), ("scored", .5, 4)):
            outcome, calls, trace = run(role)
            assert outcome == dict(accepted=True, forwards=count, edited_params=1)
            assert calls[0]["request"]["type"] == "read" and calls[-1]["gain"] == gain
            assert len([row for row in trace if row["event"] == "start"]) == 1
            assert len([row for row in trace if row["event"] == "locked_confirmation"]) == 1
            observed = set(calls[0]["request"]["examples"])
            assert not observed.intersection(calls[-1]["request"]["examples"])
            study, = [row for row in trace if row["event"] == "btw42_study"]
            assert study["proposal_scored"] is study["confirmed"] is (role == "scored")
            assert len(study["saved_digest"]) == 64
            if role == "scored":
                assert calls[1]["gain"] == .5 and not observed.intersection(calls[1]["request"]["examples"])
                assert study["proposal_sha256"] == study["saved_digest"]

        wrong = root / "tampered.pyz"
        with ZipFile(archives["off"]) as src, ZipFile(wrong, "w") as out:
            for name in src.namelist():
                out.writestr(name, src.read(name) + (b"# tampered" if name == RUNTIME else b""))
        try:
            verify_parent(parent, wrong, *contract(R81_SHA, "round-00300"))
        except ValueError as exc:
            assert "runtime changed" in str(exc)
        else:
            raise AssertionError("Altered shared runtime passed packaging validation")
    print("Real frozen R81 parity, legacy guard, charged continuation, scored proposal and runtime validation passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("trace", nargs="?", type=Path)
    args = parser.parse_args()
    execute(args.parent, args.trace) if args.execute else check(args.parent)
