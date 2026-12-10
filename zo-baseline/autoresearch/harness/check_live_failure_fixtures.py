"""Reproduce the historical R308 and R378 solver failures and the R311 author validation failure."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from home_scratch import configure_home_scratch

import numpy as np

from author_native import AuthorFailure, SCHEMA_TEXT, validate_proposal

R311_PRIMARY_SOURCE = (
    "https://arxiv.org/abs/0805.4471 — Candès and Recht, Exact Matrix Completion via Convex Optimization. "
    "The proposal borrows the low-rank completion premise and uses a closed-form block reconstruction, "
    "not the paper's convex solver or its recovery guarantee."
)


def _spread(a, n):
    return a if len(a) <= n else a[np.linspace(0, len(a) - 1, n, dtype=int)]


def check_r308():
    from inspect import getsource
    from zipfile import ZipFile

    from author_native import digest, package
    from feature_preflight import FeaturePreflightError, check_feature

    targets = [f"projection_{i}" for i in range(17)]
    assert _spread(targets[:16], 16) == targets[:16]
    try:
        _spread(targets, 16)
    except TypeError as exc:
        assert str(exc) == "only integer scalar arrays can be converted to a scalar index"
        print(f"R308 {type(exc).__name__}: {exc}")
    else:
        raise AssertionError("Expected R308 list indexing failure")

    helper = "import numpy as np\n" + getsource(_spread)
    caller = ('\ndef main(fallback):\n'
              '    targets = [f"projection_{i}" for i in range(17)]\n'
              '    def probe():\n'
              '        return _spread(targets, 16)\n'
              '    return probe()\n')
    with TemporaryDirectory(dir=configure_home_scratch()) as tmp:
        parent, child = Path(tmp) / "parent.pyz", Path(tmp) / "candidate.pyz"
        with ZipFile(parent, "w") as z:
            z.writestr("__main__.py", "pass\n")
        def freeze(source):
            package(parent, child, digest(parent), "round-00308", source)

        split = helper.replace("return a if len(a) <= n else", "if len(a) <= n:\n        return a\n    return")
        for draft in (helper, split):
            try:
                freeze(draft + caller)
            except FeaturePreflightError as exc:
                assert "scalar integer indices" in str(exc)
                corrected = exc.corrected_source
            else:
                raise AssertionError("R308-compatible feature reached archive creation")
            assert not child.exists()
            assert corrected.endswith(caller)
            freeze(corrected)
            child.unlink()
            # Only the published synthetic helper and caller run in this test.
            namespace = {}
            exec(corrected, namespace)
            gather = namespace["_spread"]
            for count in (0, 16, 17, 40):
                names = [f"projection_{i}" for i in range(count)]
                indices = range(count) if count <= 16 else np.linspace(0, count - 1, 16, dtype=int)
                assert gather(names, 16) == [names[i] for i in indices]
                array = np.arange(count, dtype=np.int32)
                got = gather(array, 16)
                assert isinstance(got, np.ndarray) and got.dtype == array.dtype
                np.testing.assert_array_equal(got, array[list(indices)])
                if count <= 16:
                    assert gather(names, 16) is names and got is array
        small = caller.replace('[f"projection_{i}" for i in range(17)]', '["q", "k"]')
        check_feature(helper + small)
        shadowed = caller.replace("    def probe():", "    _spread = lambda a, n: a[:n]\n    def probe():")
        check_feature(helper + shadowed)
        freeze(helper + caller.replace("_spread(targets, 16)", "_spread(np.asarray(targets), 16)"))
        assert child.exists()
        child.unlink()
        fixed = helper.replace("a[np.linspace(0, len(a) - 1, n, dtype=int)]",
                               "[a[i] for i in np.linspace(0, len(a) - 1, n, dtype=int)]")
        freeze(fixed + caller)
        assert child.exists()
    print("R308 list gathering corrected for both return styles. NumPy behavior, short lists and local helpers preserved.")


def check_r311():
    data = dict.fromkeys(SCHEMA_TEXT, "synthetic fixture")
    data.update(primary_source=R311_PRIMARY_SOURCE, max_calls=49, compatible_cases=[])
    with TemporaryDirectory(dir=configure_home_scratch()) as tmp:
        proposal = Path(tmp) / "proposal.json"
        proposal.write_text(json.dumps(data), encoding="utf-8")
        validated = validate_proposal(proposal, {})
        assert validated.pop("primary_source_note") == R311_PRIMARY_SOURCE.split(" — ", 1)[1]
        data["primary_source"] = "https://arxiv.org/abs/0805.4471"
        assert validated == data
        proposal.write_text(json.dumps(data), encoding="utf-8")
        assert validate_proposal(proposal, {}) == validated
        for host in ("arxiv.org:bad", "arxiv.org:", "arxiv.org:99999", "user@arxiv.org"):
            data["primary_source"] = R311_PRIMARY_SOURCE.replace("arxiv.org", host, 1)
            proposal.write_text(json.dumps(data), encoding="utf-8")
            try:
                validate_proposal(proposal, {})
            except AuthorFailure:
                pass
            else:
                raise AssertionError(f"Accepted malformed source authority {host}")
        print("R311 extracts the same URL as the bare citation, retains its explanatory note and rejects malformed URLs.")



def check_r378():
    from inspect import getsource

    from feature_preflight import FeaturePreflightError, check_feature

    # R378's per-row and sign detectors pass whole peer records through these comprehensions.
    source = """def probe(groups, stats):
    for fam in groups.values():
        width = stats[fam[0]["name"]]["c_in"]
        peers = range(1, len(fam))
        return [stats[fam[j]]["std_in"] for j in peers
                if stats[fam[j]]["finite"] and stats[fam[j]]["c_in"] == width]
"""
    rows = {"first": {"c_in": 8}, "peer": {"finite": True, "c_in": 8, "std_in": 1.25}}
    groups = {0: [{"name": "first"}, {"name": "peer"}]}
    def probe(draft, families=groups, table=rows):
        namespace = {}
        exec(draft, namespace)
        return namespace["probe"](families, table)

    try:
        probe(source)
    except TypeError as exc:
        assert str(exc) == "unhashable type: 'dict'"
    else:
        raise AssertionError("Expected R378 peer record lookup to fail")
    try:
        check_feature(source)
    except FeaturePreflightError as exc:
        assert "peer record" in str(exc)
        corrected = exc.corrected_source
    else:
        raise AssertionError("Preflight passed an R378-style peer lookup")
    check_feature(corrected)
    assert probe(corrected) == [1.25]
    check_feature(source.replace('stats[fam[j]]', 'stats[fam[j]["name"]]'))
    check_feature(source.replace('stats[fam[0]["name"]]', 'stats["first"]'))
    # A scalar peer key and custom mapping can legitimately support the original operation.
    mixed = {0: [{"name": "first"}, "peer"]}
    assert probe(source, mixed) == probe(corrected, mixed) == [1.25]
    class RecordTable(dict):
        def __getitem__(self, key):
            return super().__getitem__(key["alias"] if type(key) is dict else key)
    custom = {0: [{"name": "first"}, {"name": "unused", "alias": "peer"}]}
    assert probe(source, custom, RecordTable(rows)) == probe(corrected, custom, RecordTable(rows)) == [1.25]
    # Python normalizes the fullwidth b in this existing helper name to ASCII b.
    combined = ("import numpy as np\n" + getsource(_spread) +
                "def _ｂtw_peer_key(table, record): return 'first'\n" + source +
                "\nsampled = _spread([1, 2, 3], 2)\n")
    try:
        check_feature(combined)
    except FeaturePreflightError as exc:
        assert "peer record" in str(exc) and "scalar integer indices" in str(exc)
        check_feature(exc.corrected_source)
        namespace = {}
        exec(exc.corrected_source, namespace)
        assert namespace["probe"](groups, rows) == [1.25] and namespace["sampled"] == [1, 3]
    else:
        raise AssertionError("Preflight passed the combined R308 and R378 fixture")
    print("R378 peer lookups use module names and preserve working scalar and custom-table lookups.")


if __name__ == "__main__":
    check_r308()
    check_r311()
    check_r378()
