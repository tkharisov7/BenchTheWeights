"""Reproduce the historical R308 solver and R311 author validation failures."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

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
    targets = [f"projection_{i}" for i in range(17)]
    assert _spread(targets[:16], 16) == targets[:16]
    try:
        _spread(targets, 16)
    except TypeError as exc:
        assert str(exc) == "only integer scalar arrays can be converted to a scalar index"
        print(f"R308 {type(exc).__name__}: {exc}")
    else:
        raise AssertionError("Expected R308 list indexing failure")


def check_r311():
    data = dict.fromkeys(SCHEMA_TEXT, "synthetic fixture")
    data.update(primary_source=R311_PRIMARY_SOURCE, max_calls=49, compatible_cases=[])
    with TemporaryDirectory() as tmp:
        proposal = Path(tmp) / "proposal.json"
        proposal.write_text(json.dumps(data), encoding="utf-8")
        try:
            validate_proposal(proposal, {})
        except AuthorFailure as exc:
            assert str(exc) == "The proposal needs a primary research source URL"
            print(f"R311 {type(exc).__name__}: {exc}")
        else:
            raise AssertionError("Expected historical R311 source validation failure")
        data["primary_source"] = "https://arxiv.org/abs/0805.4471"
        proposal.write_text(json.dumps(data), encoding="utf-8")
        assert validate_proposal(proposal, {}) == data


if __name__ == "__main__":
    check_r308()
    check_r311()
