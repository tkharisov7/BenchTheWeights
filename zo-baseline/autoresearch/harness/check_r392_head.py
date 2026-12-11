"""Check the R392 terminal-head shape and reconstruction guards on CPU."""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from check_frozen_patch import check_archive


MEMBER = "_btw_feature_00392.py"
DIGEST = "12efa3595e29ebf407d5dbceb0163796ace9ad56420a28fc4beb3b2aaa004262"


def check(_original, fixed):
    tree = ast.parse(fixed)
    definitions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {
        "_verified_terminal_head", "_safe_orig"
    }]
    scope = {"np": np, "Any": object}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), MEMBER, "exec"), scope)
    verify_head = scope["_verified_terminal_head"]

    rng = np.random.default_rng(392)
    vectors = rng.normal(size=(32, 8))
    other_vectors = rng.normal(size=(16, 8))
    model = rng.normal(size=(10, 8))
    bias = rng.normal(size=10)
    logits = vectors @ model.T + bias
    other_logits = other_vectors @ model.T + bias
    with_bias = {"head_mod": "head", "shapes": {"head.bias": (10,)}}
    without_bias = {"head_mod": "head", "shapes": {}}
    context = SimpleNamespace(original={"head.weight": model, "head.bias": bias}.__getitem__)
    data_a, data_b = {"head:in": vectors}, {"head:in": other_vectors}

    assert verify_head(with_bias, context, data_a, data_b, logits, other_logits) is not None
    assert verify_head(without_bias, context, data_a, data_b, vectors @ model.T, other_vectors @ model.T) is not None
    assert verify_head(with_bias, context, data_a, data_b, logits, other_logits + 1.0) is None
    assert verify_head(with_bias, context, data_a, {"head:in": other_vectors[:, :-1]}, logits, other_logits) is None
    assert verify_head(with_bias, context, data_a, data_b, logits * np.nan, other_logits) is None
    assert verify_head(with_bias, context, data_a, {"head:in": other_vectors * np.inf}, logits, other_logits) is None
    for predicted_width, observed_width in ((1000, 10), (1000, 2), (768, 28), (1, 2)):
        wrong = SimpleNamespace(original={"head.weight": np.zeros((predicted_width, 8))}.__getitem__)
        assert verify_head(without_bias, wrong, data_a, data_b,
                           np.zeros((32, observed_width)), np.zeros((16, observed_width))) is None
    for malformed_bias in (np.zeros(1), np.zeros((1, 10)), np.full(10, np.inf)):
        bad = SimpleNamespace(original={"head.weight": model, "head.bias": malformed_bias}.__getitem__)
        assert verify_head(with_bias, bad, data_a, data_b, logits, other_logits) is None
    print("R392 exact head provenance fixtures passed.")


if __name__ == "__main__":
    check_archive(MEMBER, DIGEST, Path(__file__).with_name("r392-verified-head.patch").resolve(), check)
