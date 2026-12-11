"""Check the two R393 activation-floor expressions on CPU."""

import ast
from pathlib import Path

import numpy as np

from check_frozen_patch import check_archive


MEMBER = "_btw_feature_00393.py"
DIGEST = "82e9c35abbc803cd0f6ddb618d085caf3f9c9ae07ec3adda59ee9e691ec6c211"


def expression(source, expected):
    target = ast.dump(ast.parse(expected, mode="eval").body)
    repair = next(node for node in ast.parse(source).body
                  if isinstance(node, ast.FunctionDef) and node.name == "_activation_onset_repairs")
    matches = [node for node in ast.walk(repair) if isinstance(node, ast.Call) and ast.dump(node) == target]
    assert len(matches) == 1, expected
    return compile(ast.Expression(matches[0]), MEMBER, "eval")


def check(original, fixed):
    for stats in ("om", "im"):
        left, right = f"{stats}_a", f"{stats}_b"
        operands = f"np.abs({left}), np.abs({right})"
        scope = {"np": np, left: np.array([0.0, -2.0, 1.0]), right: np.array([0.0, 1.0, -3.0])}
        faulty = expression(original, f"np.maximum({operands}, 1e-8)")
        try:
            eval(faulty, scope)
        except TypeError as exc:
            assert str(exc) == "return arrays must be of ArrayType"
        else:
            raise AssertionError("The frozen activation-floor call should fail")
        repaired = expression(fixed, f"np.maximum(np.maximum({operands}), 1e-8)")
        np.testing.assert_array_equal(eval(repaired, scope), [1e-8, 2.0, 3.0])
    print("R393 input and output activation-floor fixtures passed.")


if __name__ == "__main__":
    check_archive(MEMBER, DIGEST, Path(__file__).with_name("r393-activation-floor.patch").resolve(), check)
