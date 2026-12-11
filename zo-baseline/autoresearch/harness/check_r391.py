"""Replay the R391 shape regressions from a supplied frozen solver archive."""

from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np

from check_frozen_patch import check_archive


MEMBER = "_btw_feature_00391.py"
ARCHIVE_SHA256 = "9702288f0ff61b26e7f9f20501265bed2b122b8dd9c7e092f1b535a244e94e15"
PATCH = Path(__file__).resolve().with_name("r391-bias-shapes.patch")


def load_fixture(source, name):
    tree = ast.parse(source)
    names = {
        "_StaticFlag", "_ModStats", "_peer_neighbor_scalar", "_robust_med_mad", "_static_scan",
        "_replicated_dc_outliers", "_replicated_var_outliers", "_localize_consumer_edges",
        "_EdgeFinding", "_ProposalSpec", "_edits_size", "_fallback_patch_digest", "_synthesize_proposals",
    }
    constants = {"EPS", "STATIC_2D_MAX_ELEMS", "STATIC_2D_MAX_TENSORS", "MAX_SCREEN_CANDIDATES"}
    tree.body = [
        stmt for stmt in tree.body
        if (isinstance(stmt, (ast.ClassDef, ast.FunctionDef)) and stmt.name in names)
        or (isinstance(stmt, ast.Assign) and stmt.targets[0].id in constants)
    ]
    module = ModuleType(name)
    sys.modules[name] = module
    module.__dict__.update(Any=Any, dataclass=dataclass, field=field, np=np, math=math, hashlib=hashlib)
    exec(compile(tree, name, "exec", dont_inherit=False), module.__dict__)
    module._patch_digest = module._fallback_patch_digest
    return module


def probe(scan, category, widths, weights, biases):
    shape = (8,) if category == "norm" else (8, 4, 3)
    values = {}
    peers = []
    for index, (width, scale, offset) in enumerate(zip(widths, weights, biases, strict=True)):
        weight = f"w{index}"
        bias = f"b{index}" if width else None
        values[weight] = np.full(shape, scale)
        if bias:
            values[bias] = np.full(width, offset)
        peers.append(SimpleNamespace(name=str(index), weight_name=weight, bias_name=bias, category=category))
    flags = scan([], {("test", shape): peers}, values.__getitem__, 10)
    return [(flag.node_name, flag.kind, flag.score, flag.channels, None if flag.ref_values is None
             else flag.ref_values.tolist()) for node_flags in flags.values() for flag in node_flags]


def localize(module, widths):
    observed = {}
    peers = []
    for index, width in enumerate(widths):
        name = f"layer{index}"
        peers.append(SimpleNamespace(name=name, out_ch=8))
        observed[name] = module._ModStats(name=name, out_mu_a=np.zeros(width), out_var_a=np.ones(width),
                                          out_mu_b=np.zeros(width), out_var_b=np.ones(width))
    return module._localize_consumer_edges([], {}, {("test", (8, 4, 3)): peers}, observed, {}, {}.__getitem__)


def edits(module, node_name):
    bias = np.zeros(128)
    bias[7] = 2.0

    def changes(arrays):
        found = np.flatnonzero(arrays["b"] != bias)
        return {"b": (found, arrays["b"][found])}

    episode = SimpleNamespace(limit=4, orig={"b": bias}.__getitem__, changes=changes)
    prod = SimpleNamespace(name="producer", bias_name="b")
    cons = SimpleNamespace(name="consumer", category="unsupported")
    flag = module._StaticFlag(node_name, "bias_spike", 10.0, channels=[7], target_attr="bias")
    anomaly = module._EdgeFinding(10.0, "consumer_affine_edge", prod, cons, None, "direct",
                                  channels=[1839], static_flag=flag)
    return module._synthesize_proposals([anomaly], episode, {}, [])


def check(original, fixed):
    original_module = load_fixture(original, "r391_original")
    fixed_module = load_fixture(fixed, "r391_fixed")
    before = original_module._static_scan
    after = fixed_module._static_scan
    for layer, bias_kind in (("conv_transpose", "peer_affine_bias"), ("norm", "peer_norm_bias")):
        homogeneous = (layer, [8, 8, 8], [1, 1, 1], [2, 0, 0])
        expected = probe(before, *homogeneous)
        assert any(flag[:2] == ("0", bias_kind) for flag in expected), expected
        assert probe(after, *homogeneous) == expected

        mixed = (layer, [8, 8, 8, 16, 16], [1, 1, 1, 1, 4], [2, 0, 0, 30, 0])
        try:
            probe(before, *mixed)
        except ValueError as error:
            assert str(error) == "all input arrays must have the same shape", error
        else:
            raise AssertionError("Expected the frozen R391 detector to crash")
        recovered = probe(after, *mixed)
        assert [flag for flag in recovered if flag[1] == bias_kind] == expected, recovered
        assert any(flag[0] == "4" and flag[1].endswith(("affine_scale", "norm_weight")) for flag in recovered)
        missing = (layer, [0, 8, 8], [1, 1, 1], [0, 0, 0])
        assert probe(before, *missing) == probe(after, *missing)
        print(f"{layer}: mixed widths reproduce the original error, and the fix retains same-width bias and full-group weight scans")

    homogeneous = localize(original_module, [8, 8, 8])
    assert homogeneous == ([], "no_localized_discovery_witness")
    assert localize(fixed_module, [8, 8, 8]) == homogeneous
    try:
        localize(original_module, [8, 8, 8, 16, 16])
    except ValueError as error:
        assert str(error) == "all input arrays must have the same shape", error
    else:
        raise AssertionError("Expected the original cross-peer activation scan to crash")
    assert localize(fixed_module, [8, 8, 8, 16, 16]) == homogeneous
    print("activation statistics: filters by observed channel width even when declared widths match")

    try:
        edits(original_module, "producer")
    except IndexError as error:
        assert "index 1839 is out of bounds" in str(error), error
    else:
        raise AssertionError("Expected the original proposal to index the bias with the activation channel")
    proposals = edits(fixed_module, "producer")
    assert len(proposals) == 1
    assert proposals[0].edits["b"][0].tolist() == [7]
    assert edits(fixed_module, "other-layer") == []
    print("proposal synthesis: uses indices from the verified producer bias and ignores a flag on a different module")


if __name__ == "__main__":
    check_archive(MEMBER, ARCHIVE_SHA256, PATCH, check)
