"""Propose local repairs from repeated BN moments on development examples."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from patches import Candidate, Rows
from proposals import cycles, modules_and_pairs, proposed


def multipliers(name, scale):
    ids = tuple(map(int, np.flatnonzero(abs(scale - 1) > 1e-6)))
    return Rows(name, ids, ids, tuple(map(float, scale[list(ids)]))) if ids else None


def bn_alignment(norm, expected_mean, expected_std, mean, std, originals, mask):
    """Express a moments correction using editable affine weights and biases."""
    gamma_name, beta_name = norm + ".weight", norm + ".bias"
    gamma = np.asarray(originals(gamma_name), dtype=float)
    beta = np.asarray(originals(beta_name), dtype=float)
    ratio = np.clip(expected_std / std, 0.25, 4.0)
    offset = gamma * ratio * (expected_mean - mean) / expected_std
    mask = mask & (abs(gamma * ratio) <= 10_000) & (abs(beta + offset) <= 10_000)
    gamma_scale = np.where(mask, ratio, 1.0)
    beta_scale = 1 + np.divide(offset, beta, out=np.zeros_like(beta), where=mask & (abs(beta) > 1e-7))
    return tuple(part for part in (multipliers(gamma_name, gamma_scale), multipliers(beta_name, beta_scale)) if part)


def assignment_candidates(weight, bias, mean, std, target_mean, target_std, error):
    # ponytail: match a small suspect set per layer, then let charged evaluations compare the hypotheses.
    suspect = np.sort(np.argsort(error)[-min(len(error), 64):])
    ref_mean = target_mean[suspect, None]
    ref_std = target_std[suspect, None]

    def costs(m, s):
        actual = m[suspect][None, :]
        variance = np.log(s[suspect][None, :] / ref_std) ** 2
        same = ((actual - ref_mean) / ref_std) ** 2 + variance
        flipped = ((-actual - ref_mean) / ref_std) ** 2 + variance
        return np.minimum(same, flipped), np.where(same <= flipped, 1, -1)

    estimates = [costs(m, s) for m, s in zip(mean, std)]
    cost = (estimates[0][0] + estimates[1][0]) / 2
    order = linear_sum_assignment(cost)[1]
    signs = estimates[0][1][np.arange(len(order)), order]
    parts = []
    for cycle in cycles(order, signs):
        if any(np.any(flip[cycle, order[cycle]] != signs[cycle]) for _, flip in estimates):
            continue
        raw = error[suspect[cycle]]
        gain = raw - np.maximum(*[matrix[cycle, order[cycle]] for matrix, _ in estimates])
        if raw.mean() < 0.15 or gain.mean() < 0.65 * raw.mean():
            continue
        parts.append((float(gain.mean()), cycle))
    if not parts:
        return []
    parts.sort(key=lambda item: item[0], reverse=True)
    result = []
    for group in ([parts[0]], parts[:4]):
        pos = np.sort(np.concatenate([cycle for _, cycle in group]))
        candidate = proposed("replicated BN cycle " + weight, weight, suspect[pos], suspect[order[pos]],
                             signs[pos], 6 + min(4, np.log1p(group[0][0])), False, bias)
        if candidate and candidate not in result:
            result.append(candidate)
    return result


def structural_candidates(info, read, snapshots, originals):
    """Populate a candidate menu with at most two charged development reads."""
    _, shapes, pairs = modules_and_pairs(info)
    if not pairs:
        return []
    names = sorted({module for pair in pairs for module in pair})
    observed = [read(ids, names, True, True, False) for ids in snapshots]
    calibrated, structure = [], []
    for producer, norm in pairs:
        pre, out = norm + ":in", producer + ":out"
        if not all(pre + ":mean" in a and out + ":mean" in a
                   and a[pre + ":mean"].shape == a[out + ":mean"].shape
                   and all(np.allclose(a[pre + key], a[out + key], atol=1e-6, rtol=2e-4)
                           for key in (":mean", ":var")) for a in observed):
            continue
        ref_mean = np.asarray(originals(norm + ".running_mean"), dtype=float)
        ref_std = np.sqrt(np.asarray(originals(norm + ".running_var"), dtype=float) + 1e-5)
        mean = np.stack([a[pre + ":mean"] for a in observed]).astype(float)
        std = np.sqrt(np.stack([a[pre + ":var"] for a in observed]).astype(float) + 1e-5)
        if not (np.isfinite(mean).all() and np.isfinite(std).all() and np.isfinite(ref_std).all()):
            continue
        errors = ((mean - ref_mean) / ref_std) ** 2 + np.log(std / ref_std) ** 2
        replicated = errors.min(axis=0)
        if norm + ".weight" in shapes and norm + ".bias" in shapes:
            mask = replicated > 0.05
            pooled_mean = mean.mean(axis=0)
            pooled_std = np.sqrt(np.mean(std ** 2 + (mean - pooled_mean) ** 2, axis=0))
            edits = bn_alignment(norm, ref_mean, ref_std, pooled_mean, pooled_std, originals, mask)
            if edits:
                severity = float(np.quantile(replicated, .8))
                calibrated.append((severity, Candidate("BN moment alignment " + norm, edits, 7 + min(3, np.log1p(severity)))))
        weight = producer + ".weight"
        if shapes[weight][0] == len(ref_mean):
            bias = producer + ".bias" if producer + ".bias" in shapes else None
            structure.extend(assignment_candidates(weight, bias, mean, std, ref_mean, ref_std, replicated))

    if not calibrated:
        return sorted(structure, key=lambda item: -item.priority)[:8]
    most_affected = sorted(calibrated, key=lambda item: -item[0])
    all_parts = tuple(part for _, candidate in calibrated for part in candidate.parts)
    prefix = tuple(part for _, candidate in calibrated[:4] for part in candidate.parts)
    proposals = [Candidate("BN alignment across layers", all_parts, 11.0),
                 Candidate("BN alignment in early layers", prefix, 10.0)]
    proposals.extend(item for _, item in most_affected[:3])
    proposals.extend(sorted(structure, key=lambda item: -item.priority)[:5])
    return proposals


def residual_bypass_candidates(info):
    """Ablate one residual branch while retaining its shortcut."""
    modules, shapes, _ = modules_and_pairs(info)
    types = dict(modules)
    result = []
    for block, kind in modules:
        if kind not in ("BasicBlock", "Bottleneck"):
            continue
        terminal = block + (".bn2" if kind == "BasicBlock" else ".bn3")
        if not types.get(terminal, "").startswith("BatchNorm"):
            continue
        affine = [terminal + suffix for suffix in (".weight", ".bias") if terminal + suffix in shapes]
        parts = tuple(multipliers(name, np.zeros(shapes[name])) for name in affine)
        if parts:
            result.append(Candidate("bypass residual branch " + block, parts, 8.0))
    return result
