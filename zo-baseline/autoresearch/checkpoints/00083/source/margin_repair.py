"""Fit a sparse change of feature coordinates to observed, paired class margins."""

import numpy as np
from scipy.linalg import solve
from scipy.special import logsumexp


def calibrated_maps(x, y, w, bias):
    n, width = x.shape
    classes = len(w)
    if n < 24 or classes < 2 or width < 2 or width > 3072:
        return []
    # Split by source row before constructing competing-label pairs.
    local = np.random.default_rng(29027)
    take = local.permutation(n)[: min(n, 1100)]
    x = x[take].astype(np.float32)
    y = y[take]
    cut = max(16, int(0.8 * len(x)))
    x, val = x[:cut], x[cut:]
    y, labels = y[:cut], y[cut:]
    rivals = []
    targets = []
    for lo in range(0, len(x), 48):
        a = x[lo : lo + 48]
        truth = y[lo : lo + 48]
        z = a @ w.T + bias
        ids = np.arange(len(z))
        correct = z[ids, truth].copy()
        tau = max(
            0.05,
            float(np.median(np.std(z[:, :: max(1, classes // 128)], axis=1))) * 0.5,
        )
        z[ids, truth] = -np.inf
        k = min(8, classes - 1)
        top = np.argpartition(-z, k - 1, axis=1)[:, :k]
        top = np.take_along_axis(
            top, np.argsort(-np.take_along_axis(z, top, axis=1), axis=1), axis=1
        )
        pos = np.unique(np.array([0, min(2, k - 1), k - 1]))
        choices = top[:, pos]
        random = local.integers(0, classes - 1, len(z))
        random += random >= truth
        choices = np.column_stack((choices, random))
        diff = correct[:, None] - np.take_along_axis(z, choices, axis=1)
        # Retain satisfied inequalities as zero displacement constraints.
        targets.append(np.maximum(tau - diff, 0))
        rivals.append(choices)
    rivals = np.concatenate(rivals)
    response = np.concatenate(targets).ravel().astype(float)
    response = np.minimum(response, np.quantile(response, 0.98))
    if np.max(response) < 1e-6:
        return []
    owner = np.repeat(np.arange(len(x)), rivals.shape[1])
    diff = (w[y[owner]] - w[rivals.ravel()]).astype(np.float32)
    mu = x.mean(0)
    sx = np.maximum(x.std(0), max(np.median(x.std(0)) * 0.1, 1e-6))
    inputs = (x[owner] - mu) / sx
    diag = inputs * diff

    def strength(z):
        half = len(response) // 2
        c1 = (z[:half].T @ response[:half]) / np.maximum(
            np.linalg.norm(z[:half], axis=0), 1e-8
        )
        c2 = (z[half:].T @ response[half:]) / np.maximum(
            np.linalg.norm(z[half:], axis=0), 1e-8
        )
        return np.where(c1 * c2 > 0, np.minimum(abs(c1), abs(c2)), 0)

    count = min(width, max(16, min(192, int(3 * np.sqrt(len(x))))))
    di = np.argsort(-strength(diag), kind="stable")[:count]
    bi = np.argsort(-strength(diff), kind="stable")[:count]
    fi = np.empty(0, int)
    fo = np.empty(0, int)
    if width <= 1536:
        half = len(response) // 2
        parts = []
        for s in (slice(0, half), slice(half, None)):
            l = inputs[s]
            r = diff[s]
            r = r / np.maximum(np.sqrt(np.mean(r * r, axis=0)), 1e-7)
            c = l.T @ (r * response[s, None].astype(np.float32)) / len(r)
            parts.append(c)
        evidence = np.where(
            parts[0] * parts[1] > 0, np.minimum(abs(parts[0]), abs(parts[1])), 0
        )
        np.fill_diagonal(evidence, 0)
        n_pair = min(count, width * (width - 1))
        top = np.argpartition(-evidence.ravel(), n_pair - 1)[:n_pair]
        fi, fo = np.unravel_index(top, evidence.shape)
    result = []
    for interaction in (False, True):
        if interaction and not len(fi):
            continue
        x1, x2 = (fi, fo) if interaction else (np.empty(0, int), np.empty(0, int))
        design = np.column_stack(
            [diag[:, di], diff[:, bi], inputs[:, x1] * diff[:, x2]]
        ).astype(float)
        scales = np.sqrt(np.mean(design**2, 0))
        scales = np.maximum(scales, max(np.median(scales) * 0.03, 1e-8))
        design /= scales
        g = design.T @ design
        g.flat[:: len(g) + 1] += len(g)
        beta = (
            solve(g, design.T @ response, assume_a="pos", check_finite=False) / scales
        )
        slopes = np.zeros(width, dtype=np.float32)
        off = np.zeros_like(slopes)
        slopes[di] = beta[: len(di)] / sx[di]
        off[bi] = beta[len(di) : len(di) + len(bi)]
        a = (beta[len(di) + len(bi) :] / sx[x1]).astype(np.float32)
        off -= mu * slopes
        np.add.at(off, x2, -mu[x1] * a)
        displacement = val * slopes + off
        if len(a):
            np.add.at(displacement, (slice(None), x2), val[:, x1] * a)
        # All line-search values reuse the same measured input to one affine layer.
        original = val @ w.T + bias
        projected = displacement @ w.T

        def score(step):
            z = original + step * projected
            return float(np.mean(z[np.arange(len(z)), labels] - logsumexp(z, axis=1)))

        step = max((0.0, 0.25, 0.6, 1.0, 1.75), key=score)
        if step:
            result.append((slopes * step, off * step, x1, x2, a * step))
    return result


def changed_columns(w, transform):
    slopes, off, source, dest, amount = transform
    cols = np.union1d(np.flatnonzero(slopes), source)
    delta = w[:, cols] * slopes[cols]
    for s, d, a in zip(source, dest, amount):
        delta[:, np.searchsorted(cols, s)] += a * w[:, d]
    return cols, delta, w @ off


def classifier_heads(x, y, base, rows, available):
    w, b = base[0][rows], base[1][rows]
    result = []
    for m in calibrated_maps(x, y, w, b):
        cols, delta, off = changed_columns(w, m)
        a, bb = base[0].copy(), base[1].copy()
        bb[rows] += off
        room = max(0, available - np.count_nonzero(bb != base[1]))
        order = np.argsort(
            -np.mean(delta**2, 0) * np.mean(x[:, cols] ** 2, 0), kind="stable"
        )[: room // len(rows)]
        a[np.ix_(rows, cols[order])] += delta[:, order]
        result.append((a, bb))
    return result


def token_edits(ep, context, x, y, wname, bname, tap, multiplier):
    w = ep.orig(wname)
    bias = ep.orig(bname) if bname else np.zeros(len(w), np.float32)
    available = ep.limit - sum(len(v[0]) for v in context.values())
    for m in calibrated_maps(x, y, w, bias):
        slope, off, source, _, _ = m
        if not len(source) and tap and ep.shapes.get(tap + ".weight") == slope.shape:
            a = {tap + ".weight": ep.orig(tap + ".weight") * (1 + slope)}
            if tap + ".bias" in ep.shapes:
                a[tap + ".bias"] = (
                    ep.orig(tap + ".bias") * (1 + slope) + off / multiplier
                )
            elif bname:
                a[bname] = bias + w @ off
            ep.assess("paired-margin normalization", {**context, **ep.changes(a)})
        cols, delta, beta = changed_columns(w, m)
        d = {}
        if bname:
            d.update(ep.changes({bname: bias + beta}))
        else:
            center = x.mean(0)
            std = np.maximum(x.std(0), 1e-7)
            const = int(np.argmax(abs(center) / std))
            if abs(center[const]) > std[const] * 0.5:
                if const not in cols:
                    cols = np.r_[cols, const]
                    delta = np.column_stack((delta, np.zeros(len(w), np.float32)))
                delta[:, np.flatnonzero(cols == const)[0]] += beta / center[const]
        room = available - sum(len(v[0]) for v in d.values())
        take = np.argsort(
            -np.mean(delta**2, 0) * np.mean(x[:, cols] ** 2, 0), kind="stable"
        )[: max(0, room // len(w))]
        c = cols[take]
        if not len(c):
            continue
        observed = w[:, c]
        values = (observed + delta[:, take]).astype(w.dtype)
        if not np.isfinite(values).all() or np.max(np.abs(values)) > 1e4:
            continue
        indices = (
            np.arange(len(w), dtype=np.int32)[:, None] * w.shape[1] + c.astype(np.int32)
        ).ravel()
        mask = (values != observed).ravel()
        if mask.any():
            d[wname] = (indices[mask], values.ravel()[mask])
        ep.assess("paired-margin output columns", {**context, **d})
