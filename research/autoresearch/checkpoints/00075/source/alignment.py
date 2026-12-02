"""Shared feature coordinates, measured residual projections and internal symmetries."""

import re
from math import prod
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

from calibrated import ridge


def normalized(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-7)


def metric_readout(ep):
    if (
        not {"attention_mask1", "attention_mask2", "labels"}
        <= ep.info["dev_fields"].keys()
    ):
        return
    norms = [
        n for n, k in ep.kinds.items() if "Norm" in k and n + ".weight" in ep.shapes
    ]
    if not norms:
        return
    n = norms[-1]
    pairs = []
    scores = []
    for ids in np.array_split(ep.fit[:192], max(1, (min(len(ep.fit), 192) + 15) // 16)):
        data = ep.read(ids, [n], False, False, True)
        raw = data.get(n + ":out")
        if raw is None or raw.ndim != 3 or len(raw) != 2 * len(ids):
            return
        parts = []
        for j, part in enumerate(np.split(raw, 2)):
            mask = ep.dev()["attention_mask" + str(j + 1)][ids]
            if mask.shape != part.shape[:2]:
                return
            parts.append(
                (part * mask[..., None]).sum(1)
                / np.maximum(mask.sum(1, keepdims=True), 1)
            )
        cosine = np.sum(normalized(parts[0]) * normalized(parts[1]), axis=1)
        if not np.allclose(cosine, np.ravel(data["outputs"]), atol=1e-4, rtol=1e-4):
            return
        pairs.append(parts)
        scores.extend(ep.dev()["labels"][ids])
    a, b = (np.concatenate([p[i] for p in pairs]) for i in (0, 1))
    joined = np.r_[a, b]
    mu = joined.mean(0)
    std = np.maximum(joined.std(0), 0.1 * np.median(joined.std(0)) + 1e-7)
    t = rankdata(scores)
    t = (t - t.mean()) / max(t.std(), 1e-7)
    x = normalized((a - mu) / std) * normalized((b - mu) / std)
    coef, _ = ridge(x, t[:, None], 2.0)
    gains = np.clip(coef[0] / max(np.median(abs(coef)), 1e-7), 0, 4)
    w = n + ".weight"
    bias = n + ".bias"
    for name, factor in (
        ("center embeddings", np.ones_like(std)),
        ("whiten embeddings", np.median(std) / std),
        ("paired metric", np.sqrt(gains) * np.median(std) / std),
    ):
        changes = {w: ep.orig(w) * factor}
        if bias in ep.shapes:
            changes[bias] = (ep.orig(bias) - mu) * factor
        ep.assess(name, ep.changes(changes))


def dual_encoder(ep):
    image = next(
        (
            n
            for n, k in ep.kinds.items()
            if k == "Linear"
            and n.rsplit(".", 1)[-1] in ("visual_projection", "vision_projection")
        ),
        None,
    )
    text = next(
        (
            n
            for n, k in ep.kinds.items()
            if k == "Linear" and n.rsplit(".", 1)[-1] == "text_projection"
        ),
        None,
    )
    if not image or not text or image + ".weight" not in ep.shapes:
        return
    reps = []
    ids = ep.fit
    for batch in np.array_split(ids, max(1, (len(ids) + 31) // 32)):
        pack = ep.read(batch, [image, text], True, False, not reps)
        x, a, b = (
            pack.get(key) for key in (image + ":in", image + ":out", text + ":out")
        )
        if x is None or a is None or b is None or x.ndim != 2 or b.ndim != 2:
            return
        if not reps:
            z = pack["outputs"]
            if z.ndim != 2 or len(b) < z.shape[1]:
                return
            directions = normalized(b[: z.shape[1]])
            text_features = pack.get(text + ":in")
            if text_features is not None:
                text_features = text_features[: z.shape[1]].copy()
            before = normalized(a) @ directions.T
            if np.corrcoef(before.ravel(), z.ravel())[0, 1] < 0.999:
                return
        reps.append(x)
    x = np.concatenate(reps)
    key = image + ".weight"
    w = ep.orig(key)
    y = ep.dev()["labels"][ids]
    target = directions[y] * np.median(np.linalg.norm(x @ w.T, axis=1))
    new, inter = ridge(x, target, 0.5)
    mu = x.mean(0)

    def fold_bias(w, b):
        return w + b[:, None] * mu[None, :] / max(float(mu @ mu), 1e-8)

    for name, candidate in (
        ("center visual embedding", fold_bias(w, -w @ mu)),
        ("align image and label features", fold_bias(new, inter)),
        ("shrink image alignment", 0.5 * (w + fold_bias(new, inter))),
    ):
        ep.assess(name, ep.changes({key: candidate}))

    if ep.margin_search and text_features is not None and text + ".weight" in ep.shapes:
        original = ep.orig(text + ".weight")
        encoded = normalized(x @ w.T)
        prior = text_features @ original.T
        gain = np.median(np.linalg.norm(prior, axis=1))
        new, shift = ridge(text_features[y], encoded * gain, 0.75)
        center = text_features.mean(0)
        new += shift[:, None] * center / max(float(center @ center), 1e-8)
        for step in (0.5, 1.0):
            ep.assess(
                "align text to visual prototypes " + str(step),
                ep.changes({text + ".weight": original + step * (new - original)}),
            )


def projection_candidates(ep, width, head):
    result = []
    for n, k in ep.kinds.items():
        if n == head or k not in ("Linear", "Conv1D", "Conv1d"):
            continue
        sh = ep.shapes.get(n + ".weight", ())
        if (
            len(sh) not in (2, 3)
            or (len(sh) == 3 and sh[2] != 1)
            or prod(sh) > 8_000_000
        ):
            continue
        out = sh[1] if k == "Conv1D" else sh[0]
        if out != width:
            continue
        if re.search(
            r"(?:^|\.)(?:fc2|c_proj|down_proj|dense_4h_to_h|wo|lin2|out_proj|dense|dense_output)$",
            n,
        ):
            result.append(n)
    return list(reversed(result[-3:]))


def residual_repair(ep, context, n, keys, response, h, y, w, b):
    if n is None or len(h) < 24:
        return
    k = np.asarray(keys, dtype=float)
    r = np.asarray(response, dtype=float)
    h = np.asarray(h, dtype=float)
    kname = n + ".weight"
    raw = ep.orig(kname)
    trans = ep.kinds[n] == "Conv1D"
    matrix = raw.reshape(raw.shape[:2])
    matrix = matrix.T if trans else matrix
    if (
        k.ndim != 2
        or r.shape != h.shape
        or matrix.shape != (h.shape[1], k.shape[1])
        or kname in context
    ):
        return
    if len(h) > 1600:
        take = ep.rng.choice(len(h), 1600, replace=False)
        k, r, h, y = k[take], r[take], h[take], y[take]
    h_std = np.maximum(h.std(0), 1e-7)
    r_std = np.maximum(r.std(0), 1e-7)
    orientation = ((r - r.mean(0)) * (h - h.mean(0))).mean(0) / (h_std * r_std)
    med = np.median(abs(orientation))
    if med < 0.025:
        return
    if len(w) == 1:
        return
    # Solve the observed margin inequality along its smallest displacement in head coordinates.
    targets = []
    semantic = []
    for lo in range(0, len(h), 64):
        hi = lo + 64
        z = h[lo:hi].astype(np.float32) @ w.T + b
        true = y[lo:hi]
        ix = np.arange(len(z))
        correct = z[ix, true].copy()
        z[ix, true] = -np.inf
        rival = np.argmax(z, axis=1)
        direction = w[true] - w[rival]
        margin = np.maximum(0, z[ix, rival] - correct + 0.5)
        delta = (margin / np.maximum(np.sum(direction**2, axis=1), 1e-8))[
            :, None
        ] * direction
        targets.append(delta)
        semantic.append(normalized(w[true] - w.mean(0) if len(w) < 512 else w[true]))
    shift = np.concatenate(targets)
    semantic = np.concatenate(semantic)
    strength = np.maximum(np.median(np.linalg.norm(h - h.mean(0), axis=1)), 1e-6)
    latent = semantic * strength - (h - h.mean(0))
    slope = (
        np.clip(r_std / h_std, 0.03, 30.0)
        * np.sign(orientation)
        * np.minimum(1, abs(orientation) / max(med, 0.05))
    )
    available = ep.limit - sum(len(v[0]) for v in context.values())
    count = min(k.shape[1], available // h.shape[1], 512)
    if count < 2:
        return
    centered = k - k.mean(0)
    scale = np.maximum(k.std(0), 1e-7)
    probe = shift * slope
    effect = (centered / scale).T @ probe
    columns = np.argsort(-np.linalg.norm(effect, axis=1), kind="stable")[:count]
    for label, delta in (("margin", shift * slope), ("semantic", latent * slope)):
        update, offset = ridge(k[:, columns], delta, 0.7)
        bias = n + ".bias"
        for step in (1.0, 3.0 if label == "margin" else 0.4):
            proposed = matrix.copy()
            proposed[:, columns] += step * update
            a = {kname: (proposed.T if trans else proposed).reshape(raw.shape)}
            if bias in ep.shapes and ep.shapes[bias] == offset.shape:
                a[bias] = ep.orig(bias) + step * offset
            change = ep.changes(a)
            if sum(len(v[0]) for v in change.values()) > available:
                change.pop(bias, None)
            ep.assess(
                "residual " + label + " repair " + n + " " + str(step),
                {**context, **change},
            )


def symmetries(ep):
    """Cross-check implied Q/K correspondences on disjoint input coordinates."""
    sets = {}
    for n in ep.kinds:
        parent, _, leaf = n.rpartition(".")
        if leaf in ("q", "query", "q_proj", "q_lin"):
            sets.setdefault(parent, {})["q"] = n
        elif leaf in ("k", "key", "k_proj", "k_lin"):
            sets.setdefault(parent, {})["k"] = n
    pairs = [
        g
        for g in sets.values()
        if len(g) == 2 and all(n + ".weight" in ep.shapes for n in g.values())
    ]
    measured = []
    for index in np.unique(
        np.linspace(0, max(0, len(pairs) - 1), min(len(pairs), 18), dtype=int)
    ):
        q, k = pairs[index]["q"], pairs[index]["k"]
        sh = ep.shapes[q + ".weight"]
        if sh != ep.shapes[k + ".weight"] or len(sh) != 2 or not 32 <= sh[0] <= 1024:
            continue
        sample = np.linspace(0, sh[1] - 1, min(192, sh[1]), dtype=int)
        a, b = ep.orig(q + ".weight")[:, sample], ep.orig(k + ".weight")[:, sample]
        views = [normalized(a[:, j::2]) @ normalized(b[:, j::2]).T for j in (0, 1)]
        c = (views[0] + views[1]) / 2
        candidates = []
        for block in (32, 64, 128):
            m = sh[0] // block
            if sh[0] % block or m < 2:
                continue
            affinity = [
                np.mean(v.reshape(m, block, m, block) ** 2, axis=(1, 3)) for v in views
            ]
            orders = [linear_sum_assignment(-v)[1] for v in affinity]
            if not np.array_equal(*orders):
                continue
            order = orders[0]
            ix = np.arange(m)
            changed = order != ix
            if not changed.any():
                continue
            gains = [
                np.mean(
                    np.log(
                        (v[ix[changed], order[changed]] + 1e-8)
                        / (v.diagonal()[changed] + 1e-8)
                    )
                )
                for v in affinity
            ]
            if min(gains) > 0.12:
                src = (order[:, None] * block + np.arange(block)).ravel()
                candidates.append((min(gains), src, np.ones(sh[0])))
        order = linear_sum_assignment(-abs(c))[1]
        ix = np.arange(len(c))
        support = np.minimum(*[abs(v[ix, order]) - abs(v.diagonal()) for v in views])
        # Retain complete, independently supported cycles.
        src = ix.copy()
        signs = np.ones(len(ix))
        seen = set()
        for i in ix:
            if i in seen:
                continue
            chain = []
            j = int(i)
            while j not in seen:
                seen.add(j)
                chain.append(j)
                j = int(order[j])
            if (
                len(chain) > 1
                and np.min(support[chain]) > 0.12
                and np.min(abs(c[chain, order[chain]])) > 0.27
            ):
                src[chain] = order[chain]
                signs[chain] = np.sign(c[chain, order[chain]])
        if np.any(src != ix):
            candidates.append((float(np.mean(support[src != ix])), src, signs))
        for evidence, src, sign in candidates:
            for name, order, sgn in (
                (k, src, sign),
                (q, np.argsort(src), sign[np.argsort(src)]),
            ):
                arrays = {}
                for suff in (".weight", ".bias"):
                    key = name + suff
                    if key in ep.shapes:
                        old = ep.orig(key)
                        arrays[key] = old[order] * sgn.reshape(
                            (-1,) + (1,) * (old.ndim - 1)
                        )
                delta = ep.changes(arrays)
                if 0 < sum(len(v[0]) for v in delta.values()) <= ep.limit:
                    measured.append(
                        (evidence, "attention correspondence " + name, delta)
                    )
    measured.sort(key=lambda row: -row[0])
    out = [(n, d) for _, n, d in measured[:4]]
    positional = []
    for key, shape in ep.shapes.items():
        if not (
            "pos_embed" in key or "position_embed" in key or "embed_positions" in key
        ) or len(shape) not in (2, 3):
            continue
        if len(shape) == 3 and shape[0] != 1:
            continue
        if not 16 <= shape[-2] <= 4096 or prod(shape) > 3_000_000:
            continue
        old = ep.orig(key)
        x = old.reshape(shape[-2:])
        interp = 0.5 * (x[2:] + x[:-2])
        orig = x[1:-1]
        err = np.mean((orig - interp) ** 2, axis=1)
        baseline = max(float(np.median(err)), 1e-12)
        bad = err > max(
            12 * baseline, float(np.median(err) + 12 * np.median(abs(err - baseline)))
        )
        if not bad.any() or bad.mean() > 0.2:
            continue
        new = x.copy()
        new[np.flatnonzero(bad) + 1] = interp[bad]
        delta = ep.changes({key: new.reshape(old.shape)})
        positional.append(("positional continuity " + key, delta))
    return out + positional[:2]
