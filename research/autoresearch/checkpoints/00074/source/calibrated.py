"""Closed-form candidate repairs from inputs measured at an affine network interface."""

from math import prod
import numpy as np
from scipy.linalg import solve
from scipy.optimize import linear_sum_assignment


def ridge(x, targets, penalty=1.0):
    """Fit a centered multivariate linear map with an empirical feature scale."""
    x, targets = np.asarray(x, dtype=float), np.asarray(targets, dtype=float)
    mu, avg = x.mean(0), targets.mean(0)
    design, target = x - mu, targets - avg
    norm = np.sqrt(np.mean(design**2, axis=0))
    norm = np.maximum(norm, max(np.median(norm) * 0.05, 1e-7))
    design /= norm
    reg = max(1.0, float(np.sum(design**2) / len(x))) * penalty
    if len(x) < design.shape[1]:
        gram = design @ design.T
        gram.flat[:: len(gram) + 1] += reg
        coeff = design.T @ solve(gram, target, assume_a="pos", check_finite=False)
    else:
        gram = design.T @ design
        gram.flat[:: len(gram) + 1] += reg
        coeff = solve(gram, design.T @ target, assume_a="pos", check_finite=False)
    coeff = (coeff / norm[:, None]).T
    return coeff, avg - coeff @ mu


def project_columns(base, rows, w, b, x, available):
    """Apply a whole-column correction, preserving all other weights exactly."""
    old, bias = base
    new_w, new_b = old.copy(), bias.copy()
    delta = w - old[rows]
    if available >= len(rows):
        new_b[rows] = b
        available -= np.count_nonzero(new_b != bias)
    capacity = min(delta.shape[1], available // len(rows))
    if capacity > 0:
        effect = np.mean(delta**2, axis=0) * np.mean(x**2, axis=0)
        cols = np.argsort(-effect, kind="stable")[:capacity]
        new_w[np.ix_(rows, cols)] = w[:, cols]
    return new_w, new_b


def classifier_alternatives(x, y, base, rows, available):
    x = np.asarray(x, dtype=float)
    ref, b = base[0][rows].astype(float), base[1][rows].astype(float)
    mu = x.mean(0)
    z = x @ ref.T + b
    std = z.std(0)
    scale = np.median(std[std > 1e-8]) if np.any(std > 1e-8) else 1.0
    ratios = np.clip(scale / np.maximum(std, scale * 0.1), 0.2, 5.0)

    def pack(w, bias):
        return project_columns(base, rows, w, bias, x, available)

    alternatives = [
        pack(ref, b - z.mean(0)),
        pack(ratios[:, None] * ref, -ratios * (ref @ mu)),
    ]
    desc = ref - ref.mean(0)
    desc /= np.maximum(np.linalg.norm(desc, axis=1, keepdims=True), 1e-8)
    target = desc[y]
    sx = np.maximum(x.std(0), max(np.median(x.std(0)) * 0.05, 1e-7))
    latent = (x - mu) / sx
    fixed = desc - np.mean(desc, axis=0)
    dest = (target - target.mean(0)) / np.maximum(desc.std(0), 1e-8)
    corr = (latent * dest).mean(0)
    factors = np.clip(corr / max(np.median(abs(corr)), 0.02), -4.0, 4.0)
    direct = ref * (factors / np.maximum(sx / np.median(sx), 0.05))
    alternatives.append(pack(direct, -direct @ mu))
    # A diagonal prior permits reflections while protecting weakly identified directions.
    d = x.shape[1]
    if 3 <= d <= 1536:
        cross = latent.T @ dest / len(x)
        diag = np.diag(cross)
        order = linear_sum_assignment(-abs(cross))[1]
        confidence = abs(cross[np.arange(d), order]) - abs(diag)
        use = (order != np.arange(d)) & (confidence > 2 / np.sqrt(len(x)))
        if np.any(use):
            decoded = ref.copy()
            decoded[:, use] = ref[:, order[use]] * np.sign(
                cross[np.flatnonzero(use), order[use]]
            )
            alternatives.append(pack(decoded, -decoded @ mu))
        if d <= 1024:
            strength = np.sqrt(d / len(x))
            cross.flat[:: d + 1] += strength
            u, _, v = np.linalg.svd(cross, full_matrices=False)
            mapped = (fixed @ (u @ v).T) / sx
            gain = np.std(z) / max(np.std(x[:64] @ mapped.T), 1e-6)
            mapped *= gain
            alternatives.append(pack(mapped, -mapped @ mu))
    return alternatives


def spec(ep, n):
    direct = n + ".weight"
    if direct in ep.shapes:
        return direct, None
    v = n + ".parametrizations.weight.original1"
    g = n + ".parametrizations.weight.original0"
    if v in ep.shapes and g in ep.shapes:
        return v, g
    return None, None


def observed_kernel(ep, n):
    k, g = spec(ep, n)
    raw = ep.orig(k)
    if g is None:
        return raw
    length = np.linalg.norm(raw.reshape(len(raw), -1), axis=1)
    return (
        raw
        * ep.orig(g)
        / np.maximum(length, 1e-12).reshape((-1,) + (1,) * (raw.ndim - 1))
    )


def patch_rows(inputs, spatial, indices, kernel, offset):
    """Read selected receptive fields. Values beyond observed input are zero-padding."""
    batch = indices[0]
    channels = np.arange(inputs.shape[1])[None, :]
    if len(spatial) == 1:
        pos = indices[1][:, None] + np.arange(kernel[0])[None, :] - offset[0]
        out = inputs[
            batch[:, None, None],
            channels[:, :, None],
            np.clip(pos, 0, inputs.shape[2] - 1)[:, None, :],
        ]
        return (out * ((pos >= 0) & (pos < inputs.shape[2]))[:, None, :]).reshape(
            len(batch), -1
        )
    h = indices[1][:, None] + np.arange(kernel[0])[None, :] - offset[0]
    w = indices[2][:, None] + np.arange(kernel[1])[None, :] - offset[1]
    out = inputs[
        batch[:, None, None, None],
        channels[:, :, None, None],
        np.clip(h, 0, inputs.shape[2] - 1)[:, None, :, None],
        np.clip(w, 0, inputs.shape[3] - 1)[:, None, None, :],
    ]
    valid = ((h >= 0) & (h < inputs.shape[2]))[:, :, None] & (
        (w >= 0) & (w < inputs.shape[3])
    )[:, None, :]
    return (out * valid[:, None]).reshape(len(batch), -1)


def spatial_targets(ep, ids, points, shape, channels):
    dev = ep.dev()
    batch = ids[points[0]]
    if ep.objective == "audio_reconstruction":
        a = dev["audio"]
        if a.ndim == 2:
            a = a[:, None]
        if a.ndim != 3 or a.shape[1] != channels:
            return None
        return a[batch, :, np.minimum(points[1], a.shape[-1] - 1)]
    if ep.objective == "segmentation":
        key = next(
            (
                k
                for k in ("annotations", "seg", "labels")
                if k in dev and dev[k].ndim == 3
            ),
            None,
        )
        if key is None:
            return None
        maps = dev[key]
        sizes = dev.get("annotation_hw", dev.get("label_size"))
        if sizes is None:
            sizes = np.broadcast_to(maps.shape[1:], (len(maps), 2))
        h = np.minimum(
            ((points[1] + 0.5) * sizes[batch, 0] / shape[0]).astype(int),
            sizes[batch, 0] - 1,
        )
        w = np.minimum(
            ((points[2] + 0.5) * sizes[batch, 1] / shape[1]).astype(int),
            sizes[batch, 1] - 1,
        )
        labels = maps[batch, h, w].astype(int)
        # ADE-style maps reserve zero for background, as specified by the interface.
        if key in ("annotations", "seg"):
            labels -= 1
        return labels
    if ep.objective == "depth":
        if "depth" not in dev:
            return None
        target = 1 / np.maximum(dev["depth"], 0.01)
        if target.ndim == 3:
            target = target[:, None]
    elif ep.objective == "denoising":
        target = dev.get("eps")
    else:
        target = dev.get("images")
        if target is None:
            return None
        if target.ndim == 4 and target.shape[-1] == channels:
            target = np.moveaxis(target, -1, 1)
        if target.ndim == 3:
            target = target[:, None]
        target = target[ids]
        if target.dtype == np.uint8:
            target = target.astype(np.float32) / 127.5 - 1
        batch = points[0]
    if target is None or target.ndim != 4 or target.shape[1] != channels:
        return None
    h = np.minimum(
        ((points[1] + 0.5) * target.shape[2] / shape[0]).astype(int),
        target.shape[2] - 1,
    )
    w = np.minimum(
        ((points[2] + 0.5) * target.shape[3] / shape[1]).astype(int),
        target.shape[3] - 1,
    )
    return target[batch, :, h, w]


def dense_repairs(ep, context):
    choices = []
    for n, k in ep.kinds.items():
        weight, _ = spec(ep, n)
        if (
            weight is None
            or not any(t in k for t in ("Conv1d", "Conv2d"))
            or "Transpose" in k
        ):
            continue
        sh = ep.shapes[weight]
        if len(sh) not in (3, 4) or sh[1] * prod(sh[2:]) > 1536:
            continue
        if ep.objective == "segmentation":
            if sh[0] < 3 or not any(
                s in n.lower() for s in ("classif", "predict", "logit")
            ):
                continue
        elif sh[0] not in (1, 2, 3, 4):
            continue
        choices.append(n)
    if not choices:
        return
    n = choices[-1]
    key, g = spec(ep, n)
    if key in context or prod(ep.shapes[key]) > ep.limit - sum(
        len(v[0]) for v in context.values()
    ):
        return
    ep.install(context)
    weights = observed_kernel(ep, n)
    bname = n + ".bias"
    bias = ep.orig(bname) if bname in ep.shapes else np.zeros(len(weights))
    kernel = weights.shape[2:]
    ids = np.asarray(ep.fit[: min(len(ep.fit), 8 if len(kernel) == 1 else 32)])
    groups = np.array_split(
        ids,
        max(
            1,
            (len(ids) + (1 if len(kernel) == 1 else 7))
            // (2 if len(kernel) == 1 else 8),
        ),
    )
    features = []
    targets = []
    observed = []
    high = []
    for ids in groups:
        pack = ep.read(
            ids, [n], True, False, ep.objective in ("denoising", "reconstruction")
        )
        if n + ":in" not in pack or n + ":out" not in pack:
            return
        x, out = pack[n + ":in"], pack[n + ":out"]
        if (
            x.ndim != len(kernel) + 2
            or x.shape[1] != weights.shape[1]
            or len(out) != len(ids)
        ):
            return
        shape = out.shape[2:]
        total = len(ids) * prod(shape)
        pts = np.unravel_index(
            ep.rng.choice(total, min(total, 3600), replace=False), (len(ids), *shape)
        )
        off = tuple(
            (size - 1 - (x.shape[2 + j] - shape[j])) // 2
            for j, size in enumerate(kernel)
        )
        sampled = patch_rows(x, shape, pts, kernel, off)
        expected = out[(pts[0], slice(None), *pts[1:])]
        pred = sampled[:96] @ weights.reshape(len(weights), -1).T + bias
        if not np.allclose(pred, expected[: len(pred)], atol=1e-3, rtol=1e-3):
            return
        target = spatial_targets(ep, ids, pts, shape, len(weights))
        if target is None:
            return
        features.append(sampled)
        targets.append(target)
        observed.append(expected)
        native = pack.get("outputs")
        if native is not None and native.shape == out.shape:
            high.append(native[(pts[0], slice(None), *pts[1:])])
    x = np.concatenate(features)
    y = np.concatenate(targets)
    obs = np.concatenate(observed)
    if ep.objective == "segmentation":
        valid = (y >= 0) & (y < len(weights))
        x, y, obs = x[valid], y[valid], obs[valid]
        if len(x) < 20:
            return
        freq = np.bincount(y, minlength=len(weights))
        counts = np.maximum(freq, 1)
        keep = ep.rng.random(len(y)) < np.minimum(
            1, np.sqrt(np.median(counts[counts > 1]) / counts[y])
        )
        if keep.sum() >= len(weights):
            x, y, obs = x[keep], y[keep], obs[keep]
        y = np.eye(len(weights), dtype=np.float32)[y]
    else:
        if y.shape != obs.shape:
            return
        if high:
            final = np.concatenate(high)
            slope = np.sum(
                (obs - obs.mean(0)) * (final - final.mean(0)), axis=0
            ) / np.maximum(np.sum((obs - obs.mean(0)) ** 2, axis=0), 1e-9)
            intercept = final.mean(0) - slope * obs.mean(0)
            if np.any(abs(slope) < 0.02) or not np.allclose(
                final, slope * obs + intercept, atol=2e-3, rtol=2e-3
            ):
                return
            y = (y - intercept) / slope
    w, b = ridge(x, y, 0.15)
    if ep.objective == "segmentation":
        adjusted = x @ w.T + b
        factor = np.std(obs - obs.mean(1, keepdims=True)) / max(
            np.std(adjusted - adjusted.mean(1, keepdims=True)), 1e-8
        )
        w *= factor
        b *= factor
    if ep.objective == "depth":
        pred = x @ w.T + b
        scale = obs.std() / max(pred.std(), 1e-8)
        w *= scale
        b = obs.mean(0) + (b - pred.mean(0)) * scale
    for step in (1.0, 0.5):
        new = (weights + step * (w.reshape(weights.shape) - weights)).astype(
            weights.dtype
        )
        arrays = {key: new}
        if g:
            arrays[g] = np.linalg.norm(new.reshape(len(new), -1), axis=1).reshape(
                ep.shapes[g]
            )
        if bname in ep.shapes:
            arrays[bname] = bias + step * (b - bias)
        ep.assess("spatial readout " + str(step), {**context, **ep.changes(arrays)})


def token_targets(ep, ids, x):
    d = ep.dev()
    if x.ndim != 3 or len(x) != len(ids):
        return None, None
    if ep.objective == "asr" and "decoder_input_ids" in d:
        y = d["decoder_input_ids"][ids, 1:]
        x = x[:, :-1]
        pad = np.bincount(y[:, -1]).argmax()
        valid = (y == pad).cumsum(1) - (y == pad) == 0
    elif ep.objective in ("lm", "next_token"):
        y = d["input_ids"][ids, 1:]
        x = x[:, :-1]
        valid = (
            d["attention_mask"][ids, 1:] != 0
            if "attention_mask" in d
            else np.ones_like(y, dtype=bool)
        )
    else:
        field = "target_ids" if "target_ids" in d else "labels"
        y = d[field][ids]
        if y.ndim != 2:
            return None, None
        if "mask_positions" in d and x.shape[1] != y.shape[1]:
            positions = d["mask_positions"][ids]
            x = x[np.arange(len(ids))[:, None], positions]
        valid = y >= 0
        if ep.objective in ("translation", "summarization", "ocr"):
            pads, counts = np.unique(y[:, -1], return_counts=True)
            if counts.max() >= 0.5 * len(y):
                valid &= y != pads[counts.argmax()]
    if x.shape[:2] != y.shape:
        return None, None
    return x[valid], y[valid].astype(int)


def token_repairs(ep, context):
    choices = []
    for n, k in ep.kinds.items():
        leaf = n.rsplit(".", 1)[-1]
        if k == "Linear" and leaf in (
            "lm_head",
            "decoder",
            "output_projection",
            "embed_out",
            "classifier",
            "dense_prediction",
            "output_embeddings",
            "output_layer",
            "proj_out",
        ):
            choices.append(n)
    if not choices:
        return
    from alignment import projection_candidates, residual_repair

    head = choices[-1]
    ep.install(context)
    slots = [
        n for n, k in ep.kinds.items() if ("Norm" in k or k == "Dropout") and n != head
    ][-12:]
    possible_widths = (
        [ep.shapes[head + ".weight"][1]]
        if head + ".weight" in ep.shapes
        else [
            sh[1]
            for key, sh in ep.shapes.items()
            if len(sh) == 2 and "embed" in key and sh[0] > sh[1]
        ]
    )
    branches = list(
        dict.fromkeys(
            n for wd in possible_widths[:3] for n in projection_candidates(ep, wd, head)
        )
    )[:3]
    probe = ep.read(ep.fit[:1], list(dict.fromkeys([head, *slots, *branches])), True)
    if head + ":in" not in probe or head + ":out" not in probe:
        return
    x0, z0 = probe[head + ":in"], probe[head + ":out"]
    if x0.ndim != 3 or z0.ndim != 3 or x0.shape[:2] != z0.shape[:2]:
        return
    vocab, width = z0.shape[-1], x0.shape[-1]
    candidates = [head + ".weight"] + [
        n + ".weight" for n, k in ep.kinds.items() if "Embedding" in k
    ]
    cols = np.unique(np.linspace(0, vocab - 1, min(vocab, 48), dtype=int))
    f, z = x0.reshape(-1, width)[:32], z0.reshape(-1, vocab)[:32, cols]
    wname = None
    for key in candidates:
        if ep.shapes.get(key) != (vocab, width) or prod(ep.shapes[key]) > 70_000_000:
            continue
        old = ep.orig(key)
        calc = f @ old[cols].T
        offset = (z - calc).mean(0)
        if np.allclose(z, calc + offset, atol=0.002, rtol=0.002):
            wname = key
            break
    if not wname or wname in context:
        return
    w = ep.orig(wname)
    keys = [head + ".bias"] + [
        k for k, sh in ep.shapes.items() if sh == (vocab,) and k.endswith("bias")
    ]
    bname = None
    for key in keys:
        if (
            key in ep.shapes
            and ep.shapes[key] == (vocab,)
            and np.allclose(ep.orig(key)[cols], offset, atol=0.002, rtol=0.002)
        ):
            bname = key
            break
    bias = ep.orig(bname) if bname else np.zeros(vocab, np.float32)
    if bname is None and np.max(abs(offset)) > 0.02:
        return
    tap = None
    multiplier = 1.0
    for n in reversed(slots):
        h = probe.get(n + ":out")
        if h is None or h.shape != x0.shape:
            continue
        factor = float(np.vdot(h, x0) / max(float(np.vdot(h, h)), 1e-12))
        if factor and np.allclose(h * factor, x0, rtol=1e-4, atol=2e-5):
            tap, multiplier = n, factor
            if "Norm" in ep.kinds[n]:
                break
    branch = next(
        (
            n
            for n in branches
            if n + ":in" in probe
            and n + ":out" in probe
            and probe[n + ":out"].shape == x0.shape
            and probe[n + ":in"].ndim == 3
            and probe[n + ":in"].shape[:2] == x0.shape[:2]
        ),
        None,
    )
    extra = probe[branch + ":in"].shape[-1] + width if branch else 0
    del probe, z0
    batches = []
    residual_inputs = []
    residual_outputs = []
    size = min(
        128,
        max(
            1, 7_000_000 // (x0.shape[1] * (extra + (width if tap else vocab + width)))
        ),
    )
    ids = ep.fit[: min(len(ep.fit), size * 4, 128)]
    for batch in np.array_split(ids, (len(ids) + size - 1) // size):
        values = ep.read(
            batch, [tap or head] + ([branch] if branch else []), bool(branch) or not tap
        )
        key = tap + ":out" if tap else head + ":in"
        if key not in values:
            return
        fx, fy = token_targets(ep, np.asarray(batch), values[key] * multiplier)
        if fx is not None and len(fy):
            batches.append((fx, fy))
            if branch:
                k, _ = token_targets(ep, np.asarray(batch), values[branch + ":in"])
                v, _ = token_targets(ep, np.asarray(batch), values[branch + ":out"])
                residual_inputs.append(k)
                residual_outputs.append(v)
    if not batches:
        return
    x = np.concatenate([a for a, _ in batches])
    y = np.concatenate([b for _, b in batches])
    ok = (y >= 0) & (y < (2 if vocab == 1 else vocab))
    x, y = x[ok], y[ok]
    if branch:
        bk = np.concatenate(residual_inputs)[ok]
        br = np.concatenate(residual_outputs)[ok]
    if len(y) < 24:
        return
    if len(y) > 6000:
        keep = ep.rng.choice(len(y), 6000, replace=False)
        x, y = x[keep], y[keep]
        if branch:
            bk, br = bk[keep], br[keep]
    if not np.isfinite(x).all():
        return
    if ep.margin_search and vocab > 1:
        from margin_repair import token_edits

        token_edits(ep, context, x, y, wname, bname, tap, multiplier)
    if branch and vocab > 1:
        residual_repair(ep, context, branch, bk, br, x, y, w, bias)

    def assess(name, edits):
        if edits:
            ep.assess(name, {**context, **edits})

    if vocab <= 160:
        if vocab == 1:
            new, b = ridge(x, (2 * y.astype(float) - 1)[:, None], 0.5)
            predicted = x @ new.T + b
            old = x @ w.T + bias
            k = float(old.std() / max(predicted.std(), 1e-8))
            new *= k
            b = old.mean() + (b - predicted.mean()) * k
            alternatives = [(new, b)]
        else:
            from experiment import fit_heads

            alternatives = fit_heads(x, y, vocab)
            fitted, inter = ridge(x, np.eye(vocab, dtype=np.float32)[y], 0.3)
            alternatives.append((fitted, inter))
        for i, (a, b) in enumerate(alternatives):
            arrays = {wname: a.astype(w.dtype)}
            if bname:
                arrays[bname] = b
            assess("token readout " + str(i), ep.changes(arrays))
        return
    freq = np.bincount(y, minlength=vocab)
    sample = ep.rng.choice(len(y), min(384, len(y)), replace=False)
    logits = x[sample] @ w.T + bias
    from scipy.special import softmax

    p = softmax(logits, axis=1).mean(0)
    if bname:
        # Empirical Bayes prior adjusts frequent tokens more strongly.
        prior = (freq + 32 * p + 1 / vocab) / (len(y) + 33)
        shift = np.clip(np.log(prior / np.maximum(p, 1e-12)), -6, 6)
        assess("token prior calibration", ep.changes({bname: bias + shift}))
    if tap and tap + ".weight" in ep.shapes and ep.shapes[tap + ".weight"] == (width,):
        gamma = ep.orig(tap + ".weight")
        beta = tap + ".bias"
        sx = np.maximum(x.std(0), max(np.median(x.std(0)) * 0.08, 1e-7))
        desc = w[y].astype(float)
        desc -= desc.mean(0)
        corr = (((x - x.mean(0)) / sx) * desc).mean(0) / np.maximum(desc.std(0), 1e-7)
        orient = np.clip(corr / max(np.median(abs(corr)), 0.015), -3.5, 3.5)
        for tag, factor in (
            ("reduce temperature", 0.5),
            ("sharpen temperature", 1.8),
            ("feature alignment", orient / np.maximum(sx / np.median(sx), 0.1)),
        ):
            a = {tap + ".weight": gamma * factor}
            if beta in ep.shapes:
                b = ep.orig(beta)
                a[beta] = (
                    b * factor
                    if np.isscalar(factor)
                    else (b - x.mean(0) / multiplier) * factor
                )
            assess(tag, ep.changes(a))
    available = ep.limit - sum(len(v[0]) for v in context.values())
    ids = np.argsort(-freq, kind="stable")[: min(384, available // (width + 1))]
    ids = ids[freq[ids] >= 2]
    if not len(ids):
        return
    # Fit a correction from observed hidden features to true output-class directions.
    # Relative margins retain the unmodified rows as competing alternatives.
    scores = x @ w[ids].T + bias[ids]
    targets = y[:, None] == ids[None, :]
    mean = x.mean(0)
    centered = x - mean
    centroids = (targets.T @ centered) / freq[ids, None]
    within = centered.copy()
    lookup = np.full(vocab, -1)
    lookup[ids] = np.arange(len(ids))
    present = lookup[y] >= 0
    within[present] -= centroids[lookup[y[present]]]
    cov = within.T @ within / len(x)
    shr = min(0.9, width / (width + len(x)))
    cov *= 1 - shr
    cov.flat[:: width + 1] += shr * np.trace(cov) / max(width * (1 - shr), 1) + 1e-6
    projected = solve(cov, centroids.T, assume_a="pos", check_finite=False).T
    biases = (
        -0.5 * np.sum(projected * centroids, axis=1)
        - projected @ mean
        + np.log((freq[ids] + 1) / len(y))
    )
    estimated = x @ projected.T + biases
    scale = np.clip(
        np.median(scores.std(0)) / max(float(np.median(estimated.std(0))), 1e-7),
        0.08,
        12.0,
    )
    replacement = projected * scale
    offsets = biases * scale + (np.mean(scores - estimated * scale, axis=0))
    for alpha in (0.5, 1.0):
        chosen = w[ids] + alpha * (replacement - w[ids])
        flat = (
            (ids[:, None] * width + np.arange(width)[None, :]).astype(np.int32).ravel()
        )
        vals = chosen.astype(w.dtype).ravel()
        diff = vals != w[ids].ravel()
        changes = {wname: (flat[diff], vals[diff])}
        if bname:
            b = bias.copy()
            b[ids] += alpha * (offsets - bias[ids])
            changes.update(ep.changes({bname: b}))
        assess("sparse token discriminant " + str(alpha), changes)
