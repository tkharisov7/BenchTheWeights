"""A forward-only, budgeted portfolio of classifier and internal weight repairs."""
import argparse
from itertools import combinations
import json

import numpy as np
from scipy.special import logsumexp

from experiment import budgeted_heads, head_layout
from patches import Candidate, Patches, Rows, combine
from proposals import embedding_anchor, head_proposals, peer_norms, terminal_proposals
from public_api import Rhine
from solve import BudgetStop, spread
from structural import residual_bypass_candidates, structural_candidates


def scale_outliers(info, store):
    """Detect anomalous scales along either axis without assuming the damaged layer."""
    shapes = {t["name"]: t["shape"] for t in info["tensors"]}
    names = []
    for module in info["modules"]:
        name = module["name"] + ".weight"
        shape = shapes.get(name, ())
        if len(shape) >= 2 and 4 <= shape[0] and np.prod(shape) <= 2_000_000:
            names.append(name)
    positions = np.unique(np.linspace(0, len(names) - 1, min(40, len(names)), dtype=int))
    candidates = []
    for index in positions:
        name = names[index]
        weight = store.original(name)
        for axis in (0, 1):
            ordered = np.moveaxis(weight, axis, 0)
            if len(ordered) < 8:
                continue
            norms = np.sqrt(np.mean(np.square(ordered, dtype=np.float64), axis=tuple(range(1, ordered.ndim))))
            positive = norms > 0
            if positive.sum() < len(norms) // 2:
                continue
            logs = np.log(np.maximum(norms, 1e-25))
            center = np.median(logs[positive])
            mad = np.median(np.abs(logs[positive] - center))
            offset = np.abs(logs - center)
            indices = np.flatnonzero(positive & (offset > max(np.log(1.8), 4.5 * 1.4826 * mad)))
            if not len(indices):
                continue
            capacity = store.limit // ordered[0].size
            indices = indices[np.argsort(-offset[indices], kind="stable")[:capacity]]
            if not len(indices):
                continue
            indices.sort()
            gains = np.exp(np.clip(center - logs[indices], -np.log(32), np.log(32)))
            rows = tuple(map(int, indices))
            parts = (Rows(name, rows, rows, tuple(map(float, gains)), axis),)
            evidence = np.mean(offset[indices]) / max(.12, 1.4826 * mad)
            candidates.append(Candidate(f"axis {axis} scale correction {name}", parts, float(evidence)))
    return sorted(candidates, key=lambda item: -item.priority)


def transferred_head(x, y, base, rows, available):
    """Predict alignment to every received class direction, including unseen labels."""
    w, b = base
    old = w[rows].astype(float)
    directions = old - old.mean(0)
    lengths = np.linalg.norm(directions, axis=1, keepdims=True)
    if len(x) < 3 or np.min(lengths) == 0 or available < len(rows):
        return None
    directions /= lengths
    x = np.asarray(x, dtype=float)
    mean = x.mean(0)
    centered = x - mean
    target = directions[y] @ directions.T
    u, s, vt = np.linalg.svd(centered, full_matrices=False)
    if s[0] < 1e-12:
        return None
    penalty = np.sum(s ** 2) / len(x)
    coeff = ((vt.T * (s / (s ** 2 + penalty))) @ (u.T @ (target - target.mean(0)))).T
    bias = target.mean(0) - coeff @ mean
    old_logits = x @ old.T + b[rows]
    new_logits = x @ coeff.T + bias
    std = np.std(new_logits - new_logits.mean(1, keepdims=True))
    if std <= 1e-10:
        return None
    scale = np.std(old_logits - old_logits.mean(1, keepdims=True)) / std
    delta = scale * (coeff - coeff.mean(0)) - directions * lengths
    shift = scale * (bias - bias.mean()) - (b[rows] - b[rows].mean())
    # Select whole columns so that classes absent from the fit can still compete.
    count = min(w.shape[1], max(0, available // len(rows) - 1))
    columns = np.argsort(-(np.mean(delta ** 2, axis=0) * np.mean(centered ** 2, axis=0)), kind="stable")[:count]
    weights, biases = w.copy(), b.copy()
    weights[np.ix_(rows, columns)] += delta[:, columns].astype(w.dtype)
    biases[rows] += shift.astype(b.dtype)
    return np.clip(weights, -10_000, 10_000), np.clip(biases, -10_000, 10_000)


def head_choices(xs, ys, base, anchors, rows, rng):
    """Compare mixtures on the recorded input to a verified final affine layer."""
    heads = [base, *anchors]
    z = [xs @ w[rows].T + b[rows] for w, b in heads]
    ids = np.arange(len(ys))
    original_ok = z[0].argmax(1) == ys
    best = (0., -np.inf)
    chosen = None
    eye = np.eye(len(z))

    def assess(coords):
        nonlocal best, chosen
        logits = sum(c * scores for c, scores in zip(coords, z) if c)
        nll = np.mean(logsumexp(logits, axis=1) - logits[ids, ys])
        delta = (logits.argmax(1) == ys).astype(float) - original_ok
        value = (float(np.mean(delta)), -float(nll))
        if value > best:
            best, chosen = value, coords.copy()
        return nll

    for direction in eye[1:]:
        for step in (.25, .5, 1.):
            assess((1 - step) * eye[0] + step * direction)
    if len(anchors) >= 3:
        # The original projected POEM candidate searches this same three-anchor simplex.
        def mix(point):
            a, b = point
            return (1 - a) * ((1 - b) * eye[1] + b * eye[2]) + a * eye[3]
        vertices = (np.array([0., 0.]), np.array([0., 1.]), np.array([1., 0.]))
        initial = min(vertices, key=lambda p: assess(mix(p)))
        point, total = initial.copy(), 0.
        for step in range(1, 17):
            radius = max(.5, np.linalg.norm(point - initial))
            direction = rng.normal(size=2)
            probe = radius * np.sqrt(2 / (step + 1)) * direction / np.linalg.norm(direction)
            lo, hi = np.clip(point - probe, 0., 1.), np.clip(point + probe, 0., 1.)
            diff = hi - lo
            grad = 2 * (assess(mix(hi)) - assess(mix(lo))) * diff / max(float(diff @ diff), 1e-12)
            total += float(grad @ grad)
            if total:
                point = np.clip(point - radius / np.sqrt(total) * grad, 0., 1.)
    if chosen is None or np.array_equal(chosen, eye[0]):
        return None
    # Express mixtures as deltas so untouched coordinates remain bit-identical.
    return tuple(np.clip(origin + sum(c * (h[i] - origin) for c, h in zip(chosen[1:], heads[1:]) if c),
                         -10_000, 10_000).astype(origin.dtype) for i, origin in enumerate(base))


def run(api, seed, max_passes):
    info, before = api.info, api.usage()
    if before["edited_params"] or before["forward_passes_used"]:
        raise ValueError("Start a fresh episode")
    cap = min(49, max_passes, before["forward_passes_max"])
    store = Patches(api, min(before["max_edit_params"], int(.03 * info["total_params"])))
    trace = api.trace_path()

    def log(event, **data):
        with trace.open("a") as f:
            f.write(json.dumps(dict(event=event, **data), allow_nan=False) + "\n")

    layout = None
    if info["objective"] == "classification":
        try:
            layout = head_layout(info)
        except ValueError:
            pass
    head_names = set(layout[1]) if layout else set()
    saved = set()
    rng = np.random.default_rng(seed)
    n = info["dev_examples"]
    train, screen, confirm = np.split(rng.permutation(n), [int(.4 * n), int(.65 * n)])
    train, screen, confirm = (spread(a, 1024) for a in (train, screen, confirm))
    if layout is None:
        # Raw outputs can include full-resolution images or waveforms.
        train, screen, confirm = spread(train, 128), spread(screen, 128), spread(confirm, 192)
    nominee = None
    best = (0., -np.inf)
    accepted = False

    def forward(request, ids, reserve=1):
        status = api.usage()
        if status["forward_passes_used"] >= cap - reserve or status.get("time_remaining_sec", 1000) < 12:
            raise BudgetStop()
        summary, arrays = api.forward(dict(request, examples=list(map(int, ids))))
        log("forward", number=summary["usage"]["forward_passes_used"], kind=request["type"], n=len(ids))
        return summary, arrays

    def read(ids, modules, inputs, reduce, outputs):
        request = dict(type="read", model="edited" if store.active else "original", modules=modules,
                       module_inputs=inputs, outputs=outputs)
        if reduce:
            request["reduce"] = "channel_stats"
        return forward(request, ids)[1]

    def install(parts, head=None):
        for name in tuple(saved):
            api.drop(name)
            saved.remove(name)
        store.install(parts)
        if head is None:
            return
        for name, value in zip(layout[1], head):
            if np.any(value != store.original(name)):
                api.save(name, value)
                saved.add(name)

    def assess(label, parts, head=None):
        nonlocal nominee, best
        install(parts, head)
        summary, _ = forward(dict(type="evaluate", model="both"), screen)
        pair = summary["paired"]
        gain = pair["difference_edited_minus_original"]
        value = (gain, -summary["edited"].get("nll", pair["standard_error"]))
        if gain > 0 and value > best:
            nominee, best = (label, parts, head), value
        return value

    log("start", mode="joint", objective=info["objective"], seed=seed, cap=cap)
    try:
        if min(len(train), len(screen), len(confirm)) < 2 or cap < 4:
            raise BudgetStop()
        try:
            snapshots = np.array_split(spread(train, 384), 2)
            structural = structural_candidates(info, read, snapshots, store.original)
            bypass = residual_bypass_candidates(info)
            internal = scale_outliers(info, store)
            peers = peer_norms(info, store.original) + embedding_anchor(info, store.original)
            dev = None
            if layout is None and info["objective"] in ("lm", "reconstruction", "denoising"):
                dev = api.development()
                peers.extend(terminal_proposals(info, dev, snapshots, read, store.original, score_search=True))
            pool = [*structural[:8], *bypass[:8], *peers[:5], *internal[:10]]
            if layout is None:
                pool += internal[10:18]
            ranked, seen = [], set()
            # Keep the original backbone in contention even if a preliminary edit has a low score.
            for c in pool:
                if c.parts in seen or not store.fits(c.parts):
                    continue
                seen.add(c.parts)
                value = assess(c.label, c.parts)
                ranked.append((value, c))
                if layout and api.usage()["forward_passes_used"] >= cap // 2:
                    break
            ranked.sort(key=lambda it: it[0], reverse=True)
            winners = [c for (gain, _), c in ranked if gain > 0]
            for a, b in list(combinations(winners[:4], 2))[:4]:
                parts = combine([a, b])
                if parts and parts not in seen and store.fits(parts):
                    seen.add(parts)
                    label = a.label + " + " + b.label
                    value = assess(label, parts)
                    ranked.append((value, Candidate(label, parts, 0)))
            if layout:
                module, names, rows, row_size = layout
                base = tuple(store.original(name) for name in names)
                if dev is None:
                    dev = api.development()
                labels = np.asarray(dev["labels"])
                contexts = {(): "received backbone"}
                ranked.sort(key=lambda it: it[0], reverse=True)
                for c in [*structural[:2], *(c for _, c in ranked)]:
                    if len(contexts) == 6:
                        break
                    if store.fits(c.parts) and not any(p.name in head_names for p in c.parts):
                        contexts.setdefault(c.parts, c.label)
                ids = np.r_[train, screen]
                for parts, label in contexts.items():
                    install(parts)
                    available = store.limit - sum(store.count(p) for p in parts)
                    if available < row_size:
                        continue
                    xs, outputs = [], []
                    for batch in np.array_split(ids, (len(ids) + 511) // 512):
                        data = read(batch, [module], True, False, True)
                        xs.append(data[module + ":in"])
                        outputs.append(data["outputs"])
                    x, logits = np.concatenate(xs), np.concatenate(outputs)
                    if x.ndim != 2 or logits.shape != (len(x), len(rows)):
                        continue
                    calc = x @ base[0][rows].T + base[1][rows]
                    if not np.allclose(calc, logits, rtol=1e-4, atol=2e-4):
                        continue
                    xt, xv = x[:len(train)], x[len(train):]
                    y, yv = labels[train], labels[screen]
                    anchors = budgeted_heads(api, xt, y, names, rows, available // row_size)
                    transfer = transferred_head(xt, y, base, rows, available)
                    if transfer is not None:
                        anchors.append(transfer)
                    # Partial heads can touch different supports. Restrict to feasible mixtures.
                    head = head_choices(xv, yv, base, anchors, rows, rng)
                    def fits_head(h):
                        return sum(np.count_nonzero(a != b) for a, b in zip(h, base)) <= available
                    if head is None or not fits_head(head):
                        head = head_choices(xv, yv, base, anchors[:3], rows, rng)
                    if head is not None and fits_head(head):
                        assess(label + " + readout", parts, head)
                    if not parts and np.array_equal(rows, np.arange(len(base[1]))):
                        halves = np.array_split(np.arange(len(xt)), 2)
                        direct = head_proposals([calc[h] - base[1] for h in halves],
                                                [y[h] for h in halves], names[0], names[1])
                        for c in direct[:3]:
                            if store.fits(c.parts):
                                assess(c.label, c.parts)
        except BudgetStop:
            pass
        if nominee is not None:
            name, parts, head = nominee
            log("nomination", proposal=name, screening_gain=best[0])
            install(parts, head)
            result, _ = forward(dict(type="evaluate", model="both"), confirm, reserve=0)
            pair = result["paired"]
            accepted = bool(pair["difference_edited_minus_original"] > 2 * pair["standard_error"])
            log("locked_confirmation", accepted=accepted, **pair)
    except BudgetStop:
        pass
    finally:
        if not accepted:
            install(())
    final = api.usage()
    result = dict(forwards=final["forward_passes_used"], edited_params=final["edited_params"], accepted=accepted)
    log("finish", **result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--max-passes", type=int, default=49)
    p.add_argument("--method", choices=["joint"], default="joint")
    a = p.parse_args()
    print(json.dumps(run(Rhine(), a.seed, a.max_passes)))

