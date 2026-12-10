"""Infer reversible convolution edits using the following BN layer's stored moments."""

from itertools import permutations
import numpy as np
from scipy.linalg import solve
from scipy.optimize import linear_sum_assignment
from proposals import modules_and_pairs


def eligible(info):
    kinds = {m["name"]: m["type"] for m in info["modules"]}
    return [(a, b) for a, b in modules_and_pairs(info)[2] if kinds[a] == "Conv2d"]


def discrepancy(mu, sd, target, ref):
    return ((mu - target) / ref) ** 2 + np.log(np.maximum(sd, 1e-6) / ref) ** 2


def maps(width):
    origin = np.arange(width)
    yield "reverse", origin[::-1]
    if width in (3, 4):
        for ix in permutations(origin):
            if ix != tuple(origin):
                yield "permute", np.asarray(ix)
    for j in set((1, -1, width // 2)):
        yield "roll", np.roll(origin, j)
    for group in (2, 4, 8, 16, 32, 64):
        if group >= width or width % group:
            continue
        rows = origin.reshape(-1, group)
        yield "reverse groups", rows[::-1].ravel()
        yield "reverse within groups", rows[:, ::-1].ravel()
        yield "interleave", rows.T.ravel()


def moments(ep):
    from solve import spread

    pairs = eligible(ep.info)
    if not pairs:
        return []
    modules = sorted({n for pair in pairs for n in pair})
    halves = np.array_split(spread(ep.fit, 24), 2)
    packs = [ep.read(ids, modules, True, True, False) for ids in halves]
    layers = []
    for order, (producer, norm) in enumerate(pairs):
        if not all(
            all(
                k in pack
                for k in (producer + ":out:mean", norm + ":in:mean", norm + ":in:var")
            )
            and pack[producer + ":out:mean"].shape == pack[norm + ":in:mean"].shape
            and np.allclose(
                pack[producer + ":out:mean"],
                pack[norm + ":in:mean"],
                atol=3e-5,
                rtol=2e-4,
            )
            for pack in packs
        ):
            continue
        mean = np.array([p[norm + ":in:mean"] for p in packs], dtype=float)
        sd = np.sqrt(np.maximum([p[norm + ":in:var"] for p in packs], 0) + 1e-5)
        mu = ep.orig(norm + ".running_mean")
        ref = np.sqrt(np.maximum(ep.orig(norm + ".running_var"), 0) + 1e-5)
        if not np.isfinite(mean).all() or not np.isfinite(sd).all():
            continue
        loss = discrepancy(mean, sd, mu, ref)
        severity = float(np.quantile(np.log1p(loss.min(0)), 0.8))
        if severity > 0.015:
            layers.append((order, severity, producer, mean, sd, mu, ref))
    if not layers:
        return []
    scored = []
    for row in layers:
        scored.extend(output_permutations(ep, *row[2:]))
    # The onset of a shift can carry more information about the fault than its downstream maximum.
    prev = 0.03
    ranked = []
    for row in layers:
        ranked.append((row[1] + max(0.0, row[1] - prev), row))
        prev = 0.5 * prev + 0.5 * row[1]
    top = [r[0] for _, r in sorted(ranked, key=lambda x: -x[0])[:4]]
    orders = list(dict.fromkeys([layers[0][0], *top]))
    by_id = {r[0]: r for r in layers}
    for idx in orders[:4]:
        _, _, name, mean, sd, mu, ref = by_id[idx]
        scored.extend(input_repairs(ep, name, mean, sd, mu, ref, halves))
    # Include a multi-layer hypothesis, even if the interventions are masked individually.
    scored.sort(key=lambda row: -row[0])
    out = []
    seen = set()
    for rank, label, edits in scored:
        if label in seen:
            continue
        seen.add(label)
        out.append((label, edits))
    joined = {}
    used = []
    for label, edits in out:
        if not joined.keys().isdisjoint(edits):
            continue
        if sum(len(v[0]) for v in [*joined.values(), *edits.values()]) > ep.limit:
            continue
        joined.update(edits)
        used.append(label)
        if len(used) == 3:
            break
    if len(used) > 1:
        out.insert(0, ("joint BN moment inversions", joined))
    return out[:9]


def output_permutations(ep, name, mean, sd, mu, ref):
    key = name + ".weight"
    shape = ep.shapes[key]
    n = len(ref)
    if n != shape[0] or n < 2:
        return []
    base = discrepancy(mean, sd, mu, ref)
    orig = np.arange(n)
    trials = [("sign", orig)]
    trials.extend(maps(n))
    if n <= 640:
        scaled = (mean.mean(0)[None, :] - mu[:, None]) / ref[:, None]
        opposite = (mean.mean(0)[None, :] + mu[:, None]) / ref[:, None]
        sigma = np.log(sd.mean(0)[None, :] / ref[:, None])
        assignment = linear_sum_assignment(
            np.minimum(scaled**2, opposite**2) + sigma**2
        )[1]
        trials.append(("match", assignment))
    best = {}
    for tag, order in trials:
        neg = discrepancy(-mean[:, order], sd[:, order], mu, ref)
        pos = discrepancy(mean[:, order], sd[:, order], mu, ref)
        strength = np.where(neg.mean(0) < pos.mean(0), -1.0, 1.0)
        for sign in (strength, np.ones(n)):
            after = discrepancy(sign * mean[:, order], sd[:, order], mu, ref)
            gain = (np.log1p(base) - np.log1p(after)).min(0)
            changed = (order != orig) | (sign != 1)
            if not changed.any():
                continue
            # Preserve entire cycles. Dropping half a permutation duplicates channels.
            seen = set()
            groups = []
            for j in np.flatnonzero(changed):
                if j in seen:
                    continue
                cycle = []
                i = int(j)
                while i not in seen:
                    seen.add(i)
                    cycle.append(i)
                    i = int(order[i])
                ix = np.array(cycle)
                value = gain[ix].mean()
                if value > 0.08:
                    groups.append((value, ix))
            groups.sort(key=lambda item: -item[0])
            capacity = ep.limit // (
                int(np.prod(shape[1:])) + int(name + ".bias" in ep.shapes)
            )
            use = []
            for _, ix in groups:
                if len(ix) <= capacity - len(use):
                    use.extend(ix)
            if not use:
                continue
            use = np.asarray(use)
            score = float(np.maximum(0, gain[use]).sum() / np.sqrt(n * len(use)))
            if score <= best.get(tag, (0, None))[0]:
                continue
            best[tag] = (score, (use, order[use], sign[use]))
    out = []
    for tag, (score, (use, src, flips)) in sorted(best.items(), key=lambda t: -t[1][0])[
        :2
    ]:
        parts = {}
        for field in (".weight", ".bias"):
            k = name + field
            if k not in ep.shapes:
                continue
            old = ep.orig(k)
            new = old.copy()
            new[use] = old[src] * flips.reshape((-1,) + (1,) * (old.ndim - 1))
            parts[k] = new
        delta = ep.changes(parts)
        if delta:
            out.append((score, "BN output " + tag + " " + name, delta))
    return out


def feature_patches(x, coords, kernel, stride, pad, dilation):
    b, h, w = coords
    kh, kw = kernel
    yy = h[:, None] * stride[0] + np.arange(kh)[None, :] * dilation - pad[0]
    xx = w[:, None] * stride[1] + np.arange(kw)[None, :] * dilation - pad[1]
    block = x[
        b[:, None, None, None],
        np.arange(x.shape[1])[None, :, None, None],
        np.clip(yy, 0, x.shape[2] - 1)[:, None, :, None],
        np.clip(xx, 0, x.shape[3] - 1)[:, None, None, :],
    ]
    mask = ((yy >= 0) & (yy < x.shape[2]))[:, :, None] & (
        (xx >= 0) & (xx < x.shape[3])
    )[:, None, :]
    return (block * mask[:, None]).reshape(len(b), x.shape[1], -1)


def predict(x, kernel):
    # X is patches x groups x input channels per group x spatial kernel.
    if x.shape[1] == 1:
        return x.reshape(len(x), -1) @ kernel.reshape(kernel.shape[1], -1).T
    return np.einsum("rgik,goik->rgo", x, kernel, optimize=True).reshape(len(x), -1)


def coordinates(raw, shape, weight, bias, selected, groups):
    x, y, points = raw
    kh, kw = weight.shape[2:]
    g = len(groups)
    per_in = weight.shape[1]
    per_out = y.shape[1] // (x.shape[1] // per_in)
    subset = weight[selected].reshape(g, -1, per_in, kh * kw)
    measured = y[points[0], :, points[1], points[2]][:, selected]
    selected_inputs = (groups[:, None] * per_in + np.arange(per_in)).ravel()
    xx = x[:, selected_inputs]
    stride = tuple(max(1, round(xx.shape[2 + i] / shape[i])) for i in range(2))
    for dilation in (1, 2):
        half = [
            ((shape[i] - 1) * stride[i] + (size - 1) * dilation + 1 - xx.shape[2 + i])
            // 2
            for i, size in enumerate((kh, kw))
        ]
        for pad in dict.fromkeys(
            [
                (max(0, half[0]), max(0, half[1])),
                (max(0, half[0] + 1), max(0, half[1] + 1)),
                (0, 0),
            ]
        ):
            small = feature_patches(
                xx, tuple(a[:24] for a in points), (kh, kw), stride, pad, dilation
            )
            z = (
                predict(small.reshape(len(small), g, per_in, -1), subset)
                + bias[selected]
            )
            if np.allclose(z, measured[: len(z)], atol=6e-4, rtol=1e-3):
                all_x = feature_patches(xx, points, (kh, kw), stride, pad, dilation)
                return all_x.reshape(len(all_x), g, per_in, -1), measured
    return None


def input_repairs(ep, name, mean, sd, mu, ref, halves):
    key = name + ".weight"
    weight = ep.orig(key)
    outputs, inputs, kh, kw = weight.shape
    if inputs * kh * kw > 5500 or outputs != len(mu):
        return []
    bias = ep.orig(name + ".bias") if name + ".bias" in ep.shapes else np.zeros(outputs)
    sampled = []
    groups = None
    selected = None
    for ids in halves:
        data = ep.read(ids[:3], [name], True)
        x, y = data.get(name + ":in"), data.get(name + ":out")
        if x is None or y is None or x.ndim != 4 or y.ndim != 4 or x.shape[1] % inputs:
            return []
        g = x.shape[1] // inputs
        if outputs % g:
            return []
        if groups is None:
            groups = np.unique(np.linspace(0, g - 1, min(g, 96), dtype=int))
            width = outputs // g
            per = max(1, 96 // len(groups))
            ou = np.unique(np.linspace(0, width - 1, min(width, per), dtype=int))
            selected = (groups[:, None] * width + ou[None, :]).ravel()
        shape = y.shape[2:]
        total = len(y) * int(np.prod(shape))
        coords = np.unravel_index(
            ep.rng.choice(total, min(320, total), replace=False), (len(y), *shape)
        )
        obs = coordinates((x, y, coords), shape, weight, bias, selected, groups)
        if obs is None:
            return []
        sampled.append(obs)
    common = weight[selected].reshape(len(groups), -1, inputs, kh * kw)
    mu0, sd0 = mean[:, selected], sd[:, selected]
    target, ref = mu[selected], ref[selected]
    base = discrepancy(mu0, sd0, target, ref)
    stats = [(z.mean(0), np.maximum(z.std(0), 0.0001 * ref + 1e-7)) for _, z in sampled]

    def gains(kernel):
        empirical = [predict(x, kernel) + bias[selected] for x, _ in sampled]
        adjusted_mu = np.array(
            [mu0[j] + y.mean(0) - stats[j][0] for j, y in enumerate(empirical)]
        )
        adjusted_sd = np.array(
            [
                sd0[j] * (y.std(0) + 1e-7) / (stats[j][1] + 1e-7)
                for j, y in enumerate(empirical)
            ]
        )
        return np.min(
            np.log1p(base)
            - np.log1p(discrepancy(adjusted_mu, adjusted_sd, target, ref)),
            axis=0,
        )

    menu = []
    if kh * kw > 1:
        for a in (0, 1, 2, 3):
            for reflect in (False, True):
                if not a and not reflect:
                    continue
                rot = np.rot90(np.arange(kh * kw).reshape(kh, kw), a)
                if rot.shape != (kh, kw):
                    continue
                if reflect:
                    rot = rot[:, ::-1]
                menu.append(("spatial " + str(a) + str(reflect), None, rot.ravel()))
    if inputs >= 2:
        menu.extend((tag, order, None) for tag, order in maps(inputs))
    ranked = []
    for tag, order, spatial in menu:
        k = common[:, :, order, :] if order is not None else common[:, :, :, spatial]
        gain = gains(k)
        score = float(np.mean(gain))
        if score > 0.025:
            ranked.append((score, tag, order, spatial))
    out = []
    for score, tag, order, spatial in sorted(ranked, key=lambda row: -row[0])[:2]:
        new = (
            weight[:, order]
            if order is not None
            else weight.reshape(outputs, inputs, kh * kw)[:, :, spatial].reshape(
                weight.shape
            )
        )
        if new.size <= ep.limit:
            d = ep.changes({key: new})
        else:
            # Retain measured rows whose moment gain was positive on both draws.
            k = (
                common[:, :, order, :]
                if order is not None
                else common[:, :, :, spatial]
            )
            gain = gains(k)
            good = np.flatnonzero(gain > 0)
            chosen = selected[
                good[
                    np.argsort(-gain[good])[
                        : ep.limit // int(np.prod(weight.shape[1:]))
                    ]
                ]
            ]
            limited = weight.copy()
            limited[chosen] = new[chosen]
            d = ep.changes({key: limited})
        if d:
            out.append((score, "BN input " + tag + " " + name, d))
    if len(groups) == 1 and inputs >= 2:
        equations = []
        desired = []
        for j, (x, z) in enumerate(sampled):
            a = np.einsum("rik,oik->roi", x[:, 0], common[0], optimize=True)
            zs = stats[j][1]
            equations.append(a.mean(0) / ref[:, None])
            equations.append(
                np.einsum("ro,roi->oi", z - z.mean(0), a, optimize=True)
                / (len(z) * zs[:, None] ** 2)
            )
            desired.extend(((target - mu0[j]) / ref, np.log(ref / sd0[j])))
        a = np.vstack(equations).astype(float)
        b = np.concatenate(desired)
        gram = a @ a.T
        gram.flat[:: len(gram) + 1] += max(
            float(np.trace(gram) / len(gram)) * 0.04, 1e-5
        )
        delta = a.T @ solve(gram, b, assume_a="pos", check_finite=False)
        cap = min(inputs, ep.limit // (outputs * kh * kw))
        keep = np.argsort(-abs(delta) * np.linalg.norm(a, axis=0))[:cap]
        for tag, factors in (
            ("secant", np.clip(1 + delta, -5, 5)),
            ("discrete sign", np.where(delta < -0.8, -1.0, 1.0)),
        ):
            scales = np.ones(inputs)
            scales[keep] = factors[keep]
            gain = gains(common * scales[None, None, :, None])
            score = float(np.mean(gain))
            if score > 0.015:
                d = ep.changes({key: weight * scales[None, :, None, None]})
                if d:
                    out.append((score, "BN input " + tag + " " + name, d))
    return out
