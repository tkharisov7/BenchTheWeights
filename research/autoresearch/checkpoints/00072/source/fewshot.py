"""One-shot classifier fitting with validation on different, semantically related classes."""

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from calibrated import project_columns


def coarse_groups(w):
    x = w.astype(float) - w.mean(0)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    return (
        fcluster(linkage(x, method="ward"), max(4, len(w) // 20), criterion="maxclust")
        - 1
    )


def prototypes(x, y, base, rows, available, power, mix):
    w, b = base[0][rows].astype(float), base[1][rows].astype(float)
    center = x.mean(0)
    xc = x.astype(float) - center
    norm = np.maximum(xc.std(0), max(0.1 * np.median(xc.std(0)), 1e-7))
    xc /= norm
    if power:
        _, s, rt = np.linalg.svd(xc, full_matrices=False)
        spec = s * s / len(xc)
        mult = (1 + spec / max(np.mean(spec), 1e-7)) ** (-power)

        def whiten(a):
            return a + ((a @ rt.T) * (mult - 1)) @ rt
    else:

        def whiten(a):
            return a

    z = whiten(xc)
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)
    means = np.zeros_like(w)
    np.add.at(means, y, z)
    counts = np.bincount(y, minlength=len(rows))
    mask = counts > 0
    means /= np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-8)
    estimate = whiten(means) / norm
    bias = -estimate @ center
    # Derive the score scale using cross-class logits, excluding the self-match.
    samples = np.arange(min(len(x), 128))
    old = x[samples] @ w.T + b
    new = x[samples] @ estimate.T + bias
    typical = np.median(np.std(old, axis=0))
    scale = typical / max(np.median(np.std(new[:, mask], axis=0)), 1e-8)
    base_bias = -w @ center
    mixed = w.copy()
    inter = base_bias.copy()
    mixed[mask] = (1 - mix) * w[mask] + mix * estimate[mask] * scale
    inter[mask] = (1 - mix) * base_bias[mask] + mix * bias[mask] * scale
    return project_columns(base, rows, mixed, inter, x, available)


def evidence(x, y, groups, base, candidate, rows):
    def predict(head):
        return groups[(x @ head[0][rows].T + head[1][rows]).argmax(1)]

    truth = groups[y]
    original = predict(base)
    edited = predict(candidate)
    diff = (edited == truth).astype(float) - (original == truth)
    # A class-frequency-only classifier should also lose to the selected representation.
    chance = np.mean(np.bincount(truth, minlength=groups.max() + 1)[edited]) / len(
        truth
    )
    se = np.std(diff, ddof=1) / np.sqrt(len(diff))
    gain = float(np.mean(diff))
    return min(gain, float(np.mean(edited == truth) - chance)) - 2 * se, gain, float(se)


def screen(ep, context, layout, xt, y, xv, yv, base, rows, available):
    labels = ep.dev()["labels"]
    counts = np.bincount(labels, minlength=len(rows))
    occupied = counts[counts > 0]
    if len(occupied) < 32 or np.mean(occupied == 1) < 0.7:
        return
    if not hasattr(ep, "coarse"):
        ep.coarse = coarse_groups(base[0][rows])
    for power in (0.0, 0.5):
        for mix in (0.55, 1.0):
            trial = prototypes(xt, y, base, rows, available, power, mix)
            quality, gain, se = evidence(xv, yv, ep.coarse, base, trial, rows)
            if quality > max(0, getattr(ep, "shot_quality", 0)):
                ep.shot_quality = quality
                ep.shot = (
                    context,
                    layout,
                    base,
                    rows,
                    available,
                    xt.copy(),
                    y.copy(),
                    xv.copy(),
                    yv.copy(),
                    power,
                    mix,
                )
                ep.log(
                    "coarse_screen",
                    gain=gain,
                    se=se,
                    quality=quality,
                    groups=len(np.unique(ep.coarse)),
                )


def confirm(ep):
    context, layout, base, rows, available, xt, y, xv, yv, power, mix = ep.shot
    module, names = layout[:2]
    ep.install(context)
    # These unused original images are independent of every fitted prototype.
    all_x = np.concatenate([xt, xv])
    all_y = np.r_[y, yv]
    provisional = prototypes(all_x, all_y, base, rows, available, power, mix)
    blocks = []
    for batch in np.array_split(ep.check, (len(ep.check) + 383) // 384):
        data = ep.call(
            dict(
                type="read",
                model="edited" if context else "original",
                modules=[module],
                module_inputs=True,
                outputs=False,
            ),
            batch,
            reserve=0,
        )[1]
        blocks.append(data[module + ":in"])
    check = np.concatenate(blocks)
    labels = ep.dev()["labels"][ep.check]
    quality, gain, se = evidence(check, labels, ep.coarse, base, provisional, rows)
    accept = bool(quality > 0)
    ep.log(
        "coarse_confirmation",
        accepted=accept,
        gain=gain,
        se=se,
        groups=len(np.unique(ep.coarse)),
        confirmation="held-out source images, labels grouped by frozen classifier geometry",
    )
    if not accept:
        return False
    # The rule is fixed before testing. Refit it with one labeled exemplar for each available class.
    x = np.concatenate([all_x, check])
    y = np.r_[all_y, labels]
    fitted = prototypes(x, y, base, rows, available, power, mix)
    edits = ep.changes(dict(zip(names, fitted)))
    ep.install({**context, **edits})
    return True
