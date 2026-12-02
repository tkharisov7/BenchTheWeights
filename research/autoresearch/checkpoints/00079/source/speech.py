"""Use the public CTC alphabet and monotone alignment of development transcripts."""

import re
import numpy as np
from scipy.special import log_softmax
from calibrated import ridge


def align(scores, tokens, blank):
    ids = np.full(2 * len(tokens) + 1, blank, int)
    ids[1::2] = tokens
    before = np.full(len(ids), -np.inf)
    before[0] = 0.0
    trace = np.zeros((len(scores), len(ids)), np.int8)
    skip = np.r_[False, False, (ids[2:] != blank) & (ids[2:] != ids[:-2])]
    for i, frame in enumerate(scores):
        options = np.stack(
            [before, np.r_[-np.inf, before[:-1]], np.r_[[-np.inf] * 2, before[:-2]]]
        )
        options[2, ~skip] = -np.inf
        best = options.argmax(0)
        before = options[best, np.arange(len(ids))] + frame[ids]
        trace[i] = best
    state = len(ids) - 2 + int(before[-1] >= before[-2])
    if not np.isfinite(before[state]):
        return None
    labels = np.empty(len(scores), int)
    for i in reversed(range(len(scores))):
        labels[i] = ids[state]
        state -= int(trace[i, state])
    return labels


def ctc(ep):
    description = ep.info["target"]
    m = re.search(r"tokens\s+(.+?)\s*\(ids\s+0", description)
    if not m:
        return
    alphabet = m[1].split()
    chars = {k: i for i, k in enumerate(alphabet) if len(k) == 1}
    if "|" in chars:
        chars[" "] = chars["|"]
    blank = next((i for i, k in enumerate(alphabet) if k in ("<blank>", "<pad>")), None)
    head = next(
        (
            n
            for n, k in reversed(ep.kinds.items())
            if k == "Linear" and ep.shapes.get(n + ".bias") == (len(alphabet),)
        ),
        None,
    )
    if blank is None or head is None or head + ".weight" not in ep.shapes:
        return
    data = ep.dev()
    inputs = []
    outputs = []
    labels = []
    ids = ep.fit[: min(48, len(ep.fit))]
    for batch in np.array_split(ids, max(1, (len(ids) + 7) // 8)):
        pack = ep.read(batch, [head], True)
        x, z = pack[head + ":in"], pack[head + ":out"]
        for k, i in enumerate(batch):
            raw = str(data["text"][i]).upper()
            if not raw or any(c not in chars for c in raw):
                continue
            keep = np.isfinite(z[k]).all(1)
            score = z[k][keep]
            codes = [chars[c] for c in raw]
            if len(score) < len(codes) or not len(codes):
                continue
            # Temper overconfident blank predictions during forced alignment.
            logits = log_softmax(score, axis=1)
            logits[:, blank] -= np.median(
                score[:, blank] - np.max(np.delete(score, blank, axis=1), axis=1)
            )
            target = align(logits, codes, blank)
            if target is not None:
                inputs.append(x[k][keep])
                outputs.append(score)
                labels.append(target)
    if not labels:
        return
    x, z, y = np.concatenate(inputs), np.concatenate(outputs), np.concatenate(labels)
    key, bname = head + ".weight", head + ".bias"
    w, b = ep.orig(key), ep.orig(bname)
    gap = z[:, blank] - np.max(np.delete(z, blank, axis=1), axis=1)
    for q in (0.3, 0.55):
        adjust = b.copy()
        adjust[blank] -= np.quantile(gap, q)
        ep.assess("CTC blank calibration " + str(q), ep.changes({bname: adjust}))
    if len(y) > 7000:
        idx = ep.rng.choice(len(y), 7000, replace=False)
        x, y, z = x[idx], y[idx], z[idx]
    coeff, offset = ridge(x, np.eye(len(b))[y], 0.3)
    scores = x @ coeff.T + offset
    scale = np.std(z - z.mean(1, keepdims=True)) / max(
        np.std(scores - scores.mean(1, keepdims=True)), 1e-7
    )
    coeff *= scale
    offset *= scale
    for step in (0.5, 1.0):
        ep.assess(
            "CTC aligned readout " + str(step),
            ep.changes({key: w + step * (coeff - w), bname: b + step * (offset - b)}),
        )
