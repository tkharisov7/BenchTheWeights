"""Opt-in positive control for a classifier head with two exchanged weight rows."""

from itertools import combinations

import numpy as np


def best_swap(logits, labels, bias):
    """Rank counterfactual swaps by correct predictions and then by log likelihood."""
    def score(values):
        centered = values - values.max(axis=1, keepdims=True)
        log_probs = centered[np.arange(len(labels)), labels] - np.log(np.exp(centered).sum(axis=1))
        return int(np.count_nonzero(values.argmax(axis=1) == labels)), float(log_probs.mean())

    baseline = score(logits)
    best, selected = baseline, None
    for left, right in combinations(range(len(bias)), 2):
        # W changes and b stays in place. For z = Wx+b, z'_i = z_j - b_j + b_i.
        proposed = logits.copy()
        proposed[:, left] = logits[:, right] - bias[right] + bias[left]
        proposed[:, right] = logits[:, left] - bias[left] + bias[right]
        value = score(proposed)
        if value > best:
            best, selected = value, (left, right)
    return selected if best[0] > baseline[0] else None


def probe(ctx):
    info = ctx.info()
    if info["objective"] != "classification" or ctx.remaining < 2 or len(ctx.fit_ids) < 4:
        return "unsupported", None
    ids = ctx.fit_ids[:128]
    labels = np.asarray(ctx.data().get("labels"))
    if labels.ndim != 1 or labels.dtype.kind not in "iu":
        return "no class labels", None
    _, arrays = ctx.read({"type": "read", "model": "original", "outputs": True}, ids)
    logits = arrays["outputs"]
    if logits.ndim != 2 or logits.shape[0] != len(ids) or not 2 <= logits.shape[1] <= 32:
        return "unsupported logits", None
    labels = labels[list(ids)]
    if labels.min() < 0 or labels.max() >= logits.shape[1]:
        return "incompatible labels", None

    linear = {m["name"] for m in info["modules"] if m["type"] == "Linear"}
    shapes = {t["name"]: t["shape"] for t in info["tensors"]}
    heads = [name for name, shape in shapes.items()
             if name.endswith(".weight") and name[:-7] in linear
             and len(shape) == 2 and shape[0] == logits.shape[1]]
    if len(heads) != 1 or 2 * shapes[heads[0]][1] > ctx.edit_limit:
        return "no unique affordable head", None
    weight_name = heads[0]
    bias_name = weight_name.removesuffix(".weight") + ".bias"
    bias = ctx.original(bias_name) if bias_name in shapes else np.zeros(logits.shape[1])
    if bias.shape != (logits.shape[1],):
        return "incompatible bias", None
    pair = best_swap(logits[::2], labels[::2], bias)
    if pair is None or pair != best_swap(logits[1::2], labels[1::2], bias):
        return "no replicated improving swap", None
    left, right = pair
    weights = ctx.original(weight_name)
    weights[[left, right]] = weights[[right, left]]
    return "replicated head weight swap", {weight_name: weights}


def main(fallback):
    return fallback.shared_episode(probe)
