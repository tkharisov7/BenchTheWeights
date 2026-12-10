"""Dev-only structured and low-dimensional zeroth-order repair experiments."""

import argparse
import json

import numpy as np
from scipy.optimize import minimize

from public_api import Rhine
import solve as v2


def run_structural(api, args):
    from adaptive import search

    if args.method.startswith("struct-"):
        from structural import residual_bypass_candidates, structural_candidates

        def proposals(info, read, snapshots, originals):
            structural = structural_candidates(info, read, snapshots, originals)
            return structural + residual_bypass_candidates(info)[:2]

        v2.first_observations = proposals

    def adaptive(n_edits, feasible, score_dev, confirmation, **kwargs):
        return search(n_edits, feasible, score_dev, method=args.method.removeprefix("struct-"), **kwargs)

    v2.search = adaptive
    return v2.run(api, "zo", args.seed, args.max_passes, api.trace_path())[0]


def fit_heads(x, y, classes):
    """Ridge with data-selected regularization, OAS LDA, and nearest centroid."""
    x = x.astype(np.float64)
    if not np.isfinite(x).all():
        return []
    n, width = x.shape
    labels = np.eye(classes)[y]
    counts = labels.sum(0)
    covered = counts > 0
    center = x.mean(0)
    centered = x - center

    u, s, vt = np.linalg.svd(centered, full_matrices=False)
    target = labels - labels.mean(0)
    coords = u.T @ target
    if s[0] == 0:
        return []
    spectrum = s ** 2
    penalties = spectrum[0] * np.logspace(-6, 2, 25)
    residual = max(0, np.sum(target ** 2) - np.sum(coords ** 2))
    shrink = spectrum[:, None] / (spectrum[:, None] + penalties)
    prediction_error = residual + np.sum((1 - shrink) ** 2 * np.sum(coords ** 2, axis=1)[:, None], axis=0)
    penalty = penalties[np.argmin(prediction_error / (n - 1 - shrink.sum(0)) ** 2)]
    ridge = ((vt.T * (s / (spectrum + penalty))) @ coords).T
    ridge_bias = labels.mean(0) - ridge @ center

    means = (labels.T @ centered) / np.maximum(counts, 1)[:, None]
    within = centered - means[y]
    cov = within.T @ within / n
    trace, energy = np.trace(cov), np.sum(cov ** 2)
    ratio = 2 / width
    numerator = (1 - ratio) * energy + trace ** 2
    denominator = (n + 1 - ratio) * (energy - trace ** 2 / width)
    rate = np.clip(numerator / denominator, 0, 1) if denominator > 0 else 1
    covariance = (1 - rate) * cov + (rate * trace / width + np.finfo(float).eps) * np.eye(width)
    lda = np.linalg.solve(covariance, means.T).T

    heads = []
    for weights, bias in ((ridge, ridge_bias), (lda, -0.5 * np.sum(lda * means, axis=1) - lda @ center),
                          (means, -0.5 * np.sum(means ** 2, axis=1) - means @ center)):
        logits = (x @ weights.T + bias)[:, covered]
        scale = max(float(np.std(logits - logits.mean(1, keepdims=True))), 1e-8)
        weights, bias = weights / scale, bias / scale
        weights[~covered] = 0
        bias[~covered] = -100
        heads.append((weights.astype(np.float32), bias.astype(np.float32)))
    return heads


def head_layout(info):
    rows = np.array(info.get("head_class_indices", range(info["num_classes"])))
    shapes = {item["name"]: item["shape"] for item in info["tensors"]}
    for module in reversed(info["modules"]):
        name = module["name"]
        weight, bias = name + ".weight", name + ".bias"
        shape = shapes.get(weight, ())
        if module["type"] == "Linear" and len(shape) == 2 and bias in shapes:
            if (shape[0] > rows.max() if "head_class_indices" in info else shape[0] == len(rows)):
                return name, (weight, bias), rows, shape[1] + 1
    raise ValueError("No compatible linear classifier head")


def budgeted_heads(api, x, y, names, rows, max_rows):
    anchors = fit_heads(x, y, len(rows))
    if not anchors or max_rows < 1:
        return []
    original_w, original_b = (api.original(name) for name in names)
    if max_rows >= len(rows) and len(rows) == len(original_b):
        return [(np.clip(w, -10_000, 10_000), np.clip(b, -10_000, 10_000)) for w, b in anchors]

    # Preserve received weights outside the selected class rows. The worst-case
    # number of changed scalars is the same for all mixtures of these anchors.
    selected = np.arange(len(rows))
    base_w, base_b = original_w[rows], original_b[rows]
    if max_rows < len(rows):
        predicted = (x @ base_w.T + base_b).argmax(1)
        counts = np.bincount(y, minlength=len(rows))
        errors = np.bincount(y, weights=(predicted != y), minlength=len(rows))
        order = np.lexsort((selected, -counts, -errors))
        selected = order[counts[order] > 0][:max_rows]
        logits = x @ base_w.T + base_b
        scale = max(float(np.std(logits - logits.mean(1, keepdims=True))), 1e-8)
        covered = counts > 0
        anchors = [(scale * (w - w[covered].mean(0)) + base_w.mean(0),
                    scale * (b - b[covered].mean()) + base_b.mean()) for w, b in anchors]

    result = []
    for w, b in anchors:
        weights, biases = original_w.copy(), original_b.copy()
        weights[rows[selected]] = np.clip(w[selected], -10_000, 10_000)
        biases[rows[selected]] = np.clip(b[selected], -10_000, 10_000)
        result.append((weights, biases))
    return result


def run_head(api, args):
    if api.info["objective"] != "classification":
        raise ValueError("Head repair requires a classifier")
    head, names, rows, row_size = head_layout(api.info)
    usage = api.usage()
    cap = min(args.max_passes, usage["forward_passes_max"])
    edit_cap = min(usage["max_edit_params"], int(.03 * api.info["total_params"]))
    if usage["forward_passes_used"] or usage["edited_params"]:
        raise ValueError("Start a fresh episode")
    log = api.trace_path()

    def record(event, **fields):
        with log.open("a") as stream:
            stream.write(json.dumps(dict(event=event, **fields), allow_nan=False) + "\n")

    def forward(request, ids):
        status = api.usage()
        if status["forward_passes_used"] >= cap or status.get("time_remaining_sec", 1000) < 9:
            raise v2.BudgetStop()
        summary, arrays = api.forward(dict(request, examples=ids.tolist()))
        record("forward", kind=request["type"], number=summary["usage"]["forward_passes_used"],
               paired=summary.get("paired"))
        return summary, arrays

    rng = np.random.default_rng(args.seed)
    n = api.info["dev_examples"]
    train, screen, holdout = np.split(rng.permutation(n), [int(.4 * n), int(.65 * n)])
    train, screen, holdout = [v2.spread(ids, 1024) for ids in (train, screen, holdout)]
    record("start", mode=args.method, seed=args.seed, cap=cap, parameter_cap=edit_cap)
    kept = False
    try:
        if len(train) >= 4 and len(screen) >= 2 and len(holdout) >= 2 and edit_cap >= row_size and cap >= 6:
            labels = api.development()["labels"]
            features = []
            for batch in np.array_split(train, (len(train) + 511) // 512):
                _, arrays = forward(dict(type="read", model="original", modules=[head],
                                         module_inputs=True, outputs=False), batch)
                features.append(arrays[f"{head}:in"])
            anchors = budgeted_heads(api, np.concatenate(features), labels[train], names, rows, edit_cap // row_size)
            if anchors:
                kept = screen_head(api, args.method, rng, anchors, names, screen, holdout, cap, forward, record)
    except v2.BudgetStop:
        pass
    finally:
        if not kept and api.usage()["edited_params"]:
            for name in names:
                api.drop(name)
    final = api.usage()
    outcome = dict(forwards=final["forward_passes_used"], edited_params=final["edited_params"], accepted=kept)
    record("finish", **outcome)
    return outcome


def screen_head(api, method, rng, anchors, names, screen, holdout, cap, forward, record):
    trials = {}

    def install(coordinates):
        a, b = coordinates
        for name, (ridge, lda, centroid) in zip(names, zip(*anchors), strict=True):
            mixture = ridge + b * (lda - ridge)
            api.save(name, mixture + a * (centroid - mixture))

    def assess(coordinates):
        key = tuple(np.round(np.clip(coordinates, 0, 1), 6))
        if key not in trials:
            if api.usage()["forward_passes_used"] >= cap - 1:
                raise v2.BudgetStop()
            install(key)
            summary, _ = forward(dict(type="evaluate", model="both"), screen)
            trials[key] = (summary["edited"]["nll"], summary["paired"]["difference_edited_minus_original"])
        return trials[key][0]

    try:
        for point in ((0., 0.), (0., 1.), (1., 0.)):
            assess(point)
        if method == "head-cobyqa":
            initial = min(trials, key=lambda point: trials[point][0])
            minimize(assess, initial, method="COBYQA", bounds=[(0, 1)] * 2,
                     options={"maxfev": cap - 1 - api.usage()["forward_passes_used"]})
        if method == "head-poem":
            # POEM's distance-scaled, accumulated-gradient step on a bounded repair subspace.
            initial = np.array(min(trials, key=lambda point: trials[point][0]))
            point, accumulated = initial.copy(), 0.
            for step in range(1, cap):
                radius = max(.5, np.linalg.norm(point - initial))
                direction = rng.normal(size=2)
                direction /= np.linalg.norm(direction)
                probe = radius * np.sqrt(2 / (step + 1)) * direction
                plus, minus = np.clip(point + probe, 0, 1), np.clip(point - probe, 0, 1)
                span = np.linalg.norm(plus - minus)
                gradient = 2 * (assess(plus) - assess(minus)) * (plus - minus) / max(span ** 2, 1e-12)
                accumulated += gradient @ gradient
                if accumulated:
                    point = np.clip(point - radius / np.sqrt(accumulated) * gradient, 0, 1)
    except v2.BudgetStop:
        pass

    finalist = max(trials, key=lambda point: (trials[point][1], -trials[point][0]), default=None)
    if finalist is None or trials[finalist][1] <= 0:
        return False
    record("nomination", coordinates=finalist, observations=len(trials), screening_gain=trials[finalist][1])
    install(finalist)
    summary, _ = forward(dict(type="evaluate", model="both"), holdout)
    pair = summary["paired"]
    accepted = pair["difference_edited_minus_original"] > 2 * pair["standard_error"]
    record("locked_confirmation", accepted=accepted, **pair)
    return accepted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-passes", type=int, required=True)
    args = parser.parse_args()
    api = Rhine()
    if args.method == "hybrid":
        from hybrid import run_hybrid
        outcome = run_hybrid(api, args)
    elif args.method.startswith("head"):
        outcome = run_head(api, args)
    else:
        outcome = run_structural(api, args)
    print(json.dumps(outcome))


if __name__ == "__main__":
    main()
