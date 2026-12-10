"""Evaluate small structural repair menus and fit linear heads on their features."""

import json

import numpy as np

from patches import Patches
from solve import BudgetStop, spread
from structural import residual_bypass_candidates, structural_candidates


def run_hybrid(api, args):
    from experiment import budgeted_heads, head_layout

    info = api.info
    if info["objective"] != "classification":
        raise ValueError("Hybrid repair requires a classifier")
    head, head_names, rows, row_size = head_layout(info)

    usage = api.usage()
    if usage["forward_passes_used"] or usage["edited_params"]:
        raise ValueError("Start a fresh episode")
    cap = min(50, args.max_passes, usage["forward_passes_max"])
    edit_cap = min(usage["max_edit_params"], int(.03 * info["total_params"]))
    head_reserve = len(rows) * row_size
    if head_reserve > edit_cap:
        head_reserve = row_size
    store = Patches(api, max(0, edit_cap - head_reserve))
    installed_head = set()
    log = api.trace_path()

    def record(event, **fields):
        with log.open("a") as stream:
            stream.write(json.dumps(dict(event=event, **fields), allow_nan=False) + "\n")

    def forward(request, ids, *, confirmation=False):
        status = api.usage()
        if status["forward_passes_used"] >= cap - int(not confirmation) or status.get("time_remaining_sec", 1000) < 9:
            raise BudgetStop()
        summary, arrays = api.forward(dict(request, examples=ids.tolist()))
        record("forward", kind=request["type"], number=summary["usage"]["forward_passes_used"],
               paired=summary.get("paired"))
        return summary, arrays

    def read(ids, modules, inputs, reduce, outputs):
        request = dict(type="read", model="edited" if store.active else "original",
                       modules=modules, module_inputs=inputs, outputs=outputs)
        if reduce:
            request["reduce"] = "channel_stats"
        return forward(request, ids)[1]

    def install(parts, coefficients=None):
        if coefficients is None or {part.name: part for part in parts} != store.active:
            for name in tuple(installed_head):
                api.drop(name)
                installed_head.remove(name)
        store.install(parts)
        if coefficients is None:
            return
        for name, values in zip(head_names, coefficients, strict=True):
            api.save(name, values)
            installed_head.add(name)

    rng = np.random.default_rng(args.seed)
    n = info["dev_examples"]
    train, screen, holdout = np.split(rng.permutation(n), [int(.4 * n), int(.65 * n)])
    train, screen, holdout = [spread(ids, 1024) for ids in (train, screen, holdout)]
    record("start", mode=args.method, seed=args.seed, cap=cap, parameter_cap=edit_cap)

    kept = False
    best = None
    best_score = (0., -np.inf)
    observations = 0

    def assess(label, parts, coefficients=None):
        nonlocal best, best_score, observations
        install(parts, coefficients)
        summary, _ = forward(dict(type="evaluate", model="both"), screen)
        score = (summary["paired"]["difference_edited_minus_original"], -summary["edited"]["nll"])
        observations += 1
        if score[0] > 0 and score > best_score:
            best_score = score
            best = (label, parts, coefficients)
        return score

    try:
        if len(train) >= 4 and len(screen) >= 2 and len(holdout) >= 2 and cap >= 6 and row_size <= edit_cap:
            try:
                snapshots = np.array_split(spread(train, 384), 2)
                structural = structural_candidates(info, read, snapshots, store.original)
                bypass = residual_bypass_candidates(info)
                screened = []
                for c in structural[:8] + bypass[:8]:
                    if store.fits(c.parts):
                        screened.append((assess(c.label, c.parts), c))

                # ponytail: refit at most six backbones; reserve the rest of the budget for their heads.
                ranked = sorted(screened, key=lambda item: item[0], reverse=True)
                contexts = {(): "received backbone"}
                for c in structural[:2] + [c for _, c in ranked]:
                    if store.fits(c.parts):
                        contexts.setdefault(c.parts, c.label)
                    if len(contexts) == 6:
                        break
                labels = api.development()["labels"]
                for parts, label in contexts.items():
                    install(parts)
                    features = [read(batch, [head], True, False, False)[f"{head}:in"]
                                for batch in np.array_split(train, (len(train) + 511) // 512)]
                    max_rows = (edit_cap - sum(store.count(part) for part in parts)) // row_size
                    candidates = budgeted_heads(api, np.concatenate(features), labels[train], head_names, rows, max_rows)
                    for tag, coefficients in zip(("ridge", "OAS LDA", "centroid"), candidates):
                        assess(f"{label} + {tag}", parts, coefficients)
            except BudgetStop:
                pass

            if best is not None:
                label, parts, coefficients = best
                record("nomination", proposal=label, observations=observations, screening_gain=best_score[0])
                install(parts, coefficients)
                summary, _ = forward(dict(type="evaluate", model="both"), holdout, confirmation=True)
                pair = summary["paired"]
                kept = pair["difference_edited_minus_original"] > 2 * pair["standard_error"]
                record("locked_confirmation", accepted=kept, **pair)
    except BudgetStop:
        pass
    finally:
        if not kept:
            install(())

    final = api.usage()
    outcome = dict(forwards=final["forward_passes_used"], edited_params=final["edited_params"], accepted=kept)
    record("finish", **outcome)
    return outcome
