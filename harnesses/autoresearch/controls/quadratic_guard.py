"""V2 chooses among the already screened points using R81's final query count."""


def record_quadratic_scores(evaluate, scores):
    def recorded(point, tag):
        result = evaluate(point, tag)
        if result is not None:
            scores.append((result[0], result[1], tag, point.copy()))
        return result
    return recorded


def choose_guarded_point(ep, adapter, scores, n_queries, center, f_init, se_init):
    has_parent = bool(ep.leader)
    parent_gain = float(ep.best[0]) if has_parent else 0.0
    parent_se = float(ep.best_se) if has_parent else 0.0
    parent_digest = edits_digest(ep.leader) if has_parent else None
    selected = (center, f_init, se_init, adapter.to_edits(center) or {})
    ranked = sorted(scores, key=lambda candidate: -candidate[0])
    chosen_tag = None
    for gain, se, tag, point in ranked:
        if not r81.screening_guard_accepts(gain, se, parent_gain, parent_se,
                                            has_parent=has_parent, is_composed=adapter.has_parent,
                                            n_queries=max(1, n_queries)):
            continue
        clipped = adapter.clip(point)
        edits = adapter.to_edits(clipped)
        if edits and edits_size(edits) <= ep.limit and edits_digest(edits) != parent_digest:
            selected = (clipped, gain, se, edits)
            chosen_tag = tag
            break
    _safe_log(ep, "quadratic_stage2_selection", n_queries=max(1, n_queries),
              raw_tag=ranked[0][2] if ranked else None,
              raw_gain=ranked[0][0] if ranked else None, raw_se=ranked[0][1] if ranked else None,
              chosen_tag=chosen_tag, chosen_gain=selected[1], chosen_se=selected[2])
    return selected
