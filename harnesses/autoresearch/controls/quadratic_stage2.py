"""Two-coordinate quadratic line search inside the frozen R81 Stage 2."""

import math

import numpy as np

import round_00081_symps_zo as r81
from round_00081_symps_zo import (
    INIT_RADIUS, MAX_STAGE2_SCREEN_EVALS, TIME_RESERVE_CALL_SEC,
    _safe_log, _time_remaining, edits_digest, edits_size,
)


def ranked_axes(adapter, skip_parent_core):
    """Use existing localization evidence. Parent scale axes fill any open slots."""
    blocks = sorted(range(len(adapter.blocks)), key=lambda i: (
        -adapter.blocks[i].priority, -abs(adapter.blocks[i].hint), i))
    parents = () if skip_parent_core else (adapter.core_idx, adapter.tail_idx)
    return [i for i in [*blocks, *parents]
            if i is not None and min(-adapter.lo[i], adapter.hi[i]) >= INIT_RADIUS][:2]


def newton_direction(values, radius):
    """Fit paired gains. Diagonal probes preserve the off-diagonal curvature."""
    f0, xp, xm, yp, ym, dp, dm = values
    gradient = np.array([xp - xm, yp - ym]) / (2 * radius)
    xx = (xp + xm - 2 * f0) / radius**2
    yy = (yp + ym - 2 * f0) / radius**2
    xy = ((dp + dm - 2 * f0) / radius**2 - xx - yy) / 2
    curvature, vectors = np.linalg.eigh(-np.array([[xx, xy], [xy, yy]]))
    floor = max(1e-8, 1e-4 * np.max(np.abs(curvature)))
    step = vectors @ ((vectors.T @ gradient) / np.maximum(curvature, floor))
    # Scale the vector as a whole so a nearly flat direction cannot jump outside the trust region.
    return step / max(1.0, np.max(np.abs(step)) / (2 * radius))


def search(ep, adapter, axes, *, f_init, se_init, confirm_reserve, shared_se_cache=None, **unused):
    # FROZEN_R81_SCREEN -- injected by the archive builder
    start = ep.passes
    center = x_inc.copy()

    def score(offset, tag):
        point = center.copy()
        point[axes] += offset
        return eval_point(point, tag)

    pilot = []
    offsets = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)]
    for j, offset in enumerate(offsets):
        value = score(np.array(offset) * INIT_RADIUS, f"quad_pilot_{j}")
        if value is None:
            break
        pilot.append(value[0])
    pilot_calls = ep.passes - start
    line_slots = 0
    reason = "incomplete pilot"
    if len(pilot) == len(offsets):
        direction = newton_direction(pilot, INIT_RADIUS)
        if np.isfinite(direction).all() and np.max(np.abs(direction)) > 1e-8:
            reason = "line searched"
            for j, length in enumerate((0.25, 0.5, 0.75, 1.0, 1.5)):
                line_slots += 1
                if score(length * direction, f"quad_line_{j}") is None:
                    reason = "incomplete line"
                    break
        else:
            reason = "flat or invalid direction"

    labels = [adapter.blocks[i].label if i < len(adapter.blocks)
              else ("parent_core" if i == adapter.core_idx else "parent_tail") for i in axes]
    _safe_log(ep, "quadratic_stage2", branch="quadratic", reason=reason, coords=list(axes),
              labels=labels, pilot_slots=len(pilot), line_slots=line_slots, pilot_calls=pilot_calls,
              line_calls=ep.passes-start-pilot_calls, cache_hits=stats["cache_hits"])
    return {"x": x_inc, "gain": f_inc, "se": se_inc, "edits": best_edits, "stats": stats}


def main(fallback):
    original = r81._low_dof_eb_nws_search

    def routed(ep, adapter, **kw):
        reserve = kw["confirm_reserve"]
        axes = ranked_axes(adapter, kw.get("skip_parent_core", False))
        if len(axes) < 2:
            reason = "fewer than two eligible axes"
        elif ep.cap - ep.passes - reserve < 12:
            reason = "fewer than twelve screen calls"
        elif _time_remaining(ep) < r81.TIME_RESERVE_STAGE_SEC:
            reason = "time reserve"
        else:
            return search(ep, adapter, axes, **kw)
        _safe_log(ep, "quadratic_stage2", branch="fallback", reason=reason, coords=axes,
                  pilot_calls=0, line_calls=0)
        return original(ep, adapter, **kw)

    r81._low_dof_eb_nws_search = routed
    try:
        return fallback()
    finally:
        r81._low_dof_eb_nws_search = original
