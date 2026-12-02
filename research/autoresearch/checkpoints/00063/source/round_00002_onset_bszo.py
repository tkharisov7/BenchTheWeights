"""Round 00002 challenger: Peer-Role Onset Localization + Adaptive Bayesian Subspace ZO.

Single coherent change on top of frozen parent `baselines/zo/moment-zo.pyz`:
After the parent's existing interface, BN moment/margin, structural, and head-refit stages,
whenever >= 6 pre-confirmation forward passes remain inside the 49-call ceiling, runs:
  1. Reference-free Peer-Role Onset Fault Localization (2-3 charged `fit`-split calls),
     synthesizing:
       - Li et al. (arXiv:2611.28781): first-onset per-layer activation deviation
         (output-minus-input replicated dispersion innovation + peer-role log-gain jump)
       - BitFlipScope (arXiv:2512.22174): robust Median/MAD cross-layer z-scoring
       - RepTran (arXiv:2607.11193): forward good-vs-bad activation divergence
       - Precision-invariant activation-weighted row salience (zero low-bit cues,
         BF16-rounding invariant per arXiv:2611.23615).
  2. Adaptive Bayesian Subspace Zeroth-Order Optimization (BSZO, arXiv:2601.01452) with
     Adaptive Layer-wise Sensitivity Prioritization (AdaLeZO, arXiv:2604.18264) over
     d <= 6 strictly disjoint localized multiplicative blocks, driven strictly by scalar
     paired screening scores (`evaluate(model="both")`), with Joseph-form Kalman gradient
     posterior updates, residual-based adaptive noise estimation, principal-uncertainty
     subspace probing, tie-expanding / loss-shrinking radii, and fault-landmark probes
     (excision alpha=0, sign-flip alpha=-1, gain boost alpha=4).
  3. Paired-SE screening guard protecting intact controls and existing strong parent leaders,
     followed by the parent's unmodified single locked > 2*SE confirmation on `check`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re

import numpy as np


MAX_PASSES_HARD = 49
VALUE_BOUND = 1e4
BOX_MIN = -2.5  # multiplier alpha = 1 + x in [-1.5, 5.0]
BOX_MAX = 4.0
INIT_AXIS_RADIUS = 0.65
MIN_AXIS_RADIUS = 0.10
MAX_AXIS_RADIUS = 2.0
OUTLIER_LOG_DEV_MIN = 0.85
HINT_LOG_DEV_MIN = 0.70
MAX_SPLIT_MODULES = 2
MAX_SUBSPACE_DIM = 6
MAX_AW_TENSOR_NUMEL = 2_000_000
MAX_AW_MODULES = 64
ZERO_BLOCK_SCALE = 0.1
TIME_RESERVE_STAGE_SEC = 25.0
TIME_RESERVE_CALL_SEC = 15.0

# Scalar paired-SE screening guards against intact-control false positives and noisy swaps.
EMPTY_LEADER_Z_MIN = 1.75
COMPOSED_Z_MIN = 1.50
COMPOSED_REL_GAIN_MIN = 0.02
COMPOSED_SE_GAIN_MULT = 0.25
STANDALONE_Z_MIN = 1.75
STANDALONE_REL_GAIN_MIN = 0.05
STANDALONE_SE_GAIN_MULT = 0.50

# BSZO Kalman / Bayesian subspace constants (arXiv:2601.01452).
BSZO_PRIOR_STD = 1.0
BSZO_NOISE_EMA_ALPHA = 0.30
BSZO_NOISE_VAR_MIN = 1e-4
BSZO_NOISE_VAR_MAX = 4.0
BSZO_SNR_MIN = 0.25
BSZO_MOVE_INFLATE = 0.25


@dataclass(frozen=True)
class ModuleTarget:
    """Mapping from a parameterized module to its editable weight tensor and axes."""

    module_name: str
    module_type: str
    peer_group: str  # "conv" | "linear" | "norm"
    role_key: str
    tensor_name: str
    shape: tuple[int, ...]
    out_axis: int
    in_axis: int | None
    is_weight_norm: bool
    order: int


@dataclass(frozen=True)
class ScoredModule:
    """Precision-invariant onset anomaly summary for one parameterized module."""

    target: ModuleTarget
    mod_score: float
    z_onset: float
    z_gain: float
    z_contrast: float
    z_aw: float
    signed_gain_dev: float
    channel_outlier: np.ndarray       # a_c: sign-replicated channel log-RMS anomaly
    channel_signed_delta: np.ndarray  # signed replicated channel log-RMS deviation
    channel_score: np.ndarray         # s_c = a_c + d_c + 0.5 * u_c


@dataclass(frozen=True)
class IndexBlock:
    """One disjoint set of flat element indices inside a single editable tensor."""

    tensor_name: str
    shape: tuple[int, ...]
    flat_indices: np.ndarray  # sorted unique int32 flat indices
    label: str
    mod_score: float = 0.0
    prior_hint_x: float = 0.0

    @property
    def numel(self) -> int:
        return int(len(self.flat_indices))


def edits_size(edits: dict[str, tuple[np.ndarray, np.ndarray]]) -> int:
    return sum(len(item[0]) for item in edits.values())


def edits_digest(edits: dict[str, tuple[np.ndarray, np.ndarray]]) -> str:
    """Canonical SHA-256 digest of realized sparse weight edits for exact score caching."""
    h = hashlib.sha256()
    for name in sorted(edits):
        ids, vals = edits[name]
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(np.ascontiguousarray(ids, dtype=np.int32).tobytes())
        h.update(b"\0")
        h.update(np.ascontiguousarray(vals, dtype=np.float32).tobytes())
        h.update(b"\n")
    return h.hexdigest()


def _sanitize_json(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (np.floating, np.integer)):
        v = float(value) if isinstance(value, np.floating) else int(value)
        return v if (not isinstance(v, float) or math.isfinite(v)) else None
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    return value


def _safe_log(ep, event: str, **details) -> None:
    ep.log(event, **_sanitize_json(details))


def role_template(module_name: str) -> str:
    """Replace interior numeric block/layer indices with '#' while preserving leaf sublayer indices."""
    return re.sub(r"(?<=\.)\d+(?=\.)", "#", module_name)


def channel_flat_indices(shape: tuple[int, ...], axis: int, channels: np.ndarray) -> np.ndarray:
    """Sorted unique int32 flat indices covering `channels` along `axis`."""
    ch = np.unique(np.asarray(channels, dtype=np.int64))
    if len(ch) == 0:
        return np.empty(0, dtype=np.int32)
    outer = int(math.prod(shape[:axis])) if axis > 0 else 1
    axis_len = int(shape[axis])
    inner = int(math.prod(shape[axis + 1 :])) if axis + 1 < len(shape) else 1
    base = (np.arange(outer, dtype=np.int64)[:, None] * axis_len + ch[None, :]).ravel()
    if inner == 1:
        return np.sort(base).astype(np.int32)
    flat = (base[:, None] * inner + np.arange(inner, dtype=np.int64)[None, :]).ravel()
    return np.sort(flat).astype(np.int32)


def candidate_modules(info: dict, exclude_tensors: set[str] | None = None) -> list[ModuleTarget]:
    """Identify parameterized compute/norm modules eligible for onset localization."""
    excluded = exclude_tensors or set()
    shapes = {t["name"]: tuple(int(s) for s in t["shape"]) for t in info.get("tensors", [])}
    targets: list[ModuleTarget] = []
    seen_tensors: set[str] = set()

    for order, mod in enumerate(info.get("modules", [])):
        name = mod.get("name", "")
        mtype = mod.get("type", "")
        if not name or "Embedding" in mtype:
            continue
        if "Conv" in mtype and mtype != "Conv1D":
            group = "conv"
        elif mtype in ("Linear", "Conv1D"):
            group = "linear"
        elif "Norm" in mtype or "Scale" in mtype:
            group = "norm"
        else:
            continue

        wn_mag = name + ".parametrizations.weight.original0"
        if wn_mag in shapes:
            tname = wn_mag
            out_axis = 0
            in_axis = None
            is_wn = True
        else:
            wname = name + ".weight"
            if wname not in shapes:
                continue
            tname = wname
            is_wn = False
            if mtype == "Conv1D" or "Transpose" in mtype:
                out_axis = 1
                in_axis = 0 if len(shapes[tname]) >= 2 else None
            else:
                out_axis = 0
                in_axis = 1 if len(shapes[tname]) >= 2 else None

        if tname in seen_tensors or tname in excluded:
            continue
        shape = shapes[tname]
        if len(shape) <= out_axis or shape[out_axis] < 2:
            continue
        if in_axis is not None and (len(shape) <= in_axis or shape[in_axis] < 1):
            in_axis = None
        seen_tensors.add(tname)
        targets.append(
            ModuleTarget(
                module_name=name,
                module_type=mtype,
                peer_group=group,
                role_key=role_template(name),
                tensor_name=tname,
                shape=shape,
                out_axis=out_axis,
                in_axis=in_axis,
                is_weight_norm=is_wn,
                order=order,
            )
        )
    return targets


def _mad_scale(values: np.ndarray, floor: float) -> tuple[float, float]:
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    return med, max(1.4826 * mad, floor)


def _hierarchical_peer_zscores(
    raw: dict[int, float],
    roles: dict[int, tuple[str, str]],
    groups: dict[int, str],
    floor: float,
    two_sided: bool,
) -> tuple[dict[int, float], dict[int, float]]:
    """Peer-role Median/MAD z-scores (role group >= 3 -> peer group >= 3 -> global)."""
    if not raw:
        return {}, {}
    by_role: dict[tuple[str, str], list[int]] = {}
    by_group: dict[str, list[int]] = {}
    for idx in raw:
        by_role.setdefault(roles[idx], []).append(idx)
        by_group.setdefault(groups[idx], []).append(idx)

    all_vals = np.array(list(raw.values()), dtype=np.float64)
    g_med, g_scale = _mad_scale(all_vals, floor)
    group_stats: dict[str, tuple[float, float]] = {}
    for grp, idxs in by_group.items():
        if len(idxs) >= 3:
            group_stats[grp] = _mad_scale(np.array([raw[i] for i in idxs], dtype=np.float64), floor)
        else:
            group_stats[grp] = (g_med, g_scale)

    z: dict[int, float] = {}
    signed_dev: dict[int, float] = {}
    for rkey, idxs in by_role.items():
        if len(idxs) >= 3:
            med, scale = _mad_scale(np.array([raw[i] for i in idxs], dtype=np.float64), floor)
        else:
            med, scale = group_stats[rkey[1]]
        for i in idxs:
            diff = raw[i] - med
            signed_dev[i] = diff
            z[i] = abs(diff) / scale if two_sided else max(0.0, diff / scale)
    return z, signed_dev


def _replicated_channel_log_dev(
    e_g: np.ndarray, e_b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Sign-replicated within-layer channel log-RMS deviation across both halves."""
    lg_g = np.log(e_g)
    lg_b = np.log(e_b)
    dg = lg_g - float(np.median(lg_g))
    db = lg_b - float(np.median(lg_b))
    same_sign = (dg * db) > 0.0
    mag = np.where(same_sign, np.minimum(np.abs(dg), np.abs(db)), 0.0)
    signed = np.where(same_sign, np.sign(dg) * mag, 0.0)
    return mag, signed


def _activation_weighted_row_dev(
    weight: np.ndarray, target: ModuleTarget, e_in: np.ndarray
) -> np.ndarray | None:
    """Precision-invariant activation-weighted output-channel salience deviation u_c."""
    if target.in_axis is None or target.is_weight_norm:
        return None
    if weight.shape != target.shape or weight.shape[target.in_axis] != len(e_in):
        return None
    w = np.asarray(weight, dtype=np.float64)
    if not np.isfinite(w).all():
        return None
    # Move out_axis -> 0, in_axis -> 1, reduce all remaining dims by sum of squares.
    out_ax = target.out_axis
    in_ax = target.in_axis
    perm = [out_ax, in_ax] + [ax for ax in range(w.ndim) if ax not in (out_ax, in_ax)]
    wt = np.transpose(w, perm)
    if wt.ndim > 2:
        sq = np.sum(wt * wt, axis=tuple(range(2, wt.ndim)))
    else:
        sq = wt * wt
    salience = np.sqrt(np.maximum(sq @ (e_in * e_in), 0.0)) + 1e-6
    ls = np.log(salience)
    return np.abs(ls - float(np.median(ls)))


def score_onset_modules(
    targets: list[ModuleTarget],
    stats_good: dict[str, np.ndarray],
    stats_bad: dict[str, np.ndarray],
    has_contrast: bool,
    orig_loader=None,
) -> list[ScoredModule]:
    """Rank modules & channels via peer-role first-onset activation & salience anomalies."""
    measured = []
    onset_raw: dict[int, float] = {}
    gain_raw: dict[int, float] = {}
    contrast_raw: dict[int, float] = {}
    aw_raw: dict[int, float] = {}
    roles: dict[int, tuple[str, str]] = {}
    groups: dict[int, str] = {}
    e_in_map: dict[int, np.ndarray] = {}

    for i, target in enumerate(targets):
        m = target.module_name
        keys = (m + ":out:mean", m + ":out:var")
        if not all(k in stats_good and k in stats_bad for k in keys):
            continue
        mu_g = np.asarray(stats_good[m + ":out:mean"], dtype=np.float64)
        var_g = np.asarray(stats_good[m + ":out:var"], dtype=np.float64)
        mu_b = np.asarray(stats_bad[m + ":out:mean"], dtype=np.float64)
        var_b = np.asarray(stats_bad[m + ":out:var"], dtype=np.float64)
        c_out = target.shape[target.out_axis]
        if (
            mu_g.ndim != 1
            or mu_g.shape != (c_out,)
            or mu_b.shape != (c_out,)
            or var_g.shape != (c_out,)
            or var_b.shape != (c_out,)
            or not (
                np.isfinite(mu_g).all()
                and np.isfinite(var_g).all()
                and np.isfinite(mu_b).all()
                and np.isfinite(var_b).all()
            )
        ):
            continue

        sd_g = np.sqrt(np.maximum(var_g, 0.0) + 1e-6)
        sd_b = np.sqrt(np.maximum(var_b, 0.0) + 1e-6)
        e_g = np.sqrt(mu_g * mu_g + np.maximum(var_g, 0.0) + 1e-6)
        e_b = np.sqrt(mu_b * mu_b + np.maximum(var_b, 0.0) + 1e-6)

        a_c, signed_a_c = _replicated_channel_log_dev(e_g, e_b)
        d_out = float(np.quantile(a_c, 0.90))

        if has_contrast:
            vdiff = np.abs(np.log(sd_b / sd_g))
            pooled_sd = np.sqrt(0.5 * (sd_g * sd_g + sd_b * sd_b)) + 1e-5
            mdiff = np.abs(mu_b - mu_g) / pooled_sd
            d_c = np.clip(vdiff + 0.5 * mdiff, 0.0, 10.0)
        else:
            d_c = np.zeros(c_out, dtype=np.float64)

        d_in = 0.0
        in_keys = (m + ":in:mean", m + ":in:var")
        if all(k in stats_good and k in stats_bad for k in in_keys):
            imu_g = np.asarray(stats_good[m + ":in:mean"], dtype=np.float64)
            ivar_g = np.asarray(stats_good[m + ":in:var"], dtype=np.float64)
            imu_b = np.asarray(stats_bad[m + ":in:mean"], dtype=np.float64)
            ivar_b = np.asarray(stats_bad[m + ":in:var"], dtype=np.float64)
            if (
                imu_g.ndim == 1
                and len(imu_g) >= 1
                and imu_g.shape == imu_b.shape == ivar_g.shape == ivar_b.shape
                and np.isfinite(imu_g).all()
                and np.isfinite(ivar_g).all()
                and np.isfinite(imu_b).all()
                and np.isfinite(ivar_b).all()
            ):
                ein_g = np.sqrt(imu_g * imu_g + np.maximum(ivar_g, 0.0) + 1e-6)
                ein_b = np.sqrt(imu_b * imu_b + np.maximum(ivar_b, 0.0) + 1e-6)
                ein = 0.5 * (ein_g + ein_b)
                eout = 0.5 * (e_g + e_b)
                gain_raw[i] = math.log((float(np.median(eout)) + 1e-5) / (float(np.median(ein)) + 1e-5))
                if len(ein_g) >= 2:
                    a_in, _ = _replicated_channel_log_dev(ein_g, ein_b)
                    d_in = float(np.quantile(a_in, 0.90))
                e_in_map[i] = ein

        # First-onset dispersion innovation: suppresses downstream echoes of upstream anomalies.
        onset_raw[i] = max(0.0, d_out - 0.7 * d_in)
        contrast_raw[i] = float(np.quantile(d_c, 0.90))
        roles[i] = (target.role_key, target.peer_group)
        groups[i] = target.peer_group
        measured.append((i, target, a_c, signed_a_c, d_c))

    if not measured:
        return []

    z_onset, _ = _hierarchical_peer_zscores(onset_raw, roles, groups, floor=0.25, two_sided=False)
    z_gain, gain_dev = _hierarchical_peer_zscores(gain_raw, roles, groups, floor=0.25, two_sided=True)
    if has_contrast:
        z_contrast, _ = _hierarchical_peer_zscores(contrast_raw, roles, groups, floor=0.15, two_sided=False)
    else:
        z_contrast = {}

    # Optional bounded precision-invariant activation-weighted row salience (0 extra forward calls).
    u_map: dict[int, np.ndarray] = {}
    if orig_loader is not None:
        prelim = sorted(
            measured,
            key=lambda row: (-(z_onset.get(row[0], 0.0) + z_gain.get(row[0], 0.0) + z_contrast.get(row[0], 0.0)), row[1].order),
        )
        eligible_aw = [
            row for row in prelim
            if row[0] in e_in_map
            and row[1].in_axis is not None
            and not row[1].is_weight_norm
            and int(math.prod(row[1].shape)) <= MAX_AW_TENSOR_NUMEL
        ]
        chosen_ids = set(r[0] for r in eligible_aw[: MAX_AW_MODULES // 2])
        if len(eligible_aw) > MAX_AW_MODULES // 2:
            stride_idx = np.unique(
                np.linspace(0, len(eligible_aw) - 1, min(len(eligible_aw), MAX_AW_MODULES), dtype=int)
            )
            for idx in stride_idx:
                if len(chosen_ids) >= MAX_AW_MODULES:
                    break
                chosen_ids.add(eligible_aw[int(idx)][0])
        for i, target, _, _, _ in measured:
            if i not in chosen_ids:
                continue
            try:
                w = orig_loader(target.tensor_name)
            except Exception:
                continue
            u_c = _activation_weighted_row_dev(w, target, e_in_map[i])
            if u_c is not None and len(u_c) == target.shape[target.out_axis]:
                u_map[i] = u_c
                aw_raw[i] = float(np.quantile(u_c, 0.90))

    z_aw, _ = _hierarchical_peer_zscores(aw_raw, roles, groups, floor=0.25, two_sided=False)

    scored: list[ScoredModule] = []
    for i, target, a_c, signed_a_c, d_c in measured:
        zo = z_onset.get(i, 0.0)
        zg = z_gain.get(i, 0.0)
        zc = z_contrast.get(i, 0.0)
        za = z_aw.get(i, 0.0)
        u_c = u_map.get(i)
        s_c = a_c + d_c + (0.5 * u_c if u_c is not None else 0.0)
        scored.append(
            ScoredModule(
                target=target,
                mod_score=zo + zg + zc + 0.5 * za,
                z_onset=zo,
                z_gain=zg,
                z_contrast=zc,
                z_aw=za,
                signed_gain_dev=gain_dev.get(i, 0.0),
                channel_outlier=a_c,
                channel_signed_delta=signed_a_c,
                channel_score=s_c,
            )
        )
    scored.sort(key=lambda item: (-item.mod_score, item.target.order))
    return scored


def _compute_prior_hint(
    signed_deltas: np.ndarray, signed_gain_dev: float, is_outlier_block: bool
) -> float:
    """Natural multiplicative counter-scale hint when strong replicated RMS shift exists."""
    if is_outlier_block and len(signed_deltas) > 0:
        med = float(np.median(signed_deltas))
        if abs(med) >= HINT_LOG_DEV_MIN:
            return float(np.clip(math.exp(-med) - 1.0, -0.95, 3.0))
    if abs(signed_gain_dev) >= 1.0:
        return float(np.clip(math.exp(-signed_gain_dev) - 1.0, -0.90, 3.0))
    return 0.0


def _fallback_blocks(
    tensors: list[tuple[str, tuple[int, ...]]],
    exclude_tensors: set[str],
    limit: int,
    seed: int,
    max_blocks: int,
) -> list[IndexBlock]:
    """Deterministic shape-and-seed disjoint fallback blocks within `limit`."""
    if limit <= 0 or max_blocks <= 0:
        return []
    eligible = [
        (name, sh, int(math.prod(sh)))
        for name, sh in tensors
        if name not in exclude_tensors and int(math.prod(sh)) > 0
    ]
    if not eligible:
        return []
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 20021]))
    order = rng.permutation(len(eligible))
    chosen = [eligible[int(i)] for i in order[: min(max_blocks, len(eligible))]]
    remaining = int(limit)
    blocks: list[IndexBlock] = []
    for pos, (name, sh, numel) in enumerate(chosen):
        slots = len(chosen) - pos
        cap = remaining if slots == 1 else max(1, remaining // slots)
        size = min(numel, cap)
        if size <= 0 or size > remaining:
            continue
        start = int(rng.integers(0, numel - size + 1)) if numel > size else 0
        flat = np.arange(start, start + size, dtype=np.int32)
        blocks.append(IndexBlock(name, sh, flat, f"{name}[fallback]", 0.0, 0.0))
        remaining -= size
        if remaining <= 0:
            break
    return blocks


def allocate_onset_blocks(
    scored_modules: list[ScoredModule],
    tensors: list[tuple[str, tuple[int, ...]]],
    exclude_tensors: set[str],
    limit: int,
    seed: int,
    max_blocks: int = MAX_SUBSPACE_DIM,
) -> list[IndexBlock]:
    """Allocate up to `max_blocks` strictly disjoint localized blocks within `limit`."""
    if limit <= 0 or max_blocks <= 0:
        return []
    target_n = min(int(max_blocks), int(limit))
    blocks: list[IndexBlock] = []
    used_tensors = set(exclude_tensors)
    remaining = int(limit)
    split_count = 0

    for item in scored_modules:
        slots_left = target_n - len(blocks)
        if slots_left <= 0 or remaining <= 0:
            break
        t = item.target
        if t.tensor_name in used_tensors:
            continue
        numel = int(math.prod(t.shape))
        c_out = t.shape[t.out_axis]
        elems_per_ch = numel // c_out
        cap = remaining if slots_left == 1 else min(
            remaining, max(remaining // slots_left, int(remaining * 0.45))
        )
        if elems_per_ch > cap:
            continue
        max_ch = min(c_out, cap // elems_per_ch)
        if max_ch < 1:
            continue

        order_ch = np.argsort(-item.channel_score, kind="stable")
        med_dev = float(np.median(item.channel_outlier))
        out_thresh = max(OUTLIER_LOG_DEV_MIN, 2.0 * med_dev)
        out_mask = item.channel_outlier >= out_thresh
        can_split = (
            split_count < MAX_SPLIT_MODULES
            and slots_left >= 2
            and c_out >= 8
            and int(out_mask.sum()) >= 1
        )
        if can_split:
            out_ch = order_ch[out_mask[order_ch]]
            if len(out_ch) < 2 and max_ch >= 2:
                out_ch = order_ch[: max(2, min(c_out // 8, max_ch))]
            out_ch = out_ch[: min(max_ch, c_out - 2)]
            out_numel = len(out_ch) * elems_per_ch
            rem_after = remaining - out_numel
            slots_after = slots_left - 1
            cap2 = rem_after if slots_after == 1 else min(
                rem_after, max(rem_after // slots_after, int(rem_after * 0.35))
            )
            max_ch2 = min(c_out - len(out_ch), cap2 // elems_per_ch)
            out_set = set(map(int, out_ch.tolist()))
            comp_ch = np.array([int(c) for c in order_ch if int(c) not in out_set], dtype=np.int64)[:max_ch2]
            if len(out_ch) >= 1 and len(comp_ch) >= 1 and (len(out_ch) + len(comp_ch)) * elems_per_ch <= remaining:
                hint_out = _compute_prior_hint(
                    item.channel_signed_delta[out_ch], item.signed_gain_dev, True
                )
                hint_comp = _compute_prior_hint(
                    item.channel_signed_delta[comp_ch], item.signed_gain_dev, False
                )
                b_out = IndexBlock(
                    t.tensor_name,
                    t.shape,
                    channel_flat_indices(t.shape, t.out_axis, out_ch),
                    f"{t.module_name}[outliers:{len(out_ch)}/{c_out}]",
                    item.mod_score,
                    hint_out,
                )
                b_comp = IndexBlock(
                    t.tensor_name,
                    t.shape,
                    channel_flat_indices(t.shape, t.out_axis, comp_ch),
                    f"{t.module_name}[rest:{len(comp_ch)}/{c_out}]",
                    item.mod_score * 0.9,
                    hint_comp,
                )
                blocks.extend((b_out, b_comp))
                remaining -= b_out.numel + b_comp.numel
                used_tensors.add(t.tensor_name)
                split_count += 1
                continue

        chosen_ch = order_ch[:max_ch]
        is_all = len(chosen_ch) == c_out
        hint = _compute_prior_hint(
            item.channel_signed_delta[chosen_ch], item.signed_gain_dev, not is_all
        )
        blk = IndexBlock(
            t.tensor_name,
            t.shape,
            channel_flat_indices(t.shape, t.out_axis, chosen_ch),
            f"{t.module_name}[{'all' if is_all else f'top:{len(chosen_ch)}/{c_out}'}]",
            item.mod_score,
            hint,
        )
        blocks.append(blk)
        remaining -= blk.numel
        used_tensors.add(t.tensor_name)

    if len(blocks) < target_n and remaining > 0:
        blocks.extend(_fallback_blocks(tensors, used_tensors, remaining, seed, target_n - len(blocks)))

    return blocks


class DisjointBlockAdapter:
    """Deterministic multiplicative coordinate adapter on disjoint IndexBlocks."""

    def __init__(self, blocks: list[IndexBlock], originals: dict[str, np.ndarray], seed: int):
        self.blocks = blocks
        self.dim = len(blocks)
        self.originals = originals
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 20022]))
        self._by_tensor: dict[str, list[tuple[int, IndexBlock, np.ndarray, np.ndarray | None]]] = {}
        for j, block in enumerate(blocks):
            orig = originals[block.tensor_name]
            base_slice = orig.ravel()[block.flat_indices].astype(np.float32, copy=True)
            norm = float(np.linalg.norm(base_slice.astype(np.float64)))
            if norm > 1e-12:
                fallback = None
            else:
                signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=block.numel)
                fallback = (ZERO_BLOCK_SCALE * signs).astype(np.float32)
            self._by_tensor.setdefault(block.tensor_name, []).append((j, block, base_slice, fallback))

    def to_edits(self, x: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
        coords = np.asarray(x, dtype=np.float64)
        if coords.shape != (self.dim,) or not np.isfinite(coords).all():
            return None
        edits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name, entries in self._by_tensor.items():
            orig = self.originals[name]
            flat_orig = orig.ravel()
            idx_parts = []
            val_parts = []
            for j, block, base_slice, fallback in entries:
                c = float(coords[j])
                if c == 0.0:
                    continue
                if fallback is None:
                    updated = (1.0 + c) * base_slice.astype(np.float64)
                else:
                    updated = c * fallback.astype(np.float64)
                if not np.isfinite(updated).all():
                    return None
                clipped = np.clip(updated, -VALUE_BOUND, VALUE_BOUND).astype(orig.dtype)
                diff_mask = clipped != flat_orig[block.flat_indices]
                if np.any(diff_mask):
                    idx_parts.append(block.flat_indices[diff_mask])
                    val_parts.append(clipped[diff_mask])
            if idx_parts:
                edits[name] = (np.concatenate(idx_parts), np.concatenate(val_parts))
        return edits


class BayesianSubspaceFilter:
    """Scale-invariant Kalman/Bayesian subspace gradient estimator (BSZO, arXiv:2601.01452)."""

    def __init__(self, dim: int, prior_std: float = BSZO_PRIOR_STD):
        self.dim = int(dim)
        self.prior_var = float(prior_std * prior_std)
        self.mu = np.zeros(self.dim, dtype=np.float64)
        self.cov = self.prior_var * np.eye(self.dim, dtype=np.float64)
        self.noise_var = 0.05
        self.obs_scale: float | None = None
        self.n_obs = 0
        self.obs_since_move = 0

    def observe(self, direction: np.ndarray, raw_slope: float, raw_se: float | None = None) -> None:
        """Incorporate a finite-difference measurement (d, y) via Joseph-form Kalman update."""
        d = np.asarray(direction, dtype=np.float64)
        norm = float(np.linalg.norm(d))
        if norm < 1e-12 or not math.isfinite(raw_slope):
            return
        d = d / norm

        if self.obs_scale is None:
            cand = abs(raw_slope)
            if cand > 1e-12:
                self.obs_scale = cand
            elif raw_se is not None and math.isfinite(raw_se) and raw_se > 1e-12:
                self.obs_scale = raw_se
            else:
                return
        y = float(np.clip(raw_slope / self.obs_scale, -25.0, 25.0))

        # Residual-based adaptive observation noise update (BSZO Eq. 13).
        pred = float(d @ self.mu)
        resid = y - pred
        if self.n_obs == 0 and raw_se is not None and math.isfinite(raw_se) and raw_se > 0.0:
            se_norm = raw_se / self.obs_scale
            self.noise_var = float(np.clip(se_norm * se_norm, BSZO_NOISE_VAR_MIN, BSZO_NOISE_VAR_MAX))
        else:
            self.noise_var = float(
                np.clip(
                    (1.0 - BSZO_NOISE_EMA_ALPHA) * self.noise_var + BSZO_NOISE_EMA_ALPHA * (resid * resid),
                    BSZO_NOISE_VAR_MIN,
                    BSZO_NOISE_VAR_MAX,
                )
            )

        # Joseph-form Kalman update preserves exact symmetry and positive definiteness.
        sd = self.cov @ d
        s_scalar = self.noise_var + float(d @ sd)
        if s_scalar <= 1e-12 or not math.isfinite(s_scalar):
            return
        k_gain = sd / s_scalar
        self.mu = self.mu + k_gain * resid
        eye = np.eye(self.dim, dtype=np.float64)
        a_mat = eye - np.outer(k_gain, d)
        self.cov = a_mat @ self.cov @ a_mat.T + self.noise_var * np.outer(k_gain, k_gain)
        self.cov = 0.5 * (self.cov + self.cov.T)
        self.n_obs += 1
        self.obs_since_move += 1

    def on_move(self) -> None:
        """Inflate posterior uncertainty gently after moving the expansion center."""
        self.cov = self.cov + (BSZO_MOVE_INFLATE * self.prior_var) * np.eye(self.dim, dtype=np.float64)
        self.cov = 0.5 * (self.cov + self.cov.T)
        self.obs_since_move = 0

    def principal_uncertainty_direction(self, active_indices: list[int]) -> np.ndarray | None:
        """Principal eigenvector of posterior covariance on `active_indices` (BSZO Sec. 3.3)."""
        if len(active_indices) < 2:
            return None
        idx = np.asarray(active_indices, dtype=int)
        sub = self.cov[np.ix_(idx, idx)]
        eigvals, eigvecs = np.linalg.eigh(sub)
        if not np.isfinite(eigvecs).all():
            return None
        v_sub = eigvecs[:, -1].copy()
        pivot = int(np.argmax(np.abs(v_sub)))
        if v_sub[pivot] < 0.0:
            v_sub = -v_sub
        norm = float(np.linalg.norm(v_sub))
        if norm < 1e-12:
            return None
        v_full = np.zeros(self.dim, dtype=np.float64)
        v_full[idx] = v_sub / norm
        return v_full

    def propose_step(self, curv: np.ndarray, radii: np.ndarray) -> np.ndarray | None:
        """Curvature-damped Bayesian subspace ascent step."""
        if self.obs_scale is None or self.n_obs < 2:
            return None
        diag_std = np.sqrt(np.maximum(np.diag(self.cov), 1e-12))
        snr = np.abs(self.mu) / diag_std
        active = snr > BSZO_SNR_MIN
        if not np.any(active):
            return None
        max_mu = float(np.max(np.abs(self.mu[active])))
        if max_mu < 1e-12:
            return None
        step = np.zeros(self.dim, dtype=np.float64)
        for j in range(self.dim):
            if not active[j]:
                continue
            r = float(radii[j])
            c_norm = float(curv[j]) / self.obs_scale if math.isfinite(curv[j]) else 0.0
            if c_norm < -1e-6:
                newton = -self.mu[j] / c_norm
                step[j] = float(np.clip(newton, -r, r))
            else:
                step[j] = float(np.clip((self.mu[j] / max_mu) * r, -r, r))
        if float(np.max(np.abs(step))) < 1e-4:
            return None
        return step


def screening_guard_accepts(
    cand_gain: float,
    cand_se: float,
    parent_gain: float,
    parent_se: float,
    composed: bool,
) -> bool:
    """Scalar paired-SE guard preventing intact-control false positives & noisy parent swaps."""
    if not math.isfinite(cand_gain) or cand_gain <= 0.0:
        return False
    se_c = float(cand_se) if (math.isfinite(cand_se) and cand_se > 0.0) else 0.0
    se_p = float(parent_se) if (math.isfinite(parent_se) and parent_se > 0.0) else 0.0

    if not math.isfinite(parent_gain) or parent_gain <= 0.0:
        return True if se_c <= 0.0 else (cand_gain > EMPTY_LEADER_Z_MIN * se_c)

    if composed:
        margin = max(COMPOSED_REL_GAIN_MIN * abs(parent_gain), COMPOSED_SE_GAIN_MULT * max(se_c, se_p))
        if cand_gain <= parent_gain + margin:
            return False
        return True if se_c <= 0.0 else (cand_gain > COMPOSED_Z_MIN * se_c)

    margin = max(STANDALONE_REL_GAIN_MIN * abs(parent_gain), STANDALONE_SE_GAIN_MULT * se_c)
    if cand_gain <= parent_gain + margin:
        return False
    return True if se_c <= 0.0 else (cand_gain > STANDALONE_Z_MIN * se_c)


def _load_eval_per_example(api, summary: dict, arrays: dict, model_key: str) -> np.ndarray | None:
    """Retrieve per-example diagnostic scores from a charged fit-split evaluate pass."""
    keys = (f"{model_key}_per_example_score", "original_per_example_score", "edited_per_example_score")
    for key in keys:
        if key in arrays:
            return np.asarray(arrays[key], dtype=np.float64)
    pass_num = summary.get("pass")
    if pass_num is None:
        return None
    if hasattr(api, "load_pass"):
        try:
            data = api.load_pass(pass_num)
            for key in keys:
                if key in data:
                    return np.asarray(data[key], dtype=np.float64)
        except Exception:
            pass
    try:
        import wsp

        data = wsp.load_pass(pass_num)
        for key in keys:
            if key in data:
                return np.asarray(data[key], dtype=np.float64)
    except Exception:
        return None
    return None


def _spread(indices: np.ndarray, count: int) -> np.ndarray:
    arr = np.asarray(indices)
    if len(arr) <= count:
        return arr
    pos = np.linspace(0, len(arr) - 1, count, dtype=int)
    return arr[pos]


def _parabolic_peak(
    p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float]
) -> float | None:
    """1D quadratic maximizer from three distinct (x, score) points if strictly concave."""
    pts = sorted((p1, p2, p3), key=lambda kv: kv[0])
    (x1, y1), (x2, y2), (x3, y3) = pts
    if (x2 - x1) < 1e-6 or (x3 - x2) < 1e-6:
        return None
    denom = (x1 - x2) * (x1 - x3) * (x2 - x3)
    if abs(denom) < 1e-12:
        return None
    a = (x3 * (y2 - y1) + x2 * (y1 - y3) + x1 * (y3 - y2)) / denom
    b = (x3 * x3 * (y1 - y2) + x2 * x2 * (y3 - y1) + x1 * x1 * (y2 - y3)) / denom
    if not (math.isfinite(a) and math.isfinite(b)) or a >= -1e-9:
        return None
    peak = -b / (2.0 * a)
    if not math.isfinite(peak):
        return None
    return float(np.clip(peak, BOX_MIN, BOX_MAX))


def onset_bszo_refine(ep, seed: int, confirm_reserve: int = 1) -> dict:
    """Single residual-budget refinement stage: Peer-Role Onset Localization + BSZO."""
    rem = ep.cap - confirm_reserve - ep.passes
    time_rem = float(ep.api.usage().get("time_remaining_sec", 1500.0))
    if rem < 6 or time_rem < TIME_RESERVE_STAGE_SEC or len(ep.fit) < 4:
        return {"ran": False, "reason": "insufficient_residual_budget", "rem": int(rem)}

    parent_leader = ep.leader.copy() if ep.leader else {}
    parent_gain = float(ep.best[0]) if parent_leader else 0.0
    parent_se = float(getattr(ep, "best_se", 0.0)) if parent_leader else 0.0

    rem_edit_with_leader = ep.limit - edits_size(parent_leader)
    if parent_leader and rem_edit_with_leader >= max(64, int(0.25 * ep.limit)):
        base_ctx = parent_leader
        base_gain = parent_gain
        base_se = parent_se
        composed = True
        edit_budget = rem_edit_with_leader
        exclude_tensors = set(base_ctx.keys())
    else:
        base_ctx = {}
        base_gain = 0.0
        base_se = 0.0
        composed = False
        edit_budget = ep.limit
        exclude_tensors = set()

    if edit_budget <= 0:
        return {"ran": False, "reason": "no_edit_budget"}

    targets = candidate_modules(ep.info, exclude_tensors=exclude_tensors)
    tensor_specs = [(t["name"], tuple(int(s) for s in t["shape"])) for t in ep.info.get("tensors", [])]
    if not targets:
        return {"ran": False, "reason": "no_candidate_modules"}

    # --- Stage 1: Budgeted Reference-Free Peer-Role Onset Localization (2-3 fit calls) ---
    n_diag = (
        8
        if ep.objective in ("asr", "audio_reconstruction")
        else (16 if ep.objective in ("segmentation", "depth", "reconstruction", "denoising") else 32)
    )
    fit_sub = _spread(ep.fit, min(n_diag, len(ep.fit)))
    diag_model = "edited" if base_ctx else "original"
    ep.install(base_ctx)

    diag_calls = 0
    has_contrast = False
    if rem >= 10:
        summary, arrays = ep.call(
            {"type": "evaluate", "model": diag_model}, fit_sub, reserve=confirm_reserve + 4
        )
        diag_calls += 1
        per_ex = _load_eval_per_example(ep.api, summary, arrays, diag_model)
        if (
            per_ex is not None
            and len(per_ex) == len(fit_sub)
            and np.isfinite(per_ex).all()
            and float(np.max(per_ex) - np.min(per_ex)) > 1e-12
        ):
            order = np.argsort(per_ex, kind="stable")
            mid = len(fit_sub) // 2
            idx_bad = fit_sub[order[:mid]]
            idx_good = fit_sub[order[mid:]]
            has_contrast = True
        else:
            idx_good = fit_sub[::2]
            idx_bad = fit_sub[1::2]
    else:
        idx_good = fit_sub[::2]
        idx_bad = fit_sub[1::2]

    mod_names = [t.module_name for t in targets]
    read_req = {
        "type": "read",
        "model": diag_model,
        "modules": mod_names,
        "module_inputs": True,
        "outputs": False,
        "reduce": "channel_stats",
    }
    _, stats_good = ep.call(read_req, idx_good, reserve=confirm_reserve + 2)
    diag_calls += 1
    _, stats_bad = ep.call(read_req, idx_bad, reserve=confirm_reserve + 1)
    diag_calls += 1

    b_zo = ep.cap - confirm_reserve - ep.passes
    if b_zo < 2:
        return {"ran": True, "diag_calls": diag_calls, "zo_evals": 0, "reason": "no_zo_budget"}

    scored = score_onset_modules(targets, stats_good, stats_bad, has_contrast, orig_loader=ep.orig)
    k_max = min(MAX_SUBSPACE_DIM, max(2, (b_zo - 1) // 2))
    blocks = allocate_onset_blocks(scored, tensor_specs, exclude_tensors, edit_budget, seed, max_blocks=k_max)
    if not blocks:
        return {"ran": True, "diag_calls": diag_calls, "zo_evals": 0, "reason": "no_blocks"}

    originals = {b.tensor_name: ep.orig(b.tensor_name) for b in blocks}
    adapter = DisjointBlockAdapter(blocks, originals, seed)
    dim = adapter.dim

    _safe_log(
        ep,
        "round_00002_localization",
        composed=composed,
        base_gain=base_gain,
        diag_calls=diag_calls,
        zo_budget=b_zo,
        has_contrast=has_contrast,
        hooked_modules=len(targets),
        scored_modules=len(scored),
        top_modules=[
            {
                "module": s.target.module_name,
                "role": s.target.role_key,
                "score": round(s.mod_score, 4),
                "z_onset": round(s.z_onset, 4),
                "z_gain": round(s.z_gain, 4),
                "z_contrast": round(s.z_contrast, 4),
                "z_aw": round(s.z_aw, 4),
            }
            for s in scored[:6]
        ],
        blocks=[
            {
                "label": b.label,
                "tensor": b.tensor_name,
                "numel": b.numel,
                "hint_x": round(b.prior_hint_x, 4),
            }
            for b in blocks
        ],
        total_block_params=sum(b.numel for b in blocks),
    )

    # --- Stage 2: Scalar-Only Adaptive Bayesian Subspace ZO (BSZO + AdaLeZO) ---
    score_cache: dict[str, tuple[float, float, float]] = {}
    base_digest = edits_digest(base_ctx)
    score_cache[base_digest] = (base_gain, base_se, float(-ep.best[1]) if composed else base_se)
    distinct_digests: set[str] = set()
    zo_evals = 0
    cache_hits = 0
    tied_pairs = 0

    best_zo_gain = base_gain
    best_zo_se = base_se
    best_zo_nll = float(-ep.best[1]) if composed else base_se
    best_zo_edits = base_ctx
    best_zo_label = "base"

    def can_spend() -> bool:
        if ep.passes >= ep.cap - confirm_reserve:
            return False
        if float(ep.api.usage().get("time_remaining_sec", 1500.0)) < TIME_RESERVE_CALL_SEC:
            return False
        return True

    def eval_coords(coords: np.ndarray, label: str) -> tuple[float, float]:
        nonlocal zo_evals, cache_hits, best_zo_gain, best_zo_se, best_zo_nll, best_zo_edits, best_zo_label
        delta = adapter.to_edits(coords)
        if delta is None:
            return -math.inf, math.inf
        combined = {**base_ctx, **delta} if delta else base_ctx
        n_ed = edits_size(combined)
        if n_ed > ep.limit:
            return -math.inf, math.inf
        digest = edits_digest(combined)
        if delta:
            distinct_digests.add(digest)
        if digest in score_cache:
            cache_hits += 1
            gain, se_val, _ = score_cache[digest]
            return gain, se_val
        if not can_spend():
            return -math.inf, math.inf
        ep.install(combined)
        s, _ = ep.call({"type": "evaluate", "model": "both"}, ep.screen, reserve=confirm_reserve)
        zo_evals += 1
        p = s["paired"]
        raw_g = p.get("difference_edited_minus_original")
        raw_se = p.get("standard_error")
        gain = float(raw_g) if (raw_g is not None and math.isfinite(float(raw_g))) else -math.inf
        se_val = float(raw_se) if (raw_se is not None and math.isfinite(float(raw_se))) else 0.0
        raw_nll = s["edited"].get("nll", se_val)
        nll_val = float(raw_nll) if (raw_nll is not None and math.isfinite(float(raw_nll))) else se_val
        score_cache[digest] = (gain, se_val, nll_val)
        _safe_log(ep, "screen", proposal=label, gain=gain, se=se_val, edited=n_ed)
        if math.isfinite(gain) and (gain > best_zo_gain or (gain == best_zo_gain and nll_val < best_zo_nll)):
            best_zo_gain = gain
            best_zo_se = se_val
            best_zo_nll = nll_val
            best_zo_edits = combined
            best_zo_label = label
        return gain, se_val

    x = np.zeros(dim, dtype=np.float64)
    inc_gain = base_gain
    radii = np.full(dim, INIT_AXIS_RADIUS, dtype=np.float64)
    curv = np.zeros(dim, dtype=np.float64)
    sens = np.zeros(dim, dtype=np.float64)  # AdaLeZO per-block sensitivity rewards
    improved_coord = [False] * dim
    tied_coord = [False] * dim
    both_lost = [False] * dim
    tried_landmarks: list[set[str]] = [set() for _ in range(dim)]
    coord_hist: list[dict[float, float]] = [{0.0: base_gain} for _ in range(dim)]
    bszo = BayesianSubspaceFilter(dim)

    # Optional 1-call activation-RMS counter-scale prior probe when strong replicated anomaly exists.
    try:
        from solve import BudgetStop as _BudgetStop
    except ImportError:
        class _BudgetStop(Exception):
            pass

    try:
        hint_vec = np.array([b.prior_hint_x for b in blocks], dtype=np.float64)
        if float(np.max(np.abs(hint_vec))) >= 0.50 and b_zo >= 5 and can_spend():
            x_hint = np.clip(hint_vec, BOX_MIN, BOX_MAX)
            g_hint, se_hint = eval_coords(x_hint, "onset_rms_prior")
            if math.isfinite(g_hint) and g_hint > inc_gain:
                step_norm = float(np.linalg.norm(x_hint - x))
                if step_norm > 1e-9:
                    bszo.observe(x_hint - x, (g_hint - inc_gain) / step_norm, se_hint / step_norm)
                x = x_hint
                inc_gain = g_hint
                bszo.on_move()
                for j in range(dim):
                    coord_hist[j][round(float(x[j]), 4)] = g_hint
                    if abs(x[j]) > 1e-6:
                        improved_coord[j] = True

        def probe_axis(j: int, r: float, tag: str) -> bool:
            """Symmetric 2-point probe on coordinate j; updates Kalman filter, curvature & AdaLeZO."""
            nonlocal x, inc_gain, tied_pairs
            x0_j = float(x[j])
            xp_j = float(np.clip(x0_j + r, BOX_MIN, BOX_MAX))
            xm_j = float(np.clip(x0_j - r, BOX_MIN, BOX_MAX))
            xp = x.copy()
            xp[j] = xp_j
            xm = x.copy()
            xm[j] = xm_j

            gp, sep = eval_coords(xp, f"{tag}_b{j}_p") if abs(xp_j - x0_j) > 1e-6 else (inc_gain, base_se)
            gm, sem = eval_coords(xm, f"{tag}_b{j}_m") if abs(xm_j - x0_j) > 1e-6 else (inc_gain, base_se)

            if math.isfinite(gp):
                coord_hist[j][round(xp_j, 4)] = gp
            if math.isfinite(gm):
                coord_hist[j][round(xm_j, 4)] = gm

            span = xp_j - xm_j
            if span > 1e-6 and math.isfinite(gp) and math.isfinite(gm):
                slope = (gp - gm) / span
                e_j = np.zeros(dim, dtype=np.float64)
                e_j[j] = 1.0
                comb_se = (
                    math.sqrt(sep * sep + sem * sem) / span
                    if (math.isfinite(sep) and math.isfinite(sem))
                    else None
                )
                bszo.observe(e_j, slope, comb_se)
                sens[j] = max(sens[j] * 0.5, abs(slope))
                hp = xp_j - x0_j
                hm = x0_j - xm_j
                if hp > 1e-6 and hm > 1e-6 and math.isfinite(inc_gain):
                    curv[j] = (2.0 / (hp + hm)) * ((gp - inc_gain) / hp + (gm - inc_gain) / hm)

            if math.isfinite(gp) and math.isfinite(gm) and gp == gm:
                tied_pairs += 1

            if math.isfinite(gp) and gp > inc_gain and (not math.isfinite(gm) or gp >= gm):
                x, inc_gain = xp, gp
                improved_coord[j] = True
                tied_coord[j] = False
                both_lost[j] = False
                bszo.on_move()
                return True
            if math.isfinite(gm) and gm > inc_gain:
                x, inc_gain = xm, gm
                improved_coord[j] = True
                tied_coord[j] = False
                both_lost[j] = False
                bszo.on_move()
                return True

            if math.isfinite(gp) and math.isfinite(gm) and gp == gm == inc_gain:
                tied_coord[j] = True
                radii[j] = min(MAX_AXIS_RADIUS, radii[j] * 2.0)
            else:
                if math.isfinite(gp) and math.isfinite(gm) and gp < inc_gain and gm < inc_gain:
                    both_lost[j] = True
                radii[j] = max(MIN_AXIS_RADIUS, radii[j] * 0.5)
            return False

        # Phase 1: Full structured axis sweep (up to 2*d calls) building initial Kalman posterior.
        for j in range(dim):
            if not can_spend():
                break
            probe_axis(j, float(radii[j]), "bszo_init")

        # Phase 2: Iterative BSZO posterior steps, uncertainty-eigenvector probes & AdaLeZO refinement.
        for cycle in range(1, 14):
            if not can_spend():
                break
            evals_before = zo_evals

            # 2A. BSZO curvature-damped joint subspace step (+ 1-call extrapolation if it improves).
            step = bszo.propose_step(curv, radii)
            if step is not None and can_spend():
                x_bszo = np.clip(x + step, BOX_MIN, BOX_MAX)
                if float(np.max(np.abs(x_bszo - x))) > 1e-4:
                    g_bszo, se_bszo = eval_coords(x_bszo, f"bszo_joint_c{cycle}")
                    sn = float(np.linalg.norm(x_bszo - x))
                    if math.isfinite(g_bszo) and sn > 1e-9:
                        bszo.observe(x_bszo - x, (g_bszo - inc_gain) / sn, se_bszo / sn)
                    if math.isfinite(g_bszo) and g_bszo > inc_gain:
                        x, inc_gain = x_bszo, g_bszo
                        bszo.on_move()
                        if can_spend():
                            x_ext = np.clip(x + step, BOX_MIN, BOX_MAX)
                            if float(np.max(np.abs(x_ext - x))) > 1e-4:
                                g_ext, _ = eval_coords(x_ext, f"bszo_extrap_c{cycle}")
                                if math.isfinite(g_ext) and g_ext > inc_gain:
                                    x, inc_gain = x_ext, g_ext
                                    bszo.on_move()

            # 2B. BSZO principal posterior uncertainty direction probe on active subspace.
            active_idxs = [j for j in range(dim) if improved_coord[j]]
            if len(active_idxs) < 2:
                active_idxs = [j for j in range(dim) if improved_coord[j] or not both_lost[j]]
            v_unc = bszo.principal_uncertainty_direction(active_idxs)
            if v_unc is not None and can_spend():
                rho = float(np.median(radii[active_idxs]))
                xp = np.clip(x + rho * v_unc, BOX_MIN, BOX_MAX)
                xm = np.clip(x - rho * v_unc, BOX_MIN, BOX_MAX)
                delta_v = xp - xm
                span_v = float(np.linalg.norm(delta_v))
                if span_v > 1e-5:
                    gp, sep = eval_coords(xp, f"bszo_eig_c{cycle}_p")
                    gm, sem = eval_coords(xm, f"bszo_eig_c{cycle}_m") if can_spend() else (-math.inf, math.inf)
                    if math.isfinite(gp) and math.isfinite(gm):
                        if gp == gm:
                            tied_pairs += 1
                        comb_se = math.sqrt(sep * sep + sem * sem) / span_v
                        bszo.observe(delta_v, (gp - gm) / span_v, comb_se)
                    if math.isfinite(gp) and gp > inc_gain and (not math.isfinite(gm) or gp >= gm):
                        x, inc_gain = xp, gp
                        bszo.on_move()
                    elif math.isfinite(gm) and gm > inc_gain:
                        x, inc_gain = xm, gm
                        bszo.on_move()

            # 2C. AdaLeZO-prioritized block landmark probes & 1D parabolic / adaptive-radius refinement.
            diag_std = np.sqrt(np.maximum(np.diag(bszo.cov), 1e-12))
            priority = sorted(
                range(dim),
                key=lambda j: (
                    0 if improved_coord[j] else (1 if not both_lost[j] else 2),
                    -(sens[j] * float(diag_std[j])) if not both_lost[j] else 0.0,
                    -blocks[j].mod_score,
                    j,
                ),
            )
            for j in priority[: min(2, dim)]:
                if not can_spend():
                    break
                landmarks: list[tuple[str, float]] = []
                if (improved_coord[j] and x[j] < -0.15) or tied_coord[j] or (not both_lost[j] and bszo.mu[j] < -1e-6):
                    if "excise" not in tried_landmarks[j]:
                        landmarks.append(("excise", -1.0))     # alpha = 0.0
                    if "sign_flip" not in tried_landmarks[j]:
                        landmarks.append(("sign_flip", -2.0))  # alpha = -1.0
                elif (improved_coord[j] and x[j] > 0.25) or (not both_lost[j] and bszo.mu[j] > 1e-6):
                    if "boost4" not in tried_landmarks[j]:
                        landmarks.append(("boost4", 3.0))      # alpha = 4.0

                landmark_moved = False
                for lname, lval in landmarks[:1]:
                    if not can_spend():
                        break
                    tried_landmarks[j].add(lname)
                    if round(lval, 4) in coord_hist[j]:
                        continue
                    x_try = x.copy()
                    x_try[j] = lval
                    g_try, se_try = eval_coords(x_try, f"bszo_b{j}_{lname}")
                    coord_hist[j][round(lval, 4)] = g_try
                    if math.isfinite(g_try) and abs(lval - x[j]) > 1e-6:
                        e_j = np.zeros(dim, dtype=np.float64)
                        e_j[j] = 1.0
                        slope = (g_try - inc_gain) / (lval - x[j])
                        bszo.observe(e_j, slope, se_try / abs(lval - x[j]))
                        sens[j] = max(sens[j], abs(slope))
                    if math.isfinite(g_try) and g_try > inc_gain:
                        x, inc_gain = x_try, g_try
                        improved_coord[j] = True
                        tied_coord[j] = False
                        both_lost[j] = False
                        bszo.on_move()
                        landmark_moved = True

                # 1D parabolic peak refinement if >= 3 finite points collected for block j.
                if not landmark_moved and improved_coord[j] and can_spend():
                    fpts = [(k, v) for k, v in coord_hist[j].items() if math.isfinite(v)]
                    if len(fpts) >= 3:
                        top3 = sorted(fpts, key=lambda kv: -kv[1])[:3]
                        peak = _parabolic_peak(top3[0], top3[1], top3[2])
                        if peak is not None and all(abs(peak - k) > 0.05 for k, _ in fpts):
                            x_try = x.copy()
                            x_try[j] = peak
                            g_try, _ = eval_coords(x_try, f"bszo_b{j}_parab_c{cycle}")
                            coord_hist[j][round(peak, 4)] = g_try
                            if math.isfinite(g_try) and g_try > inc_gain:
                                x, inc_gain = x_try, g_try
                                bszo.on_move()
                                continue

                if can_spend():
                    probe_axis(j, float(radii[j]), f"bszo_ref_c{cycle}")

            if zo_evals == evals_before:
                break
    except _BudgetStop:
        pass

    # --- Stage 3: Scalar Paired-SE Screening Guard before Updating Parent Leader ---
    adopted = False
    if best_zo_edits and best_zo_edits is not base_ctx and screening_guard_accepts(
        best_zo_gain, best_zo_se, parent_gain, parent_se, composed
    ):
        ep.leader = best_zo_edits
        ep.name = "round00002:" + best_zo_label
        ep.best = (best_zo_gain, -best_zo_nll, -edits_size(best_zo_edits))
        ep.best_se = best_zo_se
        adopted = True

    summary_out = {
        "ran": True,
        "composed": composed,
        "diag_calls": diag_calls,
        "zo_evals": zo_evals,
        "cache_hits": cache_hits,
        "tied_pairs": tied_pairs,
        "distinct_feasible_proposals": len(distinct_digests),
        "blocks": dim,
        "parent_gain": parent_gain,
        "best_zo_gain": best_zo_gain,
        "best_zo_se": best_zo_se,
        "adopted": adopted,
        "leader": ep.name,
    }
    _safe_log(ep, "round_00002_bszo_done", **summary_out)
    return summary_out


def run_round_00002(api, seed: int = 1, max_passes: int = MAX_PASSES_HARD) -> dict:
    """Frozen parent `moment-zo` policy + residual-budget Peer-Role Onset BSZO stage."""
    from adaptive import (
        Episode,
        branch_gates,
        classifier,
        moments as bn_moments,
        residual_groups,
        size,
        structural_priors,
    )
    from alignment import dual_encoder, metric_readout, symmetries
    from calibrated import dense_repairs, token_repairs
    from experiment import head_layout
    import fewshot
    from joint import scale_outliers
    from moment_repair import moments as moment_proposals
    from proposals import embedding_anchor, peer_norms
    from solve import BudgetStop, spread
    from speech import ctc
    from structural import residual_bypass_candidates, structural_candidates

    class TrackedEpisode(Episode):
        def __init__(self, api_obj, seed_val, max_p):
            super().__init__(api_obj, seed_val, max_p)
            self.best_se = 0.0

        def assess(self, label, edits):
            if not edits or size(edits) > self.limit:
                return None
            self.install(edits)
            s, _ = self.call(dict(type="evaluate", model="both"), self.screen)
            p = s["paired"]
            raw_g = p.get("difference_edited_minus_original")
            raw_se = p.get("standard_error")
            if raw_g is None or not math.isfinite(float(raw_g)):
                return None
            gain = float(raw_g)
            se_val = float(raw_se) if (raw_se is not None and math.isfinite(float(raw_se))) else 0.0
            raw_nll = s["edited"].get("nll", se_val)
            nll_or_se = float(raw_nll) if (raw_nll is not None and math.isfinite(float(raw_nll))) else se_val
            value = (gain, -nll_or_se, -size(edits))
            _safe_log(self, "screen", proposal=label, gain=gain, se=se_val, edited=size(edits))
            if gain > 0 and value > self.best:
                self.best, self.name, self.leader = value, label, edits
                self.best_se = se_val
            return value

    ep = TrackedEpisode(api, seed, min(MAX_PASSES_HARD, int(max_passes)))
    ep.margin_search = True
    _safe_log(
        ep,
        "round_00002_config",
        method="moment_plus_onset_bszo",
        track="structure_informed_zo",
        max_subspace_dim=MAX_SUBSPACE_DIM,
        box=[BOX_MIN, BOX_MAX],
        init_axis_radius=INIT_AXIS_RADIUS,
        bszo_prior_std=BSZO_PRIOR_STD,
        bszo_noise_ema_alpha=BSZO_NOISE_EMA_ALPHA,
        empty_leader_z_min=EMPTY_LEADER_Z_MIN,
        composed_z_min=COMPOSED_Z_MIN,
        cap=ep.cap,
        edit_limit=ep.limit,
    )

    layout = None
    if ep.objective == "classification":
        try:
            layout = head_layout(ep.info)
        except ValueError:
            pass
    try:
        if min(len(ep.fit), len(ep.screen), len(ep.check)) < 2:
            raise BudgetStop
        priors = bn_moments(ep) + symmetries(ep) + structural_priors(ep)
        additional = moment_proposals(ep)
        ep.log("moment_proposals", count=len(additional))
        priors = additional[:6] + priors
        # Evaluate a pure interface repair before choosing any internal edit.
        if layout:
            classifier(ep, {}, layout)
        elif ep.objective == "asr":
            if "decoder_input_ids" in ep.info["dev_fields"]:
                token_repairs(ep, {})
            else:
                ctc(ep)
        elif ep.objective == "similarity":
            metric_readout(ep)
        elif ep.objective == "classification":
            dual_encoder(ep)
        elif ep.objective in (
            "denoising",
            "reconstruction",
            "audio_reconstruction",
            "segmentation",
            "depth",
        ):
            dense_repairs(ep, {})
        elif ep.objective in (
            "masked_lm",
            "lm",
            "next_token",
            "ner",
            "rtd",
            "translation",
            "ocr",
            "summarization",
        ):
            token_repairs(ep, {})
        ep.install({})
        structural = structural_candidates(
            ep.info, ep.read, np.array_split(spread(ep.fit, 64), 2), ep.orig
        )
        gates = residual_groups(ep) + branch_gates(ep)
        initial = [
            (c.label, ep.candidate(c))
            for c in [*structural[:4], *residual_bypass_candidates(ep.info)[:3]]
        ]
        norms = scale_outliers(ep.info, ep.store)
        anchored = peer_norms(ep.info, ep.orig) + embedding_anchor(ep.info, ep.orig)
        candidates = (
            priors + [(c.label, ep.candidate(c)) for c in anchored[:3]] + initial
        )
        candidates += gates[:6] + [(c.label, ep.candidate(c)) for c in norms[:7]]
        if len(priors) >= 2:
            paired = {}
            for _, parts in priors[:4]:
                if (
                    not paired.keys().isdisjoint(parts)
                    or size(paired) + size(parts) > ep.limit
                ):
                    continue
                paired.update(parts)
            if paired and len(paired) > max(len(d) for _, d in priors[:4]):
                candidates.insert(1, ("paired structural hypothesis", paired))
        limit = ep.cap - (12 if layout else 6)
        ranked = []
        for name, edits in candidates:
            if ep.passes >= limit:
                break
            value = ep.assess(name, edits)
            if value is not None:
                ranked.append((value, name, edits))
        ranked.sort(key=lambda x: x[0], reverse=True)
        combined = {}
        for value, name, edits in ranked[:5]:
            if (
                not combined.keys().isdisjoint(edits)
                or size(combined) + size(edits) > ep.limit
            ):
                continue
            combined = {**combined, **edits}
            if len(combined) > len(edits):
                score = ep.assess("joint internal repairs including " + name, combined)
                if score is not None and score[0] < value[0]:
                    break
        if layout:
            contexts = [edits for _, _, edits in ranked[:3]]
            for repairs in contexts:
                if ep.passes + 3 < ep.cap:
                    classifier(ep, repairs, layout)
        elif (
            ep.passes + 5 < ep.cap
            and ranked
            and ranked[0][0][0] > 0
            and ep.objective
            in (
                "denoising",
                "reconstruction",
                "audio_reconstruction",
                "segmentation",
                "depth",
            )
        ):
            dense_repairs(ep, ranked[0][2])

        # --- Round 00002 single change: Residual-budget Peer-Role Onset + BSZO ---
        confirm_reserve = (
            max(1, (len(ep.check) + 383) // 384)
            if getattr(ep, "shot_quality", 0) > max(ep.best[0], 0)
            else 1
        )
        onset_bszo_refine(ep, seed=seed, confirm_reserve=confirm_reserve)
    except BudgetStop:
        pass

    accepted = False
    try:
        if (
            getattr(ep, "shot_quality", 0) > max(ep.best[0], 0)
            and ep.passes + (len(ep.check) + 383) // 384 <= ep.cap
        ):
            accepted = fewshot.confirm(ep)
        elif ep.leader:
            ep.install(ep.leader)
            s, _ = ep.call(dict(type="evaluate", model="both"), ep.check, reserve=0)
            paired = s["paired"]
            diff = paired.get("difference_edited_minus_original")
            se = paired.get("standard_error")
            accepted = bool(
                diff is not None
                and se is not None
                and math.isfinite(float(diff))
                and math.isfinite(float(se))
                and float(diff) > 2.0 * float(se)
            )
            _safe_log(ep, "locked_confirmation", proposal=ep.name, accepted=accepted, **paired)
    except BudgetStop:
        pass
    finally:
        if not accepted:
            ep.install({})
    usage = api.usage()
    outcome = dict(
        accepted=accepted,
        forwards=usage["forward_passes_used"],
        edited_params=usage["edited_params"],
    )
    ep.log("finish", **outcome)
    return outcome
