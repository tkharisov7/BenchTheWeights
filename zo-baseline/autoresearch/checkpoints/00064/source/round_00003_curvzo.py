"""Round 00003 challenger: Reference-Free Activation-Shift Localization + Block-Wise CurvZO.

Single coherent change on top of frozen parent `baselines/zo/moment-zo.pyz`:
Preserves the parent's entire interface, BN moment/margin, structural, and head-refit
pipeline verbatim. Whenever >= 6 pre-confirmation forward passes remain inside the strict
49-call ceiling, runs one residual-budget repair stage combining two fresh primary sources:

  1. Reference-Free Peer-Role Activation Shift Index (RF-ASI), adapted without a clean
     reference checkpoint from BARE-AI (Rahaman et al., arXiv:2610.08739, Oct 2026) using
     2-3 charged `fit`-split forward passes (`1 evaluate` when budget >= 10 + `2 read`
     with `reduce="channel_stats"`). Scores parameterized Conv/Linear/Norm modules via:
       - Peer-role Median/MAD z-score of input-to-output log-RMS gain (works on ALL
         architectures including 3D Conv1d `[N, C, L]` where `channel_stats` reduces to
         length `L`),
       - First-onset dispersion innovation (suppresses downstream echoes of upstream faults),
       - Good-vs-bad activation variance/mean shift across high- vs. low-scoring fit halves,
       - BF16-rounding-invariant channel weight-RMS fallback when `channel_stats` is not
         channel-aligned (e.g. Conv1d).
  2. Block-Wise Adaptive Curvature-Guided Sparse Zeroth-Order Optimization (CurvZO;
     Wang, Chen & Tang, ICML 2026, PMLR v306 / arXiv:2603.21725, Sec. 3.1-3.5) over up to
     K <= 6 strictly disjoint localized multiplicative blocks PLUS (when composing on a
     compact parent leader) 1 zero-extra-edit-cost parent-delta coupling coordinate
     `W_base(x_ctx) = W_0 + (1 + x_ctx) * (W_parent - W_0)` that decouples internal
     repair from prior readout compensation.
     Driven strictly by scalar paired screening scores (`evaluate(model="both")` on
     `ep.screen`), tracking online block curvature scores S_i, variance-minimizing sparse
     sampling probabilities pi_i proportional to sqrt(S_i), adaptive active-support budget
     B_t from effective support size d_eff and normalized Shannon entropy H, Horvitz-
     Thompson debiased gradient estimates, tie-expanding / loss-shrinking block radii,
     and discrete fault-landmark probes (excision alpha=0, sign-flip alpha=-1, boost alpha=4).
  3. Strict scalar paired-SE screening guard protecting intact controls (zero false
     nominations) and existing strong parent leaders, followed by the parent's unmodified
     single locked > 2*SE confirmation on untouched `ep.check`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re

import numpy as np


# Hard episode & safety bounds (same frozen policy for every task).
MAX_PASSES_HARD = 49
VALUE_BOUND = 1e4
TIME_RESERVE_STAGE_SEC = 20.0
TIME_RESERVE_CALL_SEC = 14.0

# Coordinate box: multiplier alpha = 1 + x in [-1.5, 5.0] covers exact sign-flip (-1.0),
# exact excision (0.0), and exact 0.25x->4.0x gain inversion (+4.0).
BOX_MIN = -2.5
BOX_MAX = 4.0
INIT_BLOCK_RADIUS = 0.65
MIN_BLOCK_RADIUS = 0.08
MAX_BLOCK_RADIUS = 2.0
ZERO_BLOCK_SCALE = 0.1

# Localization & block-allocation constants.
MIN_RESIDUAL_BUDGET = 6
MIN_CONTRAST_BUDGET = 10
MAX_LOCALIZED_BLOCKS = 6
MAX_SPLIT_MODULES = 2
OUTLIER_LOG_DEV_MIN = 0.85
HINT_LOG_DEV_MIN = 0.70

# CurvZO constants (Wang, Chen & Tang, ICML 2026 / PMLR v306, Sec. 3.1-3.5).
CURVZO_EMA_BETA = 0.35
CURVZO_ALPHA = 0.50
CURVZO_B_MIN = 1.0
CURVZO_B_MAX = 3.0
CURVZO_PI_MIN = 0.05

# Scalar paired-SE screening guard constants (intact-control safety + parent protection).
EMPTY_LEADER_Z_MIN = 2.00
COMPOSED_Z_MIN = 1.50
COMPOSED_REL_GAIN_MIN = 0.02
COMPOSED_SE_GAIN_MULT = 0.35
STANDALONE_Z_MIN = 2.00
STANDALONE_REL_GAIN_MIN = 0.05
STANDALONE_SE_GAIN_MULT = 0.50


@dataclass(frozen=True)
class ModuleTarget:
    """Mapping from a parameterized module to its editable weight tensor and output axis."""

    module_name: str
    module_type: str
    peer_group: str  # "conv" | "linear" | "norm"
    role_key: str
    tensor_name: str
    shape: tuple[int, ...]
    out_axis: int
    is_weight_norm: bool
    order: int


@dataclass(frozen=True)
class ScoredModule:
    """Precision-invariant Reference-Free Activation Shift Index summary for one module."""

    target: ModuleTarget
    rf_asi: float
    z_gain: float
    z_disp: float
    z_shift: float
    signed_gain_dev: float
    channel_outlier: np.ndarray       # a_c >= 0
    channel_signed_delta: np.ndarray  # signed channel log-RMS deviation
    channel_score: np.ndarray         # s_c = a_c + d_c
    channel_aligned: bool


@dataclass(frozen=True)
class IndexBlock:
    """One disjoint set of flat element indices inside a single editable parameter tensor."""

    tensor_name: str
    shape: tuple[int, ...]
    flat_indices: np.ndarray  # sorted unique int32 flat indices
    label: str
    rf_asi: float = 0.0
    prior_hint_x: float = 0.0
    is_parent_coupling: bool = False

    @property
    def numel(self) -> int:
        return int(len(self.flat_indices))


def edits_size(edits: dict[str, tuple[np.ndarray, np.ndarray]]) -> int:
    return sum(len(item[0]) for item in edits.values())


def edits_digest(edits: dict[str, tuple[np.ndarray, np.ndarray]]) -> str:
    """Canonical SHA-256 digest of realized sparse weight edits for exact caching."""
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
    """Mask interior numeric layer indices with '#' while preserving leaf sublayer roles."""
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
    """Identify parameterized compute/norm modules eligible for RF-ASI localization."""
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
            is_wn = True
        else:
            wname = name + ".weight"
            if wname not in shapes:
                continue
            tname = wname
            is_wn = False
            out_axis = 1 if (mtype == "Conv1D" or "Transpose" in mtype) else 0

        if tname in seen_tensors or tname in excluded:
            continue
        shape = shapes[tname]
        if len(shape) <= out_axis or shape[out_axis] < 2:
            continue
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


def _replicated_channel_log_dev(e_g: np.ndarray, e_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sign-replicated within-layer channel log-RMS deviation across both diagnostic halves."""
    lg_g = np.log(e_g)
    lg_b = np.log(e_b)
    dg = lg_g - float(np.median(lg_g))
    db = lg_b - float(np.median(lg_b))
    same_sign = (dg * db) > 0.0
    mag = np.where(same_sign, np.minimum(np.abs(dg), np.abs(db)), 0.0)
    signed = np.where(same_sign, np.sign(dg) * mag, 0.0)
    return mag, signed


def _weight_channel_log_dev(weight: np.ndarray, out_axis: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Precision-invariant (BF16-stable) per-channel log-RMS weight deviation fallback for Conv1d."""
    w = np.asarray(weight, dtype=np.float64)
    if w.ndim < 1 or out_axis >= w.ndim or not np.isfinite(w).all():
        return None
    moved = np.moveaxis(w, out_axis, 0)
    if moved.ndim == 1:
        rms = np.abs(moved) + 1e-6
    else:
        rms = np.sqrt(np.mean(moved * moved, axis=tuple(range(1, moved.ndim)))) + 1e-6
    lr = np.log(rms)
    signed = lr - float(np.median(lr))
    return np.abs(signed), signed


def score_rf_asi_modules(
    targets: list[ModuleTarget],
    stats_good: dict[str, np.ndarray],
    stats_bad: dict[str, np.ndarray],
    has_contrast: bool,
    orig_loader=None,
) -> list[ScoredModule]:
    """Compute Reference-Free Activation Shift Index (RF-ASI) across all eligible modules."""
    measured = []
    gain_raw: dict[int, float] = {}
    disp_raw: dict[int, float] = {}
    shift_raw: dict[int, float] = {}
    roles: dict[int, tuple[str, str]] = {}
    groups: dict[int, str] = {}

    for i, target in enumerate(targets):
        m = target.module_name
        keys = (m + ":out:mean", m + ":out:var")
        if not all(k in stats_good and k in stats_bad for k in keys):
            continue
        mu_g = np.asarray(stats_good[m + ":out:mean"], dtype=np.float64)
        var_g = np.asarray(stats_good[m + ":out:var"], dtype=np.float64)
        mu_b = np.asarray(stats_bad[m + ":out:mean"], dtype=np.float64)
        var_b = np.asarray(stats_bad[m + ":out:var"], dtype=np.float64)
        if (
            mu_g.ndim != 1
            or len(mu_g) < 1
            or mu_g.shape != mu_b.shape
            or var_g.shape != mu_g.shape
            or var_b.shape != mu_g.shape
            or not (
                np.isfinite(mu_g).all()
                and np.isfinite(var_g).all()
                and np.isfinite(mu_b).all()
                and np.isfinite(var_b).all()
            )
        ):
            continue

        c_out = target.shape[target.out_axis]
        sd_g = np.sqrt(np.maximum(var_g, 0.0) + 1e-6)
        sd_b = np.sqrt(np.maximum(var_b, 0.0) + 1e-6)
        e_g = np.sqrt(mu_g * mu_g + np.maximum(var_g, 0.0) + 1e-6)
        e_b = np.sqrt(mu_b * mu_b + np.maximum(var_b, 0.0) + 1e-6)
        e_out = 0.5 * (e_g + e_b)

        # Layer input-to-output log-RMS gain works even for 3D Conv1d [N, C, L] activations.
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
                gain_raw[i] = math.log(
                    (float(np.median(e_out)) + 1e-5) / (float(np.median(ein)) + 1e-5)
                )
                if len(ein_g) >= 2:
                    a_in, _ = _replicated_channel_log_dev(ein_g, ein_b)
                    d_in = float(np.quantile(a_in, 0.90))

        aligned = len(mu_g) == c_out
        if aligned:
            a_c, signed_a_c = _replicated_channel_log_dev(e_g, e_b)
            d_out = float(np.quantile(a_c, 0.90))
            # First-onset dispersion innovation: downweights downstream echoes of upstream faults.
            disp_raw[i] = max(0.0, d_out - 0.7 * d_in)
            if has_contrast:
                vdiff = np.abs(np.log(sd_b / sd_g))
                pooled_sd = np.sqrt(0.5 * (sd_g * sd_g + sd_b * sd_b)) + 1e-5
                mdiff = np.abs(mu_b - mu_g) / pooled_sd
                d_c = np.clip(vdiff + 0.5 * mdiff, 0.0, 10.0)
                shift_raw[i] = float(np.quantile(d_c, 0.90))
            else:
                d_c = np.zeros(c_out, dtype=np.float64)
        else:
            # 3D Conv1d `[N, C, L]` fallback: channel stats returned length `L`; keep activation
            # gain_raw[i] and compute precision-invariant weight-channel RMS dispersion.
            a_c = np.zeros(c_out, dtype=np.float64)
            signed_a_c = np.zeros(c_out, dtype=np.float64)
            d_c = np.zeros(c_out, dtype=np.float64)
            if orig_loader is not None and int(math.prod(target.shape)) <= 4_000_000:
                try:
                    w = orig_loader(target.tensor_name)
                    res = _weight_channel_log_dev(w, target.out_axis)
                    if res is not None and len(res[0]) == c_out:
                        a_c, signed_a_c = res
                        disp_raw[i] = 0.5 * float(np.quantile(a_c, 0.90))
                except Exception:
                    pass
            if i not in disp_raw and i not in gain_raw:
                continue

        roles[i] = (target.role_key, target.peer_group)
        groups[i] = target.peer_group
        measured.append((i, target, a_c, signed_a_c, d_c, aligned))

    if not measured:
        return []

    z_gain, gain_dev = _hierarchical_peer_zscores(gain_raw, roles, groups, floor=0.25, two_sided=True)
    z_disp, _ = _hierarchical_peer_zscores(disp_raw, roles, groups, floor=0.25, two_sided=False)
    z_shift, _ = (
        _hierarchical_peer_zscores(shift_raw, roles, groups, floor=0.15, two_sided=False)
        if has_contrast
        else ({}, {})
    )

    scored: list[ScoredModule] = []
    for i, target, a_c, signed_a_c, d_c, aligned in measured:
        zg = z_gain.get(i, 0.0)
        zd = z_disp.get(i, 0.0)
        zs = z_shift.get(i, 0.0)
        scored.append(
            ScoredModule(
                target=target,
                rf_asi=zg + zd + zs,
                z_gain=zg,
                z_disp=zd,
                z_shift=zs,
                signed_gain_dev=gain_dev.get(i, 0.0),
                channel_outlier=a_c,
                channel_signed_delta=signed_a_c,
                channel_score=a_c + d_c,
                channel_aligned=aligned,
            )
        )
    scored.sort(key=lambda item: (-item.rf_asi, item.target.order))
    return scored


def _compute_prior_hint(
    signed_deltas: np.ndarray, signed_gain_dev: float, is_outlier_block: bool
) -> float:
    """Multiplicative counter-scale hint when strong replicated log-RMS shift exists."""
    if is_outlier_block and len(signed_deltas) > 0:
        med = float(np.median(signed_deltas))
        if abs(med) >= HINT_LOG_DEV_MIN:
            return float(np.clip(math.exp(-med) - 1.0, -0.95, 3.0))
    if abs(signed_gain_dev) >= 0.90:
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
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 30031]))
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


def allocate_curvzo_blocks(
    scored_modules: list[ScoredModule],
    tensors: list[tuple[str, tuple[int, ...]]],
    exclude_tensors: set[str],
    limit: int,
    seed: int,
    max_blocks: int = MAX_LOCALIZED_BLOCKS,
) -> list[IndexBlock]:
    """Allocate up to `max_blocks` strictly disjoint RF-ASI localized blocks within `limit`."""
    if limit <= 0 or max_blocks <= 0:
        return []
    target_n = min(int(max_blocks), int(limit))
    blocks: list[IndexBlock] = []
    used_tensors = set(exclude_tensors)
    remaining = int(limit)
    split_count = 0

    for idx_m, item in enumerate(scored_modules):
        slots_left = target_n - len(blocks)
        if slots_left <= 0 or remaining <= 0:
            break
        t = item.target
        if t.tensor_name in used_tensors:
            continue
        numel = int(math.prod(t.shape))
        c_out = t.shape[t.out_axis]
        elems_per_ch = numel // c_out
        next_asi = scored_modules[idx_m + 1].rf_asi if (idx_m + 1) < len(scored_modules) else 0.0
        structural_asi = item.z_gain + item.z_disp
        if structural_asi >= 3.0 and item.rf_asi >= 1.8 * max(next_asi, 0.5):
            share = 0.75
        elif structural_asi >= 2.5:
            share = 0.55
        else:
            share = 0.40
        cap = remaining if slots_left == 1 else min(
            remaining, max(remaining // slots_left, int(remaining * share))
        )
        if elems_per_ch > cap and elems_per_ch <= remaining:
            cap = elems_per_ch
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
                    item.rf_asi,
                    hint_out,
                )
                b_comp = IndexBlock(
                    t.tensor_name,
                    t.shape,
                    channel_flat_indices(t.shape, t.out_axis, comp_ch),
                    f"{t.module_name}[rest:{len(comp_ch)}/{c_out}]",
                    item.rf_asi * 0.9,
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
            item.rf_asi,
            hint,
        )
        blocks.append(blk)
        remaining -= blk.numel
        used_tensors.add(t.tensor_name)

    # Only fall back to shape-and-seed random tensors if RF-ASI yielded fewer than 2 blocks.
    if len(blocks) < min(2, target_n) and remaining > 0:
        blocks.extend(
            _fallback_blocks(tensors, used_tensors, remaining, seed, min(2, target_n) - len(blocks))
        )

    return blocks


class CoupledBlockAdapter:
    """Multiplicative adapter on disjoint localized blocks + optional zero-cost parent coupling.

    For localized block j: w_j(x_j) = clip((1 + x_j) * w_j^(0), -1e4, 1e4).
    For the optional parent-coupling coordinate x_ctx (at index dim - 1 when composing):
      w_parent(x_ctx) = clip(w_0 + (1 + x_ctx) * (w_parent - w_0), -1e4, 1e4)
    touching strictly a subset of `base_ctx`'s already-accounted indices (0 extra edits!).
    """

    def __init__(
        self,
        blocks: list[IndexBlock],
        originals: dict[str, np.ndarray],
        seed: int,
        base_ctx: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    ):
        self.blocks = list(blocks)
        self.base_ctx = base_ctx or {}
        self.has_coupling = bool(self.base_ctx)
        self.coupling_idx = len(self.blocks) if self.has_coupling else None
        self.dim = len(self.blocks) + (1 if self.has_coupling else 0)
        self.originals = originals

        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 30032]))
        self._by_tensor: dict[str, list[tuple[int, IndexBlock, np.ndarray, np.ndarray | None]]] = {}
        for j, block in enumerate(self.blocks):
            orig = originals[block.tensor_name]
            base_slice = orig.ravel()[block.flat_indices].astype(np.float32, copy=True)
            norm = float(np.linalg.norm(base_slice.astype(np.float64)))
            if norm > 1e-12:
                fallback = None
            else:
                signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=block.numel)
                fallback = (ZERO_BLOCK_SCALE * signs).astype(np.float32)
            self._by_tensor.setdefault(block.tensor_name, []).append((j, block, base_slice, fallback))

        # Precompute base_ctx deltas for zero-extra-edit-cost coupling coordinate.
        self._ctx_parts: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.dtype]] = {}
        for name, (ids, vals) in self.base_ctx.items():
            orig = originals[name]
            ids_i32 = np.ascontiguousarray(ids, dtype=np.int32)
            orig_vals = orig.ravel()[ids_i32].astype(np.float64, copy=True)
            delta_vals = vals.astype(np.float64) - orig_vals
            self._ctx_parts[name] = (ids_i32, orig_vals, delta_vals, orig.dtype)

    def to_edits(self, x: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
        coords = np.asarray(x, dtype=np.float64)
        if coords.shape != (self.dim,) or not np.isfinite(coords).all():
            return None
        edits: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        # 1. Parent context (scaled by 1 + x_ctx when coupling coordinate is present).
        if self.has_coupling:
            c_ctx = float(coords[self.coupling_idx])
            scale = 1.0 + c_ctx
            if abs(c_ctx) <= 1e-12:
                edits.update(self.base_ctx)
            elif abs(scale) > 1e-12:
                for name, (ids_i32, orig_vals, delta_vals, dtype) in self._ctx_parts.items():
                    updated = orig_vals + scale * delta_vals
                    if not np.isfinite(updated).all():
                        return None
                    clipped = np.clip(updated, -VALUE_BOUND, VALUE_BOUND).astype(dtype)
                    orig_typed = orig_vals.astype(dtype)
                    diff_mask = clipped != orig_typed
                    if np.any(diff_mask):
                        edits[name] = (ids_i32[diff_mask], clipped[diff_mask])

        # 2. Disjoint localized multiplicative blocks.
        for name, entries in self._by_tensor.items():
            orig = self.originals[name]
            flat_orig = orig.ravel()
            idx_parts = []
            val_parts = []
            for j, block, base_slice, fallback in entries:
                c = float(coords[j])
                if abs(c) <= 1e-12:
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


class BlockCurvZOTracker:
    """Online block-wise CurvZO tracker (Wang, Chen & Tang, ICML 2026 / PMLR v306, Sec. 3.1-3.5).

    Tracks energy-normalized block curvature scores `S_i` (Eq. 8 & Eq. 27), computes
    variance-minimizing sampling probabilities `pi_i proportional to sqrt(S_i)` (Sec. 3.2),
    and adapts active block budget `B_t` via effective support size `d_eff` and normalized
    Shannon entropy `H` (Eqs. 18-20).
    """

    def __init__(
        self,
        dim: int,
        beta: float = CURVZO_EMA_BETA,
        alpha: float = CURVZO_ALPHA,
        b_min: float = CURVZO_B_MIN,
        b_max: float = CURVZO_B_MAX,
        pi_min: float = CURVZO_PI_MIN,
    ):
        self.dim = int(dim)
        self.beta = float(beta)
        self.alpha = float(alpha)
        self.b_min = float(min(b_min, self.dim))
        self.b_max = float(min(b_max, self.dim))
        self.pi_min = float(pi_min)
        self.scores = np.zeros(self.dim, dtype=np.float64)
        self.initialized = np.zeros(self.dim, dtype=bool)
        self.ht_grad = np.zeros(self.dim, dtype=np.float64)
        self.updates = 0

    def observe(
        self,
        direction: np.ndarray,
        delta: float,
        probs: np.ndarray | None = None,
    ) -> np.ndarray:
        """Update block curvature scores (Eq. 27 & Eq. 8) and Horvitz-Thompson gradient (Eq. 28)."""
        v = np.asarray(direction, dtype=np.float64)
        v_sq = v * v
        v_norm_sq = float(np.sum(v_sq))
        if v_norm_sq <= 1e-18 or not math.isfinite(delta):
            return np.zeros(self.dim, dtype=np.float64)

        # CurvZO Eq. (27): energy-normalized Fisher-diagonal block curvature score s_tilde_i.
        # Tracks E[g_i^2], naturally suppressing healthy layers sitting at a symmetric local optimum (g_i ~= 0).
        s_tilde = (v_sq / v_norm_sq) * float(delta * delta)

        active = v_sq > 1e-18
        for i in np.flatnonzero(active):
            if not self.initialized[i]:
                self.scores[i] = float(s_tilde[i])
                self.initialized[i] = True
            else:
                # CurvZO Eq. (8): EMA smoothing.
                self.scores[i] = (1.0 - self.beta) * self.scores[i] + self.beta * float(s_tilde[i])

        # CurvZO Eq. (28): Horvitz-Thompson debiased block gradient estimate.
        u = v / math.sqrt(v_norm_sq)
        pi = (
            np.clip(np.asarray(probs, dtype=np.float64), self.pi_min, 1.0)
            if probs is not None
            else np.ones(self.dim, dtype=np.float64)
        )
        g_hat = np.where(active, (delta / pi) * u, 0.0)
        self.ht_grad = 0.5 * self.ht_grad + 0.5 * g_hat
        self.updates += 1
        return g_hat

    def distribution_and_budget(self) -> tuple[np.ndarray, float, float, float]:
        """Return (pi, B_t, d_eff, H) per CurvZO Sec. 3.2-3.3 Eqs. (18)-(20)."""
        if self.dim == 1:
            return np.ones(1, dtype=np.float64), 1.0, 1.0, 0.0

        max_s = float(np.max(self.scores))
        if max_s <= 1e-24:
            p = np.full(self.dim, 1.0 / self.dim, dtype=np.float64)
            d_eff = float(self.dim)
            entropy = 1.0
        else:
            # Tiny floor preserves non-zero exploration on low-curvature blocks.
            s_safe = np.maximum(self.scores, 0.0) + 1e-4 * max_s
            root_s = np.sqrt(s_safe)
            sum_root = float(np.sum(root_s))
            p = root_s / sum_root
            # Eq. (18): effective support size d_eff in [1, G].
            d_eff = float(np.clip((sum_root * sum_root) / max(float(np.sum(s_safe)), 1e-30), 1.0, self.dim))
            # Eq. (19): normalized Shannon entropy H in [0, 1].
            entropy = float(
                np.clip(-np.sum(p * np.log(np.maximum(p, 1e-30))) / math.log(self.dim), 0.0, 1.0)
            )

        # Eq. (20): adaptive perturbation budget B_t.
        b_t = self.b_min + (self.b_max - self.b_min) * (
            self.alpha * (d_eff / self.dim) + (1.0 - self.alpha) * entropy
        )
        b_t = float(np.clip(b_t, self.b_min, self.b_max))

        # Variance-minimizing sampling probabilities pi_i proportional to sqrt(S_i), sum(pi) ~= B_t.
        pi = np.clip(b_t * p, self.pi_min, 1.0)
        for _ in range(4):
            total = float(np.sum(pi))
            if abs(total - b_t) <= 1e-3:
                break
            free = (pi > self.pi_min + 1e-9) & (pi < 1.0 - 1e-9)
            if not np.any(free):
                break
            fixed_sum = float(np.sum(pi[~free]))
            free_sum = float(np.sum(pi[free]))
            target_free = max(0.0, b_t - fixed_sum)
            if free_sum <= 1e-12:
                break
            pi[free] = np.clip(pi[free] * (target_free / free_sum), self.pi_min, 1.0)
        return pi, b_t, d_eff, entropy

    def sample_perturbation(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Draw CurvZO sparse block direction (u, mask, pi, B_t) per Eq. (26)."""
        pi, b_t, _, _ = self.distribution_and_budget()
        mask = rng.random(self.dim) < pi
        if not np.any(mask):
            p = pi / max(float(np.sum(pi)), 1e-12)
            idx = int(rng.choice(self.dim, p=p))
            mask[idx] = True
        z = rng.normal(size=self.dim)
        v = np.where(mask, z, 0.0)
        norm = float(np.linalg.norm(v))
        if norm <= 1e-12:
            v = np.where(mask, 1.0, 0.0)
            norm = float(np.linalg.norm(v))
        return v / norm, mask, pi, b_t


def screening_guard_accepts(
    cand_gain: float,
    cand_se: float,
    parent_gain: float,
    parent_se: float,
    composed: bool,
) -> bool:
    """Scalar paired-SE screening guard protecting intact controls and strong parent leaders."""
    if not math.isfinite(cand_gain) or cand_gain <= 0.0:
        return False
    se_c = float(cand_se) if (math.isfinite(cand_se) and cand_se > 0.0) else 0.0
    se_p = float(parent_se) if (math.isfinite(parent_se) and parent_se > 0.0) else 0.0

    if not math.isfinite(parent_gain) or parent_gain <= 0.0:
        return (cand_gain > 1e-7) if se_c <= 0.0 else (cand_gain > EMPTY_LEADER_Z_MIN * se_c)

    if composed:
        margin = max(COMPOSED_REL_GAIN_MIN * abs(parent_gain), COMPOSED_SE_GAIN_MULT * max(se_c, se_p))
        if cand_gain <= parent_gain + margin:
            return False
        return True if se_c <= 0.0 else (cand_gain > COMPOSED_Z_MIN * se_c)

    margin = max(STANDALONE_REL_GAIN_MIN * abs(parent_gain), STANDALONE_SE_GAIN_MULT * max(se_c, se_p))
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


def curvzo_refine(ep, seed: int, confirm_reserve: int = 1) -> dict:
    """Single residual-budget refinement stage: RF-ASI Localization + Block-Wise CurvZO."""
    rem = ep.cap - confirm_reserve - ep.passes
    time_rem = float(ep.api.usage().get("time_remaining_sec", 1500.0))
    if rem < MIN_RESIDUAL_BUDGET or time_rem < TIME_RESERVE_STAGE_SEC or len(ep.fit) < 4:
        return {"ran": False, "reason": "insufficient_residual_budget", "rem": int(rem)}

    parent_leader = ep.leader.copy() if ep.leader else {}
    parent_gain = float(ep.best[0]) if parent_leader else 0.0
    parent_se = float(getattr(ep, "best_se", 0.0)) if parent_leader else 0.0

    rem_edit_with_leader = ep.limit - edits_size(parent_leader)
    if parent_leader and rem_edit_with_leader >= max(64, int(0.20 * ep.limit)):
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

    # --- Stage 1: Budgeted Reference-Free Activation-Shift Localization (2-3 fit calls) ---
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
    if rem >= MIN_CONTRAST_BUDGET:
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

    scored = score_rf_asi_modules(targets, stats_good, stats_bad, has_contrast, orig_loader=ep.orig)
    k_max = min(MAX_LOCALIZED_BLOCKS, max(2, (b_zo - 2) // 2))
    blocks = allocate_curvzo_blocks(scored, tensor_specs, exclude_tensors, edit_budget, seed, max_blocks=k_max)
    if not blocks:
        return {"ran": True, "diag_calls": diag_calls, "zo_evals": 0, "reason": "no_blocks"}

    needed_tensors = {b.tensor_name for b in blocks} | set(base_ctx.keys())
    originals = {name: ep.orig(name) for name in needed_tensors}
    adapter = CoupledBlockAdapter(blocks, originals, seed, base_ctx=base_ctx if composed else None)
    dim = adapter.dim

    _safe_log(
        ep,
        "round_00003_localization",
        composed=composed,
        has_coupling=adapter.has_coupling,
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
                "rf_asi": round(s.rf_asi, 4),
                "z_gain": round(s.z_gain, 4),
                "z_disp": round(s.z_disp, 4),
                "z_shift": round(s.z_shift, 4),
                "aligned": s.channel_aligned,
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

    # --- Stage 2: Scalar-Only Block-Wise CurvZO over Localized + Coupled Subspace ---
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
        combined = adapter.to_edits(coords)
        if combined is None:
            return -math.inf, math.inf
        n_ed = edits_size(combined)
        if n_ed > ep.limit:
            return -math.inf, math.inf
        digest = edits_digest(combined)
        if digest != base_digest:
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

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 30033]))
    tracker = BlockCurvZOTracker(dim)
    x = np.zeros(dim, dtype=np.float64)
    inc_gain = base_gain
    radii = np.full(dim, INIT_BLOCK_RADIUS, dtype=np.float64)
    improved_block = np.zeros(dim, dtype=bool)
    both_lost = np.zeros(dim, dtype=bool)
    tried_landmarks: list[set[str]] = [set() for _ in range(dim)]

    try:
        from solve import BudgetStop as _BudgetStop
    except ImportError:
        class _BudgetStop(Exception):
            pass

    try:
        # Phase 2A: Optional 1-call RF-ASI counter-scale warm-start when strong shift is detected.
        hint_vec = np.zeros(dim, dtype=np.float64)
        for j, blk in enumerate(blocks):
            hint_vec[j] = blk.prior_hint_x
        if float(np.max(np.abs(hint_vec))) >= 0.55 and b_zo >= 5 and can_spend():
            x_hint = np.clip(hint_vec, BOX_MIN, BOX_MAX)
            g_hint, _ = eval_coords(x_hint, "rf_asi_hint")
            step_norm = float(np.linalg.norm(x_hint - x))
            if math.isfinite(g_hint) and step_norm > 1e-9:
                tracker.observe(x_hint - x, (g_hint - inc_gain) / step_norm)
                if g_hint > inc_gain:
                    x, inc_gain = x_hint, g_hint
                    improved_block[np.abs(x_hint) > 1e-6] = True
                elif adapter.has_coupling and b_zo >= 8 and can_spend():
                    # If parent's prior readout compensation fought the internal counter-scale,
                    # test decoupling (x_ctx = -1.0) in 1 call.
                    x_dec = x_hint.copy()
                    x_dec[adapter.coupling_idx] = -1.0
                    g_dec, _ = eval_coords(x_dec, "rf_asi_hint_decoupled")
                    d_norm = float(np.linalg.norm(x_dec - x))
                    if math.isfinite(g_dec) and d_norm > 1e-9:
                        tracker.observe(x_dec - x, (g_dec - inc_gain) / d_norm)
                        if g_dec > inc_gain:
                            x, inc_gain = x_dec, g_dec
                            improved_block[np.abs(x_dec) > 1e-6] = True

        # Phase 2B: Initial 1-pass-per-block symmetric curvature discovery (zero cross-block interference).
        init_order = list(range(len(blocks)))
        if adapter.has_coupling:
            init_order.insert(min(2, len(init_order)), adapter.coupling_idx)

        for j in init_order:
            if not can_spend():
                break
            x0_j = float(x[j])
            r = float(radii[j])
            xp = x.copy()
            xp[j] = float(np.clip(x0_j + r, BOX_MIN, BOX_MAX))
            xm = x.copy()
            xm[j] = float(np.clip(x0_j - r, BOX_MIN, BOX_MAX))

            gp, _ = eval_coords(xp, f"curvzo_init_b{j}_p") if abs(xp[j] - x0_j) > 1e-6 else (inc_gain, base_se)
            gm, _ = eval_coords(xm, f"curvzo_init_b{j}_m") if (can_spend() and abs(xm[j] - x0_j) > 1e-6) else (-math.inf, math.inf)

            span = float(xp[j] - xm[j])
            e_j = np.zeros(dim, dtype=np.float64)
            e_j[j] = 1.0
            if span > 1e-6 and math.isfinite(gp) and math.isfinite(gm):
                if gp == gm:
                    tied_pairs += 1
                delta = (gp - gm) / span
                # Downweight symmetric-loss bowls (healthy layers at local optimum where both probes hurt).
                if gp < inc_gain and gm < inc_gain:
                    both_lost[j] = True
                    bowl_drop = inc_gain - max(gp, gm)
                    asym = abs(gp - gm)
                    if asym < 0.5 * bowl_drop:
                        delta *= asym / max(bowl_drop, 1e-12)
                tracker.observe(e_j, delta)
            elif math.isfinite(gp) and abs(xp[j] - x0_j) > 1e-6:
                tracker.observe(e_j, (gp - inc_gain) / abs(xp[j] - x0_j))

            if math.isfinite(gp) and gp > inc_gain and (not math.isfinite(gm) or gp >= gm):
                x, inc_gain = xp, gp
                improved_block[j] = True
                both_lost[j] = False
                radii[j] = min(MAX_BLOCK_RADIUS, radii[j] * 1.25)
            elif math.isfinite(gm) and gm > inc_gain:
                x, inc_gain = xm, gm
                improved_block[j] = True
                both_lost[j] = False
                radii[j] = min(MAX_BLOCK_RADIUS, radii[j] * 1.25)
            elif math.isfinite(gp) and math.isfinite(gm) and gp == gm == inc_gain:
                radii[j] = min(MAX_BLOCK_RADIUS, radii[j] * 1.8)
            elif math.isfinite(gp) and math.isfinite(gm):
                radii[j] = max(MIN_BLOCK_RADIUS, radii[j] * 0.55)

        # Phase 2C: Iterative Curvature-Guided Sparse ZO (CurvZO Eqs. 18-28).
        for step_idx in range(1, 30):
            if not can_spend():
                break
            evals_before = zo_evals

            # Every 3rd step, probe a discrete fault landmark (excision/sign-flip/boost) on
            # the highest-curvature non-bowl localized block.
            if step_idx % 3 == 1 and can_spend():
                eligible_lm = [idx for idx in range(len(blocks)) if improved_block[idx] or not both_lost[idx]]
                if eligible_lm:
                    j_top = max(eligible_lm, key=lambda idx: (int(improved_block[idx]), tracker.scores[idx], blocks[idx].rf_asi))
                    landmark: tuple[str, float] | None = None
                    if x[j_top] < -0.15 or tracker.ht_grad[j_top] < -1e-9:
                        if "excise" not in tried_landmarks[j_top]:
                            landmark = ("excise", -1.0)
                        elif "sign_flip" not in tried_landmarks[j_top]:
                            landmark = ("sign_flip", -2.0)
                    elif x[j_top] > 0.20 or tracker.ht_grad[j_top] > 1e-9:
                        if "boost4" not in tried_landmarks[j_top]:
                            landmark = ("boost4", 3.0)
                    elif radii[j_top] >= 1.1:
                        if "excise" not in tried_landmarks[j_top]:
                            landmark = ("excise", -1.0)
                        elif "sign_flip" not in tried_landmarks[j_top]:
                            landmark = ("sign_flip", -2.0)

                    if landmark is not None:
                        lname, lval = landmark
                        tried_landmarks[j_top].add(lname)
                        if abs(lval - x[j_top]) > 0.08:
                            x_try = x.copy()
                            x_try[j_top] = lval
                            g_try, _ = eval_coords(x_try, f"curvzo_b{j_top}_{lname}")
                            if math.isfinite(g_try):
                                if g_try > inc_gain:
                                    e_j = np.zeros(dim, dtype=np.float64)
                                    e_j[j_top] = 1.0
                                    tracker.observe(e_j, (g_try - inc_gain) / (lval - x[j_top]))
                                    x, inc_gain = x_try, g_try
                                    improved_block[j_top] = True
                                    both_lost[j_top] = False

            if not can_spend():
                break

            # Sample sparse curvature-guided perturbation v_t = m_t * z_t (CurvZO Eq. 26).
            u, mask, pi, _ = tracker.sample_perturbation(rng)
            step_vec = radii * u
            xp = np.clip(x + step_vec, BOX_MIN, BOX_MAX)
            xm = np.clip(x - step_vec, BOX_MIN, BOX_MAX)
            delta_vec = xp - xm
            span = float(np.linalg.norm(delta_vec))
            if span <= 1e-6:
                continue

            gp, _ = eval_coords(xp, f"curvzo_s{step_idx}_p")
            gm, _ = eval_coords(xm, f"curvzo_s{step_idx}_m") if can_spend() else (-math.inf, math.inf)

            if math.isfinite(gp) and math.isfinite(gm):
                if gp == gm:
                    tied_pairs += 1
                delta = (gp - gm) / span
                if gp < inc_gain and gm < inc_gain:
                    bowl_drop = inc_gain - max(gp, gm)
                    asym = abs(gp - gm)
                    if asym < 0.5 * bowl_drop:
                        delta *= asym / max(bowl_drop, 1e-12)
                g_hat = tracker.observe(delta_vec, delta, probs=pi)
            elif math.isfinite(gp):
                p_norm = float(np.linalg.norm(xp - x))
                g_hat = tracker.observe(xp - x, (gp - inc_gain) / max(p_norm, 1e-6), probs=pi)
            else:
                g_hat = np.zeros(dim, dtype=np.float64)

            active_idxs = np.flatnonzero(mask)
            moved_dir: np.ndarray | None = None
            if math.isfinite(gp) and gp > inc_gain and (not math.isfinite(gm) or gp >= gm):
                moved_dir = xp - x
                x, inc_gain = xp, gp
                improved_block[active_idxs] = True
                both_lost[active_idxs] = False
                radii[active_idxs] = np.minimum(MAX_BLOCK_RADIUS, radii[active_idxs] * 1.25)
            elif math.isfinite(gm) and gm > inc_gain:
                moved_dir = xm - x
                x, inc_gain = xm, gm
                improved_block[active_idxs] = True
                both_lost[active_idxs] = False
                radii[active_idxs] = np.minimum(MAX_BLOCK_RADIUS, radii[active_idxs] * 1.25)
            elif math.isfinite(gp) and math.isfinite(gm) and gp == gm == inc_gain:
                radii[active_idxs] = np.minimum(MAX_BLOCK_RADIUS, radii[active_idxs] * 1.8)
            elif math.isfinite(gp) and math.isfinite(gm):
                radii[active_idxs] = np.maximum(MIN_BLOCK_RADIUS, radii[active_idxs] * 0.55)

            # 1-call continuation / Horvitz-Thompson extrapolated step when a sparse move improved.
            if moved_dir is not None and can_spend():
                g_norm = float(np.linalg.norm(g_hat))
                if g_norm > 1e-12:
                    combo = 0.65 * moved_dir + 0.35 * radii * (g_hat / g_norm)
                else:
                    combo = moved_dir
                x_cont = np.clip(x + combo, BOX_MIN, BOX_MAX)
                c_norm = float(np.linalg.norm(x_cont - x))
                if c_norm > 0.04:
                    gc, _ = eval_coords(x_cont, f"curvzo_s{step_idx}_cont")
                    if math.isfinite(gc) and gc > inc_gain:
                        tracker.observe(x_cont - x, (gc - inc_gain) / c_norm, probs=pi)
                        x, inc_gain = x_cont, gc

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
        ep.name = "round00003:" + best_zo_label
        ep.best = (best_zo_gain, -best_zo_nll, -edits_size(best_zo_edits))
        ep.best_se = best_zo_se
        adopted = True

    pi_final, b_final, d_eff_final, h_final = tracker.distribution_and_budget()
    summary_out = {
        "ran": True,
        "composed": composed,
        "has_coupling": adapter.has_coupling,
        "diag_calls": diag_calls,
        "zo_evals": zo_evals,
        "cache_hits": cache_hits,
        "tied_pairs": tied_pairs,
        "distinct_feasible_proposals": len(distinct_digests),
        "blocks": dim,
        "final_b_t": round(b_final, 4),
        "final_d_eff": round(d_eff_final, 4),
        "final_entropy": round(h_final, 4),
        "final_pi": [round(float(v), 4) for v in pi_final],
        "parent_gain": parent_gain,
        "best_zo_gain": best_zo_gain,
        "best_zo_se": best_zo_se,
        "adopted": adopted,
        "leader": ep.name,
    }
    _safe_log(ep, "round_00003_curvzo_done", **summary_out)
    return summary_out


def run_round_00003(api, seed: int = 1, max_passes: int = MAX_PASSES_HARD) -> dict:
    """Frozen parent `moment-zo` policy + residual-budget RF-ASI + Block-Wise CurvZO stage."""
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
        "round_00003_config",
        method="moment_plus_rf_asi_curvzo",
        track="structure_informed_zo",
        primary_sources=[
            "https://proceedings.mlr.press/v306/wang26z.html",
            "https://arxiv.org/abs/2610.08739",
        ],
        max_localized_blocks=MAX_LOCALIZED_BLOCKS,
        box=[BOX_MIN, BOX_MAX],
        init_block_radius=INIT_BLOCK_RADIUS,
        curvzo_beta=CURVZO_EMA_BETA,
        curvzo_alpha=CURVZO_ALPHA,
        curvzo_b_bounds=[CURVZO_B_MIN, CURVZO_B_MAX],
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

        # --- Round 00003 single change: Residual-budget RF-ASI + Block-Wise CurvZO ---
        confirm_reserve = (
            max(1, (len(ep.check) + 383) // 384)
            if getattr(ep, "shot_quality", 0) > max(ep.best[0], 0)
            else 1
        )
        curvzo_refine(ep, seed=seed, confirm_reserve=confirm_reserve)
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
