"""Round 00083 Stage 1 (`SmoothSym-ZO`): Zero-Pass Conservation-Law Discrete Symmetries,
BN Cascade, Sparse Elementwise Weight-Spike Sanitizer & Static Peer 1D Norm/Bias Sanitizer.

Retains all verified Stage 1 Conservation-Law symmetries from Round 00081/00082 (MHA Q<->K,
GQA Q<->K, fused QKV, PyTorch MultiheadAttention in_proj_weight, SwiGLU gate<->up, V<->O,
fc1<->fc2 Eq. 13 balancedness, residual-basis peers, non-BN Conv2d dihedral, BN cascade)
and adds two strictly peer-gated zero-pass static anomaly sanitizers:
  - Sparse Elementwise Weight-Spike / Bit-Flip Sanitizer (L >= 3 same-role peers, O(N) partition,
    handles tensors up to 16M params, zero & peer-q999 clamp on sparse spike masks).
  - Static Peer 1D Norm & Bias Anomaly Sanitizer (L >= 4 same-role peers, any channel width,
    isolated-outlier gating with tightened first/last-layer guard, peer-median / negate / zero /
    sparse-coordinate restorations).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re

import numpy as np
from scipy.optimize import linear_sum_assignment

from adaptive import (
    Episode,
    classifier,
    residual_groups,
    branch_gates,
    moments as adaptive_moments,
    structural_priors,
    size,
)
from alignment import dual_encoder, metric_readout, symmetries as parent_symmetries
from calibrated import dense_repairs, token_repairs
from experiment import head_layout
import fewshot
from joint import scale_outliers
import moment_repair
from proposals import embedding_anchor, peer_norms
from solve import BudgetStop, spread
from speech import ctc
from structural import residual_bypass_candidates, structural_candidates


# Frozen constants (single fixed rule across all tasks).
MAX_PASSES_CEILING: int = 49
MAX_STAGED_COMPONENTS: int = 3
MAX_PAIRS_PER_FAMILY: int = 24
MAX_CANDIDATES_PER_FAMILY: int = 4
MAX_STAGE1_SINGLE_CHECKS: int = 4
MAX_STAGE1_STATIC_ANOM_CHECKS: int = 3
MAX_SPIKE_TENSOR_NUMEL: int = 16_000_000
MAX_SPIKE_SCAN_TOTAL_NUMEL: int = 40_000_000
SAFE_CLIP_BOUND_S1: float = 9984.0

# Stage 1 strict invariant thresholds (proven Round 00076..79 + Kunin Conservation Laws).
BN_MIN_SEVERITY: float = 0.08
BN_DOWNSTREAM_SEVERITY: float = 0.05
BN_MIN_REL_DROP: float = 0.35
HEAD_BLOCK_SIZES: tuple[int, ...] = (16, 32, 48, 64, 80, 96, 128)
HEAD_MIN_LOG_GAIN: float = 0.16
HEAD_MIN_ENERGY: float = 0.04
CYCLE_MIN_MARGIN: float = 0.16
CYCLE_MIN_ABS_CORR: float = 0.30
PURE_SIGN_MAX_DIAG: float = -0.35
PURE_SIGN_MIN_PEER_MEDIAN: float = 0.15

# Kunin Conservation-Law discrete symmetry gates (strict split-half agreement => 0 false positives).
TRANSPOSE_ENERGY_RATIO_MIN: float = 2.2
TRANSPOSE_ENERGY_FLOOR: float = 0.04
WITHIN_HEAD_MIN_GAIN: float = 0.16
WITHIN_HEAD_MIN_SCORE: float = 0.25
RESCALE_BAL_MIN_GAIN: float = 0.22
RESCALE_BAL_MIN_CORR: float = 0.38
RESCALE_BAL_RUNNER_MARGIN: float = 0.06
RESID_PEER_CONSENSUS_MIN: float = 0.45
RESID_PEER_MIN_GAIN: float = 0.25
RESID_PEER_MIN_CORR: float = 0.45
RESID_PEER_RUNNER_MARGIN: float = 0.08
DIHEDRAL_PEER_CONSENSUS_MIN: float = 0.55
DIHEDRAL_FALLBACK_CONSENSUS_MIN: float = 0.65
DIHEDRAL_MIN_GAIN: float = 0.25
DIHEDRAL_MIN_CORR: float = 0.55
DIHEDRAL_RUNNER_MARGIN: float = 0.06
POST_REFIT_MIN_INTERNAL_Z: float = 1.5
POST_REFIT_MAX_INTERNAL_FRAC: float = 0.85

# Stage 2/3 Width-Invariant Peer-Stat Corroborated Discrete Landmark constants (0 raw bytes).
MAX_MONITORED_PEER_MODULES: int = 64
MAX_PEERS_PER_GROUP_MONITORED: int = 12
PEER_ONSET_THRESHOLD: float = 2.8
PEER_JOINT_ONSET_THRESHOLD: float = 3.5
NEXT_BLOCK_CORROB_Z: float = 2.0
MAX_LANDMARK_TARGETS: int = 3
MAX_LANDMARK_SINGLE_CHECKS: int = 8
TIES_MAX_TRIM_FRAC: float = 0.35
TIES_CORE_DROP_FRAC: float = 0.25
TIES_SATURATION_FRAC: float = 0.70


@dataclass(frozen=True)
class DiscreteRepair:
    """One reversible discrete structural edit candidate in the common finite bank."""

    label: str
    family: str  # "bn_staged", "qk_sym", "gate_up_sym", "fused_qkv_sym", "peer_landmark"
    module_name: str
    pair_key: str
    depth_order: int
    edits: dict[str, tuple[np.ndarray, np.ndarray]]
    invariant_gain: float
    relative_drop: float
    split_consistent: bool
    params_count: int


@dataclass(frozen=True)
class PeerAnomalyTarget:
    """Localized peer-role module anomaly with optional independent next-block corroboration."""

    module_name: str
    module_type: str
    role_key: str
    depth_order: int
    group_members: tuple[str, ...]
    onset_z: float
    local_z: float
    z_gain_signed: float
    z_disp: float
    z_dc: float
    z_w: float
    peer_med_fanin_log_rms: float
    layer_fanin_log_rms: float
    corroborated_next: bool
    next_in_z: float
    priority: float


def _cap_even(items: list, cap: int) -> list:
    if cap <= 0:
        return []
    if len(items) <= cap:
        return list(items)
    if cap == 1:
        return [items[0]]
    idx = np.unique(np.linspace(0, len(items) - 1, cap, dtype=int))
    return [items[int(i)] for i in idx]


def _safe_log_float(val: float | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    return round(f, 6) if math.isfinite(f) else None


def edits_digest(edits: dict[str, tuple[np.ndarray, np.ndarray]]) -> str:
    """Canonical SHA-256 of sparse edits to avoid duplicate screen evaluations."""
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


def _merge_disjoint(
    parts_list: list[dict[str, tuple[np.ndarray, np.ndarray]]], limit: int
) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    merged: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    total = 0
    for parts in parts_list:
        if not parts:
            continue
        if not merged.keys().isdisjoint(parts.keys()):
            return None
        add = size(parts)
        if total + add > limit:
            return None
        merged.update(parts)
        total += add
    return merged if total > 0 else None


def _ties_trim_edits(
    ep: Episode,
    edits: dict[str, tuple[np.ndarray, np.ndarray]],
    drop_count: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    """TIES-Merging Step 1 (Trim; arXiv:2306.01708 Sec. 4): prune lowest-importance 2D+ task-vector entries."""
    if drop_count <= 0:
        return dict(edits)
    protected: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    trimmable_keys: list[str] = []
    scores_list: list[np.ndarray] = []
    lengths: list[int] = []

    for name in sorted(edits):
        ids, vals = edits[name]
        sh = ep.shapes.get(name, ())
        if len(sh) < 2 or len(ids) == 0:
            protected[name] = (ids, vals)
            continue
        orig_flat = ep.orig(name).ravel()
        w_rms = float(np.sqrt(np.mean(orig_flat.astype(np.float64) ** 2) + 1e-12))
        tau = np.abs(vals.astype(np.float64) - orig_flat[ids].astype(np.float64)) / max(w_rms, 1e-6)
        trimmable_keys.append(name)
        scores_list.append(tau)
        lengths.append(len(ids))

    total_trimmable = sum(lengths)
    if total_trimmable < drop_count or total_trimmable == 0:
        return None
    if drop_count == total_trimmable:
        return protected if protected else None

    all_scores = np.concatenate(scores_list)
    order = np.argsort(all_scores, kind="mergesort")
    keep_mask = np.ones(total_trimmable, dtype=bool)
    keep_mask[order[:drop_count]] = False

    trimmed: dict[str, tuple[np.ndarray, np.ndarray]] = dict(protected)
    offset = 0
    for name, length in zip(trimmable_keys, lengths):
        sub_keep = keep_mask[offset : offset + length]
        offset += length
        if np.any(sub_keep):
            ids, vals = edits[name]
            trimmed[name] = (ids[sub_keep].copy(), vals[sub_keep].copy())
    return trimmed if trimmed else None


def _compose_ties_elastic(
    ep: Episode,
    base_ctx: dict[str, tuple[np.ndarray, np.ndarray]],
    new_edits: dict[str, tuple[np.ndarray, np.ndarray]],
    limit: int,
    max_trim_frac: float = TIES_MAX_TRIM_FRAC,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]] | None, str]:
    """Compose `base_ctx` + `new_edits` within `limit` via on-demand TIES-Trim or standalone fallback."""
    if not new_edits or size(new_edits) > limit:
        return None, "invalid"
    if not base_ctx:
        return dict(new_edits), "standalone"
    direct = _merge_disjoint([base_ctx, new_edits], limit)
    if direct is not None:
        return direct, "ctx_direct"
    if base_ctx.keys().isdisjoint(new_edits.keys()):
        need = size(base_ctx) + size(new_edits) - limit
        max_drop = int(limit * max_trim_frac)
        if 0 < need <= max_drop:
            trimmed_base = _ties_trim_edits(ep, base_ctx, need)
            if trimmed_base is not None:
                elastic = _merge_disjoint([trimmed_base, new_edits], limit)
                if elastic is not None:
                    return elastic, "ctx_ties"
    return dict(new_edits), "standalone_fallback"


def _module_order_map(info: dict) -> dict[str, int]:
    return {m["name"]: idx for idx, m in enumerate(info.get("modules", []))}


def _dev_field_names(ep: Episode) -> set[str]:
    fields = ep.info.get("dev_fields")
    if isinstance(fields, dict):
        return {str(k) for k in fields.keys()}
    if isinstance(fields, (list, tuple, set)):
        return {str(k) for k in fields}
    return set()


def _module_weight_axis(ep: Episode, mod_name: str) -> tuple[str, int, int] | None:
    wkey = mod_name + ".weight"
    if wkey not in ep.shapes:
        return None
    shape = ep.shapes[wkey]
    mtype = ep.kinds.get(mod_name, "")
    if mtype == "Conv1D":
        if len(shape) != 2 or shape[1] < 2:
            return None
        return wkey, 1, int(shape[1])
    if mtype in ("Linear", "Conv2d", "Conv1d"):
        if len(shape) < 2 or shape[0] < 2:
            return None
        return wkey, 0, int(shape[0])
    return None


def _normalized_columns(mat: np.ndarray) -> np.ndarray | None:
    if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] < 2:
        return None
    norms = np.linalg.norm(mat, axis=0, keepdims=True)
    if np.all(norms <= 1e-8):
        return None
    safe = np.where(norms > 1e-8, norms, 1.0)
    out = mat / safe
    out[:, (norms <= 1e-8).ravel()] = 0.0
    return out


def _assess_guarded(
    ep: Episode,
    label: str,
    edits: dict[str, tuple[np.ndarray, np.ndarray]],
    parent_best: tuple,
    eval_cache: dict[str, tuple],
    conf_reserve: int,
    parent_se: float | None = None,
    se_cache: dict[str, tuple[float, float]] | None = None,
) -> tuple | None:
    """Evaluate a residual-stage candidate with strict SNR-preserving parent-leader protection."""
    if not edits or size(edits) > ep.limit:
        return None
    dig = edits_digest(edits)
    if dig in eval_cache:
        return eval_cache[dig]
    if ep.passes >= ep.cap - conf_reserve:
        return None
    ep.install(edits)
    s, _ = ep.call(dict(type="evaluate", model="both"), ep.screen, reserve=conf_reserve)
    p = s["paired"]
    gain = p.get("difference_edited_minus_original")
    se = p.get("standard_error")
    if gain is None or se is None:
        return None
    gain = float(gain)
    se = float(se)
    if not (math.isfinite(gain) and math.isfinite(se)):
        return None
    z = gain / max(se, 1e-12)
    value = (gain, -se, -size(edits))
    eval_cache[dig] = value
    if se_cache is not None:
        se_cache[dig] = (gain, se)
    ep.log(
        "assess_guarded",
        proposal=label,
        gain=_safe_log_float(gain),
        se=_safe_log_float(se),
        z=_safe_log_float(z),
        edited=size(edits),
    )

    p_gain = float(parent_best[0])
    p_se = float(parent_se) if parent_se is not None else float(getattr(ep, "best_se", 0.0))
    p_z = (p_gain / max(p_se, 1e-12)) if (p_gain > 0.0 and p_se > 1e-12) else (3.0 if p_gain > 0.0 else 0.0)
    if p_gain > 0.0:
        # Pre-committed (eta=0) strict protection over strong parent leaders (keeps empty-leader gpt-neo untouched).
        passes_guard = (
            gain > p_gain + max(1.0 * se, 0.02 * abs(p_gain))
            and z >= max(2.25, min(p_z, 3.0))
        )
    else:
        passes_guard = gain > 0.0 and z >= 1.5

    if passes_guard and value > ep.best:
        ep.best, ep.name, ep.leader = value, label, edits
        ep.best_se = se
    return value


def _apply_channel_perm_sign(
    ep: Episode,
    mod_name: str,
    order: np.ndarray,
    signs: np.ndarray,
    base_override: dict[str, np.ndarray] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    meta = _module_weight_axis(ep, mod_name)
    if meta is None:
        return None
    _, axis, c_out = meta
    order = np.asarray(order, dtype=np.int64)
    signs = np.asarray(signs, dtype=np.float64)
    if order.shape != (c_out,) or signs.shape != (c_out,):
        return None
    if not np.array_equal(np.sort(order), np.arange(c_out)):
        return None
    arrays: dict[str, np.ndarray] = {}
    for suff, is_bias in ((".weight", False), (".bias", True)):
        key = mod_name + suff
        if key not in ep.shapes:
            continue
        old = (
            base_override[key]
            if base_override is not None and key in base_override
            else ep.orig(key)
        )
        if is_bias:
            if old.ndim != 1 or old.shape[0] != c_out:
                continue
            new = old[order] * signs.astype(old.dtype)
        else:
            moved = np.moveaxis(old, axis, 0)
            s_view = signs.reshape((-1,) + (1,) * (moved.ndim - 1)).astype(old.dtype)
            new = np.moveaxis(moved[order] * s_view, 0, axis)
        arrays[key] = new
    delta = ep.changes(arrays)
    if not delta or size(delta) > ep.limit:
        return None
    return delta


def _apply_fused_qkv_slice_perm_sign(
    ep: Episode,
    mod_name: str,
    slot_idx: int,
    d_slice: int,
    order: np.ndarray,
    signs: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    meta = _module_weight_axis(ep, mod_name)
    if meta is None:
        return None
    _, axis, c_out = meta
    if c_out != 3 * d_slice or slot_idx not in (0, 1, 2):
        return None
    order = np.asarray(order, dtype=np.int64)
    signs = np.asarray(signs, dtype=np.float64)
    if order.shape != (d_slice,) or signs.shape != (d_slice,):
        return None
    if not np.array_equal(np.sort(order), np.arange(d_slice)):
        return None
    sl = slice(slot_idx * d_slice, (slot_idx + 1) * d_slice)
    arrays: dict[str, np.ndarray] = {}
    for suff, is_bias in ((".weight", False), (".bias", True)):
        key = mod_name + suff
        if key not in ep.shapes:
            continue
        old = ep.orig(key)
        if is_bias:
            if old.ndim != 1 or old.shape[0] != c_out:
                continue
            new = old.copy()
            new[sl] = old[sl][order] * signs.astype(old.dtype)
        else:
            moved = np.moveaxis(old, axis, 0).copy()
            s_view = signs.reshape((-1,) + (1,) * (moved.ndim - 1)).astype(old.dtype)
            moved[sl] = moved[sl][order] * s_view
            new = np.moveaxis(moved, 0, axis)
        arrays[key] = new
    delta = ep.changes(arrays)
    if not delta or size(delta) > ep.limit:
        return None
    return delta


def _module_io_axes(ep: Episode, mod_name: str) -> tuple[str, int, int, int, int] | None:
    """Return (weight_key, out_axis, in_axis, c_out, c_in) for Linear/Conv1D/Conv2d/Conv1d."""
    wkey = mod_name + ".weight"
    if wkey not in ep.shapes:
        return None
    sh = ep.shapes[wkey]
    if len(sh) < 2:
        return None
    mtype = ep.kinds.get(mod_name, "")
    if mtype == "Conv1D" and len(sh) == 2:
        return wkey, 1, 0, int(sh[1]), int(sh[0])
    if mtype in ("Linear", "Conv2d", "Conv1d"):
        return wkey, 0, 1, int(sh[0]), int(sh[1])
    return None


def _apply_axis_perm_sign(
    ep: Episode,
    mod_name: str,
    axis: int,
    order: np.ndarray,
    signs: np.ndarray | None = None,
    *,
    include_bias: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    wkey = mod_name + ".weight"
    if wkey not in ep.shapes:
        return None
    old_w = ep.orig(wkey)
    if axis < 0 or axis >= old_w.ndim:
        return None
    dim = int(old_w.shape[axis])
    order = np.asarray(order, dtype=np.int64)
    if order.shape != (dim,) or not np.array_equal(np.sort(order), np.arange(dim)):
        return None
    sgn = np.ones(dim, dtype=np.float64) if signs is None else np.asarray(signs, dtype=np.float64)
    if sgn.shape != (dim,):
        return None
    moved = np.moveaxis(old_w, axis, 0)
    s_view = sgn.reshape((-1,) + (1,) * (moved.ndim - 1)).astype(old_w.dtype)
    new_w = np.moveaxis(moved[order] * s_view, 0, axis)
    arrays: dict[str, np.ndarray] = {wkey: new_w}
    if include_bias:
        bkey = mod_name + ".bias"
        if bkey in ep.shapes:
            old_b = ep.orig(bkey)
            if old_b.ndim == 1 and old_b.shape[0] == dim:
                arrays[bkey] = old_b[order] * sgn.astype(old_b.dtype)
    delta = ep.changes(arrays)
    if not delta or size(delta) > ep.limit:
        return None
    return delta


def _apply_transpose_2d(ep: Episode, mod_name: str) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    wkey = mod_name + ".weight"
    if wkey not in ep.shapes:
        return None
    sh = ep.shapes[wkey]
    if len(sh) != 2 or sh[0] != sh[1]:
        return None
    old_w = ep.orig(wkey)
    delta = ep.changes({wkey: np.ascontiguousarray(old_w.T)})
    if not delta or size(delta) > ep.limit:
        return None
    return delta


def _apply_dihedral_array(arr: np.ndarray, k_rot: int, do_flip: bool, axes: tuple[int, int]) -> np.ndarray:
    out = np.rot90(arr, k=k_rot, axes=axes) if k_rot else arr
    if do_flip:
        out = np.flip(out, axis=axes[1])
    return np.ascontiguousarray(out)


def _apply_conv2d_dihedral(
    ep: Episode, mod_name: str, k_rot: int, do_flip: bool
) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    wkey = mod_name + ".weight"
    if wkey not in ep.shapes:
        return None
    sh = ep.shapes[wkey]
    if len(sh) != 4 or sh[2] != sh[3] or sh[2] < 2:
        return None
    old_w = ep.orig(wkey)
    new_w = _apply_dihedral_array(old_w, k_rot, do_flip, axes=(2, 3))
    delta = ep.changes({wkey: new_w})
    if not delta or size(delta) > ep.limit:
        return None
    return delta


def _standardize_vec(v: np.ndarray) -> np.ndarray | None:
    v = np.asarray(v, dtype=np.float64)
    if v.ndim != 1 or v.size < 4 or not np.isfinite(v).all():
        return None
    centered = v - float(np.mean(v))
    sd = float(np.std(centered))
    if not math.isfinite(sd) or sd < 1e-6:
        return None
    return centered / sd


def _structured_maps(width: int) -> list[tuple[str, np.ndarray]]:
    """Finite group of invertible structured channel permutations (includes exact inverses)."""
    if width < 4:
        return []
    origin = np.arange(width, dtype=np.int64)
    raw: list[tuple[str, np.ndarray]] = [("reverse", origin[::-1])]
    for j in (1, -1, width // 2):
        if j % width != 0:
            raw.append((f"roll_{j}", np.roll(origin, j)))
    for group in (2, 4, 8, 16, 32, 64):
        if group >= width or width % group != 0:
            continue
        rows = origin.reshape(-1, group)
        raw.append((f"rev_grp_{group}", rows[::-1].ravel()))
        raw.append((f"rev_in_{group}", rows[:, ::-1].ravel()))
        inter = rows.T.ravel()
        raw.append((f"inter_{group}", inter))
        raw.append((f"deinter_{group}", np.argsort(inter)))
    out: list[tuple[str, np.ndarray]] = []
    seen: set[bytes] = {origin.tobytes()}
    for tag, perm in raw:
        key = perm.tobytes()
        if key not in seen:
            seen.add(key)
            out.append((tag, perm))
    return out


def _within_head_maps(block: int) -> list[tuple[str, np.ndarray]]:
    """Structured within-head maps including RoPE real/imag interleave & pair-swap."""
    if block < 4 or block % 2 != 0:
        return []
    origin = np.arange(block, dtype=np.int64)
    half = block // 2
    swap_pairs = origin.reshape(-1, 2)[:, ::-1].ravel()
    rope_inter = np.empty(block, dtype=np.int64)
    rope_inter[0::2] = np.arange(half, dtype=np.int64)
    rope_inter[1::2] = np.arange(half, block, dtype=np.int64)
    rope_deinter = np.argsort(rope_inter)
    raw = [
        ("reverse", origin[::-1]),
        ("roll_1", np.roll(origin, 1)),
        ("roll_-1", np.roll(origin, -1)),
        ("roll_half", np.roll(origin, half)),
        ("swap_pairs", swap_pairs),
        ("rope_inter", rope_inter),
        ("rope_deinter", rope_deinter),
    ]
    out: list[tuple[str, np.ndarray]] = []
    seen: set[bytes] = {origin.tobytes()}
    for tag, perm in raw:
        key = perm.tobytes()
        if key not in seen:
            seen.add(key)
            out.append((tag, perm))
    return out


# ----------------------------------------------------------------------
# Residual Stage 1: Zero-Pass Conservation-Law Symmetry Bank & BN Staging
# ----------------------------------------------------------------------


def _discover_structural_pairs(ep: Episode) -> dict[str, list[tuple]]:
    order_map = _module_order_map(ep.info)
    qk_groups: dict[str, dict[str, str]] = {}
    gu_groups: dict[str, dict[str, str]] = {}
    fused_qkv: list[tuple[str, int, int]] = []
    mha_inproj: list[tuple[str, int, int]] = []
    v_mods: list[str] = []
    o_by_parent: dict[str, list[str]] = {}
    fc1_mods: list[str] = []
    fc2_by_parent: dict[str, list[str]] = {}
    conv_by_parent: dict[str, list[str]] = {}

    q_leaves = {"q", "query", "q_proj", "q_lin"}
    k_leaves = {"k", "key", "k_proj", "k_lin"}
    v_leaves = {"v", "value", "v_proj", "v_lin"}
    o_leaves = {"o", "o_proj", "out_proj", "proj", "c_proj", "wo", "dense"}
    g_leaves = {"gate_proj", "wi_0", "w1"}
    u_leaves = {"up_proj", "wi_1", "w3"}
    fc1_leaves = {"fc1", "c_fc", "up_proj", "wi", "wi_1", "lin1", "dense_h_to_4h", "fc_in", "w1"}
    fc2_leaves = {"fc2", "c_proj", "down_proj", "wo", "lin2", "dense_4h_to_h", "fc_out", "w2"}
    fused_qkv_leaves = {"c_attn", "qkv", "query_key_value", "qkv_proj", "in_proj"}

    for name, mtype in ep.kinds.items():
        ipw = name + ".in_proj_weight"
        if ipw in ep.shapes:
            sh_ip = ep.shapes[ipw]
            if len(sh_ip) == 2 and sh_ip[0] == 3 * sh_ip[1] and 16 <= sh_ip[1] <= 1024:
                mha_inproj.append((name, int(sh_ip[1]), order_map.get(name, 0)))
        if mtype in ("Conv2d", "Conv1d"):
            parent, _, _ = name.rpartition(".")
            if parent:
                conv_by_parent.setdefault(parent, []).append(name)
            continue
        if mtype not in ("Linear", "Conv1D"):
            continue
        parent, _, leaf = name.rpartition(".")
        if not parent:
            continue
        if leaf in q_leaves:
            qk_groups.setdefault(parent, {})["q"] = name
        elif leaf in k_leaves:
            qk_groups.setdefault(parent, {})["k"] = name
        if leaf in v_leaves:
            v_mods.append(name)
        if leaf in o_leaves:
            o_by_parent.setdefault(parent, []).append(name)
        if leaf in g_leaves:
            gu_groups.setdefault(parent, {})["g"] = name
        elif leaf in u_leaves:
            gu_groups.setdefault(parent, {})["u"] = name
        if leaf in fc1_leaves or (parent.endswith(".intermediate") and leaf == "dense"):
            fc1_mods.append(name)
        if leaf in fc2_leaves or (parent.endswith(".output") and leaf == "dense"):
            fc2_by_parent.setdefault(parent, []).append(name)
        if leaf in fused_qkv_leaves:
            meta = _module_weight_axis(ep, name)
            if meta is not None:
                wkey, axis, c_out = meta
                sh = ep.shapes[wkey]
                c_in = int(sh[0] if axis == 1 else sh[1])
                if c_out == 3 * c_in and 16 <= c_in <= 1024:
                    fused_qkv.append((name, c_in, order_map.get(name, 0)))

    def _filter_parallel(groups: dict[str, dict[str, str]], a_key: str, b_key: str):
        pairs = []
        for grp in groups.values():
            if a_key not in grp or b_key not in grp:
                continue
            ma, mb = grp[a_key], grp[b_key]
            meta_a, meta_b = _module_weight_axis(ep, ma), _module_weight_axis(ep, mb)
            if meta_a is None or meta_b is None:
                continue
            if meta_a[2] != meta_b[2] or not (8 <= meta_a[2] <= 1024):
                continue
            if ep.shapes[meta_a[0]] != ep.shapes[meta_b[0]]:
                continue
            pairs.append((ma, mb, min(order_map.get(ma, 0), order_map.get(mb, 0))))
        pairs.sort(key=lambda item: item[2])
        return pairs

    qk_pairs = _filter_parallel(qk_groups, "q", "k")
    gu_pairs = _filter_parallel(gu_groups, "g", "u")
    fused_qkv.sort(key=lambda item: item[2])
    mha_inproj.sort(key=lambda item: item[2])

    # Discover Grouped-Query Attention (GQA) Q <-> K pairs where c_out(Q) = G * c_out(K), G in (2,4,6,8).
    gqa_pairs: list[tuple[str, str, int, int]] = []
    for grp in qk_groups.values():
        if "q" not in grp or "k" not in grp:
            continue
        mq, mk = grp["q"], grp["k"]
        meta_q, meta_k = _module_io_axes(ep, mq), _module_io_axes(ep, mk)
        if meta_q is None or meta_k is None:
            continue
        cq, iq = meta_q[3], meta_q[4]
        ck, ik = meta_k[3], meta_k[4]
        if iq == ik and cq > ck and ck >= 16 and ck <= 1024 and cq % ck == 0:
            g_ratio = cq // ck
            if g_ratio in (2, 4, 6, 8) and cq <= 4096:
                gqa_pairs.append((mq, mk, int(g_ratio), min(order_map.get(mq, 0), order_map.get(mk, 0))))
    gqa_pairs.sort(key=lambda item: item[3])

    # Discover V <-> O pairs (separate V or fused QKV V-slice paired with attention output proj).
    vo_pairs: list[tuple[str, str, int | None, int]] = []
    seen_vo: set[tuple[str, str]] = set()
    for v_mod in v_mods:
        meta_v = _module_io_axes(ep, v_mod)
        if meta_v is None or not (8 <= meta_v[3] <= 1024):
            continue
        parent, _, _ = v_mod.rpartition(".")
        gparent, _, pleaf = parent.rpartition(".")
        search_parents = [parent]
        if pleaf in ("self", "self_attn", "attn", "attention") and gparent:
            search_parents.extend([gparent + ".output", gparent])
        v_ord = order_map.get(v_mod, 0)
        best_o = None
        for sp in search_parents:
            for o_mod in o_by_parent.get(sp, []):
                if o_mod == v_mod or o_mod.rsplit(".", 1)[-1] in (q_leaves | k_leaves | v_leaves):
                    continue
                meta_o = _module_io_axes(ep, o_mod)
                if meta_o is None or meta_o[4] != meta_v[3]:
                    continue
                if order_map.get(o_mod, 0) >= v_ord:
                    best_o = o_mod
                    break
            if best_o is not None:
                break
        if best_o is not None and (v_mod, best_o) not in seen_vo:
            seen_vo.add((v_mod, best_o))
            vo_pairs.append((v_mod, best_o, None, min(v_ord, order_map.get(best_o, 0))))

    for qkv_mod, d_slice, qkv_ord in fused_qkv:
        parent, _, _ = qkv_mod.rpartition(".")
        for o_mod in o_by_parent.get(parent, []):
            if o_mod == qkv_mod:
                continue
            meta_o = _module_io_axes(ep, o_mod)
            if meta_o is not None and meta_o[4] == d_slice and order_map.get(o_mod, 0) >= qkv_ord:
                if (qkv_mod, o_mod) not in seen_vo:
                    seen_vo.add((qkv_mod, o_mod))
                    vo_pairs.append((qkv_mod, o_mod, 2, qkv_ord))
                break
    vo_pairs.sort(key=lambda item: item[3])

    # Discover MLP fc1 <-> fc2 producer->consumer pairs (including BERT intermediate.dense -> output.dense).
    fc_pairs: list[tuple[str, str, int]] = []
    seen_fc: set[tuple[str, str]] = set()
    vo_o_set = {row[1] for row in vo_pairs}
    for m1 in fc1_mods:
        meta_1 = _module_io_axes(ep, m1)
        if meta_1 is None or not (8 <= meta_1[3] <= 8192):
            continue
        parent, _, _ = m1.rpartition(".")
        gparent, _, pleaf = parent.rpartition(".")
        search_parents = [parent]
        if pleaf == "intermediate" and gparent:
            search_parents.append(gparent + ".output")
        ord1 = order_map.get(m1, 0)
        for sp in search_parents:
            matched = False
            for m2 in fc2_by_parent.get(sp, []):
                if m2 == m1 or m2 in vo_o_set:
                    continue
                meta_2 = _module_io_axes(ep, m2)
                if meta_2 is None:
                    continue
                # Producer out == Consumer in, and avoid pairing Q/K/V with unrelated projections.
                if meta_1[3] == meta_2[4] and meta_1[4] == meta_2[3] and order_map.get(m2, 0) >= ord1:
                    if (m1, m2) not in seen_fc:
                        seen_fc.add((m1, m2))
                        fc_pairs.append((m1, m2, ord1))
                    matched = True
                    break
            if matched:
                break
    fc_pairs.sort(key=lambda item: item[2])

    bn_pairs = moment_repair.eligible(ep.info)
    bn_producers = {p[0] for p in bn_pairs}

    # Discover non-BN consecutive Conv2d->Conv2d / Conv1d->Conv1d pairs inside shared parent blocks.
    conv_pairs: list[tuple[str, str, int]] = []
    for parent, mods in conv_by_parent.items():
        if len(mods) < 2:
            continue
        mods_sorted = sorted(mods, key=lambda n: order_map.get(n, 0))
        for idx in range(len(mods_sorted) - 1):
            c1, c2 = mods_sorted[idx], mods_sorted[idx + 1]
            if c1 in bn_producers or ep.kinds.get(c1) != ep.kinds.get(c2):
                continue
            m1, m2 = _module_io_axes(ep, c1), _module_io_axes(ep, c2)
            if m1 is None or m2 is None:
                continue
            if m1[3] == m2[4] and 8 <= m1[3] <= 1024:
                conv_pairs.append((c1, c2, order_map.get(c1, 0)))
    conv_pairs.sort(key=lambda item: item[2])

    return {
        "bn_pairs": bn_pairs,
        "qk_pairs": _cap_even(qk_pairs, MAX_PAIRS_PER_FAMILY),
        "gqa_pairs": _cap_even(gqa_pairs, MAX_PAIRS_PER_FAMILY),
        "gu_pairs": _cap_even(gu_pairs, MAX_PAIRS_PER_FAMILY),
        "fused_qkv": _cap_even(fused_qkv, MAX_PAIRS_PER_FAMILY),
        "mha_inproj": _cap_even(mha_inproj, MAX_PAIRS_PER_FAMILY),
        "vo_pairs": _cap_even(vo_pairs, MAX_PAIRS_PER_FAMILY),
        "fc_pairs": _cap_even(fc_pairs, MAX_PAIRS_PER_FAMILY),
        "conv_pairs": _cap_even(conv_pairs, MAX_PAIRS_PER_FAMILY),
    }


def _solve_split_half_matching(
    c0: np.ndarray,
    c1: np.ndarray,
    allow_head_blocks: bool,
    min_cycle_margin: float,
    min_cycle_abs: float,
) -> list[tuple[float, float, str, np.ndarray, np.ndarray]]:
    n = c0.shape[0]
    if c0.shape != (n, n) or c1.shape != (n, n) or n < 2:
        return []
    if not (np.isfinite(c0).all() and np.isfinite(c1).all()):
        return []

    results: list[tuple[float, float, str, np.ndarray, np.ndarray]] = []
    ix = np.arange(n)
    c_avg = 0.5 * (c0 + c1)

    if allow_head_blocks:
        for block in HEAD_BLOCK_SIZES:
            m = n // block
            if n % block != 0 or m < 2:
                continue

            def _head_affinity(cmat: np.ndarray) -> np.ndarray:
                blocks = cmat.reshape(m, block, m, block)
                frob = np.mean(blocks ** 2, axis=(1, 3))
                diag_idx = np.arange(block)
                diag_e = np.mean(blocks[:, diag_idx, :, diag_idx] ** 2, axis=0)
                return 0.5 * frob + 0.5 * diag_e

            aff0 = _head_affinity(c0)
            aff1 = _head_affinity(c1)
            ord0 = linear_sum_assignment(-aff0)[1]
            ord1 = linear_sum_assignment(-aff1)[1]
            if not np.array_equal(ord0, ord1):
                continue
            b_ix = np.arange(m)
            changed = ord0 != b_ix
            if not np.any(changed):
                continue
            gains = [
                float(
                    np.mean(
                        np.log(
                            (aff[b_ix[changed], ord0[changed]] + 1e-8)
                            / (aff.diagonal()[changed] + 1e-8)
                        )
                    )
                )
                for aff in (aff0, aff1)
            ]
            min_e = min(
                float(np.mean(aff[b_ix[changed], ord0[changed]])) for aff in (aff0, aff1)
            )
            if min(gains) >= HEAD_MIN_LOG_GAIN and min_e >= HEAD_MIN_ENERGY:
                src = (ord0[:, None] * block + np.arange(block)).ravel()
                head_signs = np.ones(n, dtype=np.float64)
                for h_i in range(m):
                    if not changed[h_i]:
                        continue
                    sl_r = slice(h_i * block, (h_i + 1) * block)
                    sl_c = slice(int(ord0[h_i]) * block, (int(ord0[h_i]) + 1) * block)
                    tr0 = float(np.trace(c0[sl_r, sl_c]))
                    tr1 = float(np.trace(c1[sl_r, sl_c]))
                    if tr0 < 0 and tr1 < 0 and min(abs(tr0), abs(tr1)) > 0.1 * block:
                        head_signs[sl_r] = -1.0
                before_e = float(np.mean(0.5 * (aff0.diagonal()[changed] + aff1.diagonal()[changed])))
                after_e = float(
                    np.mean(0.5 * (aff0[b_ix[changed], ord0[changed]] + aff1[b_ix[changed], ord0[changed]]))
                )
                rel_drop = max(0.0, 1.0 - (before_e + 1e-8) / (after_e + 1e-8))
                results.append((min(gains), rel_drop, f"head_perm_b{block}", src, head_signs))

    ord0 = linear_sum_assignment(-np.abs(c0))[1]
    ord1 = linear_sum_assignment(-np.abs(c1))[1]
    ord_avg = linear_sum_assignment(-np.abs(c_avg))[1]
    src = ix.copy()
    signs = np.ones(n, dtype=np.float64)
    seen: set[int] = set()
    cycle_margins: list[float] = []
    before_abs_list: list[float] = []
    after_abs_list: list[float] = []

    for i in ix:
        i_int = int(i)
        if i_int in seen:
            continue
        chain: list[int] = []
        j = i_int
        while j not in seen:
            seen.add(j)
            chain.append(j)
            j = int(ord_avg[j])
        if len(chain) <= 1:
            continue
        ch = np.asarray(chain, dtype=np.int64)
        tgt = ord_avg[ch]
        if not (np.array_equal(ord0[ch], tgt) and np.array_equal(ord1[ch], tgt)):
            continue
        s0 = np.sign(c0[ch, tgt])
        s1 = np.sign(c1[ch, tgt])
        if not np.array_equal(s0, s1) or np.any(s0 == 0):
            continue
        m0 = np.abs(c0[ch, tgt]) - np.abs(c0[ch, ch])
        m1 = np.abs(c1[ch, tgt]) - np.abs(c1[ch, ch])
        a0 = np.abs(c0[ch, tgt])
        a1 = np.abs(c1[ch, tgt])
        if (
            float(np.min(np.minimum(m0, m1))) >= min_cycle_margin
            and float(np.min(np.minimum(a0, a1))) >= min_cycle_abs
        ):
            src[ch] = tgt
            signs[ch] = s0
            cycle_margins.append(float(np.mean(np.minimum(m0, m1))))
            before_abs_list.append(float(np.mean(0.5 * (np.abs(c0[ch, ch]) + np.abs(c1[ch, ch])))))
            after_abs_list.append(float(np.mean(0.5 * (a0 + a1))))

    d0 = np.diag(c0)
    d1 = np.diag(c1)
    peer_med = min(float(np.median(d0)), float(np.median(d1)))
    if peer_med >= PURE_SIGN_MIN_PEER_MEDIAN:
        neg_mask = (src == ix) & (d0 <= PURE_SIGN_MAX_DIAG) & (d1 <= PURE_SIGN_MAX_DIAG)
        if 0 < int(np.sum(neg_mask)) <= max(1, n // 2):
            signs[neg_mask] = -1.0
            neg_gain = float(np.mean(np.minimum(-d0[neg_mask], -d1[neg_mask])))
            cycle_margins.append(neg_gain)
            before_abs_list.append(0.0)
            after_abs_list.append(neg_gain)

    changed_mask = (src != ix) | (signs != 1.0)
    if np.any(changed_mask) and cycle_margins:
        gain = float(np.mean(cycle_margins))
        b_mean = float(np.mean(before_abs_list))
        a_mean = float(np.mean(after_abs_list))
        rel_drop = max(0.0, min(1.0, (a_mean - b_mean) / max(a_mean, 1e-6)))
        results.append((gain, rel_drop, "signed_cycle", src, signs))

    results.sort(key=lambda item: -item[0])
    return results


def _split_matrix_corrs(wa: np.ndarray, wb: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if (
        wa.ndim != 2
        or wb.ndim != 2
        or wa.shape[1] != wb.shape[1]
        or wa.shape[0] < 2
        or wb.shape[0] < 2
        or wa.shape[1] < 4
    ):
        return None
    if wa.shape[1] > 256:
        idx = np.linspace(0, wa.shape[1] - 1, 256, dtype=int)
        wa, wb = wa[:, idx], wb[:, idx]
    na0, na1 = _normalized_columns(wa[:, 0::2].T), _normalized_columns(wa[:, 1::2].T)
    nb0, nb1 = _normalized_columns(wb[:, 0::2].T), _normalized_columns(wb[:, 1::2].T)
    if na0 is None or na1 is None or nb0 is None or nb1 is None:
        return None
    return na0.T @ nb0, na1.T @ nb1


def _static_weight_split_corrs(ep: Episode, mod_a: str, mod_b: str) -> tuple[np.ndarray, np.ndarray] | None:
    meta_a, meta_b = _module_weight_axis(ep, mod_a), _module_weight_axis(ep, mod_b)
    if meta_a is None or meta_b is None or meta_a[2] != meta_b[2]:
        return None
    wa = np.moveaxis(ep.orig(meta_a[0]), meta_a[1], 0).reshape(meta_a[2], -1).astype(np.float64)
    wb = np.moveaxis(ep.orig(meta_b[0]), meta_b[1], 0).reshape(meta_b[2], -1).astype(np.float64)
    return _split_matrix_corrs(wa, wb)


def _pair_block_energy(wa: np.ndarray, wb: np.ndarray) -> tuple[float, float] | None:
    corrs = _split_matrix_corrs(wa, wb)
    if corrs is None:
        return None
    d = corrs[0].shape[0]
    block = next((b for b in (64, 32, 16) if d % b == 0 and d // b >= 2), 1)
    vals = []
    for c in corrs:
        diag_e = float(np.mean(np.abs(np.diag(c))))
        if block > 1:
            m = d // block
            blk = c.reshape(m, block, m, block)
            frob_diag = float(np.mean(blk[np.arange(m), :, np.arange(m), :] ** 2))
            vals.append(0.5 * frob_diag + 0.5 * diag_e)
        else:
            vals.append(diag_e)
    return vals[0], vals[1]


def _detect_square_transpose(wa: np.ndarray, wb: np.ndarray) -> list[tuple[str, float, float]]:
    """Detect whether transposing square D x D partner(s) restores split-half alignment."""
    if wa.ndim != 2 or wb.ndim != 2 or wa.shape != wb.shape:
        return []
    d, c_in = wa.shape
    if d != c_in or not (16 <= d <= 1024):
        return []
    e_id = _pair_block_energy(wa, wb)
    e_at = _pair_block_energy(wa.T, wb)
    e_bt = _pair_block_energy(wa, wb.T)
    if e_id is None or e_at is None or e_bt is None:
        return []
    out: list[tuple[str, float, float]] = []
    for side, e_cand in (("a", e_at), ("b", e_bt)):
        ratio = min(e_cand[0] / (e_id[0] + 1e-6), e_cand[1] / (e_id[1] + 1e-6))
        min_e = min(e_cand)
        if ratio >= TRANSPOSE_ENERGY_RATIO_MIN and min_e >= TRANSPOSE_ENERGY_FLOOR:
            gain = float(math.log(max(ratio, 1.0)))
            rel = float(max(0.0, 1.0 - max(e_id) / max(min_e, 1e-8)))
            out.append((side, gain, rel))
    out.sort(key=lambda row: -row[1])
    return out


def _detect_within_head_map(
    c0: np.ndarray, c1: np.ndarray
) -> tuple[float, float, str, np.ndarray, np.ndarray] | None:
    """Detect uniform within-head discrete permutations (reverse, roll, RoPE interleave/swap)."""
    d = c0.shape[0]
    best: tuple[float, float, str, np.ndarray, np.ndarray] | None = None
    for block in (32, 64, 128):
        if d % block != 0 or d // block < 2:
            continue
        m = d // block
        ix = np.arange(m)
        b0 = np.mean(c0.reshape(m, block, m, block)[ix, :, ix, :], axis=0)
        b1 = np.mean(c1.reshape(m, block, m, block)[ix, :, ix, :], axis=0)
        id0 = float(np.mean(np.abs(np.diag(b0))))
        id1 = float(np.mean(np.abs(np.diag(b1))))
        maps_b = _within_head_maps(block)
        if not maps_b:
            continue
        r_idx = np.arange(block)
        scores0: list[tuple[float, int]] = []
        scores1: list[tuple[float, int]] = []
        for idx, (_, perm) in enumerate(maps_b):
            s0 = float(np.mean(np.abs(b0[r_idx, perm])))
            s1 = float(np.mean(np.abs(b1[r_idx, perm])))
            scores0.append((s0, idx))
            scores1.append((s1, idx))
        scores0.sort(key=lambda x: -x[0])
        scores1.sort(key=lambda x: -x[0])
        top0_s, top0_i = scores0[0]
        top1_s, top1_i = scores1[0]
        if top0_i != top1_i:
            continue
        gain = min(top0_s - id0, top1_s - id1)
        min_s = min(top0_s, top1_s)
        if gain < WITHIN_HEAD_MIN_GAIN or min_s < WITHIN_HEAD_MIN_SCORE:
            continue
        tag, perm = maps_b[top0_i]
        v0 = b0[r_idx, perm]
        v1 = b1[r_idx, perm]
        sgn_blk = np.where((v0 < -0.20) & (v1 < -0.20), -1.0, 1.0)
        full_order = (np.arange(m, dtype=np.int64)[:, None] * block + perm[None, :]).ravel()
        full_signs = np.tile(sgn_blk, m)
        rel = float(max(0.0, gain / max(min_s, 1e-6)))
        cand = (float(gain), rel, f"wh_{block}_{tag}", full_order, full_signs)
        if best is None or cand[0] > best[0]:
            best = cand
    return best


def _detect_rescale_balancedness(
    wa_rows: np.ndarray, wb_rows: np.ndarray
) -> tuple[float, float, str, np.ndarray] | None:
    """Kunin et al. (ICLR 2021 Eq. 13): split-half rescale balancedness structured map recovery."""
    if wa_rows.ndim != 2 or wb_rows.ndim != 2:
        return None
    h, pa = wa_rows.shape
    hb, pb = wb_rows.shape
    if h != hb or not (8 <= h <= 8192) or pa < 4 or pb < 4:
        return None
    u0 = _standardize_vec(np.log(np.linalg.norm(wa_rows[:, 0::2], axis=1) + 1e-8))
    u1 = _standardize_vec(np.log(np.linalg.norm(wa_rows[:, 1::2], axis=1) + 1e-8))
    v0 = _standardize_vec(np.log(np.linalg.norm(wb_rows[:, 0::2], axis=1) + 1e-8))
    v1 = _standardize_vec(np.log(np.linalg.norm(wb_rows[:, 1::2], axis=1) + 1e-8))
    if u0 is None or u1 is None or v0 is None or v1 is None:
        return None
    id0 = float(np.mean(u0 * v0))
    id1 = float(np.mean(u1 * v1))
    maps_h = _structured_maps(h)
    if not maps_h:
        return None
    s0_list: list[tuple[float, int]] = []
    s1_list: list[tuple[float, int]] = []
    for idx, (_, perm) in enumerate(maps_h):
        s0_list.append((float(np.mean(u0[perm] * v0)), idx))
        s1_list.append((float(np.mean(u1[perm] * v1)), idx))
    s0_list.sort(key=lambda x: -x[0])
    s1_list.sort(key=lambda x: -x[0])
    r0, i0 = s0_list[0]
    r1, i1 = s1_list[0]
    if i0 != i1:
        return None
    sec0 = max(id0, s0_list[1][0] if len(s0_list) > 1 else -1.0)
    sec1 = max(id1, s1_list[1][0] if len(s1_list) > 1 else -1.0)
    gain = min(r0 - id0, r1 - id1)
    min_r = min(r0, r1)
    if (
        gain < RESCALE_BAL_MIN_GAIN
        or min_r < RESCALE_BAL_MIN_CORR
        or min(r0 - sec0, r1 - sec1) < RESCALE_BAL_RUNNER_MARGIN
    ):
        return None
    tag, perm = maps_h[i0]
    rel = float(max(0.0, gain / max(min_r, 1e-6)))
    return float(gain), rel, tag, perm


def _build_residual_peer_symmetries(
    ep: Episode,
    excluded: set[str],
    order_map: dict[str, int],
) -> list[DiscreteRepair]:
    """Kunin Eq. 12 + shared residual-basis peer profile discrete symmetry & transpose recovery."""
    groups: dict[tuple[str, tuple[int, ...], str], list[str]] = {}
    for name, mtype in ep.kinds.items():
        if mtype not in ("Linear", "Conv1D"):
            continue
        wkey = name + ".weight"
        sh = ep.shapes.get(wkey)
        if sh is None or len(sh) != 2 or min(sh) < 16 or max(sh) > 8192:
            continue
        role = re.sub(r"(?<=\.)\d+(?=\.|$)", "#", name)
        groups.setdefault((role, sh, mtype), []).append(name)

    cands: list[DiscreteRepair] = []
    for (role, sh, mtype), mods in groups.items():
        if len(mods) < 3:
            continue
        mods_sorted = _cap_even(sorted(mods, key=lambda n: order_map.get(n, 0)), MAX_PAIRS_PER_FAMILY)
        meta0 = _module_io_axes(ep, mods_sorted[0])
        if meta0 is None:
            continue
        _, out_axis, in_axis, c_out, c_in = meta0

        # Precompute split-half log-RMS profiles along both axes for every peer in this group.
        prof: dict[int, tuple[list[np.ndarray | None], list[np.ndarray | None]]] = {}
        for test_axis, other_axis in ((in_axis, out_axis), (out_axis, in_axis)):
            p0_list: list[np.ndarray | None] = []
            p1_list: list[np.ndarray | None] = []
            for m in mods_sorted:
                w = np.moveaxis(ep.orig(m + ".weight").astype(np.float64), test_axis, 0)
                if w.shape[1] < 4:
                    p0_list.append(None)
                    p1_list.append(None)
                    continue
                p0_list.append(_standardize_vec(np.log(np.linalg.norm(w[:, 0::2], axis=1) + 1e-8)))
                p1_list.append(_standardize_vec(np.log(np.linalg.norm(w[:, 1::2], axis=1) + 1e-8)))
            prof[test_axis] = (p0_list, p1_list)

        for test_axis, other_axis, axis_tag in (
            (in_axis, out_axis, "in"),
            (out_axis, in_axis, "out"),
        ):
            p0_list, p1_list = prof[test_axis]
            valid_idx = [i for i in range(len(mods_sorted)) if p0_list[i] is not None and p1_list[i] is not None]
            if len(valid_idx) < 3:
                continue
            mat0 = np.stack([p0_list[i] for i in valid_idx], axis=0)
            mat1 = np.stack([p1_list[i] for i in valid_idx], axis=0)
            n_val, dim = mat0.shape
            id0 = np.zeros(n_val, dtype=np.float64)
            id1 = np.zeros(n_val, dtype=np.float64)
            refs0: list[np.ndarray | None] = []
            refs1: list[np.ndarray | None] = []
            for pos in range(n_val):
                others = [j for j in range(n_val) if j != pos]
                r0 = _standardize_vec(np.median(mat0[others], axis=0))
                r1 = _standardize_vec(np.median(mat1[others], axis=0))
                refs0.append(r0)
                refs1.append(r1)
                if r0 is not None and r1 is not None:
                    id0[pos] = float(np.mean(mat0[pos] * r0))
                    id1[pos] = float(np.mean(mat1[pos] * r1))
            med0 = float(np.median(id0))
            med1 = float(np.median(id1))
            # Peer Consensus Gate: family MUST share a canonical basis!
            if med0 < RESID_PEER_CONSENSUS_MIN or med1 < RESID_PEER_CONSENSUS_MIN:
                continue
            maps_d = _structured_maps(dim)
            if not maps_d:
                continue
            for pos in range(n_val):
                mod = mods_sorted[valid_idx[pos]]
                if (mod + ".weight") in excluded:
                    continue
                if max(id0[pos], id1[pos]) >= min(med0, med1) - 0.22:
                    continue
                r0, r1 = refs0[pos], refs1[pos]
                if r0 is None or r1 is None:
                    continue
                # Also check square transpose W.T when square!
                if c_in == c_out:
                    op0 = prof[other_axis][0][valid_idx[pos]]
                    op1 = prof[other_axis][1][valid_idx[pos]]
                    if op0 is not None and op1 is not None:
                        t0 = float(np.mean(op0 * r0))
                        t1 = float(np.mean(op1 * r1))
                        tgain = min(t0 - id0[pos], t1 - id1[pos])
                        if tgain >= RESID_PEER_MIN_GAIN and min(t0, t1) >= RESID_PEER_MIN_CORR:
                            delta_t = _apply_transpose_2d(ep, mod)
                            if delta_t is not None:
                                cands.append(
                                    DiscreteRepair(
                                        label=f"peer_transpose_{mod}",
                                        family="resid_peer_sym",
                                        module_name=mod,
                                        pair_key=f"resid_peer_sym:{mod}",
                                        depth_order=order_map.get(mod, 0),
                                        edits=delta_t,
                                        invariant_gain=float(tgain),
                                        relative_drop=float(max(0.0, tgain / max(min(t0, t1), 1e-6))),
                                        split_consistent=True,
                                        params_count=size(delta_t),
                                    )
                                )
                                continue
                s0_list: list[tuple[float, int]] = []
                s1_list: list[tuple[float, int]] = []
                v0, v1 = mat0[pos], mat1[pos]
                for idx_m, (_, perm) in enumerate(maps_d):
                    s0_list.append((float(np.mean(v0[perm] * r0)), idx_m))
                    s1_list.append((float(np.mean(v1[perm] * r1)), idx_m))
                s0_list.sort(key=lambda x: -x[0])
                s1_list.sort(key=lambda x: -x[0])
                c0_top, idx0 = s0_list[0]
                c1_top, idx1 = s1_list[0]
                if idx0 != idx1:
                    continue
                sec0 = max(id0[pos], s0_list[1][0] if len(s0_list) > 1 else -1.0)
                sec1 = max(id1[pos], s1_list[1][0] if len(s1_list) > 1 else -1.0)
                gain = min(c0_top - id0[pos], c1_top - id1[pos])
                min_c = min(c0_top, c1_top)
                if (
                    gain < RESID_PEER_MIN_GAIN
                    or min_c < RESID_PEER_MIN_CORR
                    or min(c0_top - sec0, c1_top - sec1) < RESID_PEER_RUNNER_MARGIN
                ):
                    continue
                tag, perm = maps_d[idx0]
                delta = _apply_axis_perm_sign(
                    ep, mod, test_axis, perm, include_bias=(test_axis == out_axis)
                )
                if delta is None:
                    continue
                cands.append(
                    DiscreteRepair(
                        label=f"peer_{axis_tag}_{tag}_{mod}",
                        family="resid_peer_sym",
                        module_name=mod,
                        pair_key=f"resid_peer_sym:{mod}",
                        depth_order=order_map.get(mod, 0),
                        edits=delta,
                        invariant_gain=float(gain),
                        relative_drop=float(max(0.0, gain / max(min_c, 1e-6))),
                        split_consistent=True,
                        params_count=size(delta),
                    )
                )
    cands.sort(key=lambda r: (-r.invariant_gain, r.depth_order))
    return cands[:MAX_CANDIDATES_PER_FAMILY]


def _build_conv2d_dihedral_symmetries(
    ep: Episode,
    excluded: set[str],
    order_map: dict[str, int],
) -> list[DiscreteRepair]:
    """Non-BN Conv2d 8-dihedral spatial kernel symmetry recovery (rot90 + fliplr)."""
    role_groups: dict[tuple[str, int, int], list[str]] = {}
    all_by_k: dict[tuple[int, int], list[str]] = {}
    for name, mtype in ep.kinds.items():
        if mtype != "Conv2d":
            continue
        wkey = name + ".weight"
        sh = ep.shapes.get(wkey)
        if sh is None or len(sh) != 4 or sh[2] != sh[3] or not (2 <= sh[2] <= 11):
            continue
        if sh[0] * sh[1] < 16:
            continue
        role = re.sub(r"(?<=\.)\d+(?=\.|$)", "#", name)
        role_groups.setdefault((role, int(sh[2]), int(sh[3])), []).append(name)
        all_by_k.setdefault((int(sh[2]), int(sh[3])), []).append(name)

    grouped_mods: set[str] = set()
    work_groups: list[tuple[list[str], float]] = []
    for (_, kh, kw), mods in role_groups.items():
        if len(mods) >= 3:
            work_groups.append((mods, DIHEDRAL_PEER_CONSENSUS_MIN))
            grouped_mods.update(mods)
    for (kh, kw), mods in all_by_k.items():
        leftover = [m for m in mods if m not in grouped_mods]
        if len(mods) >= 4 and leftover:
            work_groups.append((mods, DIHEDRAL_FALLBACK_CONSENSUS_MIN))

    dihedral_ops = [
        (k_rot, do_flip, f"r{k_rot}" + ("f" if do_flip else ""))
        for k_rot in (0, 1, 2, 3)
        for do_flip in (False, True)
        if not (k_rot == 0 and not do_flip)
    ]

    cands: list[DiscreteRepair] = []
    seen_mods: set[str] = set()
    for mods, consensus_min in work_groups:
        mods_sorted = _cap_even(sorted(mods, key=lambda n: order_map.get(n, 0)), MAX_PAIRS_PER_FAMILY)
        sig0_list: list[np.ndarray | None] = []
        sig1_list: list[np.ndarray | None] = []
        for m in mods_sorted:
            w = ep.orig(m + ".weight").astype(np.float64)
            kh, kw = int(w.shape[2]), int(w.shape[3])
            flat = w.reshape(-1, kh, kw)
            if flat.shape[0] < 16:
                sig0_list.append(None)
                sig1_list.append(None)
                continue
            h0, h1 = flat[0::2], flat[1::2]
            # Mask out the dihedral-invariant center pixel on odd k x k kernels so orientation drives score.
            mask = np.ones((kh, kw), dtype=bool)
            if kh % 2 == 1 and kh >= 3:
                mask[kh // 2, kw // 2] = False

            def _std_masked(grid: np.ndarray) -> np.ndarray | None:
                vals = _standardize_vec(grid[mask])
                if vals is None:
                    return None
                out_g = np.zeros((kh, kw), dtype=np.float64)
                out_g[mask] = vals
                return out_g

            e0 = _std_masked(np.mean(h0 * h0, axis=0))
            m0 = _std_masked(np.mean(h0, axis=0))
            e1 = _std_masked(np.mean(h1 * h1, axis=0))
            m1 = _std_masked(np.mean(h1, axis=0))
            if e0 is None or m0 is None or e1 is None or m1 is None:
                sig0_list.append(None)
                sig1_list.append(None)
                continue
            sig0_list.append(np.stack([e0, m0], axis=0))
            sig1_list.append(np.stack([e1, m1], axis=0))
        valid_idx = [i for i in range(len(mods_sorted)) if sig0_list[i] is not None and sig1_list[i] is not None]
        if len(valid_idx) < 3:
            continue
        arr0 = np.stack([sig0_list[i] for i in valid_idx], axis=0)
        arr1 = np.stack([sig1_list[i] for i in valid_idx], axis=0)
        kh_g, kw_g = int(arr0.shape[2]), int(arr0.shape[3])
        mask2 = np.ones((2, kh_g, kw_g), dtype=bool)
        if kh_g % 2 == 1 and kh_g >= 3:
            mask2[:, kh_g // 2, kw_g // 2] = False
        n_val = len(valid_idx)
        id0 = np.zeros(n_val, dtype=np.float64)
        id1 = np.zeros(n_val, dtype=np.float64)
        refs0: list[np.ndarray | None] = []
        refs1: list[np.ndarray | None] = []
        for pos in range(n_val):
            others = [j for j in range(n_val) if j != pos]
            r0_v = _standardize_vec(np.median(arr0[others], axis=0)[mask2])
            r1_v = _standardize_vec(np.median(arr1[others], axis=0)[mask2])
            if r0_v is None or r1_v is None:
                refs0.append(None)
                refs1.append(None)
                continue
            refs0.append(r0_v)
            refs1.append(r1_v)
            id0[pos] = float(np.mean(arr0[pos][mask2] * r0_v))
            id1[pos] = float(np.mean(arr1[pos][mask2] * r1_v))
        med0 = float(np.median(id0))
        med1 = float(np.median(id1))
        if med0 < consensus_min or med1 < consensus_min:
            continue
        for pos in range(n_val):
            mod = mods_sorted[valid_idx[pos]]
            if mod in seen_mods or (mod + ".weight") in excluded:
                continue
            if max(id0[pos], id1[pos]) >= min(med0, med1) - 0.22:
                continue
            r0_v, r1_v = refs0[pos], refs1[pos]
            if r0_v is None or r1_v is None:
                continue
            s0_ops: list[tuple[float, int]] = []
            s1_ops: list[tuple[float, int]] = []
            for idx_op, (k_rot, do_flip, _) in enumerate(dihedral_ops):
                t0 = _apply_dihedral_array(arr0[pos], k_rot, do_flip, axes=(1, 2))[mask2]
                t1 = _apply_dihedral_array(arr1[pos], k_rot, do_flip, axes=(1, 2))[mask2]
                s0_ops.append((float(np.mean(t0 * r0_v)), idx_op))
                s1_ops.append((float(np.mean(t1 * r1_v)), idx_op))
            s0_ops.sort(key=lambda x: -x[0])
            s1_ops.sort(key=lambda x: -x[0])
            c0_top, op0 = s0_ops[0]
            c1_top, op1 = s1_ops[0]
            if op0 != op1:
                continue
            sec0 = max(id0[pos], s0_ops[1][0] if len(s0_ops) > 1 else -1.0)
            sec1 = max(id1[pos], s1_ops[1][0] if len(s1_ops) > 1 else -1.0)
            gain = min(c0_top - id0[pos], c1_top - id1[pos])
            min_c = min(c0_top, c1_top)
            if (
                gain < DIHEDRAL_MIN_GAIN
                or min_c < DIHEDRAL_MIN_CORR
                or min(c0_top - sec0, c1_top - sec1) < DIHEDRAL_RUNNER_MARGIN
            ):
                continue
            k_rot, do_flip, tag = dihedral_ops[op0]
            delta = _apply_conv2d_dihedral(ep, mod, k_rot, do_flip)
            if delta is None:
                continue
            seen_mods.add(mod)
            cands.append(
                DiscreteRepair(
                    label=f"conv_dihedral_{tag}_{mod}",
                    family="conv2d_dihedral_sym",
                    module_name=mod,
                    pair_key=f"conv2d_dihedral_sym:{mod}",
                    depth_order=order_map.get(mod, 0),
                    edits=delta,
                    invariant_gain=float(gain),
                    relative_drop=float(max(0.0, gain / max(min_c, 1e-6))),
                    split_consistent=True,
                    params_count=size(delta),
                )
            )
    cands.sort(key=lambda r: (-r.invariant_gain, r.depth_order))
    return cands[:MAX_CANDIDATES_PER_FAMILY]


def build_weight_symmetry_bank(
    ep: Episode,
    pairs_info: dict[str, list[tuple]],
    exclude_tensors: set[str] | None = None,
) -> list[DiscreteRepair]:
    """Zero-pass Conservation-Law discrete symmetry bank across all architectures (0 raw reads)."""
    excluded = exclude_tensors or set()
    order_map = _module_order_map(ep.info)
    bank: list[DiscreteRepair] = []

    # 1. Q <-> K bilinear head LAP + sign flips + square transpose + within-head maps.
    qk_cands: list[DiscreteRepair] = []
    for mod_q, mod_k, depth_ord in pairs_info["qk_pairs"]:
        if (mod_q + ".weight") in excluded or (mod_k + ".weight") in excluded:
            continue
        corrs = _static_weight_split_corrs(ep, mod_q, mod_k)
        if corrs is None:
            continue
        matches = _solve_split_half_matching(
            corrs[0],
            corrs[1],
            allow_head_blocks=True,
            min_cycle_margin=CYCLE_MIN_MARGIN,
            min_cycle_abs=CYCLE_MIN_ABS_CORR,
        )
        for gain, rel_drop, tag, order, signs in matches[:1]:
            inv_order = np.argsort(order)
            inv_signs = signs[inv_order]
            for target_mod, ord_use, sgn_use in (
                (mod_k, order, signs),
                (mod_q, inv_order, inv_signs),
            ):
                delta = _apply_channel_perm_sign(ep, target_mod, ord_use, sgn_use)
                if delta is None:
                    continue
                qk_cands.append(
                    DiscreteRepair(
                        label=f"qk_{tag}_{target_mod}",
                        family="qk_sym",
                        module_name=target_mod,
                        pair_key=f"qk_sym:{mod_q}|{mod_k}",
                        depth_order=depth_ord,
                        edits=delta,
                        invariant_gain=gain,
                        relative_drop=rel_drop,
                        split_consistent=True,
                        params_count=size(delta),
                    )
                )
        # Within-head structured maps (reverse, roll, RoPE interleave/pair-swap).
        if not matches:
            wh = _detect_within_head_map(corrs[0], corrs[1])
            if wh is not None:
                gain, rel_drop, tag, order, signs = wh
                inv_order = np.argsort(order)
                inv_signs = signs[inv_order]
                for target_mod, ord_use, sgn_use in (
                    (mod_k, order, signs),
                    (mod_q, inv_order, inv_signs),
                ):
                    delta = _apply_channel_perm_sign(ep, target_mod, ord_use, sgn_use)
                    if delta is None:
                        continue
                    qk_cands.append(
                        DiscreteRepair(
                            label=f"qk_{tag}_{target_mod}",
                            family="qk_sym",
                            module_name=target_mod,
                            pair_key=f"qk_sym:{mod_q}|{mod_k}",
                            depth_order=depth_ord,
                            edits=delta,
                            invariant_gain=gain,
                            relative_drop=rel_drop,
                            split_consistent=True,
                            params_count=size(delta),
                        )
                    )
        # Square transpose symmetry W_Q.T / W_K.T.
        meta_q, meta_k = _module_weight_axis(ep, mod_q), _module_weight_axis(ep, mod_k)
        if meta_q is not None and meta_k is not None:
            wq = np.moveaxis(ep.orig(meta_q[0]), meta_q[1], 0).astype(np.float64)
            wk = np.moveaxis(ep.orig(meta_k[0]), meta_k[1], 0).astype(np.float64)
            for side, gain, rel_drop in _detect_square_transpose(wq, wk):
                target_mod = mod_q if side == "a" else mod_k
                delta = _apply_transpose_2d(ep, target_mod)
                if delta is not None:
                    qk_cands.append(
                        DiscreteRepair(
                            label=f"qk_transpose_{target_mod}",
                            family="qk_sym",
                            module_name=target_mod,
                            pair_key=f"qk_sym:{mod_q}|{mod_k}",
                            depth_order=depth_ord,
                            edits=delta,
                            invariant_gain=gain,
                            relative_drop=rel_drop,
                            split_consistent=True,
                            params_count=size(delta),
                        )
                    )
    qk_cands.sort(key=lambda r: (-r.invariant_gain, r.depth_order))
    bank.extend(qk_cands[:MAX_CANDIDATES_PER_FAMILY])

    # 2. SwiGLU gate <-> up parallel symmetry.
    gu_cands: list[DiscreteRepair] = []
    for mod_g, mod_u, depth_ord in pairs_info["gu_pairs"]:
        if (mod_g + ".weight") in excluded or (mod_u + ".weight") in excluded:
            continue
        corrs = _static_weight_split_corrs(ep, mod_g, mod_u)
        if corrs is None:
            continue
        matches = _solve_split_half_matching(
            corrs[0],
            corrs[1],
            allow_head_blocks=False,
            min_cycle_margin=CYCLE_MIN_MARGIN,
            min_cycle_abs=CYCLE_MIN_ABS_CORR,
        )
        for gain, rel_drop, tag, order, signs in matches[:1]:
            inv_order = np.argsort(order)
            inv_signs = signs[inv_order]
            for target_mod, ord_use, sgn_use in (
                (mod_u, order, signs),
                (mod_g, inv_order, inv_signs),
            ):
                delta = _apply_channel_perm_sign(ep, target_mod, ord_use, sgn_use)
                if delta is None:
                    continue
                gu_cands.append(
                    DiscreteRepair(
                        label=f"gu_{tag}_{target_mod}",
                        family="gate_up_sym",
                        module_name=target_mod,
                        pair_key=f"gate_up_sym:{mod_g}|{mod_u}",
                        depth_order=depth_ord,
                        edits=delta,
                        invariant_gain=gain,
                        relative_drop=rel_drop,
                        split_consistent=True,
                        params_count=size(delta),
                    )
                )
    gu_cands.sort(key=lambda r: (-r.invariant_gain, r.depth_order))
    bank.extend(gu_cands[:MAX_CANDIDATES_PER_FAMILY])

    # 3. Contiguous fused QKV (c_attn / qkv / query_key_value) Q <-> K symmetry + within-head maps.
    qkv_cands: list[DiscreteRepair] = []
    for mod_qkv, d_slice, depth_ord in pairs_info["fused_qkv"]:
        if (mod_qkv + ".weight") in excluded:
            continue
        meta = _module_weight_axis(ep, mod_qkv)
        if meta is None:
            continue
        wkey, axis, c_out = meta
        if c_out != 3 * d_slice:
            continue
        w_moved = np.moveaxis(ep.orig(wkey), axis, 0).reshape(c_out, -1).astype(np.float64)
        corrs = _split_matrix_corrs(w_moved[:d_slice], w_moved[d_slice : 2 * d_slice])
        if corrs is None:
            continue
        matches = _solve_split_half_matching(
            corrs[0],
            corrs[1],
            allow_head_blocks=True,
            min_cycle_margin=CYCLE_MIN_MARGIN,
            min_cycle_abs=CYCLE_MIN_ABS_CORR,
        )
        if not matches:
            wh = _detect_within_head_map(corrs[0], corrs[1])
            if wh is not None:
                matches = [wh]
        for gain, rel_drop, tag, order, signs in matches[:1]:
            inv_order = np.argsort(order)
            inv_signs = signs[inv_order]
            for slot_idx, tag_side, ord_use, sgn_use in (
                (1, "k", order, signs),
                (0, "q", inv_order, inv_signs),
            ):
                delta = _apply_fused_qkv_slice_perm_sign(
                    ep, mod_qkv, slot_idx, d_slice, ord_use, sgn_use
                )
                if delta is None:
                    continue
                qkv_cands.append(
                    DiscreteRepair(
                        label=f"fqkv_{tag_side}_{tag}_{mod_qkv}",
                        family="fused_qkv_sym",
                        module_name=mod_qkv,
                        pair_key=f"fused_qkv_sym:{mod_qkv}",
                        depth_order=depth_ord,
                        edits=delta,
                        invariant_gain=gain,
                        relative_drop=rel_drop,
                        split_consistent=True,
                        params_count=size(delta),
                    )
                )
    qkv_cands.sort(key=lambda r: (-r.invariant_gain, r.depth_order))
    bank.extend(qkv_cands[:MAX_CANDIDATES_PER_FAMILY])

    # 3b. PyTorch MultiheadAttention in_proj_weight ([3*D, D]) Q <-> K head LAP + sign flips.
    mha_cands: list[DiscreteRepair] = []
    for mod_mha, d_slice, depth_ord in pairs_info.get("mha_inproj", []):
        ipw = mod_mha + ".in_proj_weight"
        if ipw in excluded or ipw not in ep.shapes:
            continue
        w_ip = ep.orig(ipw).astype(np.float64)
        if w_ip.ndim != 2 or w_ip.shape[0] != 3 * d_slice:
            continue
        corrs = _split_matrix_corrs(w_ip[:d_slice], w_ip[d_slice : 2 * d_slice])
        if corrs is None:
            continue
        matches = _solve_split_half_matching(
            corrs[0],
            corrs[1],
            allow_head_blocks=True,
            min_cycle_margin=CYCLE_MIN_MARGIN,
            min_cycle_abs=CYCLE_MIN_ABS_CORR,
        )
        for gain, rel_drop, tag, order, signs in matches[:1]:
            inv_order = np.argsort(order)
            inv_signs = signs[inv_order]
            for slot_idx, tag_side, ord_use, sgn_use in (
                (1, "k", order, signs),
                (0, "q", inv_order, inv_signs),
            ):
                sl = slice(slot_idx * d_slice, (slot_idx + 1) * d_slice)
                old_w = ep.orig(ipw)
                new_w = old_w.copy()
                new_w[sl] = old_w[sl][ord_use] * sgn_use[:, None].astype(old_w.dtype)
                arrs: dict[str, np.ndarray] = {ipw: new_w}
                ipb = mod_mha + ".in_proj_bias"
                if ipb in ep.shapes and ep.shapes[ipb] == (3 * d_slice,):
                    old_b = ep.orig(ipb)
                    new_b = old_b.copy()
                    new_b[sl] = old_b[sl][ord_use] * sgn_use.astype(old_b.dtype)
                    arrs[ipb] = new_b
                delta = ep.changes(arrs)
                if not delta or size(delta) > ep.limit:
                    continue
                mha_cands.append(
                    DiscreteRepair(
                        label=f"mha_{tag_side}_{tag}_{mod_mha}",
                        family="fused_qkv_sym",
                        module_name=mod_mha,
                        pair_key=f"mha_inproj:{mod_mha}",
                        depth_order=depth_ord,
                        edits=delta,
                        invariant_gain=gain,
                        relative_drop=rel_drop,
                        split_consistent=True,
                        params_count=size(delta),
                    )
                )
    mha_cands.sort(key=lambda r: (-r.invariant_gain, r.depth_order))
    bank.extend(mha_cands[:MAX_CANDIDATES_PER_FAMILY])

    # 3c. Grouped-Query Attention (GQA) Q <-> K head-group LAP + sign flips (Qwen/Llama/Mistral/Gemma).
    gqa_cands: list[DiscreteRepair] = []
    for mod_q, mod_k, g_ratio, depth_ord in pairs_info.get("gqa_pairs", []):
        if (mod_q + ".weight") in excluded or (mod_k + ".weight") in excluded:
            continue
        meta_q, meta_k = _module_io_axes(ep, mod_q), _module_io_axes(ep, mod_k)
        if meta_q is None or meta_k is None:
            continue
        wq = np.moveaxis(ep.orig(meta_q[0]), meta_q[1], 0).reshape(meta_q[3], -1).astype(np.float64)
        wk = np.moveaxis(ep.orig(meta_k[0]), meta_k[1], 0).reshape(meta_k[3], -1).astype(np.float64)
        corrs = _split_matrix_corrs(wq, wk)
        if corrs is None:
            continue
        c0_g, c1_g = corrs
        ck = meta_k[3]
        best_gqa = None
        for block in HEAD_BLOCK_SIZES:
            if ck % block != 0:
                continue
            m_k = ck // block
            if m_k < 2:
                continue
            affs = []
            traces = []
            for cs in (c0_g, c1_g):
                blk = cs.reshape(m_k, g_ratio, block, m_k, block)
                frob = np.mean(blk * blk, axis=(1, 2, 4))
                diag_blk = np.diagonal(blk, axis1=2, axis2=4)  # (m_k, g_ratio, m_k, block)
                diag_abs = np.mean(np.abs(diag_blk), axis=(1, 3))
                tr_blk = np.mean(diag_blk, axis=(1, 3))
                affs.append(0.5 * frob + 0.5 * diag_abs)
                traces.append(tr_blk)
            orders = [linear_sum_assignment(-a)[1] for a in affs]
            if not np.array_equal(orders[0], orders[1]):
                continue
            ord_k = orders[0]
            ix = np.arange(m_k)
            changed = ord_k != ix
            t0 = traces[0][ix, ord_k]
            t1 = traces[1][ix, ord_k]
            sgn_heads = np.where((t0 < -0.12) & (t1 < -0.12), -1.0, 1.0)
            has_flip = bool(np.any(sgn_heads < 0))
            if not (np.any(changed) or has_flip):
                continue
            if np.any(changed):
                gains = [
                    float(
                        np.mean(
                            np.log(
                                (a[ix[changed], ord_k[changed]] + 1e-8)
                                / (a.diagonal()[changed] + 1e-8)
                            )
                        )
                    )
                    for a in affs
                ]
                energies = [float(np.mean(a[ix[changed], ord_k[changed]])) for a in affs]
                min_gain, min_e = min(gains), min(energies)
                if min_gain < HEAD_MIN_LOG_GAIN or min_e < HEAD_MIN_ENERGY:
                    continue
                rel = float(max(0.0, 1.0 - max(float(np.mean(a.diagonal()[changed])) for a in affs) / max(min_e, 1e-8)))
            else:
                flip_ix = np.flatnonzero(sgn_heads < 0)
                min_gain = float(min(np.mean(-t0[flip_ix]), np.mean(-t1[flip_ix])))
                if min_gain < 0.25:
                    continue
                rel = 0.5
            cand_g = (min_gain, rel, f"gqa_b{block}", block, ord_k, sgn_heads)
            if best_gqa is None or cand_g[0] > best_gqa[0]:
                best_gqa = cand_g
        if best_gqa is not None:
            gain, rel_drop, tag, block, ord_k, sgn_heads = best_gqa
            m_k = ck // block
            full_ord_k = (ord_k[:, None] * block + np.arange(block, dtype=np.int64)[None, :]).ravel()
            full_sgn_k = np.repeat(sgn_heads, block)
            d_k = _apply_channel_perm_sign(ep, mod_k, full_ord_k, full_sgn_k)
            if d_k is not None:
                gqa_cands.append(
                    DiscreteRepair(
                        label=f"gqa_k_{tag}_{mod_k}",
                        family="qk_sym",
                        module_name=mod_k,
                        pair_key=f"gqa_sym:{mod_q}|{mod_k}",
                        depth_order=depth_ord,
                        edits=d_k,
                        invariant_gain=gain,
                        relative_drop=rel_drop,
                        split_consistent=True,
                        params_count=size(d_k),
                    )
                )
            inv_ord_k = np.argsort(ord_k)
            inv_sgn_k = sgn_heads[inv_ord_k]
            q_grp_sz = g_ratio * block
            full_ord_q = (inv_ord_k[:, None] * q_grp_sz + np.arange(q_grp_sz, dtype=np.int64)[None, :]).ravel()
            full_sgn_q = np.repeat(inv_sgn_k, q_grp_sz)
            d_q = _apply_channel_perm_sign(ep, mod_q, full_ord_q, full_sgn_q)
            if d_q is not None:
                gqa_cands.append(
                    DiscreteRepair(
                        label=f"gqa_q_{tag}_{mod_q}",
                        family="qk_sym",
                        module_name=mod_q,
                        pair_key=f"gqa_sym:{mod_q}|{mod_k}",
                        depth_order=depth_ord,
                        edits=d_q,
                        invariant_gain=gain,
                        relative_drop=rel_drop,
                        split_consistent=True,
                        params_count=size(d_q),
                    )
                )
    gqa_cands.sort(key=lambda r: (-r.invariant_gain, r.depth_order))
    bank.extend(gqa_cands[:MAX_CANDIDATES_PER_FAMILY])

    # 4. V <-> O OV-circuit alignment (split-half head LAP + sign flips + transpose + Eq. 13 balancedness).
    vo_cands: list[DiscreteRepair] = []
    for mod_v, mod_o, v_slot, depth_ord in pairs_info.get("vo_pairs", []):
        if (mod_v + ".weight") in excluded or (mod_o + ".weight") in excluded:
            continue
        meta_v = _module_io_axes(ep, mod_v)
        meta_o = _module_io_axes(ep, mod_o)
        if meta_v is None or meta_o is None:
            continue
        wv_full = np.moveaxis(ep.orig(meta_v[0]), meta_v[1], 0).astype(np.float64)
        wo_rows = np.moveaxis(ep.orig(meta_o[0]), meta_o[2], 0).astype(np.float64)  # [H, D]
        if v_slot is not None:
            d_sl = meta_o[4]
            if wv_full.shape[0] != 3 * d_sl:
                continue
            wv_rows = wv_full[v_slot * d_sl : (v_slot + 1) * d_sl]
        else:
            wv_rows = wv_full
        if wv_rows.shape[0] != wo_rows.shape[0]:
            continue
        # OV-circuit residual alignment when V input dim == O output dim (residual stream D).
        if wv_rows.ndim == 2 and wo_rows.ndim == 2 and wv_rows.shape[1] == wo_rows.shape[1]:
            corrs = _split_matrix_corrs(wv_rows, wo_rows)
            if corrs is not None:
                matches = _solve_split_half_matching(
                    corrs[0],
                    corrs[1],
                    allow_head_blocks=True,
                    min_cycle_margin=CYCLE_MIN_MARGIN,
                    min_cycle_abs=CYCLE_MIN_ABS_CORR,
                )
                for gain, rel_drop, tag, order, signs in matches[:1]:
                    inv_order = np.argsort(order)
                    inv_signs = signs[inv_order]
                    # Option 1: fix O's in_axis by (order, signs).
                    d_o = _apply_axis_perm_sign(ep, mod_o, meta_o[2], order, signs, include_bias=False)
                    if d_o is not None:
                        vo_cands.append(
                            DiscreteRepair(
                                label=f"vo_{tag}_{mod_o}",
                                family="vo_sym",
                                module_name=mod_o,
                                pair_key=f"vo_sym:{mod_v}|{mod_o}",
                                depth_order=depth_ord,
                                edits=d_o,
                                invariant_gain=gain,
                                relative_drop=rel_drop,
                                split_consistent=True,
                                params_count=size(d_o),
                            )
                        )
                    # Option 2: fix V's out_axis (or fused V-slice) by (inv_order, inv_signs).
                    if v_slot is not None:
                        d_v = _apply_fused_qkv_slice_perm_sign(
                            ep, mod_v, v_slot, meta_o[4], inv_order, inv_signs
                        )
                    else:
                        d_v = _apply_axis_perm_sign(
                            ep, mod_v, meta_v[1], inv_order, inv_signs, include_bias=True
                        )
                    if d_v is not None:
                        vo_cands.append(
                            DiscreteRepair(
                                label=f"vo_{tag}_{mod_v}",
                                family="vo_sym",
                                module_name=mod_v,
                                pair_key=f"vo_sym:{mod_v}|{mod_o}",
                                depth_order=depth_ord,
                                edits=d_v,
                                invariant_gain=gain,
                                relative_drop=rel_drop,
                                split_consistent=True,
                                params_count=size(d_v),
                            )
                        )
            # Square transpose check for separate square V/O.
            if v_slot is None and wv_rows.shape[0] == wv_rows.shape[1]:
                for side, gain, rel_drop in _detect_square_transpose(wv_rows, wo_rows):
                    target_mod = mod_v if side == "a" else mod_o
                    delta_t = _apply_transpose_2d(ep, target_mod)
                    if delta_t is not None:
                        vo_cands.append(
                            DiscreteRepair(
                                label=f"vo_transpose_{target_mod}",
                                family="vo_sym",
                                module_name=target_mod,
                                pair_key=f"vo_sym:{mod_v}|{mod_o}",
                                depth_order=depth_ord,
                                edits=delta_t,
                                invariant_gain=gain,
                                relative_drop=rel_drop,
                                split_consistent=True,
                                params_count=size(delta_t),
                            )
                        )
        # Kunin Eq. 13 Rescale Balancedness on V <-> O.
        bal = _detect_rescale_balancedness(
            wv_rows.reshape(wv_rows.shape[0], -1), wo_rows.reshape(wo_rows.shape[0], -1)
        )
        if bal is not None:
            gain, rel_drop, tag, perm = bal
            inv_perm = np.argsort(perm)
            if v_slot is not None:
                d_v = _apply_fused_qkv_slice_perm_sign(
                    ep, mod_v, v_slot, meta_o[4], perm, np.ones(len(perm))
                )
            else:
                d_v = _apply_axis_perm_sign(ep, mod_v, meta_v[1], perm, include_bias=True)
            if d_v is not None:
                vo_cands.append(
                    DiscreteRepair(
                        label=f"vo_bal_{tag}_{mod_v}",
                        family="vo_sym",
                        module_name=mod_v,
                        pair_key=f"vo_sym:{mod_v}|{mod_o}",
                        depth_order=depth_ord,
                        edits=d_v,
                        invariant_gain=gain,
                        relative_drop=rel_drop,
                        split_consistent=True,
                        params_count=size(d_v),
                    )
                )
            d_o = _apply_axis_perm_sign(ep, mod_o, meta_o[2], inv_perm, include_bias=False)
            if d_o is not None:
                vo_cands.append(
                    DiscreteRepair(
                        label=f"vo_bal_{tag}_{mod_o}",
                        family="vo_sym",
                        module_name=mod_o,
                        pair_key=f"vo_sym:{mod_v}|{mod_o}",
                        depth_order=depth_ord,
                        edits=d_o,
                        invariant_gain=gain,
                        relative_drop=rel_drop,
                        split_consistent=True,
                        params_count=size(d_o),
                    )
                )
    vo_cands.sort(key=lambda r: (-r.invariant_gain, r.depth_order))
    bank.extend(vo_cands[:MAX_CANDIDATES_PER_FAMILY])

    # 5. Kunin Eq. 13 Rescale Balancedness on MLP fc1 <-> fc2 and non-BN Conv <-> Conv pairs.
    bal_cands: list[DiscreteRepair] = []
    for fam_tag, pair_list in (
        ("fc_bal", pairs_info.get("fc_pairs", [])),
        ("conv_bal", pairs_info.get("conv_pairs", [])),
    ):
        for mod_a, mod_b, depth_ord in pair_list:
            if (mod_a + ".weight") in excluded or (mod_b + ".weight") in excluded:
                continue
            meta_a = _module_io_axes(ep, mod_a)
            meta_b = _module_io_axes(ep, mod_b)
            if meta_a is None or meta_b is None or meta_a[3] != meta_b[4]:
                continue
            wa = np.moveaxis(ep.orig(meta_a[0]), meta_a[1], 0).reshape(meta_a[3], -1).astype(np.float64)
            wb = np.moveaxis(ep.orig(meta_b[0]), meta_b[2], 0).reshape(meta_b[4], -1).astype(np.float64)
            bal = _detect_rescale_balancedness(wa, wb)
            if bal is None:
                continue
            gain, rel_drop, tag, perm = bal
            inv_perm = np.argsort(perm)
            d_a = _apply_axis_perm_sign(ep, mod_a, meta_a[1], perm, include_bias=True)
            if d_a is not None:
                bal_cands.append(
                    DiscreteRepair(
                        label=f"{fam_tag}_{tag}_{mod_a}",
                        family="rescale_bal_sym",
                        module_name=mod_a,
                        pair_key=f"rescale_bal_sym:{mod_a}|{mod_b}",
                        depth_order=depth_ord,
                        edits=d_a,
                        invariant_gain=gain,
                        relative_drop=rel_drop,
                        split_consistent=True,
                        params_count=size(d_a),
                    )
                )
            d_b = _apply_axis_perm_sign(ep, mod_b, meta_b[2], inv_perm, include_bias=False)
            if d_b is not None:
                bal_cands.append(
                    DiscreteRepair(
                        label=f"{fam_tag}_{tag}_{mod_b}",
                        family="rescale_bal_sym",
                        module_name=mod_b,
                        pair_key=f"rescale_bal_sym:{mod_a}|{mod_b}",
                        depth_order=depth_ord,
                        edits=d_b,
                        invariant_gain=gain,
                        relative_drop=rel_drop,
                        split_consistent=True,
                        params_count=size(d_b),
                    )
                )
    bal_cands.sort(key=lambda r: (-r.invariant_gain, r.depth_order))
    bank.extend(bal_cands[:MAX_CANDIDATES_PER_FAMILY])

    # 6. Kunin Eq. 12 Shared Residual-Basis Peer Profile Symmetry & Non-BN Conv2d Dihedral Symmetry.
    bank.extend(_build_residual_peer_symmetries(ep, excluded, order_map))
    bank.extend(_build_conv2d_dihedral_symmetries(ep, excluded, order_map))

    dedup: list[DiscreteRepair] = []
    seen_digests: set[str] = set()
    for item in sorted(bank, key=lambda r: (-r.invariant_gain, r.depth_order)):
        dig = edits_digest(item.edits)
        if dig not in seen_digests:
            seen_digests.add(dig)
            dedup.append(item)
    return dedup


def _bn_layers_from_packs(
    ep: Episode, bn_pairs: list[tuple[str, str]], packs: list[dict[str, np.ndarray]]
) -> list[tuple[int, float, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    layers = []
    for order, (producer, norm) in enumerate(bn_pairs):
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
        mean_arr = np.array([p[norm + ":in:mean"] for p in packs], dtype=np.float64)
        sd_arr = np.sqrt(
            np.maximum([p[norm + ":in:var"] for p in packs], 0.0) + 1e-5
        )
        mu = ep.orig(norm + ".running_mean").astype(np.float64)
        ref = np.sqrt(np.maximum(ep.orig(norm + ".running_var").astype(np.float64), 0.0) + 1e-5)
        if not (np.isfinite(mean_arr).all() and np.isfinite(sd_arr).all()):
            continue
        loss = moment_repair.discrepancy(mean_arr, sd_arr, mu, ref)
        severity = float(np.quantile(np.log1p(loss.min(0)), 0.8))
        layers.append((order, severity, producer, mean_arr, sd_arr, mu, ref))
    return layers


def _best_bn_discrete_for_layers(
    ep: Episode,
    layers: list[tuple[int, float, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    exclude_tensors: set[str],
    min_severity: float,
) -> list[DiscreteRepair]:
    cands: list[DiscreteRepair] = []
    for order, severity, producer, mean_arr, sd_arr, mu, ref in layers:
        if severity < min_severity or (producer + ".weight") in exclude_tensors:
            continue
        base_loss = moment_repair.discrepancy(mean_arr, sd_arr, mu, ref)
        base_scalar = float(np.mean(np.log1p(base_loss)))
        if base_scalar <= 1e-6:
            continue
        props = moment_repair.output_permutations(ep, producer, mean_arr, sd_arr, mu, ref)
        for score, label, delta in props[:1]:
            if not delta or size(delta) > ep.limit or (producer + ".weight") not in delta:
                continue
            w_orig = ep.orig(producer + ".weight")
            w_edit = w_orig.copy()
            ids, vals = delta[producer + ".weight"]
            w_edit.ravel()[ids] = vals
            n = w_orig.shape[0]
            flat_o = w_orig.reshape(n, -1).astype(np.float64)
            flat_e = w_edit.reshape(n, -1).astype(np.float64)
            no = _normalized_columns(flat_o.T)
            ne = _normalized_columns(flat_e.T)
            if no is None or ne is None:
                continue
            sim = ne.T @ no
            matched_src = np.argmax(np.abs(sim), axis=1)
            matched_sgn = np.sign(sim[np.arange(n), matched_src])
            matched_sgn = np.where(matched_sgn == 0, 1.0, matched_sgn)
            after_loss = moment_repair.discrepancy(
                matched_sgn * mean_arr[:, matched_src],
                sd_arr[:, matched_src],
                mu,
                ref,
            )
            per_pack_rel = []
            for p_idx in range(base_loss.shape[0]):
                b_p = float(np.mean(np.log1p(base_loss[p_idx])))
                a_p = float(np.mean(np.log1p(after_loss[p_idx])))
                per_pack_rel.append((b_p - a_p) / max(b_p, 1e-6))
            min_rel = min(per_pack_rel)
            if min_rel >= BN_MIN_REL_DROP:
                cands.append(
                    DiscreteRepair(
                        label=f"staged_{label}",
                        family="bn_staged",
                        module_name=producer,
                        pair_key=f"bn_staged:{producer}",
                        depth_order=order,
                        edits=delta,
                        invariant_gain=float(score),
                        relative_drop=float(min_rel),
                        split_consistent=True,
                        params_count=size(delta),
                    )
                )
    cands.sort(key=lambda r: (r.depth_order, -r.relative_drop))
    return cands


def _run_loo_pruning_guarded(
    ep: Episode,
    components: list[DiscreteRepair],
    joint_edits: dict[str, tuple[np.ndarray, np.ndarray]],
    joint_value: tuple,
    parent_best: tuple,
    eval_cache: dict[str, tuple],
    conf_reserve: int,
    base_ctx: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    parent_se: float | None = None,
    se_cache: dict[str, tuple[float, float]] | None = None,
) -> tuple[list[DiscreteRepair], dict[str, tuple[np.ndarray, np.ndarray]], tuple]:
    kept = list(components)
    cur_edits = dict(joint_edits)
    cur_val = joint_value
    if len(kept) < 2 or float(joint_value[0]) <= 0.0:
        return kept, cur_edits, cur_val

    for idx, comp in enumerate(list(kept)):
        if ep.cap - ep.passes <= conf_reserve:
            break
        remaining = [c for j, c in enumerate(kept) if j != idx]
        parts = ([base_ctx] if base_ctx else []) + [c.edits for c in remaining]
        sub_edits = _merge_disjoint(parts, ep.limit)
        if sub_edits is None:
            continue
        sub_val = _assess_guarded(
            ep,
            f"loo_drop_{comp.label}",
            sub_edits,
            parent_best,
            eval_cache,
            conf_reserve,
            parent_se=parent_se,
            se_cache=se_cache,
        )
        if sub_val is None:
            continue
        if float(sub_val[0]) >= float(cur_val[0]) - 1e-6:
            ep.log(
                "corrobsym_loo_pruned",
                dropped=comp.label,
                joint_gain=_safe_log_float(cur_val[0]),
                without_gain=_safe_log_float(sub_val[0]),
            )
            kept = remaining
            cur_edits = sub_edits
            cur_val = sub_val
            if len(kept) < 2:
                break
        else:
            ep.log(
                "corrobsym_loo_kept",
                component=comp.label,
                joint_gain=_safe_log_float(cur_val[0]),
                without_gain=_safe_log_float(sub_val[0]),
            )
    return kept, cur_edits, cur_val


def _build_sparse_weight_spike_repairs(
    ep: Episode,
    excluded: set[str],
    order_map: dict[str, int],
) -> list[DiscreteRepair]:
    """Zero-pass peer-gated sparse elementwise weight-spike / bit-flip sanitizer."""
    groups: dict[tuple, list[tuple[int, str, str]]] = {}
    for m in ep.info.get("modules", []):
        mname = m["name"]
        mtype = m["type"]
        wname = mname + ".weight"
        if wname not in ep.shapes or wname in excluded:
            continue
        shape = tuple(ep.shapes[wname])
        if len(shape) < 2:
            continue
        numel = int(np.prod(shape))
        if numel < 64 or numel > MAX_SPIKE_TENSOR_NUMEL:
            continue
        role = re.sub(r"(?<=\.)\d+(?=\.|$)", "#", mname)
        groups.setdefault((role, mtype, shape), []).append((order_map.get(mname, 999999), mname, wname))

    valid_groups = [
        (key, sorted(members, key=lambda r: r[0]))
        for key, members in groups.items()
        if len(members) >= 3
    ]
    # Scan smaller peer groups completely first to stay well within bounded CPU scan cost.
    valid_groups.sort(key=lambda kv: int(np.prod(kv[0][2])) * len(kv[1]))

    out: list[DiscreteRepair] = []
    scanned_total = 0
    for (_, _, shape), members in valid_groups:
        t_numel = int(np.prod(shape))
        if scanned_total + t_numel * len(members) > MAX_SPIKE_SCAN_TOTAL_NUMEL:
            continue
        scanned_total += t_numel * len(members)

        stats: list[tuple[int, str, str, float, float, bool]] = []
        for ord_i, mname, wname in members:
            arr = np.asarray(ep.orig(wname), dtype=np.float32).ravel()
            fin = np.isfinite(arr)
            has_nonfin = not bool(fin.all())
            fin_abs = np.abs(arr[fin]) if has_nonfin else np.abs(arr)
            if fin_abs.size == 0:
                continue
            max_abs = float(fin_abs.max())
            k999 = max(0, min(fin_abs.size - 1, int(0.999 * (fin_abs.size - 1))))
            q999 = float(np.partition(fin_abs, k999)[k999])
            stats.append((ord_i, mname, wname, max_abs, q999, has_nonfin))

        if len(stats) < 3:
            continue
        max_arr = np.array([s[3] for s in stats], dtype=np.float64)
        q999_arr = np.array([s[4] for s in stats], dtype=np.float64)

        for idx_pos, (ord_i, mname, wname, max_abs, _q999, has_nonfin) in enumerate(stats):
            other_max = np.delete(max_arr, idx_pos)
            other_q999 = np.delete(q999_arr, idx_pos)
            peer_max = float(np.median(other_max))
            peer_q999 = float(np.median(other_q999))
            if not has_nonfin:
                if not (
                    max_abs > 4.5 * max(peer_max, 1e-4)
                    and max_abs > 15.0 * max(peer_q999, 1e-5)
                ):
                    continue
            arr = np.asarray(ep.orig(wname), dtype=np.float32).ravel()
            thr = max(2.5 * peer_max, 8.0 * peer_q999, 1e-3)
            spike_idx = np.flatnonzero((~np.isfinite(arr)) | (np.abs(arr) > thr)).astype(np.int32)
            max_sparse = min(ep.limit, max(64, int(0.05 * arr.size)))
            if spike_idx.size < 1 or spike_idx.size > max_sparse:
                continue

            ratio_log = math.log(max(max_abs, 1e-4) / max(peer_max, 1e-4)) if not has_nonfin else 8.0
            vals_zero = np.zeros(spike_idx.size, dtype=np.float32)
            edits_zero = {wname: (spike_idx, vals_zero)}
            out.append(
                DiscreteRepair(
                    label=f"sparse_spike_zero:{mname}",
                    family="sparse_weight_spike",
                    module_name=mname,
                    pair_key=f"sparse_spike:{mname}",
                    depth_order=ord_i,
                    edits=edits_zero,
                    invariant_gain=float(ratio_log),
                    relative_drop=1.0,
                    split_consistent=True,
                    params_count=int(spike_idx.size),
                )
            )
            if peer_q999 > 1e-5:
                signs = np.where(np.isfinite(arr[spike_idx]) & (arr[spike_idx] < 0.0), -1.0, 1.0)
                clamp_mag = min(peer_q999, SAFE_CLIP_BOUND_S1)
                vals_clamp = np.clip(signs * clamp_mag, -SAFE_CLIP_BOUND_S1, SAFE_CLIP_BOUND_S1).astype(np.float32)
                edits_clamp = {wname: (spike_idx, vals_clamp)}
                out.append(
                    DiscreteRepair(
                        label=f"sparse_spike_clamp:{mname}",
                        family="sparse_weight_spike",
                        module_name=mname,
                        pair_key=f"sparse_spike:{mname}",
                        depth_order=ord_i,
                        edits=edits_clamp,
                        invariant_gain=float(ratio_log) - 0.05,
                        relative_drop=0.95,
                        split_consistent=True,
                        params_count=int(spike_idx.size),
                    )
                )

    out.sort(key=lambda r: (-r.invariant_gain, r.depth_order))
    return out[:MAX_CANDIDATES_PER_FAMILY]


def _make_1d_edit(
    tname: str,
    orig_vec: np.ndarray,
    target_vec: np.ndarray,
    limit: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    tgt = np.clip(np.asarray(target_vec, dtype=np.float64), -SAFE_CLIP_BOUND_S1, SAFE_CLIP_BOUND_S1)
    if not np.isfinite(tgt).all():
        return None
    orig_f = np.asarray(orig_vec, dtype=np.float64)
    changed = (~np.isfinite(orig_f)) | (np.abs(tgt - orig_f) > 1e-6)
    idx = np.flatnonzero(changed).astype(np.int32)
    if idx.size < 1 or idx.size > limit:
        return None
    return {tname: (idx, tgt[idx].astype(np.float32))}


def _build_static_peer_norm_bias_repairs(
    ep: Episode,
    excluded: set[str],
    order_map: dict[str, int],
) -> list[DiscreteRepair]:
    """Zero-pass isolated-outlier 1D Norm (.weight/.bias) & layer .bias peer sanitizer."""
    groups: dict[tuple, list[tuple[int, str, str]]] = {}
    for m in ep.info.get("modules", []):
        mname = m["name"]
        mtype = m["type"]
        role = re.sub(r"(?<=\.)\d+(?=\.|$)", "#", mname)
        is_norm = ("Norm" in mtype) or ("Scale" in mtype)
        suffixes = (".weight", ".bias") if is_norm else (".bias",)
        for suf in suffixes:
            tname = mname + suf
            if tname not in ep.shapes or tname in excluded:
                continue
            shape = tuple(ep.shapes[tname])
            if len(shape) != 1 or shape[0] < 4 or shape[0] > ep.limit:
                continue
            groups.setdefault((role, mtype, suf, shape[0]), []).append(
                (order_map.get(mname, 999999), mname, tname)
            )

    out: list[DiscreteRepair] = []
    for (_, _mtype, suf, width), members in groups.items():
        if len(members) < 4:
            continue
        members = sorted(members, key=lambda r: r[0])
        vecs: list[np.ndarray] = []
        valid_members: list[tuple[int, str, str]] = []
        for row in members:
            arr = np.asarray(ep.orig(row[2]), dtype=np.float64).ravel()
            if arr.size == width and np.isfinite(arr).all():
                vecs.append(arr)
                valid_members.append(row)
        if len(valid_members) < 4:
            continue
        mat = np.stack(vecs, axis=0)  # (L, C)
        L = mat.shape[0]
        for i in range(L):
            ord_i, mname, tname = valid_members[i]
            other = np.delete(mat, i, axis=0)
            peer_med = np.median(other, axis=0)
            diff_i = mat[i] - peer_med
            dist_i = float(np.linalg.norm(diff_i))
            peer_l2 = float(np.linalg.norm(peer_med))
            other_dists = np.linalg.norm(other - peer_med[None, :], axis=1)
            med_d = float(np.median(other_dists))
            mad_d = float(np.median(np.abs(other_dists - med_d)))
            q85_d = float(np.quantile(other_dists, 0.85))
            scale_d = max(1.4826 * mad_d, 0.15 * med_d, 1e-4)
            z_dist = (dist_i - med_d) / scale_d
            is_edge = (i == 0) or (i == L - 1)

            norm_i = float(np.linalg.norm(mat[i]))
            cos_sim = (
                float(np.dot(mat[i], peer_med) / max(norm_i * peer_l2, 1e-12))
                if (norm_i > 1e-8 and peer_l2 > 1e-8)
                else 1.0
            )
            neg_norm_hit = (suf == ".weight") and (peer_l2 > 0.2) and (cos_sim < -0.5)
            if is_edge:
                iso_hit = (
                    dist_i > max(5.0 * q85_d, med_d + 8.0 * scale_d, 0.50 * max(peer_l2, 0.5))
                    and z_dist >= 8.0
                )
            else:
                iso_hit = (
                    dist_i > max(3.5 * q85_d, med_d + 6.0 * scale_d, 0.30 * max(peer_l2, 0.5))
                    and z_dist >= 5.5
                )
            if not (iso_hit or neg_norm_hit):
                continue

            fam = "static_peer_norm" if suf == ".weight" else "static_peer_bias"
            score_val = float(max(z_dist, 6.5 if neg_norm_hit else 0.0))

            if neg_norm_hit:
                ed_neg = _make_1d_edit(tname, mat[i], -mat[i], ep.limit)
                if ed_neg is not None:
                    out.append(
                        DiscreteRepair(
                            label=f"static_norm_negate:{mname}",
                            family=fam,
                            module_name=mname,
                            pair_key=f"{fam}:{tname}",
                            depth_order=ord_i,
                            edits=ed_neg,
                            invariant_gain=score_val + 0.25,
                            relative_drop=1.0,
                            split_consistent=True,
                            params_count=size(ed_neg),
                        )
                    )

            ed_med = _make_1d_edit(tname, mat[i], peer_med, ep.limit)
            if ed_med is not None:
                out.append(
                    DiscreteRepair(
                        label=f"{fam}_peermed:{tname}",
                        family=fam,
                        module_name=mname,
                        pair_key=f"{fam}:{tname}",
                        depth_order=ord_i,
                        edits=ed_med,
                        invariant_gain=score_val,
                        relative_drop=1.0,
                        split_consistent=True,
                        params_count=size(ed_med),
                    )
                )

            if suf == ".bias" and norm_i > 4.0 * max(peer_l2, 1e-2):
                ed_zero = _make_1d_edit(tname, mat[i], np.zeros_like(mat[i]), ep.limit)
                if ed_zero is not None:
                    out.append(
                        DiscreteRepair(
                            label=f"static_bias_zero:{tname}",
                            family=fam,
                            module_name=mname,
                            pair_key=f"{fam}:{tname}",
                            depth_order=ord_i,
                            edits=ed_zero,
                            invariant_gain=score_val - 0.1,
                            relative_drop=0.95,
                            split_consistent=True,
                            params_count=size(ed_zero),
                        )
                    )

            # Sparse coordinate outlier repair inside the 1D tensor.
            peer_mad_c = np.median(np.abs(other - peer_med[None, :]), axis=0)
            abs_diff = np.abs(diff_i)
            coord_thr = np.maximum(
                6.0 * 1.4826 * peer_mad_c,
                max(4.0 * float(np.median(abs_diff)), 0.5),
            )
            sp_mask = abs_diff > coord_thr
            n_sp = int(sp_mask.sum())
            if 1 <= n_sp <= max(1, int(0.35 * width)):
                tgt_sp = mat[i].copy()
                tgt_sp[sp_mask] = peer_med[sp_mask]
                ed_sp = _make_1d_edit(tname, mat[i], tgt_sp, ep.limit)
                if ed_sp is not None:
                    out.append(
                        DiscreteRepair(
                            label=f"{fam}_sparse:{tname}",
                            family=fam,
                            module_name=mname,
                            pair_key=f"{fam}:{tname}",
                            depth_order=ord_i,
                            edits=ed_sp,
                            invariant_gain=score_val + 0.10,
                            relative_drop=0.98,
                            split_consistent=True,
                            params_count=size(ed_sp),
                        )
                    )

    dedup: list[DiscreteRepair] = []
    seen_digs: set[str] = set()
    for item in sorted(out, key=lambda r: (-r.invariant_gain, r.depth_order)):
        dig = edits_digest(item.edits)
        if dig not in seen_digs:
            seen_digs.add(dig)
            dedup.append(item)
    return dedup[:MAX_CANDIDATES_PER_FAMILY]


def run_weight_symmetry_stage_residual(
    ep: Episode,
    pairs_info: dict[str, list[tuple]],
    bn_orig_packs: list[dict[str, np.ndarray]],
    bn_fit_ids: np.ndarray | None,
    parent_best: tuple,
    parent_leader: dict[str, tuple[np.ndarray, np.ndarray]],
    eval_cache: dict[str, tuple],
    conf_reserve: int,
    internal_candidates: list[tuple[tuple, str, dict[str, tuple[np.ndarray, np.ndarray]]]] | None = None,
    parent_se: float | None = None,
    se_cache: dict[str, tuple[float, float]] | None = None,
) -> dict[str, object]:
    """Residual Stage 1: Joint-first zero-raw-read Conservation-Law symmetry, BN staging & static spike/norm/bias sanitizers."""
    cov = {
        "bn_supported": bool(pairs_info["bn_pairs"]),
        "weight_sym_supported": True,
        "bn_exercised": False,
        "weight_sym_exercised": False,
        "weight_sym_screen_pos": 0,
        "staged_triggered": False,
        "joint_evaluated": False,
        "families_triggered": [],
        "static_anom_families": [],
        "static_anom_evals": 0,
    }
    if ep.cap - ep.passes <= conf_reserve:
        return cov
    p_se_frozen = float(parent_se) if parent_se is not None else float(getattr(ep, "best_se", 0.0))

    def _record_internal(val: tuple | None, lbl: str, edits: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
        if internal_candidates is None or val is None:
            return
        g, z = float(val[0]), float(val[1])
        if g > 0.0 and z >= POST_REFIT_MIN_INTERNAL_Z and size(edits) <= int(POST_REFIT_MAX_INTERNAL_FRAC * ep.limit):
            internal_candidates.append((val, lbl, edits))

    # Path A: Residual BN cascade staging (runs ONLY after parent classifier/moment pipeline finished).
    if (
        pairs_info["bn_pairs"]
        and bn_orig_packs
        and bn_fit_ids is not None
        and len(pairs_info["bn_pairs"]) >= 2
        and ep.cap - ep.passes >= conf_reserve + 3
    ):
        bn_layers = _bn_layers_from_packs(ep, pairs_info["bn_pairs"], bn_orig_packs)
        severe_layers = [row for row in bn_layers if row[1] >= BN_DOWNSTREAM_SEVERITY]
        bn_cands = _best_bn_discrete_for_layers(ep, bn_layers, set(), BN_MIN_SEVERITY)
        if bn_cands and len(severe_layers) >= 2:
            cov["bn_exercised"] = True
            first = bn_cands[0]
            has_downstream = any(
                row[0] > first.depth_order and row[1] >= BN_DOWNSTREAM_SEVERITY
                for row in bn_layers
            )
            if has_downstream:
                cov["staged_triggered"] = True
                ep.install(first.edits)
                bn_modules = sorted({n for pair in pairs_info["bn_pairs"] for n in pair})
                try:
                    re_pack = ep.read(bn_fit_ids, bn_modules, True, True, False)
                    down_pairs = [
                        p for idx, p in enumerate(pairs_info["bn_pairs"]) if idx > first.depth_order
                    ]
                    down_layers = _bn_layers_from_packs(ep, down_pairs, [re_pack])
                    down_cands = _best_bn_discrete_for_layers(
                        ep,
                        down_layers,
                        set(first.edits.keys()),
                        BN_DOWNSTREAM_SEVERITY,
                    )
                    if down_cands:
                        components = [first]
                        for dc in down_cands:
                            if len(components) >= MAX_STAGED_COMPONENTS:
                                break
                            if _merge_disjoint([*(c.edits for c in components), dc.edits], ep.limit) is not None:
                                components.append(dc)
                        if len(components) >= 2:
                            joint_edits = _merge_disjoint([c.edits for c in components], ep.limit)
                            if joint_edits is not None:
                                ep.install({})
                                jval = _assess_guarded(
                                    ep,
                                    "staged_bn_joint_" + "+".join(c.module_name for c in components),
                                    joint_edits,
                                    parent_best,
                                    eval_cache,
                                    conf_reserve,
                                    parent_se=p_se_frozen,
                                    se_cache=se_cache,
                                )
                                cov["joint_evaluated"] = True
                                if jval is not None and float(jval[0]) > 0.0:
                                    _run_loo_pruning_guarded(
                                        ep,
                                        components,
                                        joint_edits,
                                        jval,
                                        parent_best,
                                        eval_cache,
                                        conf_reserve,
                                        parent_se=p_se_frozen,
                                        se_cache=se_cache,
                                    )
                except BudgetStop:
                    ep.install({})
                    raise
                finally:
                    ep.install({})

    # Path B: Zero-pass Conservation-Law weight-symmetry bank -> JOINT-FIRST evaluation (preserves GPT-Neo +86.5 pp!).
    if ep.cap - ep.passes <= conf_reserve:
        return cov

    bank = build_weight_symmetry_bank(ep, pairs_info)
    cov["families_triggered"] = sorted({c.family for c in bank})
    ep.log(
        "stage1_conslaw_sym_bank",
        count=len(bank),
        families=cov["families_triggered"],
        top=[c.label for c in bank[:6]],
    )
    if bank:
        cov["weight_sym_exercised"] = True
        stage_pool = [
            c
            for c in bank
            if c.split_consistent and (c.relative_drop >= 0.30 or c.invariant_gain >= 0.18)
        ]
        if stage_pool:
            stage_pool.sort(key=lambda r: (r.depth_order, -r.invariant_gain))
            first = stage_pool[0]
            alt_first = next(
                (
                    c
                    for c in stage_pool[1:]
                    if c.family == first.family
                    and c.depth_order == first.depth_order
                    and c.module_name != first.module_name
                ),
                None,
            )
            unmasked_bank = build_weight_symmetry_bank(
                ep, pairs_info, exclude_tensors=set(first.edits.keys())
            )
            merged_pool = list(unmasked_bank) + [
                c for c in bank if set(c.edits.keys()).isdisjoint(first.edits.keys())
            ]
            components = [first]
            seen_pairs = {first.pair_key}
            for c in merged_pool:
                if len(components) >= MAX_STAGED_COMPONENTS:
                    break
                if c.pair_key in seen_pairs:
                    continue
                if _merge_disjoint([*(x.edits for x in components), c.edits], ep.limit) is not None:
                    components.append(c)
                    seen_pairs.add(c.pair_key)

            if len(components) >= 2 and ep.cap - ep.passes > conf_reserve:
                joint_edits = _merge_disjoint([c.edits for c in components], ep.limit)
                if joint_edits is not None:
                    cov["staged_triggered"] = True
                    cov["joint_evaluated"] = True
                    jlabel = "staged_sym_joint_" + "+".join(c.module_name for c in components)
                    jval = _assess_guarded(
                        ep, jlabel, joint_edits, parent_best, eval_cache, conf_reserve,
                        parent_se=p_se_frozen, se_cache=se_cache,
                    )
                    _record_internal(jval, jlabel, joint_edits)
                    if (
                        alt_first is not None
                        and (jval is None or float(jval[0]) <= max(0.0, float(parent_best[0])))
                        and ep.cap - ep.passes > conf_reserve
                    ):
                        alt_comps = [alt_first, *components[1:]]
                        alt_joint = _merge_disjoint([c.edits for c in alt_comps], ep.limit)
                        if alt_joint is not None:
                            albl = "staged_sym_alt_joint_" + "+".join(c.module_name for c in alt_comps)
                            aval = _assess_guarded(
                                ep,
                                albl,
                                alt_joint,
                                parent_best,
                                eval_cache,
                                conf_reserve,
                                parent_se=p_se_frozen,
                                se_cache=se_cache,
                            )
                            _record_internal(aval, albl, alt_joint)
                            if aval is not None and (jval is None or float(aval[0]) > float(jval[0])):
                                components, joint_edits, jval = alt_comps, alt_joint, aval
                    # If parent had an active disjoint leader, also check parent_leader + joint when standalone didn't beat it.
                    if (
                        parent_leader
                        and (jval is None or float(jval[0]) <= float(parent_best[0]))
                        and ep.cap - ep.passes > conf_reserve
                    ):
                        comp_joint, comp_mode = _compose_ties_elastic(ep, parent_leader, joint_edits, ep.limit)
                        if comp_joint is not None and comp_mode in ("ctx_direct", "ctx_ties"):
                            cval = _assess_guarded(
                                ep,
                                "staged_sym_with_parent_" + "+".join(c.module_name for c in components),
                                comp_joint,
                                parent_best,
                                eval_cache,
                                conf_reserve,
                                parent_se=p_se_frozen,
                                se_cache=se_cache,
                            )
                            if cval is not None and (jval is None or float(cval[0]) > float(jval[0])):
                                jval = cval
                    if jval is not None and float(jval[0]) > 0.0:
                        cov["weight_sym_screen_pos"] += 1
                        _, kept_edits, kept_val = _run_loo_pruning_guarded(
                            ep,
                            components,
                            joint_edits,
                            jval,
                            parent_best,
                            eval_cache,
                            conf_reserve,
                            parent_se=p_se_frozen,
                            se_cache=se_cache,
                        )
                        _record_internal(kept_val, "loo_" + jlabel, kept_edits)

        # Screen up to MAX_STAGE1_SINGLE_CHECKS uncached single edits across discovered families.
        single_tried = 0
        for cand in bank[: MAX_STAGE1_SINGLE_CHECKS + 2]:
            if single_tried >= MAX_STAGE1_SINGLE_CHECKS or ep.cap - ep.passes <= conf_reserve:
                break
            if edits_digest(cand.edits) in eval_cache:
                continue
            val = _assess_guarded(
                ep, cand.label, cand.edits, parent_best, eval_cache, conf_reserve,
                parent_se=p_se_frozen, se_cache=se_cache,
            )
            single_tried += 1
            _record_internal(val, cand.label, cand.edits)
            if val is not None and float(val[0]) > 0.0:
                cov["weight_sym_screen_pos"] += 1

    # Zero-pass static anomaly sanitizers (strictly AFTER symmetries, capped at <= 3 evals).
    if ep.cap - ep.passes >= conf_reserve + 2:
        order_map = _module_order_map(ep.info)
        excluded_static = set(ep.leader.keys()) if ep.leader else set()
        static_anom_bank = (
            _build_sparse_weight_spike_repairs(ep, excluded_static, order_map)
            + _build_static_peer_norm_bias_repairs(ep, excluded_static, order_map)
        )
        static_anom_bank.sort(key=lambda r: (-r.invariant_gain, r.depth_order))
        if static_anom_bank:
            cov["static_anom_families"] = sorted({c.family for c in static_anom_bank})
            anom_tried = 0
            cur_parent_leader = dict(parent_leader) if parent_leader else {}
            for cand in static_anom_bank:
                if anom_tried >= MAX_STAGE1_STATIC_ANOM_CHECKS or ep.cap - ep.passes <= conf_reserve + 1:
                    break
                trial_edits = cand.edits
                trial_label = cand.label
                if cur_parent_leader and float(parent_best[0]) > 0.0:
                    comp_ed, comp_mode = _compose_ties_elastic(ep, cur_parent_leader, cand.edits, ep.limit)
                    if comp_ed is not None and comp_mode in ("ctx_direct", "ctx_ties"):
                        trial_edits = comp_ed
                        trial_label = "with_parent_" + cand.label
                if edits_digest(trial_edits) in eval_cache:
                    continue
                val = _assess_guarded(
                    ep,
                    trial_label,
                    trial_edits,
                    parent_best,
                    eval_cache,
                    conf_reserve,
                    parent_se=p_se_frozen,
                    se_cache=se_cache,
                )
                anom_tried += 1
                cov["static_anom_evals"] = anom_tried
                _record_internal(val, trial_label, trial_edits)
                if val is not None and float(val[0]) > 0.0:
                    cov["weight_sym_screen_pos"] += 1
    ep.install({})
    return cov

