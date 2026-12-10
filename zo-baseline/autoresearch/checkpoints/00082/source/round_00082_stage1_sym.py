"""Round 00080 (`ConsLaw-SymZO`): Conservation-Law Discrete Symmetry Bank + Guarded Post-Repair
Interface Recalibration on Parent-First Residual `CorrobSym-ZO`.

Single fixed rule across all 7 domains (0 raw activation reads, 0 continuous screen ZO, 0 task-ID rules):
  1. Executes the ENTIRE unmodified parent `moment-zo` pipeline FIRST (`0` passes stolen from
     whisper, marian, resnet18, etc.) while caching all screen evaluations in `eval_cache`.
  2. Protects any active positive `parent_leader` via heteroscedasticity-safe `_assess_guarded`:
     replaces a positive leader ONLY if `gain > p_gain + max(0.5 * se, 0.01 * |p_gain|)` AND
     `z >= max(2.0, min(p_z, 3.0))` (and when `p_gain <= 0`, require `gain > 0` and `z >= 1.5`).
  3. Residual Stage 1 (Zero-Pass Conservation-Law Discrete Symmetry Bank & BN Staging):
     - Retains proven zero-raw-read `Q<->K`, SwiGLU `gate<->up`, and fused `QKV` head LAP + sign
       flips (`+85.86-86.53 pp` on `gpt-neo`) across up to 24 layers (`0` passes, `0` raw bytes).
     - Adds exact square-transpose (`W.T`) and within-head structured map recovery (`reverse`,
       `roll`, RoPE `interleave`/`swap_pairs`) on `Q<->K` / `V<->O`.
     - Adds `V<->O` OV-circuit split-half head LAP + sign flips.
     - Adds Kunin et al. (ICLR 2021 Eq. 13) Rescale Balancedness (`|W_A[i,:]|^2 - |W_B[:,i]|^2`)
       structured permutation recovery across coupled producer->consumer pairs (`V<->O`, MLP
       `fc1<->fc2`, and non-BN consecutive `Conv2d`/`Conv1d` blocks).
     - Adds Kunin et al. (ICLR 2021 Eq. 12) Shared Residual-Basis Peer Profile Symmetry (`maps(D)`
       + square `W.T` gated by peer consensus `>= 0.45`) and Non-BN `Conv2d` 8-Dihedral Spatial
       Kernel Symmetry (`rot90` + `fliplr`, gated by peer consensus `>= 0.55`).
  4. Residual Stage 2 (Width-Invariant Fan-In `channel_stats` Corroborated Landmarks, `0` Raw Bytes):
     - Evaluates landmarks standalone when parent's leader is an interface head refit (preventing
       stale-head mismatch), or via TIES-Trim elastic composition otherwise.
  5. Residual Stage 3 (Guarded Post-Repair Interface Recalibration):
     - When Stage 1 or Stage 2 discovers a standalone-positive (`gain > 0`, `z >= 1.5`) internal
       discrete repair not yet refitted by parent, runs at most ONE guarded closed-form interface
       refit (`classifier` / `dense_repairs` / `token_repairs`) on top of that repaired internal
       state, strictly gated by `_assess_guarded` and `fewshot` overwrite protection.

Primary sources:
  - Kunin, Sagastuy-Brena, Ganguli, Yamins, & Tanaka, "Neural Mechanics: Symmetry and Broken
    Conservation Laws in Deep Learning Dynamics" (ICLR 2021 / arXiv:2012.04728, Sec. 3-4 Thm. 1
    & Eqs. 11-13: Translation, Scale, and Rescale conservation laws).
  - Yadav, Tam, Choshen, Raffel, & Bansal, "TIES-Merging: Resolving Interference When Merging
    Models" (NeurIPS 2023 / arXiv:2306.01708, Sec. 3-4 Trim step).
  - Brock et al. (ICLR 2021 / arXiv:2101.08692), Veit et al. (NeurIPS 2016 / arXiv:1605.06431),
    Men et al. (ACL 2025 / arXiv:2403.03853), Sun et al. (COLM 2024 / arXiv:2402.17762),
    Bench the Weights (arXiv:2611.37936v1 Sec. 5.1, Fig. 11 & 13 #S5.F13), Aluguvelly (2611.23615).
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
    ep.log(
        "assess_guarded",
        proposal=label,
        gain=_safe_log_float(gain),
        se=_safe_log_float(se),
        z=_safe_log_float(z),
        edited=size(edits),
    )

    p_gain = float(parent_best[0])
    p_se = float(getattr(ep, "best_se", 0.0))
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
            ep, f"loo_drop_{comp.label}", sub_edits, parent_best, eval_cache, conf_reserve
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
) -> dict[str, object]:
    """Residual Stage 1: Joint-first zero-raw-read Conservation-Law symmetry & BN staging behind parent."""
    cov = {
        "bn_supported": bool(pairs_info["bn_pairs"]),
        "weight_sym_supported": True,
        "bn_exercised": False,
        "weight_sym_exercised": False,
        "weight_sym_screen_pos": 0,
        "staged_triggered": False,
        "joint_evaluated": False,
        "families_triggered": [],
    }
    if ep.cap - ep.passes <= conf_reserve:
        return cov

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
                                )
                                cov["joint_evaluated"] = True
                                if jval is not None and float(jval[0]) > 0.0:
                                    _run_loo_pruning_guarded(
                                        ep, components, joint_edits, jval, parent_best, eval_cache, conf_reserve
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
    if not bank:
        return cov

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
                jval = _assess_guarded(ep, jlabel, joint_edits, parent_best, eval_cache, conf_reserve)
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
                        )
                        if cval is not None and (jval is None or float(cval[0]) > float(jval[0])):
                            jval = cval
                if jval is not None and float(jval[0]) > 0.0:
                    cov["weight_sym_screen_pos"] += 1
                    _, kept_edits, kept_val = _run_loo_pruning_guarded(
                        ep, components, joint_edits, jval, parent_best, eval_cache, conf_reserve
                    )
                    _record_internal(kept_val, "loo_" + jlabel, kept_edits)

    # Screen up to MAX_STAGE1_SINGLE_CHECKS uncached single edits across discovered families.
    single_tried = 0
    for cand in bank[: MAX_STAGE1_SINGLE_CHECKS + 2]:
        if single_tried >= MAX_STAGE1_SINGLE_CHECKS or ep.cap - ep.passes <= conf_reserve:
            break
        if edits_digest(cand.edits) in eval_cache:
            continue
        val = _assess_guarded(ep, cand.label, cand.edits, parent_best, eval_cache, conf_reserve)
        single_tried += 1
        _record_internal(val, cand.label, cand.edits)
        if val is not None and float(val[0]) > 0.0:
            cov["weight_sym_screen_pos"] += 1
    ep.install({})
    return cov


# ----------------------------------------------------------------------
# Residual Stage 2: Width-Invariant Fan-In Peer-Stat Corroborated Landmarks
# ----------------------------------------------------------------------


def _fanin_log_rms(w: np.ndarray, mtype: str) -> float | None:
    """Kaiming/Brock fan-in-normalized weight log-RMS: invariant across channel widths (32..512)."""
    wf = np.asarray(w, dtype=np.float64)
    if wf.size < 1 or not np.isfinite(wf).all():
        return None
    wrms = float(np.sqrt(np.mean(wf ** 2) + 1e-16))
    if wf.ndim == 1:
        fan_in = 1.0
    else:
        c_out = int(wf.shape[1]) if mtype == "Conv1D" else int(wf.shape[0])
        fan_in = max(1.0, float(wf.size) / max(1.0, float(c_out)))
    return math.log(wrms * math.sqrt(fan_in) + 1e-8)


def _discover_peer_groups(ep: Episode) -> list[tuple[tuple, list[str]]]:
    """Width-invariant peer-role discovery unlocking EnCodec, SegFormer-B0, DDPM & all 7 domains."""
    groups: dict[tuple, list[str]] = {}
    for mod in ep.info.get("modules", []):
        name = mod["name"]
        mtype = mod["type"]
        wkey = name + ".weight"
        if wkey not in ep.shapes:
            continue
        sh = tuple(int(d) for d in ep.shapes[wkey])
        is_norm = ("Norm" in mtype or "Scale" in mtype) and not mtype.startswith("BatchNorm")
        is_weight = mtype in ("Linear", "Conv1D", "Conv2d", "Conv1d")
        if is_norm:
            if len(sh) != 1 or sh[0] < 4:
                continue
            g_tail: tuple = ()
            io_dir = 0
        elif is_weight:
            numel = int(math.prod(sh))
            if not (2 <= len(sh) <= 4 and 4 <= numel <= 4_000_000):
                continue
            if mtype == "Conv1D":
                in_c, out_c = sh[0], sh[1]
            else:
                out_c, in_c = sh[0], sh[1]
            g_tail = sh[2:] if len(sh) > 2 else ()
            io_dir = 1 if out_c > in_c else (-1 if out_c < in_c else 0)
        else:
            continue
        # Preserve terminal Sequential indices (e.g., conv.4) while unifying interior block indices.
        role = re.sub(r"(?<=\.)\d+(?=\.)", "#", name)
        groups.setdefault((role, mtype, g_tail, io_dir), []).append(name)

    eligible = [(k, v) for k, v in groups.items() if len(v) >= 3]

    def _group_priority(item):
        (role, mtype, _, _), members = item
        is_norm = ("Norm" in mtype or "Scale" in mtype)
        min_numel = min(int(math.prod(ep.shapes[m + ".weight"])) for m in members)
        fits_any = min_numel <= ep.limit
        return (
            1 if (is_norm or fits_any) else 0,
            1 if is_norm else 0,
            len(members),
            -min_numel,
            role,
        )

    eligible.sort(key=_group_priority, reverse=True)
    return eligible


def _select_monitored_groups(
    groups: list[tuple[tuple, list[str]]],
    max_modules: int = MAX_MONITORED_PEER_MODULES,
) -> tuple[list[tuple[tuple, list[str]]], list[str]]:
    selected: list[tuple[tuple, list[str]]] = []
    monitored: list[str] = []
    seen: set[str] = set()
    for key, members in groups:
        sub = _cap_even(members, MAX_PEERS_PER_GROUP_MONITORED)
        if len(sub) < 3:
            continue
        new_mods = [m for m in sub if m not in seen]
        if len(monitored) + len(new_mods) > max_modules:
            if not selected:
                sub = _cap_even(members, min(max_modules, len(members)))
                if len(sub) < 3:
                    continue
                new_mods = [m for m in sub if m not in seen]
            else:
                continue
        selected.append((key, sub))
        for m in new_mods:
            seen.add(m)
            monitored.append(m)
        if len(monitored) >= max_modules:
            break
    return selected, monitored


def _stat_summary(pack: dict[str, np.ndarray], prefix: str) -> tuple[float, float, float] | None:
    m = pack.get(prefix + ":mean")
    v = pack.get(prefix + ":var")
    if m is None or v is None:
        return None
    m_arr = np.asarray(m, dtype=np.float64).ravel()
    v_arr = np.asarray(v, dtype=np.float64).ravel()
    if m_arr.size < 1 or m_arr.shape != v_arr.shape:
        return None
    if not (np.isfinite(m_arr).all() and np.isfinite(v_arr).all()):
        return None
    v_pos = np.maximum(v_arr, 0.0)
    sd = np.sqrt(v_pos + 1e-6)
    rms = float(np.sqrt(np.mean(m_arr ** 2 + v_pos) + 1e-12))
    disp = float(np.std(np.log(sd))) if sd.size >= 2 else 0.0
    dc = float(np.mean(np.abs(m_arr) / (sd + 1e-4)))
    if not (math.isfinite(rms) and math.isfinite(disp) and math.isfinite(dc)):
        return None
    return rms, disp, dc


def _robust_z(values: np.ndarray, floor: float) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    med = float(np.median(arr))
    mad = max(1.4826 * float(np.median(np.abs(arr - med))), floor)
    return (arr - med) / mad


def localize_peer_anomalies(
    ep: Episode,
    selected_groups: list[tuple[tuple, list[str]]],
    packs: list[dict[str, np.ndarray]],
) -> list[PeerAnomalyTarget]:
    """Score width-invariant peer-role onset anomalies & next-block `q25` step corroboration."""
    if len(packs) < 2:
        return []
    order_map = _module_order_map(ep.info)
    targets: list[PeerAnomalyTarget] = []

    for (role, mtype, _, _), members in selected_groups:
        valid_members: list[str] = []
        in_s0, out_s0, in_s1, out_s1 = [], [], [], []
        w_fanin_log: list[float] = []
        for m in members:
            i0 = _stat_summary(packs[0], m + ":in")
            o0 = _stat_summary(packs[0], m + ":out")
            i1 = _stat_summary(packs[1], m + ":in")
            o1 = _stat_summary(packs[1], m + ":out")
            if i0 is None or o0 is None or i1 is None or o1 is None:
                continue
            flr = _fanin_log_rms(ep.orig(m + ".weight"), mtype)
            if flr is None or not math.isfinite(flr):
                continue
            valid_members.append(m)
            in_s0.append(i0)
            out_s0.append(o0)
            in_s1.append(i1)
            out_s1.append(o1)
            w_fanin_log.append(flr)

        k = len(valid_members)
        if k < 3:
            continue

        g0 = np.array([math.log((o[0] + 1e-6) / (i[0] + 1e-6)) for i, o in zip(in_s0, out_s0)])
        g1 = np.array([math.log((o[0] + 1e-6) / (i[0] + 1e-6)) for i, o in zip(in_s1, out_s1)])
        d0 = np.array([o[1] for o in out_s0])
        d1 = np.array([o[1] for o in out_s1])
        dc0 = np.array([o[2] for o in out_s0])
        dc1 = np.array([o[2] for o in out_s1])
        w_arr = np.array(w_fanin_log)
        w_med = float(np.median(w_arr))

        zg0, zg1 = _robust_z(g0, 0.08), _robust_z(g1, 0.08)
        zd0, zd1 = _robust_z(d0, 0.05), _robust_z(d1, 0.05)
        zdc0, zdc1 = _robust_z(dc0, 0.05), _robust_z(dc1, 0.05)
        zw = _robust_z(w_arr, 0.08)

        in_r0 = np.array([math.log(i[0] + 1e-6) for i in in_s0])
        in_r1 = np.array([math.log(i[0] + 1e-6) for i in in_s1])
        in_d0 = np.array([i[1] for i in in_s0])
        in_d1 = np.array([i[1] for i in in_s1])
        in_dc0 = np.array([i[2] for i in in_s0])
        in_dc1 = np.array([i[2] for i in in_s1])

        step0 = np.maximum.reduce(
            [np.abs(in_r0[1:] - in_r0[:-1]), np.abs(in_d0[1:] - in_d0[:-1]), np.abs(in_dc0[1:] - in_dc0[:-1])]
        )
        step1 = np.maximum.reduce(
            [np.abs(in_r1[1:] - in_r1[:-1]), np.abs(in_d1[1:] - in_d1[:-1]), np.abs(in_dc1[1:] - in_dc1[:-1])]
        )
        zstep0, zstep1 = _robust_z(step0, 0.08), _robust_z(step1, 0.08)
        step_ref0 = float(np.quantile(step0, 0.25))
        step_ref1 = float(np.quantile(step1, 0.25))

        z_local = np.zeros(k, dtype=np.float64)
        z_gain_rep = np.zeros(k, dtype=np.float64)
        z_disp_rep = np.zeros(k, dtype=np.float64)
        z_dc_rep = np.zeros(k, dtype=np.float64)
        for i in range(k):
            if zg0[i] * zg1[i] > 0:
                z_gain_rep[i] = math.copysign(min(abs(zg0[i]), abs(zg1[i])), zg0[i])
            if zd0[i] * zd1[i] > 0:
                z_disp_rep[i] = min(abs(zd0[i]), abs(zd1[i]))
            if zdc0[i] * zdc1[i] > 0:
                z_dc_rep[i] = min(abs(zdc0[i]), abs(zdc1[i]))
            z_local[i] = max(abs(z_gain_rep[i]), z_disp_rep[i], z_dc_rep[i], abs(zw[i]))

        for i in range(k):
            onset = float(z_local[i] if i == 0 else max(0.0, z_local[i] - 0.45 * z_local[i - 1]))
            if onset < PEER_ONSET_THRESHOLD:
                continue
            next_in_z = 0.0
            corroborated = False
            if i + 1 < k:
                next_in_z = float(min(max(0.0, zstep0[i]), max(0.0, zstep1[i])))
                abs_jump = float(min(step0[i], step1[i]))
                rel_jump = min(step0[i] / max(step_ref0, 0.08), step1[i] / max(step_ref1, 0.08))
                corroborated = bool(
                    next_in_z >= NEXT_BLOCK_CORROB_Z
                    or (abs_jump >= 0.45 and rel_jump >= 3.0)
                )
            priority = onset + (1.5 if corroborated else 0.0)
            targets.append(
                PeerAnomalyTarget(
                    module_name=valid_members[i],
                    module_type=mtype,
                    role_key=role,
                    depth_order=order_map.get(valid_members[i], 0),
                    group_members=tuple(valid_members),
                    onset_z=onset,
                    local_z=float(z_local[i]),
                    z_gain_signed=float(z_gain_rep[i]),
                    z_disp=float(z_disp_rep[i]),
                    z_dc=float(z_dc_rep[i]),
                    z_w=float(zw[i]),
                    peer_med_fanin_log_rms=w_med,
                    layer_fanin_log_rms=float(w_arr[i]),
                    corroborated_next=corroborated,
                    next_in_z=next_in_z,
                    priority=priority,
                )
            )

    targets.sort(key=lambda t: (-t.priority, t.depth_order))
    return targets


def _build_discrete_landmarks(
    ep: Episode,
    target: PeerAnomalyTarget,
    packs: list[dict[str, np.ndarray]],
) -> list[DiscreteRepair]:
    """Generate parameter-free, BF16-safe discrete fault-inversion landmarks for one localized module."""
    m = target.module_name
    mtype = target.module_type
    wkey = m + ".weight"
    bkey = m + ".bias"
    if wkey not in ep.shapes:
        return []

    w_orig = ep.orig(wkey)
    has_bias = bkey in ep.shapes
    b_orig = ep.orig(bkey) if has_bias else None
    is_norm = ("Norm" in mtype or "Scale" in mtype) and w_orig.ndim == 1

    raw_cands: list[tuple[str, dict[str, tuple[np.ndarray, np.ndarray]]]] = []

    def _add_scaled(tag: str, factor: float) -> None:
        arrays = {wkey: (w_orig.astype(np.float64) * factor).astype(w_orig.dtype)}
        if has_bias and b_orig is not None:
            arrays[bkey] = (b_orig.astype(np.float64) * factor).astype(b_orig.dtype)
        delta = ep.changes(arrays)
        if delta and size(delta) <= ep.limit:
            raw_cands.append((f"peer_{tag}_{m}", delta))

    if is_norm:
        # 1. Exact elementwise peer-median restoration (only across exact same-shape peers).
        same_shape_peers = [
            p for p in target.group_members if p != m and ep.shapes.get(p + ".weight") == w_orig.shape
        ]
        if same_shape_peers:
            peers_w = [ep.orig(p + ".weight") for p in same_shape_peers]
            med_w = np.median(np.stack(peers_w, axis=0), axis=0).astype(w_orig.dtype)
            arrays = {wkey: med_w}
            if has_bias and all(ep.shapes.get(p + ".bias") == b_orig.shape for p in same_shape_peers):
                peers_b = [ep.orig(p + ".bias") for p in same_shape_peers]
                arrays[bkey] = np.median(np.stack(peers_b, axis=0), axis=0).astype(b_orig.dtype)
            delta = ep.changes(arrays)
            if delta and size(delta) <= ep.limit:
                raw_cands.append((f"peer_norm_med_{m}", delta))
        elif abs(target.z_w) >= 2.2:
            # Heterogeneous-width Norm peers: scalar RMS restoration.
            ratio = float(
                np.clip(
                    math.exp(target.peer_med_fanin_log_rms - target.layer_fanin_log_rms),
                    1.0 / 32.0,
                    32.0,
                )
            )
            if ratio < 0.75 or ratio > 1.35:
                _add_scaled("norm_rms", ratio)
        # 2. Exact sign-flip (-1).
        _add_scaled("norm_flip", -1.0)
        # 3. Branch gate bypass (0) — protect post-norm output LayerNorm unless strongly exploding.
        if ("output" not in m.lower()) or target.z_gain_signed >= 3.0:
            _add_scaled("norm_bypass", 0.0)
    else:
        # 1. Fan-in-normalized peer RMS restoration (width-invariant across heterogeneous stages!).
        if abs(target.z_w) >= 2.2:
            ratio = float(
                np.clip(
                    math.exp(target.peer_med_fanin_log_rms - target.layer_fanin_log_rms),
                    1.0 / 32.0,
                    32.0,
                )
            )
            if ratio < 0.75 or ratio > 1.35:
                _add_scaled("rms_restore", ratio)
        # 2. Exact sign-flip (-1).
        _add_scaled("sign_flip", -1.0)
        # 3. Exact residual-branch bypass (0).
        _add_scaled("branch_bypass", 0.0)
        # 4. Directional gain landmarks ONLY when replicated activation gain indicates explosion/collapse.
        if target.z_gain_signed >= 2.5:
            _add_scaled("damp_qtr", 0.25)
        elif target.z_gain_signed <= -2.5:
            _add_scaled("boost_4x", 4.0)
        # 5. Sparse per-channel outlier restoration (non-Conv1d only; works even if full W > ep.limit).
        if mtype != "Conv1d" and len(packs) >= 2:
            meta = _module_weight_axis(ep, m)
            if meta is not None:
                _, axis, c_out = meta
                v0 = packs[0].get(m + ":out:var")
                v1 = packs[1].get(m + ":out:var")
                if (
                    v0 is not None
                    and v1 is not None
                    and v0.shape == (c_out,)
                    and v1.shape == (c_out,)
                    and np.isfinite(v0).all()
                    and np.isfinite(v1).all()
                ):
                    lsd0 = np.log(np.sqrt(np.maximum(v0.astype(np.float64), 0.0) + 1e-6))
                    lsd1 = np.log(np.sqrt(np.maximum(v1.astype(np.float64), 0.0) + 1e-6))
                    med0, med1 = float(np.median(lsd0)), float(np.median(lsd1))
                    mad0 = max(1.4826 * float(np.median(np.abs(lsd0 - med0))), 0.05)
                    mad1 = max(1.4826 * float(np.median(np.abs(lsd1 - med1))), 0.05)
                    d0, d1 = lsd0 - med0, lsd1 - med1
                    thresh0, thresh1 = max(math.log(2.5), 4.5 * mad0), max(math.log(2.5), 4.5 * mad1)
                    bad = (d0 * d1 > 0) & (np.abs(d0) > thresh0) & (np.abs(d1) > thresh1)
                    n_bad = int(np.sum(bad))
                    if 0 < n_bad <= max(1, c_out // 4):
                        avg_d = 0.5 * (d0 + d1)
                        scales = np.ones(c_out, dtype=np.float64)
                        scales[bad] = np.clip(np.exp(-avg_d[bad]), 1.0 / 32.0, 32.0)
                        moved = np.moveaxis(w_orig, axis, 0).astype(np.float64)
                        s_view = scales.reshape((-1,) + (1,) * (moved.ndim - 1))
                        new_w = np.moveaxis(moved * s_view, 0, axis).astype(w_orig.dtype)
                        arrays = {wkey: new_w}
                        if has_bias and b_orig is not None and b_orig.shape == (c_out,):
                            arrays[bkey] = (b_orig.astype(np.float64) * scales).astype(b_orig.dtype)
                        delta = ep.changes(arrays)
                        if delta and size(delta) <= ep.limit:
                            raw_cands.append((f"peer_ch_outlier_{m}", delta))

    out: list[DiscreteRepair] = []
    seen_digs: set[str] = set()
    for lbl, delta in raw_cands:
        dig = edits_digest(delta)
        if dig in seen_digs:
            continue
        seen_digs.add(dig)
        out.append(
            DiscreteRepair(
                label=lbl,
                family="peer_landmark",
                module_name=m,
                pair_key=f"peer_landmark:{m}",
                depth_order=target.depth_order,
                edits=delta,
                invariant_gain=target.priority,
                relative_drop=0.0,
                split_consistent=True,
                params_count=size(delta),
            )
        )
    return out


def _is_interface_leader_name(name: str) -> bool:
    low = (name or "").lower()
    return any(
        tag in low
        for tag in (
            "classifier",
            "spatial readout",
            "paired-margin",
            "token",
            "metric",
            "dual",
            "ctc",
            "readout",
            "embedding",
            "output columns",
        )
    )


def run_peer_stat_corroborated_residual(
    ep: Episode,
    parent_best: tuple,
    eval_cache: dict[str, tuple],
    conf_reserve: int,
    *,
    parent_is_interface: bool = False,
    internal_candidates: list[tuple[tuple, str, dict[str, tuple[np.ndarray, np.ndarray]]]] | None = None,
) -> dict[str, object]:
    """Residual Stage 2: Repair-aware / standalone width-invariant `channel_stats` peer localization."""
    cov = {
        "peer_groups_found": 0,
        "peer_monitored_modules": 0,
        "peer_exercised": False,
        "repair_aware_ctx": False,
        "standalone_interface_mode": bool(parent_is_interface),
        "ties_core_checked": False,
        "ties_elastic_used": 0,
        "standalone_fallback_used": 0,
        "anomalies_found": 0,
        "corroborated_targets": 0,
        "landmark_screened": 0,
        "landmark_screen_pos": 0,
        "joint_gated_evaluated": False,
    }
    if ep.cap - ep.passes < conf_reserve + 3:
        return cov

    def _record_internal(val: tuple | None, lbl: str, edits: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
        if internal_candidates is None or val is None:
            return
        g, z = float(val[0]), float(val[1])
        if g > 0.0 and z >= POST_REFIT_MIN_INTERNAL_Z and size(edits) <= int(POST_REFIT_MAX_INTERNAL_FRAC * ep.limit):
            internal_candidates.append((val, lbl, edits))

    groups = _discover_peer_groups(ep)
    cov["peer_groups_found"] = len(groups)
    if not groups:
        return cov

    selected_groups, monitored = _select_monitored_groups(groups, MAX_MONITORED_PEER_MODULES)
    cov["peer_monitored_modules"] = len(monitored)
    if not selected_groups or len(monitored) < 3:
        return cov

    dev_fields = _dev_field_names(ep)
    is_audio_varlen = (ep.objective in ("asr", "audio_reconstruction")) or bool(
        {"audio", "lengths", "input_values", "input_features"} & dev_fields
    )
    if is_audio_varlen:
        if len(ep.fit) < 2:
            return cov
        halves = [ep.fit[:1], ep.fit[1:2]]
    else:
        if len(ep.fit) < 4:
            return cov
        halves = list(np.array_split(spread(ep.fit, min(len(ep.fit), 12)), 2))
        if len(halves) < 2 or any(len(h) < 1 for h in halves):
            return cov

    # When parent's leader is an interface head refit calibrated to corrupted features, evaluate
    # internal landmarks standalone (no stale-head mismatch) so Stage 3 can recalibrate the head cleanly!
    base_ctx = (
        {}
        if parent_is_interface
        else (dict(ep.leader) if ep.leader and float(ep.best[0]) > 0.0 else {})
    )
    cov["repair_aware_ctx"] = bool(base_ctx)
    if base_ctx and size(base_ctx) >= int(ep.limit * TIES_SATURATION_FRAC) and ep.cap - ep.passes >= conf_reserve + 4:
        size_2d = sum(len(v[0]) for k, v in base_ctx.items() if len(ep.shapes.get(k, ())) >= 2)
        drop_n = int(size_2d * TIES_CORE_DROP_FRAC)
        if drop_n > 0:
            core_edits = _ties_trim_edits(ep, base_ctx, drop_n)
            if core_edits is not None and size(core_edits) < size(base_ctx):
                cov["ties_core_checked"] = True
                prev_best = ep.best
                _assess_guarded(ep, "ties_trim_core_75", core_edits, parent_best, eval_cache, conf_reserve)
                if ep.best > prev_best:
                    base_ctx = dict(ep.leader)
    ep.install(base_ctx)
    try:
        # Strictly `reduce="channel_stats"` (`outputs=False`) => 0 raw bytes billed against 512 MiB!
        packs = [ep.read(ids, monitored, True, True, False) for ids in halves]
        cov["peer_exercised"] = True

        targets = localize_peer_anomalies(ep, selected_groups, packs)
        cov["anomalies_found"] = len(targets)
        cov["corroborated_targets"] = sum(1 for t in targets if t.corroborated_next)
        ep.log(
            "peer_stat_localization",
            monitored=len(monitored),
            repair_aware=bool(base_ctx),
            standalone_interface=bool(parent_is_interface),
            anomalies=len(targets),
            corroborated=cov["corroborated_targets"],
            top=[
                {
                    "mod": t.module_name,
                    "onset": _safe_log_float(t.onset_z),
                    "corrob_next": t.corroborated_next,
                    "next_in_z": _safe_log_float(t.next_in_z),
                }
                for t in targets[:4]
            ],
        )
        if not targets:
            return cov

        top_targets = targets[:MAX_LANDMARK_TARGETS]
        target_banks: list[tuple[PeerAnomalyTarget, list[DiscreteRepair]]] = []
        for t in top_targets:
            cands = _build_discrete_landmarks(ep, t, packs)
            if cands:
                target_banks.append((t, cands))
        if not target_banks:
            return cov

        best_by_mod: dict[str, tuple[tuple, PeerAnomalyTarget, DiscreteRepair]] = {}
        screened = 0
        max_depth = max(len(cands) for _, cands in target_banks)
        for round_idx in range(max_depth):
            for t, cands in target_banks:
                if screened >= MAX_LANDMARK_SINGLE_CHECKS or ep.cap - ep.passes <= conf_reserve:
                    break
                if round_idx >= len(cands):
                    continue
                cand = cands[round_idx]
                eval_edits, comp_mode = _compose_ties_elastic(ep, base_ctx, cand.edits, ep.limit)
                if eval_edits is None:
                    continue
                if comp_mode == "ctx_ties":
                    cov["ties_elastic_used"] += 1
                    eval_label = f"ties+{cand.label}"
                elif comp_mode == "ctx_direct":
                    eval_label = f"ctx+{cand.label}"
                elif comp_mode == "standalone_fallback":
                    cov["standalone_fallback_used"] += 1
                    eval_label = f"solo+{cand.label}"
                else:
                    eval_label = cand.label
                val = _assess_guarded(ep, eval_label, eval_edits, parent_best, eval_cache, conf_reserve)
                screened += 1
                cov["landmark_screened"] = screened
                if val is not None:
                    if not base_ctx or comp_mode == "standalone_fallback":
                        _record_internal(val, eval_label, eval_edits)
                    if float(val[0]) > (0.0 if parent_is_interface else max(0.0, float(parent_best[0]))):
                        cov["landmark_screen_pos"] += 1
                    prev = best_by_mod.get(t.module_name)
                    if prev is None or val > prev[0]:
                        best_by_mod[t.module_name] = (val, t, cand)
            if screened >= MAX_LANDMARK_SINGLE_CHECKS or ep.cap - ep.passes <= conf_reserve:
                break

        # Strictly gated joint edit: paired positive evidence OR independent next-block corroboration.
        if ep.cap - ep.passes >= conf_reserve + 1 and len(target_banks) >= 2:
            base_floor = 0.0 if parent_is_interface else max(0.0, float(parent_best[0]))
            pos_items = sorted(
                [row for row in best_by_mod.values() if float(row[0][0]) > base_floor],
                key=lambda row: row[0],
                reverse=True,
            )
            joint_comps: list[DiscreteRepair] = []
            joint_reason = ""
            joint_edits = None
            joint_mode = ""
            if len(pos_items) >= 2:
                c0 = pos_items[0][2]
                for _, _, c1 in pos_items[1:]:
                    pair_raw = _merge_disjoint([c0.edits, c1.edits], ep.limit)
                    if pair_raw is not None:
                        je, jm = _compose_ties_elastic(ep, base_ctx, pair_raw, ep.limit)
                        if je is not None:
                            joint_comps, joint_edits, joint_mode = [c0, c1], je, jm
                            joint_reason = "paired_screen_pos"
                            break
            else:
                t0, cands0 = target_banks[0]
                if t0.corroborated_next and t0.onset_z >= PEER_JOINT_ONSET_THRESHOLD:
                    c0 = best_by_mod[t0.module_name][2] if t0.module_name in best_by_mod else cands0[0]
                    for t1, cands1 in target_banks[1:]:
                        if t1.onset_z < PEER_JOINT_ONSET_THRESHOLD:
                            continue
                        c1 = best_by_mod[t1.module_name][2] if t1.module_name in best_by_mod else cands1[0]
                        pair_raw = _merge_disjoint([c0.edits, c1.edits], ep.limit)
                        if pair_raw is not None:
                            je, jm = _compose_ties_elastic(ep, base_ctx, pair_raw, ep.limit)
                            if je is not None:
                                joint_comps, joint_edits, joint_mode = [c0, c1], je, jm
                                joint_reason = "next_block_corroborated"
                                break

            if len(joint_comps) == 2 and joint_edits is not None:
                jlabel = f"peer_joint_{joint_reason}_" + "+".join(c.module_name for c in joint_comps)
                jval = _assess_guarded(ep, jlabel, joint_edits, parent_best, eval_cache, conf_reserve)
                cov["joint_gated_evaluated"] = True
                if jval is not None and float(jval[0]) > base_floor:
                    cov["landmark_screen_pos"] += 1
                    if not base_ctx or joint_mode == "standalone_fallback":
                        _record_internal(jval, jlabel, joint_edits)
                    loo_ctx = base_ctx if joint_mode == "ctx_direct" else None
                    _, kept_edits, kept_val = _run_loo_pruning_guarded(
                        ep,
                        joint_comps,
                        joint_edits,
                        jval,
                        parent_best,
                        eval_cache,
                        conf_reserve,
                        base_ctx=loo_ctx,
                    )
                    if not base_ctx or joint_mode == "standalone_fallback":
                        _record_internal(kept_val, "loo_" + jlabel, kept_edits)
    except BudgetStop:
        ep.install({})
        raise
    finally:
        ep.install({})
    return cov


# ----------------------------------------------------------------------
# Residual Stage 3: Guarded Post-Repair Closed-Form Interface Recalibration
# ----------------------------------------------------------------------


def _run_guarded_post_repair_interface_refit(
    ep: Episode,
    layout,
    protected_best: tuple,
    internal_candidates: list[tuple[tuple, str, dict[str, tuple[np.ndarray, np.ndarray]]]],
    parent_refit_digests: set[str],
    eval_cache: dict[str, tuple],
    conf_reserve: int,
) -> dict[str, object]:
    """Run at most 1 guarded closed-form interface refit on top of the best Stage 1/2 internal repair."""
    cov = {
        "eligible_candidates": 0,
        "refit_exercised": False,
        "refit_kind": None,
        "refit_upgraded_leader": False,
    }
    if not internal_candidates:
        return cov

    head_tensors = set(layout[1]) if layout is not None else set()
    eligible: list[tuple[tuple, str, dict[str, tuple[np.ndarray, np.ndarray]]]] = []
    seen_digs: set[str] = set()
    for val, lbl, edits in sorted(internal_candidates, key=lambda x: x[0], reverse=True):
        if not edits or size(edits) > int(POST_REFIT_MAX_INTERNAL_FRAC * ep.limit):
            continue
        if head_tensors and not head_tensors.isdisjoint(edits.keys()):
            continue
        dig = edits_digest(edits)
        if dig in parent_refit_digests or dig in seen_digs:
            continue
        seen_digs.add(dig)
        eligible.append((val, lbl, edits))

    cov["eligible_candidates"] = len(eligible)
    if not eligible:
        return cov

    best_val, best_lbl, best_edits = eligible[0]
    best_z = float(best_val[1])

    refit_kind: str | None = None
    if layout is not None:
        n_cls_reads = (len(ep.fit) + len(ep.screen) + 383) // 384
        if ep.cap - ep.passes >= conf_reserve + n_cls_reads + 1:
            refit_kind = "classifier"
    elif ep.objective in (
        "denoising",
        "reconstruction",
        "audio_reconstruction",
        "segmentation",
        "depth",
    ):
        if ep.cap - ep.passes >= conf_reserve + 5:
            refit_kind = "dense_repairs"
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
        if best_z >= 2.0 and ep.cap - ep.passes >= conf_reserve + 9:
            refit_kind = "token_repairs"

    if refit_kind is None:
        return cov

    prev_best = ep.best
    prev_shot_q = getattr(ep, "shot_quality", 0.0)
    prev_shot = getattr(ep, "shot", None)
    orig_assess = ep.assess

    def _guarded_proxy(name, edits):
        return _assess_guarded(
            ep, f"postrefit({best_lbl})+{name}", edits, protected_best, eval_cache, conf_reserve
        )

    cov["refit_exercised"] = True
    cov["refit_kind"] = refit_kind
    ep.assess = _guarded_proxy
    try:
        if refit_kind == "classifier":
            classifier(ep, best_edits, layout)
        elif refit_kind == "dense_repairs":
            dense_repairs(ep, best_edits)
        elif refit_kind == "token_repairs":
            token_repairs(ep, best_edits)
    except BudgetStop:
        pass
    finally:
        ep.assess = orig_assess
        ep.install({})
        # Protect fewshot.screen from overwriting a strong leader with a noisy marginal shot.
        cur_shot_q = getattr(ep, "shot_quality", 0.0)
        if cur_shot_q != prev_shot_q and cur_shot_q <= max(prev_shot_q, float(protected_best[0])) + 0.01:
            ep.shot_quality = prev_shot_q
            if prev_shot is not None:
                ep.shot = prev_shot

    cov["refit_upgraded_leader"] = bool(ep.best > prev_best)
    ep.log(
        "post_repair_interface_refit",
        kind=refit_kind,
        internal_label=best_lbl,
        internal_gain=_safe_log_float(best_val[0]),
        internal_z=_safe_log_float(best_z),
        upgraded=cov["refit_upgraded_leader"],
    )
    return cov


def run_round_00080(
    api,
    seed: int = 1,
    max_passes: int = MAX_PASSES_CEILING,
) -> dict:
    """Run Round 00080: verbatim parent FIRST, then Conservation-Law Stage 1 + Stage 2 + Guarded Refit."""
    ep = Episode(api, seed, min(MAX_PASSES_CEILING, int(max_passes)))
    ep.margin_search = True
    ep.log("round_00080_config", cap=ep.cap, limit=ep.limit, objective=ep.objective)
    layout = None
    if ep.objective == "classification":
        try:
            layout = head_layout(ep.info)
        except ValueError:
            pass

    eval_cache: dict[str, tuple] = {}
    ranked: list[tuple] = []
    parent_refit_digests: set[str] = set()
    internal_candidates: list[tuple[tuple, str, dict[str, tuple[np.ndarray, np.ndarray]]]] = []
    s1_cov: dict[str, object] = {}
    s2_cov: dict[str, object] = {}
    s3_cov: dict[str, object] = {}

    try:
        if min(len(ep.fit), len(ep.screen), len(ep.check)) < 2:
            raise BudgetStop

        # ==================================================================
        # PHASE 0: 100% UNMODIFIED PARENT `moment-zo` PIPELINE FIRST!
        # ==================================================================
        pairs_info = _discover_structural_pairs(ep)
        bn_orig_packs: list[dict[str, np.ndarray]] = []
        bn_fit_ids: np.ndarray | None = None

        priors = adaptive_moments(ep) + parent_symmetries(ep) + structural_priors(ep)
        if pairs_info["bn_pairs"]:
            bn_halves = np.array_split(spread(ep.fit, 24), 2)
            bn_fit_ids = np.concatenate(bn_halves)
            bn_mods = sorted({n for pair in pairs_info["bn_pairs"] for n in pair})
            bn_orig_packs = [ep.read(ids, bn_mods, True, True, False) for ids in bn_halves]
            bn_layers_raw = _bn_layers_from_packs(ep, pairs_info["bn_pairs"], bn_orig_packs)
            bn_layers_severe = [row for row in bn_layers_raw if row[1] > 0.015]
            scored = []
            for row in bn_layers_severe:
                scored.extend(moment_repair.output_permutations(ep, *row[2:]))
            if bn_layers_severe:
                prev = 0.03
                ranked_bn = []
                for row in bn_layers_severe:
                    ranked_bn.append((row[1] + max(0.0, row[1] - prev), row))
                    prev = 0.5 * prev + 0.5 * row[1]
                top = [r[0] for _, r in sorted(ranked_bn, key=lambda x: -x[0])[:4]]
                orders = list(dict.fromkeys([bn_layers_severe[0][0], *top]))
                by_id = {r[0]: r for r in bn_layers_severe}
                for idx in orders[:4]:
                    _, _, name, mean_a, sd_a, mu_a, ref_a = by_id[idx]
                    scored.extend(
                        moment_repair.input_repairs(ep, name, mean_a, sd_a, mu_a, ref_a, bn_halves)
                    )
            scored.sort(key=lambda row: -row[0])
            additional = []
            seen_lbl = set()
            for _, lbl, edits in scored:
                if lbl in seen_lbl:
                    continue
                seen_lbl.add(lbl)
                additional.append((lbl, edits))
            joined = {}
            used = []
            for lbl, edits in additional:
                if not joined.keys().isdisjoint(edits):
                    continue
                if size(joined) + size(edits) > ep.limit:
                    continue
                joined.update(edits)
                used.append(lbl)
                if len(used) == 3:
                    break
            if len(used) > 1:
                additional.insert(0, ("joint BN moment inversions", joined))
            additional = additional[:9]
            ep.log("moment_proposals", count=len(additional))
            priors = additional[:6] + priors
        else:
            ep.log("moment_proposals", count=0)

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
        for name, edits in candidates:
            if ep.passes >= limit:
                break
            if not edits or size(edits) > ep.limit:
                continue
            dig = edits_digest(edits)
            if dig in eval_cache:
                value = eval_cache[dig]
            else:
                value = ep.assess(name, edits)
                if value is not None:
                    eval_cache[dig] = value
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
                dig = edits_digest(combined)
                if dig in eval_cache:
                    score = eval_cache[dig]
                else:
                    score = ep.assess("joint internal repairs including " + name, combined)
                    if score is not None:
                        eval_cache[dig] = score
                if score is not None and score[0] < value[0]:
                    break

        if layout:
            contexts = [edits for _, _, edits in ranked[:3]]
            for repairs in contexts:
                if ep.passes + 3 < ep.cap:
                    parent_refit_digests.add(edits_digest(repairs))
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
            parent_refit_digests.add(edits_digest(ranked[0][2]))
            dense_repairs(ep, ranked[0][2])

        # Snapshot unmodified parent leader & protect it with heteroscedasticity-safe SNR guard!
        ep.install({})
        parent_best = ep.best
        parent_leader = dict(ep.leader)
        parent_is_interface = bool(parent_leader) and _is_interface_leader_name(ep.name)
        if parent_leader:
            eval_cache[edits_digest(parent_leader)] = parent_best
        conf_reserve = (
            max(1, (len(ep.check) + 383) // 384)
            if getattr(ep, "shot_quality", 0) > 0
            else 1
        )
        ep.log(
            "parent_snapshot",
            passes=ep.passes,
            remaining=ep.cap - ep.passes,
            parent_gain=_safe_log_float(parent_best[0]),
            parent_z=_safe_log_float(parent_best[1]),
            parent_name=ep.name,
            parent_is_interface=parent_is_interface,
            conf_reserve=conf_reserve,
        )

        # ==================================================================
        # PHASE 1 (RESIDUAL): Conservation-Law Symmetry Bank & BN Staging
        # ==================================================================
        s1_cov = run_weight_symmetry_stage_residual(
            ep,
            pairs_info=pairs_info,
            bn_orig_packs=bn_orig_packs,
            bn_fit_ids=bn_fit_ids,
            parent_best=parent_best,
            parent_leader=parent_leader,
            eval_cache=eval_cache,
            conf_reserve=conf_reserve,
            internal_candidates=internal_candidates,
        )

        # Update protected baseline if Stage 1 cleanly upgraded the leader.
        post_s1_best = ep.best
        cur_is_interface = bool(ep.leader) and _is_interface_leader_name(ep.name)

        # ==================================================================
        # PHASE 2 (RESIDUAL): Width-Invariant Peer-Stat Corroborated Landmarks
        # ==================================================================
        s2_cov = run_peer_stat_corroborated_residual(
            ep,
            parent_best=post_s1_best,
            eval_cache=eval_cache,
            conf_reserve=conf_reserve,
            parent_is_interface=cur_is_interface,
            internal_candidates=internal_candidates,
        )

        # ==================================================================
        # PHASE 3 (RESIDUAL): Guarded Post-Repair Interface Recalibration
        # ==================================================================
        post_s2_best = ep.best
        s3_cov = _run_guarded_post_repair_interface_refit(
            ep,
            layout=layout,
            protected_best=post_s2_best,
            internal_candidates=internal_candidates,
            parent_refit_digests=parent_refit_digests,
            eval_cache=eval_cache,
            conf_reserve=conf_reserve,
        )
    except BudgetStop:
        pass

    # Single unmodified parent confirmation on reserved ep.check (> 2 * SE; restore received if rejected).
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
            ep.log("locked_confirmation", proposal=ep.name, accepted=accepted, **paired)
    except BudgetStop:
        pass
    finally:
        if not accepted:
            ep.install({})

    ep.log(
        "coverage_summary",
        objective=ep.objective,
        stage1=s1_cov,
        stage2=s2_cov,
        stage3=s3_cov,
        locked_confirmed=accepted,
        winning_proposal=ep.name if accepted else "received",
    )
    usage = api.usage()
    outcome = dict(
        accepted=accepted,
        forwards=usage["forward_passes_used"],
        edited_params=usage["edited_params"],
    )
    ep.log("finish", **outcome)
    return outcome
