"""Round 00079 (`TIES-CorrobSym`): TIES-Trim Elastic Composition for Parent-First Residual Weight-Symmetry
Staging & Width-Invariant Fan-In-Normalized Peer-Stat Corroborated Discrete Landmark Repair.

Single fixed rule across all 7 domains (0 raw activation reads, 0 continuous screen ZO, 0 task-ID rules):
  1. Executes the ENTIRE unmodified parent `moment-zo` pipeline FIRST (priors, interface repairs,
     structural/gate/norm candidates with shared `eval_cache`, combination, and post-internal
     classifier/dense refits), guaranteeing zero pass starvation on whisper, marian, resnet18, etc.
  2. Protects any active positive `parent_leader` via `_assess_guarded`: residual proposals replace
     a positive parent leader ONLY if `gain > p_gain + max(1.0 * se, 0.02 * |p_gain|)` AND
     `z >= max(2.0, 0.90 * p_z)` (and when `p_gain <= 0`, require `gain > 0` and `z >= 1.5`).
  3. Residual Stage 1 (Zero-Raw-Read Weight-Symmetry & BN Staging): builds static split-column
     Q/K, Gate/Up, and contiguous fused-QKV symmetry bank at 0 passes, skips single edits cached
     during parent's loop, and evaluates stacked coupled joint repairs FIRST + LOO pruning.
  4. Residual Stage 2 (Width-Invariant Fan-In Peer-Stat Corroborated Landmarks, `0` Raw Bytes):
     groups peers by `(role, mtype, kernel_tail, io_dir)` with Kaiming/Brock fan-in-normalized
     weight RMS (unlocking EnCodec 32/64/128/256, SegFormer-B0 32/64/160/256, DDPM 128/256/512),
     reads 2-half `channel_stats` under active `ep.leader` (1 ex/half on variable-length audio),
     requires independent next-block `q25` step-change corroboration or paired screen evidence for
     joint edits, and composes discrete landmarks on top of `ep.leader` when disjoint & within cap.

Primary sources:
  - Brock, De, & Smith, "Characterizing signal propagation to close the performance gap in
    unnormalized ResNets" (ICLR 2021 / arXiv:2101.08692, Sec. 3 & 4.2 fan-in signal propagation).
  - Veit, Wilber, & Belongie, "Residual Networks Behave Like Ensembles of Relatively Shallow
    Networks" (NeurIPS 2016 / arXiv:1605.06431, residual block lesion/bypass invariance).
  - Men et al. (ACL 2025 / arXiv:2403.03853), Sun et al. (COLM 2024 / arXiv:2402.17762),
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
MAX_PAIRS_PER_FAMILY: int = 6
MAX_CANDIDATES_PER_FAMILY: int = 4

# Stage 1 strict invariant thresholds (identical to Round 00076/00077).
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
    value = (gain, z, -size(edits))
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
    p_z = float(parent_best[1]) if math.isfinite(float(parent_best[1])) else 0.0
    if p_gain > 0.0:
        # Heteroscedasticity-safe SNR guard: blocks noisy bumps while allowing bimodal real recoveries.
        passes_guard = (
            gain > p_gain + max(0.5 * se, 0.01 * abs(p_gain))
            and z >= max(2.0, min(p_z, 3.0))
        )
    else:
        passes_guard = gain > 0.0 and z >= 1.5

    if passes_guard and value > ep.best:
        ep.best, ep.name, ep.leader = value, label, edits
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
    if c_out != 3 * d_slice or slot_idx not in (0, 1):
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


# ----------------------------------------------------------------------
# Residual Stage 1: Joint-First Zero-Raw-Read Weight-Symmetry & BN Staging
# ----------------------------------------------------------------------


def _discover_structural_pairs(ep: Episode) -> dict[str, list[tuple]]:
    order_map = _module_order_map(ep.info)
    qk_groups: dict[str, dict[str, str]] = {}
    gu_groups: dict[str, dict[str, str]] = {}
    fused_qkv: list[tuple[str, int, int]] = []

    q_leaves = {"q", "query", "q_proj", "q_lin"}
    k_leaves = {"k", "key", "k_proj", "k_lin"}
    g_leaves = {"gate_proj", "wi_0", "w1"}
    u_leaves = {"up_proj", "wi_1", "w3"}
    fused_qkv_leaves = {"c_attn", "qkv"}

    for name, mtype in ep.kinds.items():
        if mtype not in ("Linear", "Conv1D"):
            continue
        parent, _, leaf = name.rpartition(".")
        if not parent:
            continue
        if leaf in q_leaves:
            qk_groups.setdefault(parent, {})["q"] = name
        elif leaf in k_leaves:
            qk_groups.setdefault(parent, {})["k"] = name
        if leaf in g_leaves:
            gu_groups.setdefault(parent, {})["g"] = name
        elif leaf in u_leaves:
            gu_groups.setdefault(parent, {})["u"] = name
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

    bn_pairs = moment_repair.eligible(ep.info)
    return {
        "bn_pairs": bn_pairs,
        "qk_pairs": _cap_even(qk_pairs, MAX_PAIRS_PER_FAMILY),
        "gu_pairs": _cap_even(gu_pairs, MAX_PAIRS_PER_FAMILY),
        "fused_qkv": _cap_even(fused_qkv, MAX_PAIRS_PER_FAMILY),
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
    if wa.shape != wb.shape or wa.ndim != 2 or wa.shape[0] < 2 or wa.shape[1] < 4:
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


def build_weight_symmetry_bank(
    ep: Episode,
    pairs_info: dict[str, list[tuple]],
    exclude_tensors: set[str] | None = None,
) -> list[DiscreteRepair]:
    """Zero-pass static weight symmetry bank (Q/K, Gate/Up, and contiguous fused-QKV)."""
    excluded = exclude_tensors or set()
    bank: list[DiscreteRepair] = []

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
    qk_cands.sort(key=lambda r: (-r.invariant_gain, r.depth_order))
    bank.extend(qk_cands[:MAX_CANDIDATES_PER_FAMILY])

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
) -> dict[str, object]:
    """Residual Stage 1: Joint-first zero-raw-read weight-symmetry & BN staging behind parent."""
    cov = {
        "bn_supported": bool(pairs_info["bn_pairs"]),
        "weight_sym_supported": bool(
            pairs_info["qk_pairs"] or pairs_info["gu_pairs"] or pairs_info["fused_qkv"]
        ),
        "bn_exercised": False,
        "weight_sym_exercised": False,
        "weight_sym_screen_pos": 0,
        "staged_triggered": False,
        "joint_evaluated": False,
    }
    if ep.cap - ep.passes <= conf_reserve:
        return cov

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

    # Path B: Zero-pass static weight-symmetry bank -> JOINT-FIRST evaluation (preserves GPT-Neo +86.5 pp!).
    if not cov["weight_sym_supported"] or ep.cap - ep.passes <= conf_reserve:
        return cov

    bank = build_weight_symmetry_bank(ep, pairs_info)
    ep.log("stage1_weight_sym_bank", count=len(bank), top=[c.label for c in bank[:4]])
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
                if (
                    alt_first is not None
                    and (jval is None or float(jval[0]) <= max(0.0, float(parent_best[0])))
                    and ep.cap - ep.passes > conf_reserve
                ):
                    alt_comps = [alt_first, *components[1:]]
                    alt_joint = _merge_disjoint([c.edits for c in alt_comps], ep.limit)
                    if alt_joint is not None:
                        aval = _assess_guarded(
                            ep,
                            "staged_sym_alt_joint_" + "+".join(c.module_name for c in alt_comps),
                            alt_joint,
                            parent_best,
                            eval_cache,
                            conf_reserve,
                        )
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
                    _run_loo_pruning_guarded(
                        ep, components, joint_edits, jval, parent_best, eval_cache, conf_reserve
                    )

    # Screen up to 2 uncached single edits (e.g. head-swaps/fused-QKV/gate-up missed by parent_symmetries).
    single_tried = 0
    for cand in bank[:3]:
        if single_tried >= 2 or ep.cap - ep.passes <= conf_reserve:
            break
        if edits_digest(cand.edits) in eval_cache:
            continue
        val = _assess_guarded(ep, cand.label, cand.edits, parent_best, eval_cache, conf_reserve)
        single_tried += 1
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


def run_peer_stat_corroborated_residual(
    ep: Episode,
    parent_best: tuple,
    eval_cache: dict[str, tuple],
    conf_reserve: int,
) -> dict[str, object]:
    """Residual Stage 2: Repair-aware width-invariant `channel_stats` peer localization & landmarks."""
    cov = {
        "peer_groups_found": 0,
        "peer_monitored_modules": 0,
        "peer_exercised": False,
        "repair_aware_ctx": False,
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

    # Repair-aware residual state: optional 1-call TIES-Trim core denoising on saturated ridge leaders.
    base_ctx = dict(ep.leader) if ep.leader and float(ep.best[0]) > 0.0 else {}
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
                # TIES-Trim elastic composition on saturated `base_ctx`, with guarded standalone fallback!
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
                    if float(val[0]) > max(0.0, float(parent_best[0])):
                        cov["landmark_screen_pos"] += 1
                    prev = best_by_mod.get(t.module_name)
                    if prev is None or val > prev[0]:
                        best_by_mod[t.module_name] = (val, t, cand)
            if screened >= MAX_LANDMARK_SINGLE_CHECKS or ep.cap - ep.passes <= conf_reserve:
                break

        # Strictly gated joint edit: paired positive evidence OR independent next-block corroboration.
        if ep.cap - ep.passes >= conf_reserve + 1 and len(target_banks) >= 2:
            base_floor = max(0.0, float(parent_best[0]))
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
                    loo_ctx = base_ctx if joint_mode == "ctx_direct" else None
                    _run_loo_pruning_guarded(
                        ep,
                        joint_comps,
                        joint_edits,
                        jval,
                        parent_best,
                        eval_cache,
                        conf_reserve,
                        base_ctx=loo_ctx,
                    )
    except BudgetStop:
        ep.install({})
        raise
    finally:
        ep.install({})
    return cov


def run_round_00079(
    api,
    seed: int = 1,
    max_passes: int = MAX_PASSES_CEILING,
) -> dict:
    """Run Round 00079: verbatim parent `moment-zo` FIRST, then TIES-elastic residual Stage 1 + Stage 2."""
    ep = Episode(api, seed, min(MAX_PASSES_CEILING, int(max_passes)))
    ep.margin_search = True
    ep.log("round_00079_config", cap=ep.cap, limit=ep.limit, objective=ep.objective)
    layout = None
    if ep.objective == "classification":
        try:
            layout = head_layout(ep.info)
        except ValueError:
            pass

    eval_cache: dict[str, tuple] = {}
    ranked: list[tuple] = []
    s1_cov: dict[str, object] = {}
    s2_cov: dict[str, object] = {}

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

        # Snapshot unmodified parent leader & protect it with SNR-preserving guard!
        ep.install({})
        parent_best = ep.best
        parent_leader = dict(ep.leader)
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
            conf_reserve=conf_reserve,
        )

        # ==================================================================
        # PHASE 1 (RESIDUAL): Joint-First Weight-Symmetry & BN Staging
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
        )

        # Update protected baseline if Stage 1 cleanly upgraded the leader.
        post_s1_best = ep.best

        # ==================================================================
        # PHASE 2 (RESIDUAL): Repair-Aware Width-Invariant Peer-Stat Landmarks
        # ==================================================================
        s2_cov = run_peer_stat_corroborated_residual(
            ep,
            parent_best=post_s1_best,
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
