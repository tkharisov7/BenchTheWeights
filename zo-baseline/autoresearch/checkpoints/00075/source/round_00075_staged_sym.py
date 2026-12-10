"""Round 00075 (Preregistered Greedy Acceptance Control): Candidate A with Provisional Staging OFF
Discrete Symmetry Recovery with Upfront Conservative Byte-Bounded Raw Reads.

Exact matched greedy acceptance control derived from Round 00074 (baselines/zo/round_00074_staged_sym.py):
preserves its upfront byte planner, finite discrete proposal bank, fit/screen IDs, activation-weighted
ranking (`ENABLE_ACTIVATION_WEIGHTED_RANKING = True`), and budget verbatim, toggling ONLY
`ENABLE_PROVISIONAL_STAGING = False` and adding strictly read-only second-boundary corroboration telemetry
(0 extra passes, 0 behavioral changes) on existing fit reads (arXiv:2611.37936v1 Fig. 11 & 13 #S5.F13;
Jordan et al., REPAIR, ICLR 2023 / arXiv:2211.08403). Retains Round 00074 sizing invariants:
  - Computes an explicit conservative byte upper bound from public `ep.dev()`, `ep.info`, `ep.shapes`,
    `ep.kinds`, float32 bytes, `module_inputs`, repetition factors, and safety padding strictly BEFORE
    issuing any raw `read`.
  - Selects a bounded subset of complete comparable module pairs and a small common `fit` batch
    staying strictly below 512 MiB (<= 200 MiB ceiling), or abstains cleanly if unprovable.
  - Never probes with a rejected request (no retry-on-oversized-error loop).
  - Reuses the exact same frozen `fit` IDs, module set, and `module_inputs` flag on original & edited reads.

Grounded in:
  - Stoica et al., "ZipIt! Merging Models from Different Tasks without Training"
    (ICLR 2024 / arXiv:2305.03053v3, Sec. 4, App. A Partial Zipping, App. B Data Usage).
  - Ainsworth, Hayase, & Srinivasa, "Git Re-Basin: Merging Models modulo Permutation Symmetries"
    (ICLR 2023 / arXiv:2209.04836v6, Sec. 3.1-3.2: Activation & Weight Matching via Linear Assignment).
  - "Bench the Weights: Can AI Agents Debug Neural Networks?" (arXiv:2611.37936, Sec. 5.1-5.2,
    Fig. 11 & Fig. 13 #S5.F13).
  - Aluguvelly, "Weight Space Programming for Vision-Language Model Repair" (arXiv:2611.23615:
    BF16 precision-invariance discipline).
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


# Explicit switches for controlled matched-arm ablations (Round 00075 greedy control: staging OFF).
ENABLE_PROVISIONAL_STAGING: bool = False
ENABLE_ACTIVATION_WEIGHTED_RANKING: bool = True

# Frozen constants (single policy across all tasks).
MAX_PASSES_CEILING: int = 49
MAX_STAGED_COMPONENTS: int = 3
MAX_PAIRS_PER_FAMILY: int = 6
MAX_CANDIDATES_PER_FAMILY: int = 4
MIN_BUDGET_FOR_CANDIDATE_A: int = 10
MIN_BUDGET_FOR_LAYOUT_STAGING: int = 14
MIN_BUDGET_FOR_STAGING_REREAD: int = 7
MIN_BUDGET_FOR_LOO_STEP: int = 3

# Upfront conservative raw-read sizing guards (strictly below engine's 512 MiB MAX_READ_BYTES).
ENGINE_MAX_READ_BYTES: int = 512 * 2**20
SAFE_RAW_READ_BUDGET_BYTES: int = 200 * 2**20
RAW_READ_SAFETY_PAD: float = 1.5
FLOAT32_BYTES: int = 4
RAW_BATCH_LADDER: tuple[int, ...] = (16, 12, 8, 6, 4)
UNBOUNDED_RAW_OBJECTIVES: frozenset[str] = frozenset(
    {"asr", "audio_reconstruction", "translation", "summarization", "ocr"}
)
UNBOUNDED_DEV_FIELDS: frozenset[str] = frozenset(
    {"decoder_input_ids", "audio", "input_features", "input_values"}
)

# Strict invariant thresholds (chosen to guarantee zero false positives on intact models).
BN_MIN_SEVERITY: float = 0.08
BN_DOWNSTREAM_SEVERITY: float = 0.05
BN_MIN_REL_DROP: float = 0.35
HEAD_BLOCK_SIZES: tuple[int, ...] = (16, 32, 48, 64, 80, 96, 128)
HEAD_MIN_LOG_GAIN: float = 0.16
HEAD_MIN_ENERGY: float = 0.04
CYCLE_MIN_MARGIN: float = 0.16
CYCLE_MIN_ABS_CORR: float = 0.30
RESID_MIN_MARGIN: float = 0.22
RESID_MIN_ABS_CORR: float = 0.40
PURE_SIGN_MAX_DIAG: float = -0.35
PURE_SIGN_MIN_PEER_MEDIAN: float = 0.15


@dataclass(frozen=True)
class DiscreteRepair:
    """One reversible discrete structural edit candidate in the common finite bank."""

    label: str
    family: str  # "bn_staged", "qk_sym", "gate_up_sym", "resid_out_sym"
    module_name: str
    pair_key: str  # Unique symmetry-pair key so both sides of one pair are never stacked together
    depth_order: int
    edits: dict[str, tuple[np.ndarray, np.ndarray]]
    invariant_gain: float
    relative_drop: float
    split_consistent: bool
    params_count: int


@dataclass(frozen=True)
class RawReadPlan:
    """Immutable pre-planned bounded raw-read request shared identically by original & edited reads."""

    can_read: bool
    reason: str
    raw_ids: tuple[int, ...]
    raw_modules: tuple[str, ...]
    need_inputs: bool
    selected_qk: tuple[tuple, ...]
    selected_gu: tuple[tuple, ...]
    selected_resid: tuple[tuple, ...]
    l_ext: int
    base_reps: int
    estimated_bytes: int
    budget_bytes: int


def _cap_even(items: list, cap: int) -> list:
    """Deterministically select up to `cap` items evenly spaced across depth."""
    if cap <= 0:
        return []
    if len(items) <= cap:
        return list(items)
    if cap == 1:
        return [items[0]]
    idx = np.unique(np.linspace(0, len(items) - 1, cap, dtype=int))
    return [items[int(i)] for i in idx]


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
    """Merge strictly tensor-disjoint edits if combined size fits within `limit`."""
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


def _module_order_map(info: dict) -> dict[str, int]:
    return {m["name"]: idx for idx, m in enumerate(info.get("modules", []))}


def _module_weight_axis(ep: Episode, mod_name: str) -> tuple[str, int, int] | None:
    """Return (weight_tensor_name, out_channel_axis, c_out) for Linear/Conv1D/Conv2d."""
    wkey = mod_name + ".weight"
    if wkey not in ep.shapes:
        return None
    shape = ep.shapes[wkey]
    mtype = ep.kinds.get(mod_name, "")
    if mtype == "Conv1D":
        if len(shape) != 2 or shape[1] < 2:
            return None
        return wkey, 1, int(shape[1])
    if mtype == "Linear" or mtype == "Conv2d":
        if len(shape) < 2 or shape[0] < 2:
            return None
        return wkey, 0, int(shape[0])
    return None


def _extract_channel_matrix(arr: np.ndarray, c_out: int, mtype: str) -> np.ndarray | None:
    """Reshape a raw module tensor into [samples, c_out] float64 with strict axis validation.

    Explicitly rejects ambiguous 3D [N, C, T] Conv1d layouts to prevent axis-mismatch bugs.
    """
    a = np.asarray(arr)
    if a.ndim < 2 or not np.isfinite(a).all():
        return None
    if mtype == "Conv2d":
        if a.ndim != 4 or a.shape[1] != c_out:
            return None
        return np.moveaxis(a, 1, -1).reshape(-1, c_out).astype(np.float64, copy=False)
    if a.ndim in (2, 3):
        if a.shape[-1] != c_out:
            return None
        # Guard against 3D [N, C, T] accidentally matching C == T on Conv1d.
        if "Conv1d" in mtype:
            return None
        return a.reshape(-1, c_out).astype(np.float64, copy=False)
    return None


def _normalized_columns(mat: np.ndarray) -> np.ndarray | None:
    """Unit-normalize columns of [S, C] matrix; returns None if degenerate."""
    if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] < 2:
        return None
    norms = np.linalg.norm(mat, axis=0, keepdims=True)
    if np.all(norms <= 1e-8):
        return None
    safe = np.where(norms > 1e-8, norms, 1.0)
    out = mat / safe
    out[:, (norms <= 1e-8).ravel()] = 0.0
    return out


def _apply_channel_perm_sign(
    ep: Episode,
    mod_name: str,
    order: np.ndarray,
    signs: np.ndarray,
    base_override: dict[str, np.ndarray] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    """Apply an exact reversible channel permutation + sign flip to weight (and bias if present)."""
    meta = _module_weight_axis(ep, mod_name)
    if meta is None:
        return None
    wkey, axis, c_out = meta
    order = np.asarray(order, dtype=np.int64)
    signs = np.asarray(signs, dtype=np.float64)
    if order.shape != (c_out,) or signs.shape != (c_out,):
        return None
    # Verify exact bijection (reversibility invariant).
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


def _discover_structural_pairs(ep: Episode) -> dict[str, list[tuple]]:
    """Discover all eligible discrete symmetry families across the architecture."""
    order_map = _module_order_map(ep.info)
    qk_groups: dict[str, dict[str, str]] = {}
    gu_groups: dict[str, dict[str, str]] = {}
    resid_pairs: list[tuple[str, str, int]] = []

    q_leaves = {"q", "query", "q_proj", "q_lin"}
    k_leaves = {"k", "key", "k_proj", "k_lin"}
    g_leaves = {"gate_proj", "wi_0", "w1"}
    u_leaves = {"up_proj", "wi_1", "w3"}
    resid_out_leaves = {"o_proj", "out_proj", "c_proj", "down_proj", "fc2"}

    all_mod_names = set(ep.kinds.keys())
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
        if leaf in resid_out_leaves:
            # Find the enclosing block module (parent or grandparent) whose input is the residual stream.
            grand, _, _ = parent.rpartition(".")
            block_cand = grand if (grand and grand in all_mod_names) else parent
            if block_cand in all_mod_names:
                meta = _module_weight_axis(ep, name)
                if meta is not None and 16 <= meta[2] <= 1024:
                    resid_pairs.append((block_cand, name, order_map.get(name, 0)))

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
    resid_pairs.sort(key=lambda item: item[2])

    bn_pairs = moment_repair.eligible(ep.info)
    return {
        "bn_pairs": bn_pairs,
        "qk_pairs": _cap_even(qk_pairs, MAX_PAIRS_PER_FAMILY),
        "gu_pairs": _cap_even(gu_pairs, MAX_PAIRS_PER_FAMILY),
        "resid_pairs": _cap_even(resid_pairs, MAX_PAIRS_PER_FAMILY),
    }


def _solve_split_half_matching(
    c0: np.ndarray,
    c1: np.ndarray,
    allow_head_blocks: bool,
    min_cycle_margin: float,
    min_cycle_abs: float,
) -> list[tuple[float, float, str, np.ndarray, np.ndarray]]:
    """Solve split-half-verified signed Hungarian matching (Git Re-Basin Sec. 3.1/3.2).

    Returns list of (invariant_gain, relative_drop, tag, order, signs).
    Strictly preserves paired symmetry invariance: identity diagonal is always optimal on matched pairs.
    """
    n = c0.shape[0]
    if c0.shape != (n, n) or c1.shape != (n, n) or n < 2:
        return []
    if not (np.isfinite(c0).all() and np.isfinite(c1).all()):
        return []

    results: list[tuple[float, float, str, np.ndarray, np.ndarray]] = []
    ix = np.arange(n)
    c_avg = 0.5 * (c0 + c1)

    # 1. Head-block permutation search (for attention Q/K pairs).
    if allow_head_blocks:
        for block in HEAD_BLOCK_SIZES:
            m = n // block
            if n % block != 0 or m < 2:
                continue

            def _head_affinity(cmat: np.ndarray) -> np.ndarray:
                blocks = cmat.reshape(m, block, m, block)
                frob = np.mean(blocks ** 2, axis=(1, 3))
                # Diagonal correspondence inside each (head_i, head_j) block avoids O(block) dilution.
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
                # Check per-head sign alignment across both halves.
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

    # 2. Fine-grained signed complete-cycle permutation matching (split-half verified).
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
        # Require exact split-half agreement on this cycle.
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

    # 3. Pure in-place sign flip detection (strictly gated on positive peer diagonal median).
    d0 = np.diag(c0)
    d1 = np.diag(c1)
    peer_med = min(float(np.median(d0)), float(np.median(d1)))
    if peer_med >= PURE_SIGN_MIN_PEER_MEDIAN:
        neg_mask = (src == ix) & (d0 <= PURE_SIGN_MAX_DIAG) & (d1 <= PURE_SIGN_MAX_DIAG)
        # Never flip > 50% of channels as pure sign flips (would suggest naturally negative pair).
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


# ----------------------------------------------------------------------
# Upfront Conservative Raw-Read Byte Planner & Non-Probing Executor
# ----------------------------------------------------------------------


def _dev_field_names(ep: Episode, dev: dict | None) -> set[str]:
    names: set[str] = set()
    if isinstance(dev, dict):
        names.update(str(k) for k in dev.keys())
    raw_fields = ep.info.get("dev_fields")
    if isinstance(raw_fields, dict):
        names.update(str(k) for k in raw_fields.keys())
    elif isinstance(raw_fields, (list, tuple, set)):
        names.update(str(k) for k in raw_fields)
    return names


def _max_pos_embed_length(ep: Episode) -> int:
    best = 0
    for key, sh in ep.shapes.items():
        low = key.lower()
        if not any(tok in low for tok in ("pos_embed", "position_embed", "embed_positions", ".wpe.")):
            continue
        if len(sh) in (2, 3):
            best = max(best, int(sh[-2]))
    return best


def _dual_encoder_classes(ep: Episode) -> int | None:
    leaves = {name.rsplit(".", 1)[-1] for name in ep.kinds}
    has_vis = bool(leaves & {"visual_projection", "vision_projection"})
    has_txt = "text_projection" in leaves
    if has_vis and has_txt:
        return max(2, int(ep.info.get("num_classes", 1000)))
    return None


def _safe_array_shape(val) -> tuple[int, ...] | None:
    """Return numeric tensor shape without failing on ragged/object containers."""
    if hasattr(val, "shape") and hasattr(val, "dtype"):
        if getattr(val.dtype, "kind", "") == "O":
            return None
        return tuple(int(d) for d in val.shape)
    try:
        arr = np.asarray(val)
    except Exception:
        return None
    if arr.dtype.kind == "O":
        return None
    return tuple(int(d) for d in arr.shape)


def _estimate_spatial_or_seq_extent(ep: Episode) -> tuple[int, int, str] | None:
    """Conservatively bound (L_ext, base_reps, reason) from public `ep.dev()` & `ep.info` (0 passes).

    Returns None whenever a safe single-pass byte upper bound cannot be proven.
    """
    if ep.objective in UNBOUNDED_RAW_OBJECTIVES:
        return None

    # Shared/recurrent architectures can invoke the same hooked module many times per forward pass.
    for mname, mtype in ep.kinds.items():
        if "albert" in mname.lower():
            return None
        if any(tok in mtype for tok in ("RNN", "LSTM", "GRU")):
            return None

    try:
        dev = ep.dev()
    except Exception:
        return None
    if not isinstance(dev, dict) or not dev:
        return None

    field_names = _dev_field_names(ep, dev)
    if field_names & UNBOUNDED_DEV_FIELDS:
        return None

    base_reps = 1
    if (
        ({"attention_mask1", "attention_mask2"} <= field_names)
        or ({"input_ids1", "input_ids2"} <= field_names)
        or ({"text1", "text2"} <= field_names)
    ):
        base_reps = 2

    input_desc = str(ep.info.get("input", ""))
    extents: list[int] = []
    has_token_tensor = False

    # 1. Sequence token tensors (exact public tokenized extent + special-token cushion).
    for key in (
        "input_ids",
        "attention_mask",
        "input_ids1",
        "input_ids2",
        "attention_mask1",
        "attention_mask2",
        "token_type_ids",
    ):
        if key not in dev:
            continue
        sh = _safe_array_shape(dev[key])
        if sh is None:
            return None
        if len(sh) == 2 and sh[1] >= 1:
            extents.append(int(sh[1]) + 16)
            has_token_tensor = True
        elif len(sh) == 1 and sh[0] >= 1:
            extents.append(1)
            has_token_tensor = True
        elif len(sh) >= 3:
            extents.append(int(math.prod(sh[1:])) + 16)
            has_token_tensor = True

    # 2. Image / dense spatial tensors (account for documented resizes & pos embeddings).
    for key in ("images", "pixel_values", "x_t", "x"):
        if key not in dev:
            continue
        sh = _safe_array_shape(dev[key])
        if sh is None:
            return None
        if len(sh) == 4:
            if sh[3] in (1, 3, 4):
                raw_hw = int(sh[1]) * int(sh[2])
            elif sh[1] in (1, 3, 4):
                raw_hw = int(sh[2]) * int(sh[3])
            else:
                raw_hw = max(
                    int(sh[1]) * int(sh[2]),
                    int(sh[2]) * int(sh[3]),
                )
        elif len(sh) == 3:
            raw_hw = int(sh[1]) * int(sh[2])
        elif len(sh) == 2:
            raw_hw = 1
        else:
            return None

        max_hw = raw_hw
        for a_s, b_s in re.findall(r"\b(\d+)\s*[x×]\s*(\d+)\b(?!\s*patch)", input_desc, flags=re.I):
            a_i, b_i = int(a_s), int(b_s)
            if min(a_i, b_i) >= 16:
                max_hw = max(max_hw, a_i * b_i)

        l_pos = _max_pos_embed_length(ep)
        patch_matches = re.findall(r"\b(\d+)\s*[x×]\s*(\d+)\s*patch", input_desc, flags=re.I)
        n_conv2d = sum(1 for t in ep.kinds.values() if t == "Conv2d")
        if (
            patch_matches
            and n_conv2d <= 1
            and ep.objective not in ("segmentation", "depth", "denoising", "reconstruction")
        ):
            p_h, p_w = int(patch_matches[0][0]), int(patch_matches[0][1])
            if p_h >= 2 and p_w >= 2:
                vision_ext = max(
                    (l_pos + 16) if l_pos else 0,
                    int(math.ceil(max_hw / float(p_h * p_w))) + 16,
                )
            else:
                vision_ext = max(max_hw + 16, (l_pos + 16) if l_pos else 0)
        else:
            vision_ext = max(max_hw + 16, (l_pos + 16) if l_pos else 0)
            if ep.objective in ("segmentation", "depth"):
                vision_ext = max(vision_ext, 16384 + 16)
        extents.append(vision_ext)

    # 3. Raw text strings when no pre-tokenized tensor exists in dev.
    if not has_token_tensor:
        for key in ("text", "text1", "text2", "sentence", "sentence1", "sentence2"):
            if key not in dev:
                continue
            vals = dev[key]
            try:
                max_chars = max((len(str(s)) for s in vals), default=0)
            except TypeError:
                return None
            if max_chars <= 0:
                return None
            extents.append(max(max_chars + 16, 128))

    if not extents:
        return None

    l_ext = max(extents)
    if _dual_encoder_classes(ep) is not None:
        l_ext = max(l_ext, 77 + 16)
    for tok_s in re.findall(r"(\d+)-token", input_desc, flags=re.I):
        l_ext = max(l_ext, int(tok_s) + 16)
    for dim_s in re.findall(r"\[N,\s*(\d+)\]", input_desc):
        l_ext = max(l_ext, int(dim_s) + 16)
    return int(l_ext), int(base_reps), "proven"


def _module_byte_channels(
    ep: Episode,
    mod_name: str,
    capture_in: bool,
    dual_classes: int | None,
) -> int | None:
    """Conservative float32 channel count billed per (example * L_ext) for one hooked module."""
    if mod_name not in ep.kinds:
        return None
    mod_reps = dual_classes if (dual_classes is not None and "text" in mod_name.lower()) else 1
    wkey = mod_name + ".weight"
    if wkey in ep.shapes:
        sh = ep.shapes[wkey]
        mtype = ep.kinds.get(mod_name, "")
        if mtype == "Conv1D" and len(sh) == 2:
            in_ch, out_ch = int(sh[0]), int(sh[1])
        elif mtype in ("Linear", "Conv2d") and len(sh) >= 2:
            out_ch, in_ch = int(sh[0]), int(sh[1])
        else:
            return None
    else:
        # Parent container block (e.g. Transformer block in resid_pairs): conservatively bound both
        # :out and :in by the maximum matrix width strictly under this container.
        prefix = mod_name + "."
        child_dims = [
            max(int(sh[0]), int(sh[1]))
            for k, sh in ep.shapes.items()
            if k.startswith(prefix) and k.endswith(".weight") and len(sh) >= 2
        ]
        if not child_dims:
            return None
        max_w = max(child_dims)
        out_ch, in_ch = max_w, max_w

    eff_ch = out_ch + (in_ch if capture_in else 0)
    if eff_ch <= 0:
        return None
    return int(mod_reps * eff_ch)


def _estimate_raw_read_bytes(
    ep: Episode,
    modules: list[str],
    n_raw: int,
    need_inputs: bool,
    l_ext: int,
    base_reps: int,
    dual_classes: int | None,
) -> int | None:
    """Conservative upper bound on bytes charged by engine._read() for one request."""
    uniq = list(dict.fromkeys(modules))
    if not uniq or n_raw < 1 or l_ext < 1 or base_reps < 1:
        return None
    total_ch = 0
    for m in uniq:
        ch = _module_byte_channels(ep, m, need_inputs, dual_classes)
        if ch is None:
            return None
        total_ch += ch
    return int(
        math.ceil(
            n_raw * l_ext * base_reps * RAW_READ_SAFETY_PAD * FLOAT32_BYTES * total_ch
        )
    )


def plan_bounded_raw_read(
    ep: Episode,
    pairs_info: dict[str, list[tuple]],
    fit_ids: np.ndarray,
    budget_bytes: int = SAFE_RAW_READ_BUDGET_BYTES,
) -> RawReadPlan:
    """Plan a strictly byte-bounded subset of complete comparable pairs & common fit batch.

    Guarantees `estimated_bytes <= min(budget_bytes, ENGINE_MAX_READ_BYTES - 1)` before any
    `read` call is issued, or returns `can_read=False` to abstain cleanly without probing.
    """
    eff_budget = min(int(budget_bytes), ENGINE_MAX_READ_BYTES // 2)

    def _abstain(reason: str, l_ext: int = 0, base_reps: int = 0) -> RawReadPlan:
        return RawReadPlan(
            can_read=False,
            reason=reason,
            raw_ids=(),
            raw_modules=(),
            need_inputs=False,
            selected_qk=(),
            selected_gu=(),
            selected_resid=(),
            l_ext=l_ext,
            base_reps=base_reps,
            estimated_bytes=0,
            budget_bytes=eff_budget,
        )

    if len(fit_ids) < 4:
        return _abstain("insufficient_fit_ids")

    bound = _estimate_spatial_or_seq_extent(ep)
    if bound is None:
        return _abstain("unbounded_extent")
    l_ext, base_reps, _ = bound
    dual_classes = _dual_encoder_classes(ep)

    def _pair_modules(
        qk: list[tuple], gu: list[tuple], res: list[tuple]
    ) -> list[str]:
        mods: list[str] = []
        for mq, mk, _ in qk:
            mods.extend([mq, mk])
        for mg, mu, _ in gu:
            mods.extend([mg, mu])
        for blk, out_m, _ in res:
            mods.extend([blk, out_m])
        return list(dict.fromkeys(mods))

    def _best_for_mode(include_resid: bool) -> RawReadPlan | None:
        need_inputs = bool(include_resid and pairs_info["resid_pairs"])
        qk_all = [
            p
            for p in pairs_info["qk_pairs"]
            if _module_byte_channels(ep, p[0], need_inputs, dual_classes) is not None
            and _module_byte_channels(ep, p[1], need_inputs, dual_classes) is not None
        ]
        gu_all = [
            p
            for p in pairs_info["gu_pairs"]
            if _module_byte_channels(ep, p[0], need_inputs, dual_classes) is not None
            and _module_byte_channels(ep, p[1], need_inputs, dual_classes) is not None
        ]
        res_all = (
            [
                p
                for p in pairs_info["resid_pairs"]
                if _module_byte_channels(ep, p[0], need_inputs, dual_classes) is not None
                and _module_byte_channels(ep, p[1], need_inputs, dual_classes) is not None
            ]
            if need_inputs
            else []
        )
        if not (qk_all or gu_all or res_all):
            return None

        best_plan: RawReadPlan | None = None
        best_key: tuple[int, int] = (-1, -1)

        for n_raw in RAW_BATCH_LADDER:
            if n_raw > len(fit_ids):
                continue
            k_qk, k_gu, k_res = len(qk_all), len(gu_all), len(res_all)
            chosen: tuple[list[tuple], list[tuple], list[tuple], list[str], int] | None = None

            # Trim evenly spaced complete pairs across families until conservative upper bound fits.
            while k_qk + k_gu + k_res > 0:
                sel_qk = _cap_even(qk_all, k_qk)
                sel_gu = _cap_even(gu_all, k_gu)
                sel_res = _cap_even(res_all, k_res)
                mods = _pair_modules(sel_qk, sel_gu, sel_res)
                est = _estimate_raw_read_bytes(
                    ep, mods, n_raw, need_inputs, l_ext, base_reps, dual_classes
                )
                if est is not None and est <= eff_budget:
                    chosen = (sel_qk, sel_gu, sel_res, mods, est)
                    break
                # Trim the heaviest/largest family count first (preferring resid on ties).
                counts = [(k_res, 2, "res"), (k_gu, 1, "gu"), (k_qk, 0, "qk")]
                _, _, victim = max(counts, key=lambda row: (row[0], row[1]))
                if victim == "res":
                    k_res -= 1
                elif victim == "gu":
                    k_gu -= 1
                else:
                    k_qk -= 1

            # Fallback for heterogeneous pair widths (e.g., attn c_proj vs wider mlp c_proj).
            if chosen is None:
                tagged = (
                    [("qk", p) for p in qk_all]
                    + [("gu", p) for p in gu_all]
                    + [("res", p) for p in res_all]
                )
                scored = []
                for fam, p in tagged:
                    p_est = _estimate_raw_read_bytes(
                        ep, [p[0], p[1]], n_raw, need_inputs, l_ext, base_reps, dual_classes
                    )
                    if p_est is not None and p_est <= eff_budget:
                        scored.append((p_est, p[2], fam, p))
                scored.sort(key=lambda row: (row[0], row[1]))
                sel_qk, sel_gu, sel_res = [], [], []
                cur_est = 0
                cur_mods: list[str] = []
                for _, _, fam, p in scored:
                    cand_qk = sel_qk + ([p] if fam == "qk" else [])
                    cand_gu = sel_gu + ([p] if fam == "gu" else [])
                    cand_res = sel_res + ([p] if fam == "res" else [])
                    cand_mods = _pair_modules(cand_qk, cand_gu, cand_res)
                    est = _estimate_raw_read_bytes(
                        ep, cand_mods, n_raw, need_inputs, l_ext, base_reps, dual_classes
                    )
                    if est is not None and est <= eff_budget:
                        sel_qk, sel_gu, sel_res = cand_qk, cand_gu, cand_res
                        cur_mods, cur_est = cand_mods, est
                if sel_qk or sel_gu or sel_res:
                    sel_qk.sort(key=lambda item: item[2])
                    sel_gu.sort(key=lambda item: item[2])
                    sel_res.sort(key=lambda item: item[2])
                    chosen = (sel_qk, sel_gu, sel_res, cur_mods, cur_est)

            if chosen is not None:
                sel_qk, sel_gu, sel_res, mods, est = chosen
                total_pairs = len(sel_qk) + len(sel_gu) + len(sel_res)
                score_key = (total_pairs, n_raw)
                if score_key > best_key:
                    best_key = score_key
                    ids = tuple(int(i) for i in spread(fit_ids, n_raw))
                    best_plan = RawReadPlan(
                        can_read=True,
                        reason="bounded_with_inputs" if need_inputs else "bounded_outputs_only",
                        raw_ids=ids,
                        raw_modules=tuple(mods),
                        need_inputs=need_inputs,
                        selected_qk=tuple(sel_qk),
                        selected_gu=tuple(sel_gu),
                        selected_resid=tuple(sel_res),
                        l_ext=l_ext,
                        base_reps=base_reps,
                        estimated_bytes=est,
                        budget_bytes=eff_budget,
                    )
        return best_plan

    plan_with_in = _best_for_mode(include_resid=True) if pairs_info["resid_pairs"] else None
    plan_out_only = (
        _best_for_mode(include_resid=False)
        if (pairs_info["qk_pairs"] or pairs_info["gu_pairs"])
        else None
    )

    total_all = (
        len(pairs_info["qk_pairs"])
        + len(pairs_info["gu_pairs"])
        + len(pairs_info["resid_pairs"])
    )
    if (
        plan_with_in is not None
        and len(plan_with_in.raw_ids) >= 8
        and (
            len(plan_with_in.selected_qk)
            + len(plan_with_in.selected_gu)
            + len(plan_with_in.selected_resid)
        )
        == total_all
    ):
        return plan_with_in

    candidates = [p for p in (plan_with_in, plan_out_only) if p is not None]
    if not candidates:
        return _abstain("exceeds_safe_byte_budget", l_ext=l_ext, base_reps=base_reps)

    candidates.sort(
        key=lambda p: (
            len(p.selected_qk) + len(p.selected_gu) + len(p.selected_resid),
            len(p.raw_ids),
            int(p.need_inputs),
        ),
        reverse=True,
    )
    return candidates[0]


def _bounded_raw_read(
    ep: Episode,
    plan: RawReadPlan,
    model_which: str,
    reserve: int = 2,
) -> dict[str, np.ndarray]:
    """Execute one upfront byte-bounded raw read (never probes with oversized/rejected calls)."""
    if (
        not plan.can_read
        or not plan.raw_modules
        or len(plan.raw_ids) < 4
        or plan.estimated_bytes > plan.budget_bytes
        or plan.estimated_bytes >= ENGINE_MAX_READ_BYTES
    ):
        return {}
    req = {
        "type": "read",
        "model": model_which,
        "modules": list(plan.raw_modules),
        "module_inputs": bool(plan.need_inputs),
        "outputs": False,
    }
    _, data = ep.call(req, np.asarray(plan.raw_ids, dtype=int), reserve=reserve)
    return data


def _activation_split_corrs(
    data: dict[str, np.ndarray],
    key_a: str,
    key_b: str,
    c_out: int,
    mtype_a: str,
    mtype_b: str,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute disjoint split-half channel cosine matrices (C0, C1) from raw arrays."""
    if key_a not in data or key_b not in data:
        return None
    raw_a = np.asarray(data[key_a])
    raw_b = np.asarray(data[key_b])
    if raw_a.shape[0] < 4 or raw_a.shape[0] != raw_b.shape[0]:
        return None
    a0 = _extract_channel_matrix(raw_a[0::2], c_out, mtype_a)
    a1 = _extract_channel_matrix(raw_a[1::2], c_out, mtype_a)
    b0 = _extract_channel_matrix(raw_b[0::2], c_out, mtype_b)
    b1 = _extract_channel_matrix(raw_b[1::2], c_out, mtype_b)
    if a0 is None or a1 is None or b0 is None or b1 is None:
        return None
    if a0.shape != b0.shape or a1.shape != b1.shape:
        return None
    na0, na1 = _normalized_columns(a0), _normalized_columns(a1)
    nb0, nb1 = _normalized_columns(b0), _normalized_columns(b1)
    if na0 is None or na1 is None or nb0 is None or nb1 is None:
        return None
    return na0.T @ nb0, na1.T @ nb1


def _static_weight_split_corrs(
    ep: Episode, mod_a: str, mod_b: str
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute disjoint split-column weight cosine matrices (C0, C1) for static baseline switch."""
    meta_a, meta_b = _module_weight_axis(ep, mod_a), _module_weight_axis(ep, mod_b)
    if meta_a is None or meta_b is None or meta_a[2] != meta_b[2]:
        return None
    wa = np.moveaxis(ep.orig(meta_a[0]), meta_a[1], 0).reshape(meta_a[2], -1).astype(np.float64)
    wb = np.moveaxis(ep.orig(meta_b[0]), meta_b[1], 0).reshape(meta_b[2], -1).astype(np.float64)
    if wa.shape != wb.shape or wa.shape[1] < 4:
        return None
    # Sample up to 256 input dims deterministically to keep computation fast.
    if wa.shape[1] > 256:
        idx = np.linspace(0, wa.shape[1] - 1, 256, dtype=int)
        wa, wb = wa[:, idx], wb[:, idx]
    na0, na1 = _normalized_columns(wa[:, 0::2].T), _normalized_columns(wa[:, 1::2].T)
    nb0, nb1 = _normalized_columns(wb[:, 0::2].T), _normalized_columns(wb[:, 1::2].T)
    if na0 is None or na1 is None or nb0 is None or nb1 is None:
        return None
    return na0.T @ nb0, na1.T @ nb1


def build_non_bn_discrete_bank(
    ep: Episode,
    pairs_info: dict[str, list[tuple]],
    raw_data: dict[str, np.ndarray],
    enable_activation_weighted_ranking: bool,
    exclude_tensors: set[str] | None = None,
) -> list[DiscreteRepair]:
    """Build and rank the common finite set of non-BN discrete symmetry repairs (0 extra passes)."""
    excluded = exclude_tensors or set()
    bank: list[DiscreteRepair] = []

    # 1. Attention Q <-> K pairs.
    qk_cands: list[DiscreteRepair] = []
    for mod_q, mod_k, depth_ord in pairs_info["qk_pairs"]:
        if (mod_q + ".weight") in excluded or (mod_k + ".weight") in excluded:
            continue
        meta_q = _module_weight_axis(ep, mod_q)
        if meta_q is None:
            continue
        c_out = meta_q[2]
        corrs = None
        if enable_activation_weighted_ranking and raw_data:
            corrs = _activation_split_corrs(
                raw_data,
                mod_q + ":out",
                mod_k + ":out",
                c_out,
                ep.kinds.get(mod_q, ""),
                ep.kinds.get(mod_k, ""),
            )
        if corrs is None and not enable_activation_weighted_ranking:
            corrs = _static_weight_split_corrs(ep, mod_q, mod_k)
        elif corrs is None:
            # Graceful fallback to static if raw read omitted this module.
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

    # 2. Gated-MLP parallel pairs (gate_proj <-> up_proj).
    gu_cands: list[DiscreteRepair] = []
    for mod_g, mod_u, depth_ord in pairs_info["gu_pairs"]:
        if (mod_g + ".weight") in excluded or (mod_u + ".weight") in excluded:
            continue
        meta_g = _module_weight_axis(ep, mod_g)
        if meta_g is None:
            continue
        c_out = meta_g[2]
        corrs = None
        if enable_activation_weighted_ranking and raw_data:
            corrs = _activation_split_corrs(
                raw_data,
                mod_g + ":out",
                mod_u + ":out",
                c_out,
                ep.kinds.get(mod_g, ""),
                ep.kinds.get(mod_u, ""),
            )
        if corrs is None:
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

    # 3. Residual output-to-stream alignment (requires raw activations; off when activation switch is False).
    if enable_activation_weighted_ranking and raw_data:
        resid_cands: list[DiscreteRepair] = []
        for block_mod, out_mod, depth_ord in pairs_info["resid_pairs"]:
            if (out_mod + ".weight") in excluded:
                continue
            meta_o = _module_weight_axis(ep, out_mod)
            if meta_o is None:
                continue
            c_out = meta_o[2]
            corrs = _activation_split_corrs(
                raw_data,
                block_mod + ":in",
                out_mod + ":out",
                c_out,
                ep.kinds.get(out_mod, ""),
                ep.kinds.get(out_mod, ""),
            )
            if corrs is None:
                continue
            matches = _solve_split_half_matching(
                corrs[0],
                corrs[1],
                allow_head_blocks=False,
                min_cycle_margin=RESID_MIN_MARGIN,
                min_cycle_abs=RESID_MIN_ABS_CORR,
            )
            for gain, rel_drop, tag, order, signs in matches[:1]:
                delta = _apply_channel_perm_sign(ep, out_mod, order, signs)
                if delta is None:
                    continue
                resid_cands.append(
                    DiscreteRepair(
                        label=f"resid_{tag}_{out_mod}",
                        family="resid_out_sym",
                        module_name=out_mod,
                        pair_key=f"resid_out_sym:{out_mod}",
                        depth_order=depth_ord,
                        edits=delta,
                        invariant_gain=gain,
                        relative_drop=rel_drop,
                        split_consistent=True,
                        params_count=size(delta),
                    )
                )
        resid_cands.sort(key=lambda r: (-r.invariant_gain, r.depth_order))
        bank.extend(resid_cands[:MAX_CANDIDATES_PER_FAMILY])

    # Deduplicate by edit digest while preserving highest-ranked entry.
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
    """Compute per-layer BN moment discrepancy records from 1 or 2 channel_stats packs."""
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
    """Score reversible BN output permutations/signs on severe layers (0 extra forward passes)."""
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
            if not delta or size(delta) > ep.limit:
                continue
            # Estimate exact discrepancy reduction implied by the discrete permutation/sign edit.
            w_orig = ep.orig(producer + ".weight")
            w_edit = w_orig.copy()
            ids, vals = delta[producer + ".weight"]
            w_edit.ravel()[ids] = vals
            # Infer applied output row order/sign by matching rows against w_orig.
            n = w_orig.shape[0]
            flat_o = w_orig.reshape(n, -1).astype(np.float64)
            flat_e = w_edit.reshape(n, -1).astype(np.float64)
            # Re-check via normalized inner product (exact even under BF16).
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
            # Verify reduction on EVERY pack (split-half consistency when 2 packs exist).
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
    # Prefer earliest-depth severe layer first to unmask downstream coupled bugs!
    cands.sort(key=lambda r: (r.depth_order, -r.relative_drop))
    return cands


def _run_loo_pruning(
    ep: Episode,
    components: list[DiscreteRepair],
    joint_edits: dict[str, tuple[np.ndarray, np.ndarray]],
    joint_value: tuple,
    eval_cache: dict[str, tuple],
    ranked: list[tuple],
) -> tuple[list[DiscreteRepair], dict[str, tuple[np.ndarray, np.ndarray]], tuple]:
    """Astra Fig. 9 leave-one-component-out control: drop any component whose removal does not hurt screen."""
    kept = list(components)
    cur_edits = dict(joint_edits)
    cur_val = joint_value
    joint_gain = float(joint_value[0])
    if len(kept) < 2 or joint_gain <= 0.0:
        return kept, cur_edits, cur_val

    # Test removing each component one at a time (bounded to <= MAX_STAGED_COMPONENTS calls).
    pruned: list[DiscreteRepair] = []
    for idx, comp in enumerate(list(kept)):
        if ep.cap - ep.passes < MIN_BUDGET_FOR_LOO_STEP:
            break
        remaining = [c for j, c in enumerate(kept) if j != idx]
        sub_edits = _merge_disjoint([c.edits for c in remaining], ep.limit)
        if sub_edits is None:
            continue
        dig = edits_digest(sub_edits)
        if dig in eval_cache:
            sub_val = eval_cache[dig]
        else:
            sub_val = ep.assess(f"loo_drop_{comp.label}", sub_edits)
            if sub_val is None:
                continue
            eval_cache[dig] = sub_val
            ranked.append((sub_val, f"loo_drop_{comp.label}", sub_edits))
        # Component is verified necessary iff dropping it strictly degrades screen gain.
        if float(sub_val[0]) >= float(cur_val[0]) - 1e-6:
            pruned.append(comp)
            ep.log(
                "candidate_a_loo_pruned",
                dropped=comp.label,
                joint_gain=float(cur_val[0]),
                without_gain=float(sub_val[0]),
            )
            kept = remaining
            cur_edits = sub_edits
            cur_val = sub_val
            if len(kept) < 2:
                break
        else:
            ep.log(
                "candidate_a_loo_kept",
                component=comp.label,
                joint_gain=float(cur_val[0]),
                without_gain=float(sub_val[0]),
            )
    return kept, cur_edits, cur_val


def _safe_log_float(val: float | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    return round(f, 6) if math.isfinite(f) else None


def _log_bn_second_boundary_corroboration(
    ep: Episode,
    bn_pairs: list[tuple[str, str]],
    bn_orig_packs: list[dict[str, np.ndarray]],
) -> None:
    """Read-only telemetry (0 extra passes): log whether the following BN boundary corroborates the first."""
    if not bn_pairs or not bn_orig_packs:
        return
    bn_layers = _bn_layers_from_packs(ep, bn_pairs, bn_orig_packs)
    if not bn_layers:
        return
    severe = [row for row in bn_layers if row[1] >= BN_MIN_SEVERITY]
    first = severe[0] if severe else bn_layers[0]
    following = [row for row in bn_layers if row[0] > first[0]]
    second = following[0] if following else None
    downstream_severe = [row for row in following if row[1] >= BN_DOWNSTREAM_SEVERITY]
    first_is_severe = bool(first[1] >= BN_MIN_SEVERITY)
    next_corroborates = bool(
        first_is_severe and second is not None and second[1] >= BN_DOWNSTREAM_SEVERITY
    )
    ep.log(
        "second_boundary_corroboration",
        family="bn",
        has_first_anomaly=first_is_severe,
        first_boundary=first[2],
        first_order=int(first[0]),
        first_severity=_safe_log_float(first[1]),
        second_boundary=second[2] if second is not None else None,
        second_order=int(second[0]) if second is not None else None,
        second_severity=_safe_log_float(second[1]) if second is not None else None,
        corroborated=next_corroborates,
        any_downstream_corroborated=bool(first_is_severe and downstream_severe),
        downstream_severe_count=len(downstream_severe),
    )


def _pair_split_alignment_metrics(
    ep: Episode,
    raw_data: dict[str, np.ndarray],
    fam: str,
    pair: tuple,
) -> tuple[float | None, float | None]:
    """Read-only split-half alignment diagnostics (diag_median, offdiag_excess) from existing raw_orig."""
    if not raw_data:
        return None, None
    if fam in ("qk_pairs", "gu_pairs"):
        mod_a, mod_b, _ = pair
        meta_a = _module_weight_axis(ep, mod_a)
        if meta_a is None:
            return None, None
        corrs = _activation_split_corrs(
            raw_data,
            mod_a + ":out",
            mod_b + ":out",
            meta_a[2],
            ep.kinds.get(mod_a, ""),
            ep.kinds.get(mod_b, ""),
        )
    elif fam == "resid_pairs":
        blk, out_m, _ = pair
        meta_o = _module_weight_axis(ep, out_m)
        if meta_o is None:
            return None, None
        corrs = _activation_split_corrs(
            raw_data,
            blk + ":in",
            out_m + ":out",
            meta_o[2],
            ep.kinds.get(out_m, ""),
            ep.kinds.get(out_m, ""),
        )
    else:
        return None, None
    if corrs is None:
        return None, None
    c0, c1 = corrs
    d0, d1 = np.diag(c0), np.diag(c1)
    diag_med = min(float(np.median(d0)), float(np.median(d1)))
    abs_avg = 0.5 * (np.abs(c0) + np.abs(c1))
    off = abs_avg.copy()
    np.fill_diagonal(off, 0.0)
    max_off_med = float(np.median(np.max(off, axis=1)))
    off_excess = max_off_med - float(np.median(np.diag(abs_avg)))
    return diag_med, off_excess


def _log_non_bn_second_boundary_corroboration(
    ep: Episode,
    pairs_info: dict[str, list[tuple]],
    raw_orig: dict[str, np.ndarray],
    bank: list[DiscreteRepair],
) -> None:
    """Read-only telemetry (0 extra passes): log whether the following block corroborates the first on fit reads."""
    ordered: list[tuple[int, str, tuple, str]] = []
    for fam in ("qk_pairs", "gu_pairs", "resid_pairs"):
        for pair in pairs_info.get(fam, []):
            ordered.append((int(pair[2]), fam, pair, f"{fam}:{pair[0]}|{pair[1]}"))
    if not ordered:
        return
    ordered.sort(key=lambda row: (row[0], row[3]))

    bank_sorted = sorted(bank, key=lambda r: (r.depth_order, -r.invariant_gain))
    first_cand = bank_sorted[0] if bank_sorted else None
    if first_cand is not None:
        first_depth = int(first_cand.depth_order)
        first_name = first_cand.module_name
        first_fam = first_cand.family
        has_first_cand = True
    else:
        first_depth = ordered[0][0]
        first_name = ordered[0][2][1]
        first_fam = ordered[0][1]
        has_first_cand = False

    following_all = [row for row in ordered if row[0] > first_depth]
    same_fam_key = {
        "qk_sym": "qk_pairs",
        "gate_up_sym": "gu_pairs",
        "resid_out_sym": "resid_pairs",
    }.get(first_fam, first_fam)
    following_same = [row for row in following_all if row[1] == same_fam_key]
    second_row = following_same[0] if following_same else (following_all[0] if following_all else None)

    bank_following = [
        c
        for c in bank_sorted
        if c.depth_order > first_depth
        and (first_cand is None or c.pair_key != first_cand.pair_key)
    ]
    bank_corroborated = bool(has_first_cand and bank_following)

    follow_diag = None
    follow_excess = None
    if second_row is not None and raw_orig:
        follow_diag, follow_excess = _pair_split_alignment_metrics(
            ep, raw_orig, second_row[1], second_row[2]
        )

    signal_corroborated = bool(
        has_first_cand
        and (
            bank_corroborated
            or (follow_excess is not None and follow_excess >= CYCLE_MIN_MARGIN)
        )
    )
    ep.log(
        "second_boundary_corroboration",
        family="non_bn",
        has_first_anomaly=has_first_cand,
        first_boundary=first_name,
        first_depth=first_depth,
        second_boundary=second_row[2][1] if second_row is not None else None,
        second_depth=second_row[0] if second_row is not None else None,
        bank_corroborated=bank_corroborated,
        following_diag_median=_safe_log_float(follow_diag),
        following_offdiag_excess=_safe_log_float(follow_excess),
        corroborated=signal_corroborated,
        following_bank_count=len(bank_following),
    )


def run_staged_symmetry_phase(
    ep: Episode,
    pairs_info: dict[str, list[tuple]],
    bn_orig_packs: list[dict[str, np.ndarray]],
    bn_fit_ids: np.ndarray | None,
    layout: object | None,
    eval_cache: dict[str, tuple],
    ranked: list[tuple],
    enable_provisional_staging: bool = ENABLE_PROVISIONAL_STAGING,
    enable_activation_weighted_ranking: bool = ENABLE_ACTIVATION_WEIGHTED_RANKING,
) -> dict[str, object]:
    """Execute Candidate A (T1 + T2) inside the episode budget and return coverage diagnostics."""
    coverage = {
        "bn_pairs": len(pairs_info["bn_pairs"]),
        "qk_pairs": len(pairs_info["qk_pairs"]),
        "gu_pairs": len(pairs_info["gu_pairs"]),
        "resid_pairs": len(pairs_info["resid_pairs"]),
        "provisional_staging": bool(enable_provisional_staging),
        "activation_weighted_ranking": bool(enable_activation_weighted_ranking),
        "staged_triggered": False,
        "re_read_calls": 0,
        "joint_evaluated": False,
        "loo_calls": 0,
    }

    min_budget = MIN_BUDGET_FOR_LAYOUT_STAGING if layout is not None else MIN_BUDGET_FOR_CANDIDATE_A
    if ep.cap - ep.passes < min_budget:
        ep.log("candidate_a_skip", reason="tight_budget", remaining=ep.cap - ep.passes, **coverage)
        return coverage

    def _assess_cached(label: str, edits: dict[str, tuple[np.ndarray, np.ndarray]]):
        dig = edits_digest(edits)
        if dig in eval_cache:
            return eval_cache[dig]
        val = ep.assess(label, edits)
        if val is not None:
            eval_cache[dig] = val
            ranked.append((val, label, edits))
        return val

    # ------------------------------------------------------------------
    # Path A: Conv2d -> BatchNorm Coupled Staging (CNN cascade unmasking)
    # ------------------------------------------------------------------
    _log_bn_second_boundary_corroboration(ep, pairs_info["bn_pairs"], bn_orig_packs)
    if (
        enable_provisional_staging
        and pairs_info["bn_pairs"]
        and bn_orig_packs
        and bn_fit_ids is not None
        and len(pairs_info["bn_pairs"]) >= 2
    ):
        bn_layers = _bn_layers_from_packs(ep, pairs_info["bn_pairs"], bn_orig_packs)
        severe_layers = [row for row in bn_layers if row[1] >= BN_DOWNSTREAM_SEVERITY]
        bn_cands = _best_bn_discrete_for_layers(ep, bn_layers, set(), BN_MIN_SEVERITY)
        if (
            bn_cands
            and len(severe_layers) >= 2
            and ep.cap - ep.passes >= MIN_BUDGET_FOR_STAGING_REREAD + (6 if layout else 0)
        ):
            first = bn_cands[0]
            ep.install({})
            v1 = _assess_cached(first.label, first.edits)
            # Trigger provisional staging if Fix 1 had flat/modest gain OR downstream layers remain severely mismatched.
            has_downstream = any(
                row[0] > first.depth_order and row[1] >= BN_DOWNSTREAM_SEVERITY
                for row in bn_layers
            )
            if has_downstream and (v1 is None or float(v1[0]) < 0.15):
                coverage["staged_triggered"] = True
                ep.install(first.edits)
                bn_modules = sorted({n for pair in pairs_info["bn_pairs"] for n in pair})
                try:
                    # Charged edited-state re-read on the EXACT SAME fit IDs (1 call, channel_stats).
                    re_pack = ep.read(bn_fit_ids, bn_modules, True, True, False)
                    coverage["re_read_calls"] += 1
                    ep.log("candidate_a_bn_reread", staged=first.label, n_ids=len(bn_fit_ids))
                    # Evaluate downstream layers on the newly unmasked edited-state activations.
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
                                jval = _assess_cached(
                                    "staged_bn_joint_" + "+".join(c.module_name for c in components),
                                    joint_edits,
                                )
                                coverage["joint_evaluated"] = True
                                if jval is not None and float(jval[0]) > 0.0:
                                    before_p = ep.passes
                                    _run_loo_pruning(ep, components, joint_edits, jval, eval_cache, ranked)
                                    coverage["loo_calls"] += ep.passes - before_p
                except BudgetStop:
                    ep.install({})
                    raise
                finally:
                    ep.install({})

    # ------------------------------------------------------------------
    # Path B: Non-BN Discrete Symmetry Bank (Q/K, Gate/Up, Residual-Out)
    # ------------------------------------------------------------------
    has_non_bn = bool(pairs_info["qk_pairs"] or pairs_info["gu_pairs"] or pairs_info["resid_pairs"])
    if not has_non_bn:
        ep.log("candidate_a_coverage", **coverage)
        return coverage

    # Upfront conservative byte planning strictly BEFORE calling `read` (0 passes; zero probing).
    raw_plan = plan_bounded_raw_read(ep, pairs_info, ep.fit)
    ep.log(
        "candidate_a_raw_plan",
        can_read=raw_plan.can_read,
        reason=raw_plan.reason,
        n_raw=len(raw_plan.raw_ids),
        n_modules=len(raw_plan.raw_modules),
        need_inputs=raw_plan.need_inputs,
        l_ext=raw_plan.l_ext,
        base_reps=raw_plan.base_reps,
        estimated_bytes=raw_plan.estimated_bytes,
        budget_bytes=raw_plan.budget_bytes,
        selected_qk=len(raw_plan.selected_qk),
        selected_gu=len(raw_plan.selected_gu),
        selected_resid=len(raw_plan.selected_resid),
    )

    raw_orig: dict[str, np.ndarray] = {}
    if enable_activation_weighted_ranking and raw_plan.can_read and ep.cap - ep.passes >= 6:
        ep.install({})
        raw_orig = _bounded_raw_read(ep, raw_plan, "original", reserve=2)

    bank = build_non_bn_discrete_bank(
        ep,
        pairs_info,
        raw_orig,
        enable_activation_weighted_ranking=enable_activation_weighted_ranking,
    )
    ep.log("candidate_a_bank", count=len(bank), top=[c.label for c in bank[:4]], **coverage)
    _log_non_bn_second_boundary_corroboration(ep, pairs_info, raw_orig, bank)
    if not bank:
        return coverage

    # Screen top discrete candidates from the finite bank (up to 3 single edits).
    assessed_bank: list[tuple[DiscreteRepair, tuple | None]] = []
    for cand in bank[:3]:
        if ep.cap - ep.passes < 4:
            break
        val = _assess_cached(cand.label, cand.edits)
        assessed_bank.append((cand, val))

    if not enable_provisional_staging or ep.cap - ep.passes < MIN_BUDGET_FOR_STAGING_REREAD:
        return coverage

    # Choose the strongest earliest-depth high-confidence discrete repair for provisional staging.
    stage_pool = [
        c
        for c in bank
        if c.split_consistent and (c.relative_drop >= 0.30 or c.invariant_gain >= 0.18)
    ]
    if not stage_pool:
        return coverage
    stage_pool.sort(key=lambda r: (r.depth_order, -r.invariant_gain))
    first = stage_pool[0]
    # Also retain an alternate dual orientation at the same depth (e.g., gate vs. up) if present.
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

    # Provisionally commit Fix 1 (even if its single-edit screen gain was flat <= 0!) and re-read
    # on the EXACT SAME frozen `raw_plan` (identical fit IDs, module set, and module_inputs).
    coverage["staged_triggered"] = True
    ep.install(first.edits)
    try:
        raw_edited: dict[str, np.ndarray] = {}
        if enable_activation_weighted_ranking and raw_plan.can_read and raw_orig:
            raw_edited = _bounded_raw_read(ep, raw_plan, "edited", reserve=2)
            if raw_edited:
                coverage["re_read_calls"] += 1
                ep.log(
                    "candidate_a_non_bn_reread",
                    staged=first.label,
                    n_ids=len(raw_plan.raw_ids),
                    n_modules=len(raw_plan.raw_modules),
                )

        # Unmask Bug #2 on edited-state activations (excluding tensors already edited in Fix 1).
        unmasked_bank = build_non_bn_discrete_bank(
            ep,
            pairs_info,
            raw_edited if raw_edited else raw_orig,
            enable_activation_weighted_ranking=enable_activation_weighted_ranking,
            exclude_tensors=set(first.edits.keys()),
        )
        # Also include disjoint candidates from initial bank as fallback if second bug was parallel, not chained.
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

        if len(components) >= 2:
            joint_edits = _merge_disjoint([c.edits for c in components], ep.limit)
            if joint_edits is not None:
                ep.install({})
                jlabel = "staged_sym_joint_" + "+".join(c.module_name for c in components)
                jval = _assess_cached(jlabel, joint_edits)
                coverage["joint_evaluated"] = True
                # If dual orientation exists at depth 0 and first joint was non-positive, check alternate orientation.
                if (
                    alt_first is not None
                    and (jval is None or float(jval[0]) <= 0.0)
                    and ep.cap - ep.passes >= MIN_BUDGET_FOR_LOO_STEP + 1
                ):
                    alt_comps = [alt_first, *components[1:]]
                    alt_joint = _merge_disjoint([c.edits for c in alt_comps], ep.limit)
                    if alt_joint is not None:
                        aval = _assess_cached(
                            "staged_sym_alt_joint_" + "+".join(c.module_name for c in alt_comps),
                            alt_joint,
                        )
                        if aval is not None and (jval is None or float(aval[0]) > float(jval[0])):
                            components, joint_edits, jval = alt_comps, alt_joint, aval
                if jval is not None and float(jval[0]) > 0.0:
                    before_p = ep.passes
                    _run_loo_pruning(ep, components, joint_edits, jval, eval_cache, ranked)
                    coverage["loo_calls"] += ep.passes - before_p
    except BudgetStop:
        ep.install({})
        raise
    finally:
        ep.install({})

    ep.log("candidate_a_done", **coverage)
    return coverage


def run_round_00075(
    api,
    seed: int = 1,
    max_passes: int = MAX_PASSES_CEILING,
    enable_provisional_staging: bool = ENABLE_PROVISIONAL_STAGING,
    enable_activation_weighted_ranking: bool = ENABLE_ACTIVATION_WEIGHTED_RANKING,
) -> dict:
    """Run Round 00075 (Preregistered Greedy Control) preserving frozen moment-zo baseline and <= 49-call contract."""
    ep = Episode(api, seed, min(MAX_PASSES_CEILING, int(max_passes)))
    ep.margin_search = True
    ep.log(
        "round_00075_config",
        enable_provisional_staging=bool(enable_provisional_staging),
        enable_activation_weighted_ranking=bool(enable_activation_weighted_ranking),
        cap=ep.cap,
        limit=ep.limit,
    )
    layout = None
    if ep.objective == "classification":
        try:
            layout = head_layout(ep.info)
        except ValueError:
            pass

    eval_cache: dict[str, tuple] = {}
    ranked: list[tuple] = []

    try:
        if min(len(ep.fit), len(ep.screen), len(ep.check)) < 2:
            raise BudgetStop

        # Capture BN original packs once on exact deterministic fit IDs so both moment_repair
        # and Candidate A BN staging share identical fit IDs without extra baseline reads.
        pairs_info = _discover_structural_pairs(ep)
        bn_orig_packs: list[dict[str, np.ndarray]] = []
        bn_fit_ids: np.ndarray | None = None

        priors = adaptive_moments(ep) + parent_symmetries(ep) + structural_priors(ep)
        if pairs_info["bn_pairs"]:
            bn_halves = np.array_split(spread(ep.fit, 24), 2)
            bn_fit_ids = np.concatenate(bn_halves)
            bn_mods = sorted({n for pair in pairs_info["bn_pairs"] for n in pair})
            bn_orig_packs = [ep.read(ids, bn_mods, True, True, False) for ids in bn_halves]
            # Reproduce moment_repair.moments(ep) proposals from the exact same packs (0 extra reads!).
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

        # Parent initial interface repair (exact baseline preservation).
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

        # Candidate A (T1 + T2): Discrete symmetry bank + provisional staging + LOO control.
        run_staged_symmetry_phase(
            ep,
            pairs_info=pairs_info,
            bn_orig_packs=bn_orig_packs,
            bn_fit_ids=bn_fit_ids,
            layout=layout,
            eval_cache=eval_cache,
            ranked=ranked,
            enable_provisional_staging=enable_provisional_staging,
            enable_activation_weighted_ranking=enable_activation_weighted_ranking,
        )

        # Parent remaining internal candidates, combination, and post-internal refits.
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
                continue
            value = ep.assess(name, edits)
            if value is not None:
                eval_cache[dig] = value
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
    usage = api.usage()
    outcome = dict(
        accepted=accepted,
        forwards=usage["forward_passes_used"],
        edited_params=usage["edited_params"],
    )
    ep.log("finish", **outcome)
    return outcome
