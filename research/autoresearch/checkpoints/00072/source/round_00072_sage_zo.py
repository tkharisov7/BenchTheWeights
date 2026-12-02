"""Round 00072 challenger: Elastic-Budget Cross-Layer Localization + SAGE Noise-Aware Shrinkage ZO.

Primary research source:
  Lele Zheng, Weifeng Kong, Xinyi Zhang, Ke Cheng, Tao Zhang, and Yulong Shen,
  "Noise-Aware Shrinkage for Differentially Private Zeroth-Order Fine-Tuning of Large
  Language Models" (SAGE), arXiv:2608.03277v1 (Aug 2026), Eqs. 6-15 & 16-19.
  URL: https://arxiv.org/abs/2608.03277

Precision-invariance control reference:
  Avinash Goutham Aluguvelly, arXiv:2611.23615 (BF16 rounding invariance).

Single falsifiable change on top of frozen parent `baselines/zo/moment-zo.pyz`:
  Preserves all 18 parent modules, the entire parent interface/moment/margin/structural/refit
  pipeline, and the unmodified single locked > 2 * SE confirmation on untouched `ep.check`
  verbatim. On leftover pre-confirmation calls, runs one residual-budget refinement stage:
    1. Elastic-Budget Cross-Layer Localization (0-call BF16-invariant static scan + 2-call
       replicated `fit` `channel_stats` when >= 8 calls remain), supporting weight-norm
       `original0` tensors, outlier-channel block splitting, and Core/Tail elastic
       decomposition for budget-heavy parent leaders (> 55% of `ep.limit`).
    2. Scalar-Only SAGE Noise-Aware Shrinkage Subspace ZO (Eqs. 6-19 of arXiv:2608.03277v1),
       driven strictly by scalar paired `evaluate(model="both")` gains & SEs on `ep.screen`
       (SHA-256 edit cache), attenuating noise-dominated updates via noise-floor-corrected
       signal energy `q_hat_t = max(r_t^2 - tau_t^2, rho)`, EMA tracking `v_t`, reliability
       `phi_t = v_t / (v_t + lam * tau_t^2)`, warmup multiplier `m_t`, per-direction shrinkage
       `psi_{t,k}`, curvature-bounded steps, tie-expanding radius, and early clean abstention.
    3. Multiplicity-adjusted `ep.screen` guard + 1-2 call disjoint `ep.fit` cross-validation
       gate protecting intact controls and strong parent leaders before locked `ep.check`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re

import numpy as np


# Hard episode & safety bounds (single frozen policy across all tasks).
MAX_PASSES_HARD = 49
SAFE_CLIP_BOUND = 9984.0  # Safe below 1e4 even after BF16 rounding.
TIME_RESERVE_STAGE_SEC = 25.0
TIME_RESERVE_CALL_SEC = 14.0

# Static BF16-invariant structural scan limits (fast CPU runtime).
MAX_STATIC_TENSOR_NUMEL = 4_000_000
MAX_STATIC_TOTAL_NUMEL = 24_000_000
MAX_STATIC_MODULES = 200

# Localization & elastic-leader constants.
MAX_DIM = 6
MAX_SPLIT_MODULES = 2
OUTLIER_LOG_DEV_MIN = 0.60
HINT_LOG_DEV_MIN = 0.55
ERASE_FRAC_MIN = 0.04
ERASE_FRAC_MAX = 0.85
ERASE_Z_MIN = 3.0
ELASTIC_HEAVY_FRAC = 0.55
ELASTIC_TAIL_MAX_FRAC = 0.30
SMALL_PARENT_TENSOR_CUTOFF = 4096

# Coordinate box bounds.
# Internal multiplier alpha = 1 + x in [-1.5, 5.0] covers sign-flip (-1), excision (0), gain (4).
BOX_MIN = -2.5
BOX_MAX = 4.0
PARENT_CORE_MIN = -0.95
PARENT_CORE_MAX = 1.50
PARENT_TAIL_MIN = -1.00
PARENT_TAIL_MAX = 1.50

# SAGE Noise-Aware Shrinkage ZO constants (Zheng et al., arXiv:2608.03277v1, Eqs. 6-19).
SAGE_BETA = 0.40          # Eq. 10 EMA smoothing coefficient.
SAGE_LAMBDA = 2.00        # Eq. 12 noise-floor reliability weight.
SAGE_RHO = 1e-12          # Eq. 9 positive energy floor.
SAGE_M_MIN = 0.20         # Eq. 14 relative shrinkage lower bound.
SAGE_PHI_REF_FLOOR = 0.25 # Warmup reference floor preventing noise amplification.
SAGE_MU_INIT = 0.65       # Initial probe smoothing radius.
SAGE_MU_MIN = 0.08
SAGE_MU_MAX = 2.00
SAGE_EXPAND_GAIN = 1.25
SAGE_EXPAND_TIE = 1.65
SAGE_CONTRACT = 0.55
SAGE_LANDMARK_PSI_MIN = 0.35
SAGE_CLEAN_MOD_SCORE_MAX = 1.50
SAGE_CLEAN_PHI_STOP = 0.15

# Multiplicity-adjusted screen guard + disjoint `ep.fit` cross-validation constants.
EMPTY_SCREEN_Z_MIN = 2.25
EMPTY_FIT_Z_MIN = 2.25
COMPOSED_SCREEN_Z_MIN = 1.85
COMPOSED_FIT_Z_MIN = 2.00
COMPOSED_REL_GAIN_MIN = 0.015
COMPOSED_SE_GAIN_MULT = 0.25
COMPOSED_SNR_KEEP_FRAC = 0.85
COMPOSED_SNR_FLOOR = 2.50


@dataclass(frozen=True)
class ModuleTarget:
    """Parameterized module mapped to its editable weight (and optional norm bias)."""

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
    bias_name: str | None = None


@dataclass(frozen=True)
class ScoredModule:
    """Reference-free cross-layer calibrated anomaly summary for one module."""

    target: ModuleTarget
    mod_score: float
    z_gain: float
    z_disp: float
    z_dc: float
    z_wrms: float
    z_zero_col: float
    gain_excess: float
    signed_ch_dev: np.ndarray
    channel_priority: np.ndarray
    used_activation: bool


@dataclass(frozen=True)
class IndexBlock:
    """Strictly disjoint set of flat parameter indices (1 tensor, or norm weight+bias)."""

    parts: tuple[tuple[str, np.ndarray], ...]
    label: str
    hint: float = 0.0
    priority: float = 0.0
    is_compact_gate: bool = False

    @property
    def numel(self) -> int:
        return sum(int(len(ids)) for _, ids in self.parts)

    @property
    def tensor_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.parts)


@dataclass(frozen=True)
class ElasticLeaderPlan:
    """Core/tail decomposition of a non-empty parent `ep.leader`."""

    mode: str  # "standalone" | "compact" | "elastic"
    parent_edits: dict[str, tuple[np.ndarray, np.ndarray]]
    core_indices: dict[str, np.ndarray]
    core_deltas: dict[str, np.ndarray]
    tail_tensors: tuple[str, ...]
    tail_indices: np.ndarray
    tail_deltas: np.ndarray
    tail_tensor_ids: np.ndarray
    core_size: int
    tail_size: int
    orig_arrays: dict[str, np.ndarray]


# ---------------------------------------------------------------------------
# Numeric, Hashing & Logging Utilities
# ---------------------------------------------------------------------------


def edits_size(edits: dict) -> int:
    return sum(int(len(item[0])) for item in edits.values())


def edits_digest(edits: dict) -> str:
    h = hashlib.sha256()
    for name in sorted(edits):
        ids, vals = edits[name]
        h.update(name.encode("utf-8"))
        h.update(b"\x00")
        h.update(np.ascontiguousarray(ids, dtype=np.int32).tobytes())
        h.update(b"\x01")
        h.update(np.ascontiguousarray(vals, dtype=np.float32).tobytes())
        h.update(b"\x02")
    return h.hexdigest()


def _sanitize_json(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    return value


def _safe_log(ep, event: str, **details) -> None:
    ep.log(event, **_sanitize_json(details))


def _time_remaining(ep) -> float:
    return float(ep.api.usage().get("time_remaining_sec", 1500.0))


def _role_key(name: str) -> str:
    return re.sub(r"(?<=\.)\d+(?=\.|$)", "#", name)


def _spread(indices: np.ndarray, count: int) -> np.ndarray:
    arr = np.asarray(indices)
    if len(arr) <= count:
        return arr
    return arr[np.linspace(0, len(arr) - 1, count, dtype=int)]


def _mad_zscores(
    values: dict[int, float],
    groups: dict[int, tuple[str, str]],
    *,
    two_sided: bool,
    floor: float,
) -> dict[int, float]:
    """Hierarchical peer-role Median/MAD robust z-scores."""
    if not values:
        return {}
    by_role: dict[str, list[int]] = {}
    by_kind: dict[str, list[int]] = {}
    all_ids = list(values.keys())
    for idx in all_ids:
        rk, kind = groups[idx]
        by_role.setdefault(rk, []).append(idx)
        by_kind.setdefault(kind, []).append(idx)

    out: dict[int, float] = {}
    for idx, val in values.items():
        rk, kind = groups[idx]
        peers = by_role[rk]
        if len(peers) < 3:
            peers = by_kind[kind]
        if len(peers) < 3:
            peers = all_ids
        arr = np.array([values[j] for j in peers], dtype=np.float64)
        med = float(np.median(arr))
        mad = 1.4826 * float(np.median(np.abs(arr - med)))
        scale = max(mad, floor)
        diff = abs(val - med) if two_sided else max(0.0, val - med)
        out[idx] = float(min(diff / scale, 12.0))
    return out


# ---------------------------------------------------------------------------
# Stage 1: Elastic-Budget Cross-Layer Calibrated Localization (BF16-Invariant)
# ---------------------------------------------------------------------------


def discover_module_targets(info: dict) -> list[ModuleTarget]:
    """Enumerate parameterized Conv, Linear, Conv1D, Norm/Scale, and weight-norm modules."""
    shapes = {t["name"]: tuple(int(s) for s in t["shape"]) for t in info["tensors"]}
    targets: list[ModuleTarget] = []
    seen_tensors: set[str] = set()
    order = 0
    for m in info["modules"]:
        name, mtype = m["name"], m["type"]
        if any(tok in mtype for tok in ("Conv1d", "Conv2d", "Conv3d", "ConvTranspose")):
            peer_group = "conv"
            out_axis = 1 if "Transpose" in mtype else 0
            in_axis = 0 if "Transpose" in mtype else 1
        elif mtype == "Conv1D":
            peer_group = "linear"
            out_axis, in_axis = 1, 0
        elif mtype == "Linear" or mtype.endswith("Linear"):
            peer_group = "linear"
            out_axis, in_axis = 0, 1
        elif "Norm" in mtype or "Scale" in mtype:
            peer_group = "norm"
            out_axis, in_axis = 0, None
        else:
            continue

        wname = name + ".weight"
        is_wn = False
        if wname not in shapes:
            wn_g = name + ".parametrizations.weight.original0"
            wn_v = name + ".parametrizations.weight.original1"
            if wn_g in shapes and wn_v in shapes and shapes[wn_g][0] >= 2:
                wname = wn_g
                out_axis, in_axis = 0, None
                is_wn = True
            else:
                continue

        if wname in seen_tensors:
            continue
        shape = shapes[wname]
        if not shape or out_axis >= len(shape) or shape[out_axis] < 2:
            continue
        if in_axis is not None and (in_axis >= len(shape) or shape[in_axis] < 2):
            in_axis = None

        bname = None
        if peer_group == "norm":
            cand_b = name + ".bias"
            if cand_b in shapes and shapes[cand_b] == shape:
                bname = cand_b

        seen_tensors.add(wname)
        targets.append(
            ModuleTarget(
                module_name=name,
                module_type=mtype,
                peer_group=peer_group,
                role_key=_role_key(name),
                tensor_name=wname,
                shape=shape,
                out_axis=out_axis,
                in_axis=in_axis,
                is_weight_norm=is_wn,
                order=order,
                bias_name=bname,
            )
        )
        order += 1

    if len(targets) > MAX_STATIC_MODULES:
        idx = np.unique(np.linspace(0, len(targets) - 1, MAX_STATIC_MODULES, dtype=int))
        targets = [targets[int(i)] for i in idx]
    return targets


def _replicated_channel_stats(
    packs: list[dict],
    key_prefix: str,
    expected_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Extract strictly shape-validated replicated (mean, var, rms) across two fit halves."""
    if len(packs) < 2:
        return None
    means, vars_ = [], []
    for pack in packs:
        mk, vk = key_prefix + ":mean", key_prefix + ":var"
        if mk not in pack or vk not in pack:
            return None
        m = np.asarray(pack[mk], dtype=np.float64).ravel()
        v = np.asarray(pack[vk], dtype=np.float64).ravel()
        if len(m) != expected_len or len(v) != expected_len:
            return None
        if not (np.isfinite(m).all() and np.isfinite(v).all()):
            return None
        means.append(m)
        vars_.append(np.maximum(v, 0.0))
    m_avg = 0.5 * (means[0] + means[1])
    v_avg = 0.5 * (vars_[0] + vars_[1])
    rms_a = np.sqrt(means[0] ** 2 + vars_[0] + 1e-8)
    rms_b = np.sqrt(means[1] ** 2 + vars_[1] + 1e-8)
    # Replicated geometric mean suppresses single-sample outlier noise.
    rms = np.sqrt(rms_a * rms_b)
    return m_avg, v_avg, rms


def score_cross_layer_anomalies(
    targets: list[ModuleTarget],
    orig_loader,
    packs: list[dict] | None = None,
) -> list[ScoredModule]:
    """Compute BF16-rounding-invariant cross-layer anomaly scores across all eligible modules."""
    if not targets:
        return []

    groups: dict[int, tuple[str, str]] = {}
    w_log_rms_map: dict[int, float] = {}
    w_ch_disp_map: dict[int, float] = {}
    zero_col_map: dict[int, float] = {}
    log_gain_map: dict[int, float] = {}
    act_disp_innov_map: dict[int, float] = {}
    act_dc_innov_map: dict[int, float] = {}
    act_signed_dc_map: dict[int, float] = {}

    signed_dev_store: dict[int, np.ndarray] = {}
    chan_prio_store: dict[int, np.ndarray] = {}
    used_act_store: dict[int, bool] = {}

    total_scanned = 0
    ema_disp = 0.10
    ema_dc = 0.15

    for idx, t in enumerate(targets):
        groups[idx] = (t.role_key, t.peer_group)
        out_ch = int(t.shape[t.out_axis])
        numel = int(np.prod(t.shape))

        # Static BF16-invariant weight statistics.
        w_ch_dev = np.zeros(out_ch, dtype=np.float64)
        if numel <= MAX_STATIC_TENSOR_NUMEL and total_scanned + numel <= MAX_STATIC_TOTAL_NUMEL:
            w = np.asarray(orig_loader(t.tensor_name), dtype=np.float64)
            total_scanned += numel
            if np.isfinite(w).all():
                overall_rms = float(np.sqrt(np.mean(w * w) + 1e-12))
                w_log_rms_map[idx] = math.log(overall_rms + 1e-8)

                w_out = np.moveaxis(w, t.out_axis, 0).reshape(out_ch, -1)
                ch_rms = np.sqrt(np.mean(w_out * w_out, axis=1) + 1e-12)
                pos = ch_rms[ch_rms > 1e-9]
                med_ch = float(np.median(pos)) if len(pos) else overall_rms
                med_ch = max(med_ch, 1e-8)
                w_ch_dev = np.clip(np.log((ch_rms + 1e-8) / med_ch), -5.0, 5.0)
                w_ch_disp_map[idx] = float(np.quantile(np.abs(w_ch_dev), 0.90))

                if t.in_axis is not None and not t.is_weight_norm:
                    in_ch = int(t.shape[t.in_axis])
                    w_in = np.moveaxis(w, t.in_axis, 0).reshape(in_ch, -1)
                    col_rms = np.sqrt(np.mean(w_in * w_in, axis=1))
                    zero_frac = float(np.mean(col_rms <= 1e-12))
                    if ERASE_FRAC_MIN <= zero_frac <= ERASE_FRAC_MAX:
                        zero_col_map[idx] = zero_frac
                    else:
                        zero_col_map[idx] = 0.0

        # Replicated activation channel statistics (strictly shape-checked).
        act_ch_dev = None
        used_act = False
        if packs:
            out_stats = _replicated_channel_stats(packs, t.module_name + ":out", out_ch)
            if out_stats is not None:
                used_act = True
                m_out, v_out, rms_out = out_stats
                pos_r = rms_out[rms_out > 1e-8]
                med_out = float(np.median(pos_r)) if len(pos_r) else 1.0
                med_out = max(med_out, 1e-8)
                act_ch_dev = np.clip(np.log((rms_out + 1e-8) / med_out), -5.0, 5.0)
                disp_raw = float(np.quantile(np.abs(act_ch_dev), 0.90))
                # First-onset innovation emphasizes where distortion starts, not downstream echoes.
                act_disp_innov_map[idx] = disp_raw + max(0.0, disp_raw - ema_disp)
                ema_disp = 0.65 * ema_disp + 0.35 * disp_raw

                dc_raw = float(np.median(np.abs(m_out) / np.sqrt(v_out + 1e-6)))
                act_dc_innov_map[idx] = dc_raw + max(0.0, dc_raw - ema_dc)
                ema_dc = 0.65 * ema_dc + 0.35 * dc_raw
                act_signed_dc_map[idx] = float(np.mean(m_out / np.sqrt(v_out + 1e-6)))

                if t.in_axis is not None:
                    in_ch = int(t.shape[t.in_axis])
                    in_stats = _replicated_channel_stats(packs, t.module_name + ":in", in_ch)
                    if in_stats is not None:
                        _, _, rms_in = in_stats
                        med_in = max(float(np.median(rms_in)), 1e-8)
                        log_gain_map[idx] = float(np.clip(math.log(med_out / med_in), -6.0, 6.0))

        used_act_store[idx] = used_act
        if act_ch_dev is not None:
            combined_dev = 0.60 * act_ch_dev + 0.40 * w_ch_dev
        else:
            combined_dev = w_ch_dev
        signed_dev_store[idx] = combined_dev
        chan_prio_store[idx] = np.abs(combined_dev)

    z_wrms = _mad_zscores(w_log_rms_map, groups, two_sided=True, floor=0.12)
    z_wdisp = _mad_zscores(w_ch_disp_map, groups, two_sided=False, floor=0.10)
    z_zero = _mad_zscores(zero_col_map, groups, two_sided=False, floor=0.04)
    z_gain = _mad_zscores(log_gain_map, groups, two_sided=True, floor=0.18)
    z_disp = _mad_zscores(act_disp_innov_map, groups, two_sided=False, floor=0.12)
    z_dc = _mad_zscores(act_dc_innov_map, groups, two_sided=False, floor=0.15)
    z_sdc = _mad_zscores(act_signed_dc_map, groups, two_sided=True, floor=0.12)

    # Compute peer median log-gain for directional gain-excess hint.
    role_gains: dict[str, list[float]] = {}
    for idx, val in log_gain_map.items():
        role_gains.setdefault(targets[idx].role_key, []).append(val)
    role_med_gain = {k: float(np.median(v)) for k, v in role_gains.items()}

    scored: list[ScoredModule] = []
    n_tot = max(1, len(targets))
    for idx, t in enumerate(targets):
        zg = z_gain.get(idx, 0.0)
        zd = max(z_disp.get(idx, 0.0), z_wdisp.get(idx, 0.0))
        zdc = max(z_dc.get(idx, 0.0), z_sdc.get(idx, 0.0))
        zw = z_wrms.get(idx, 0.0)
        zz = z_zero.get(idx, 0.0)
        erase_bonus = 0.30 * zz if zz >= ERASE_Z_MIN and zero_col_map.get(idx, 0.0) >= ERASE_FRAC_MIN else 0.0

        mod_score = (
            0.35 * zg
            + 0.35 * zd
            + 0.20 * zdc
            + 0.25 * zw
            + erase_bonus
            + 0.08 * (1.0 - t.order / n_tot)
        )
        gain_excess = 0.0
        if idx in log_gain_map:
            gain_excess = log_gain_map[idx] - role_med_gain.get(t.role_key, 0.0)

        scored.append(
            ScoredModule(
                target=t,
                mod_score=float(mod_score),
                z_gain=float(zg),
                z_disp=float(zd),
                z_dc=float(zdc),
                z_wrms=float(zw),
                z_zero_col=float(zz),
                gain_excess=float(gain_excess),
                signed_ch_dev=signed_dev_store[idx],
                channel_priority=chan_prio_store[idx],
                used_activation=used_act_store[idx],
            )
        )

    scored.sort(key=lambda s: (-s.mod_score, s.target.order))
    return scored


def _channel_flat_indices(shape: tuple[int, ...], out_axis: int, channels: np.ndarray) -> np.ndarray:
    """Return sorted unique flat int32 indices for the selected channels along `out_axis`."""
    ch = np.unique(np.asarray(channels, dtype=np.int64))
    if len(ch) == 0:
        return np.empty(0, dtype=np.int32)
    stride_after = int(np.prod(shape[out_axis + 1 :])) if out_axis + 1 < len(shape) else 1
    stride_before = int(np.prod(shape[:out_axis])) if out_axis > 0 else 1
    dim_axis = int(shape[out_axis])
    inner = np.arange(stride_after, dtype=np.int64)
    if stride_before == 1:
        flat = (ch[:, None] * stride_after + inner[None, :]).ravel()
    else:
        outer = np.arange(stride_before, dtype=np.int64) * (dim_axis * stride_after)
        flat = (outer[:, None, None] + ch[None, :, None] * stride_after + inner[None, None, :]).ravel()
    return np.sort(flat.astype(np.int32))


def allocate_localized_blocks(
    scored: list[ScoredModule],
    total_budget: int,
    excluded_tensors: set[str],
    max_blocks: int,
    zero_trim_budget: int = 0,
) -> list[IndexBlock]:
    """Allocate up to `max_blocks` strictly disjoint localized blocks within `total_budget`."""
    if total_budget <= 0 or max_blocks <= 0 or not scored:
        return []

    blocks: list[IndexBlock] = []
    used_tensors: set[str] = set(excluded_tensors)
    remaining = int(total_budget)

    # If tight zero-trim budget exists (elastic mode), reserve at most 1 compact Norm/Scale gate
    # that fits without touching parent tail!
    if zero_trim_budget > 0 and max_blocks >= 2:
        for sm in scored:
            t = sm.target
            if t.peer_group != "norm" or t.tensor_name in used_tensors:
                continue
            w_numel = int(np.prod(t.shape))
            b_numel = int(np.prod(t.shape)) if t.bias_name and t.bias_name not in used_tensors else 0
            need = w_numel + b_numel
            if 0 < need <= min(zero_trim_budget, remaining):
                parts = [(t.tensor_name, np.arange(w_numel, dtype=np.int32))]
                used_tensors.add(t.tensor_name)
                if b_numel > 0 and t.bias_name is not None:
                    parts.append((t.bias_name, np.arange(b_numel, dtype=np.int32)))
                    used_tensors.add(t.bias_name)
                hint = -0.35 if sm.gain_excess > HINT_LOG_DEV_MIN else (0.50 if sm.gain_excess < -HINT_LOG_DEV_MIN else 0.0)
                blocks.append(
                    IndexBlock(
                        parts=tuple(parts),
                        label=f"norm_gate:{t.module_name}",
                        hint=hint,
                        priority=sm.mod_score + 0.15,
                        is_compact_gate=True,
                    )
                )
                remaining -= need
                break

    splits_done = 0
    for sm in scored:
        if len(blocks) >= max_blocks or remaining <= 0:
            break
        t = sm.target
        if t.tensor_name in used_tensors:
            continue
        out_ch = int(t.shape[t.out_axis])
        numel = int(np.prod(t.shape))
        per_ch = numel // out_ch
        if per_ch <= 0 or per_ch > remaining:
            continue

        # Weight-norm original0 or 1D Norm: cheap whole-layer or split-channel gate.
        max_ch_fit = min(out_ch, remaining // per_ch)
        if max_ch_fit < 1:
            continue

        abs_dev = np.abs(sm.signed_ch_dev)
        # Try outlier-channel vs complement splitting on top anomalous modules!
        outlier_mask = abs_dev > OUTLIER_LOG_DEV_MIN
        n_out = int(np.sum(outlier_mask))
        can_split = (
            splits_done < MAX_SPLIT_MODULES
            and len(blocks) + 2 <= max_blocks
            and out_ch >= 6
            and 2 <= n_out <= int(0.65 * out_ch)
        )
        if can_split:
            out_idx = np.flatnonzero(outlier_mask)
            comp_idx = np.flatnonzero(~outlier_mask)
            # Rank outlier channels by |dev|; rank complement channels by |dev|.
            out_idx = out_idx[np.argsort(-abs_dev[out_idx], kind="stable")]
            comp_idx = comp_idx[np.argsort(-abs_dev[comp_idx], kind="stable")]

            # Budget split: give outlier subset priority, complement gets up to remaining room.
            take_out = min(len(out_idx), max_ch_fit)
            sel_out = out_idx[:take_out]
            rem_ch = max_ch_fit - take_out
            take_comp = min(len(comp_idx), rem_ch)
            sel_comp = comp_idx[:take_comp]

            if len(sel_out) >= 1 and len(sel_comp) >= 1:
                flat_out = _channel_flat_indices(t.shape, t.out_axis, sel_out)
                flat_comp = _channel_flat_indices(t.shape, t.out_axis, sel_comp)
                mean_out_dev = float(np.mean(sm.signed_ch_dev[sel_out]))
                hint_out = -0.55 if mean_out_dev > HINT_LOG_DEV_MIN else (0.90 if mean_out_dev < -HINT_LOG_DEV_MIN else 0.0)
                blocks.append(
                    IndexBlock(
                        parts=((t.tensor_name, flat_out),),
                        label=f"outlier:{t.module_name}[{len(sel_out)}/{out_ch}]",
                        hint=hint_out,
                        priority=sm.mod_score + 0.25,
                    )
                )
                blocks.append(
                    IndexBlock(
                        parts=((t.tensor_name, flat_comp),),
                        label=f"comp:{t.module_name}[{len(sel_comp)}/{out_ch}]",
                        hint=0.0,
                        priority=sm.mod_score - 0.05,
                    )
                )
                used_tensors.add(t.tensor_name)
                remaining -= len(flat_out) + len(flat_comp)
                splits_done += 1
                continue

        # Whole-layer or top-channel slice.
        if max_ch_fit == out_ch:
            sel_ch = np.arange(out_ch, dtype=np.int64)
            tag = "full"
        else:
            sel_ch = np.argsort(-sm.channel_priority, kind="stable")[:max_ch_fit]
            tag = f"top{max_ch_fit}/{out_ch}"
        flat = _channel_flat_indices(t.shape, t.out_axis, sel_ch)
        if len(flat) == 0 or len(flat) > remaining:
            continue
        mean_dev = float(np.mean(sm.signed_ch_dev[sel_ch]))
        hint = 0.0
        if sm.gain_excess > HINT_LOG_DEV_MIN or mean_dev > HINT_LOG_DEV_MIN:
            hint = -0.45
        elif sm.gain_excess < -HINT_LOG_DEV_MIN or mean_dev < -HINT_LOG_DEV_MIN:
            hint = 0.75
        parts = [(t.tensor_name, flat)]
        used_tensors.add(t.tensor_name)
        remaining -= len(flat)
        if (
            t.peer_group == "norm"
            and max_ch_fit == out_ch
            and t.bias_name is not None
            and t.bias_name not in used_tensors
            and len(flat) <= remaining
        ):
            parts.append((t.bias_name, flat))
            used_tensors.add(t.bias_name)
            remaining -= len(flat)
        blocks.append(
            IndexBlock(
                parts=tuple(parts),
                label=f"{tag}:{t.module_name}",
                hint=hint,
                priority=sm.mod_score,
                is_compact_gate=(t.peer_group == "norm" or t.is_weight_norm),
            )
        )

    blocks.sort(key=lambda b: -b.priority)
    return blocks[:max_blocks]


# ---------------------------------------------------------------------------
# Stage 2: Elastic Parent-Leader Core/Tail Plan & Coordinate Adapter
# ---------------------------------------------------------------------------


def build_elastic_leader_plan(
    parent_edits: dict[str, tuple[np.ndarray, np.ndarray]],
    orig_loader,
    edit_limit: int,
) -> ElasticLeaderPlan:
    """Decompose budget-heavy parent leaders into protected Core + magnitude-ranked Elastic Tail."""
    if not parent_edits:
        return ElasticLeaderPlan(
            mode="standalone",
            parent_edits={},
            core_indices={},
            core_deltas={},
            tail_tensors=(),
            tail_indices=np.empty(0, dtype=np.int32),
            tail_deltas=np.empty(0, dtype=np.float32),
            tail_tensor_ids=np.empty(0, dtype=np.int32),
            core_size=0,
            tail_size=0,
            orig_arrays={},
        )

    parent_size = edits_size(parent_edits)
    orig_arrays = {name: np.asarray(orig_loader(name)) for name in parent_edits}

    if parent_size <= int(ELASTIC_HEAVY_FRAC * edit_limit):
        core_idx: dict[str, np.ndarray] = {}
        core_del: dict[str, np.ndarray] = {}
        for name, (ids, vals) in parent_edits.items():
            o_flat = orig_arrays[name].ravel()
            ids32 = np.asarray(ids, dtype=np.int32)
            core_idx[name] = ids32
            core_del[name] = (np.asarray(vals, dtype=np.float64) - o_flat[ids32].astype(np.float64)).astype(np.float32)
        return ElasticLeaderPlan(
            mode="compact",
            parent_edits=parent_edits,
            core_indices=core_idx,
            core_deltas=core_del,
            tail_tensors=(),
            tail_indices=np.empty(0, dtype=np.int32),
            tail_deltas=np.empty(0, dtype=np.float32),
            tail_tensor_ids=np.empty(0, dtype=np.int32),
            core_size=parent_size,
            tail_size=0,
            orig_arrays=orig_arrays,
        )

    # Elastic mode: protect all 1D/small tensors + top 70% relative-magnitude deltas of 2D+ tensors.
    large_names = [
        name
        for name, (ids, _) in parent_edits.items()
        if orig_arrays[name].ndim >= 2 and orig_arrays[name].size > SMALL_PARENT_TENSOR_CUTOFF and len(ids) >= 32
    ]
    if not large_names:
        # Fallback to compact if no large 2D+ tensor exists.
        core_idx, core_del = {}, {}
        for name, (ids, vals) in parent_edits.items():
            o_flat = orig_arrays[name].ravel()
            ids32 = np.asarray(ids, dtype=np.int32)
            core_idx[name] = ids32
            core_del[name] = (np.asarray(vals, dtype=np.float64) - o_flat[ids32].astype(np.float64)).astype(np.float32)
        return ElasticLeaderPlan(
            mode="compact",
            parent_edits=parent_edits,
            core_indices=core_idx,
            core_deltas=core_del,
            tail_tensors=(),
            tail_indices=np.empty(0, dtype=np.int32),
            tail_deltas=np.empty(0, dtype=np.float32),
            tail_tensor_ids=np.empty(0, dtype=np.int32),
            core_size=parent_size,
            tail_size=0,
            orig_arrays=orig_arrays,
        )

    core_idx = {}
    core_del = {}
    tail_tensor_list: list[str] = []
    tail_idx_parts: list[np.ndarray] = []
    tail_del_parts: list[np.ndarray] = []
    tail_tid_parts: list[np.ndarray] = []
    tail_score_parts: list[np.ndarray] = []

    max_tail_total = max(1, int(ELASTIC_TAIL_MAX_FRAC * parent_size))
    large_total = sum(len(parent_edits[n][0]) for n in large_names)
    tail_frac_large = min(0.45, max_tail_total / max(1, large_total))

    for name, (ids, vals) in parent_edits.items():
        ids32 = np.asarray(ids, dtype=np.int32)
        o_flat = orig_arrays[name].ravel()
        delta = (np.asarray(vals, dtype=np.float64) - o_flat[ids32].astype(np.float64)).astype(np.float32)
        if name not in large_names:
            core_idx[name] = ids32
            core_del[name] = delta
            continue
        rms = max(float(np.sqrt(np.mean(o_flat.astype(np.float64) ** 2) + 1e-12)), 1e-6)
        rel_mag = np.abs(delta).astype(np.float64) / rms
        n_tail = int(len(ids32) * tail_frac_large)
        if n_tail <= 0 or n_tail >= len(ids32):
            core_idx[name] = ids32
            core_del[name] = delta
            continue
        order = np.argsort(rel_mag, kind="stable")  # Ascending: smallest |delta| first -> tail.
        t_pos = order[:n_tail]
        c_pos = order[n_tail:]
        core_idx[name] = ids32[c_pos]
        core_del[name] = delta[c_pos]
        tid = len(tail_tensor_list)
        tail_tensor_list.append(name)
        tail_idx_parts.append(ids32[t_pos])
        tail_del_parts.append(delta[t_pos])
        tail_tid_parts.append(np.full(len(t_pos), tid, dtype=np.int32))
        tail_score_parts.append(rel_mag[t_pos])

    if not tail_idx_parts:
        return ElasticLeaderPlan(
            mode="compact",
            parent_edits=parent_edits,
            core_indices=core_idx,
            core_deltas=core_del,
            tail_tensors=(),
            tail_indices=np.empty(0, dtype=np.int32),
            tail_deltas=np.empty(0, dtype=np.float32),
            tail_tensor_ids=np.empty(0, dtype=np.int32),
            core_size=parent_size,
            tail_size=0,
            orig_arrays=orig_arrays,
        )

    all_t_idx = np.concatenate(tail_idx_parts)
    all_t_del = np.concatenate(tail_del_parts)
    all_t_tid = np.concatenate(tail_tid_parts)
    all_t_score = np.concatenate(tail_score_parts)
    # Sort DESCENDING by score so keeping [:room] drops the smallest-magnitude tail entries first.
    desc = np.argsort(-all_t_score, kind="stable")
    all_t_idx = all_t_idx[desc]
    all_t_del = all_t_del[desc]
    all_t_tid = all_t_tid[desc]

    core_size = sum(len(v) for v in core_idx.values())
    tail_size = len(all_t_idx)
    return ElasticLeaderPlan(
        mode="elastic",
        parent_edits=parent_edits,
        core_indices=core_idx,
        core_deltas=core_del,
        tail_tensors=tuple(tail_tensor_list),
        tail_indices=all_t_idx,
        tail_deltas=all_t_del,
        tail_tensor_ids=all_t_tid,
        core_size=core_size,
        tail_size=tail_size,
        orig_arrays=orig_arrays,
    )


class ElasticSAGEAdapter:
    """Maps continuous coordinates x in R^d to strictly feasible sparse edits within `edit_limit`."""

    def __init__(
        self,
        blocks: list[IndexBlock],
        orig_tensors: dict[str, np.ndarray],
        plan: ElasticLeaderPlan,
        edit_limit: int,
    ):
        self.blocks = list(blocks)
        self.orig_tensors = orig_tensors
        self.plan = plan
        self.edit_limit = int(edit_limit)
        self.parent_dims = 2 if plan.mode == "elastic" else (1 if plan.mode == "compact" else 0)
        self.dim = self.parent_dims + len(self.blocks)

        lo, hi = [], []
        if plan.mode == "elastic":
            lo.extend([PARENT_CORE_MIN, PARENT_TAIL_MIN])
            hi.extend([PARENT_CORE_MAX, PARENT_TAIL_MAX])
        elif plan.mode == "compact":
            lo.append(PARENT_CORE_MIN)
            hi.append(PARENT_CORE_MAX)
        for _ in self.blocks:
            lo.append(BOX_MIN)
            hi.append(BOX_MAX)
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)

        # Build structural directional prior vector.
        prior = np.zeros(self.dim, dtype=np.float64)
        for i, b in enumerate(self.blocks):
            prior[self.parent_dims + i] = float(b.hint)
        self.prior_vec = prior

    def clip(self, x: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(x, dtype=np.float64), self.lo, self.hi)

    def to_edits(self, x: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
        xc = self.clip(x)
        if np.all(np.abs(xc) <= 1e-12):
            return self.plan.parent_edits.copy() if self.plan.parent_edits else {}

        edits: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        # 1. Internal localized blocks (disjoint from parent tensors).
        internal_edits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        tensor_accum: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        for i, block in enumerate(self.blocks):
            xi = float(xc[self.parent_dims + i])
            if abs(xi) <= 1e-9:
                continue
            alpha = 1.0 + xi
            for tname, flat_ids in block.parts:
                orig = self.orig_tensors[tname]
                o_vals = orig.ravel()[flat_ids]
                new_vals = np.clip(o_vals.astype(np.float64) * alpha, -SAFE_CLIP_BOUND, SAFE_CLIP_BOUND).astype(orig.dtype)
                mask = new_vals != o_vals
                if np.any(mask):
                    tensor_accum.setdefault(tname, []).append((flat_ids[mask], new_vals[mask]))

        for tname, chunks in tensor_accum.items():
            if len(chunks) == 1:
                ids_c, vals_c = chunks[0]
            else:
                ids_c = np.concatenate([c[0] for c in chunks])
                vals_c = np.concatenate([c[1] for c in chunks])
                order = np.argsort(ids_c, kind="stable")
                ids_c, vals_c = ids_c[order], vals_c[order]
            internal_edits[tname] = (ids_c.astype(np.int32), vals_c)

        int_size = edits_size(internal_edits)

        # 2. Parent leader (compact or elastic core + dynamically trimmed tail).
        if self.plan.mode == "compact":
            alpha_p = 1.0 + float(xc[0])
            if abs(xc[0]) <= 1e-9:
                edits.update(self.plan.parent_edits)
            else:
                for tname, ids in self.plan.core_indices.items():
                    orig = self.plan.orig_arrays[tname]
                    o_vals = orig.ravel()[ids]
                    new_vals = np.clip(
                        o_vals.astype(np.float64) + alpha_p * self.plan.core_deltas[tname].astype(np.float64),
                        -SAFE_CLIP_BOUND,
                        SAFE_CLIP_BOUND,
                    ).astype(orig.dtype)
                    mask = new_vals != o_vals
                    if np.any(mask):
                        edits[tname] = (ids[mask].astype(np.int32), new_vals[mask])
            edits.update(internal_edits)
        elif self.plan.mode == "elastic":
            alpha_core = 1.0 + float(xc[0])
            alpha_tail = max(0.0, 1.0 + float(xc[1]))
            per_tensor: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}

            for tname, ids in self.plan.core_indices.items():
                orig = self.plan.orig_arrays[tname]
                o_vals = orig.ravel()[ids]
                new_vals = np.clip(
                    o_vals.astype(np.float64) + alpha_core * self.plan.core_deltas[tname].astype(np.float64),
                    -SAFE_CLIP_BOUND,
                    SAFE_CLIP_BOUND,
                ).astype(orig.dtype)
                mask = new_vals != o_vals
                if np.any(mask):
                    per_tensor.setdefault(tname, []).append((ids[mask].astype(np.int32), new_vals[mask]))

            core_used = sum(len(c[0]) for chunks in per_tensor.values() for c in chunks)
            room_tail = max(0, self.edit_limit - core_used - int_size)

            if alpha_tail > 1e-9 and room_tail > 0 and self.plan.tail_size > 0:
                keep = min(self.plan.tail_size, room_tail)
                k_idx = self.plan.tail_indices[:keep]
                k_del = self.plan.tail_deltas[:keep]
                k_tid = self.plan.tail_tensor_ids[:keep]
                for tid, tname in enumerate(self.plan.tail_tensors):
                    sel = k_tid == tid
                    if not np.any(sel):
                        continue
                    ids_t = k_idx[sel]
                    del_t = k_del[sel]
                    orig = self.plan.orig_arrays[tname]
                    o_vals = orig.ravel()[ids_t]
                    new_vals = np.clip(
                        o_vals.astype(np.float64) + alpha_tail * del_t.astype(np.float64),
                        -SAFE_CLIP_BOUND,
                        SAFE_CLIP_BOUND,
                    ).astype(orig.dtype)
                    mask = new_vals != o_vals
                    if np.any(mask):
                        per_tensor.setdefault(tname, []).append((ids_t[mask].astype(np.int32), new_vals[mask]))

            for tname, chunks in per_tensor.items():
                if len(chunks) == 1:
                    ids_c, vals_c = chunks[0]
                else:
                    ids_c = np.concatenate([c[0] for c in chunks])
                    vals_c = np.concatenate([c[1] for c in chunks])
                    order = np.argsort(ids_c, kind="stable")
                    ids_c, vals_c = ids_c[order], vals_c[order]
                edits[tname] = (ids_c.astype(np.int32), vals_c)
            edits.update(internal_edits)
        else:
            edits = internal_edits

        if edits_size(edits) > self.edit_limit:
            return None
        for _, vals in edits.values():
            if not np.isfinite(vals).all() or (len(vals) and float(np.max(np.abs(vals))) > 1e4):
                return None
        return edits


# ---------------------------------------------------------------------------
# Stage 3: SAGE Noise-Aware Shrinkage Controller (arXiv:2608.03277v1 Eqs. 6-19)
# ---------------------------------------------------------------------------


class SAGEShrinkageController:
    """Exact scalar SAGE reliability & shrinkage state (Zheng et al., arXiv:2608.03277v1)."""

    def __init__(
        self,
        beta: float = SAGE_BETA,
        lam: float = SAGE_LAMBDA,
        rho: float = SAGE_RHO,
        m_min: float = SAGE_M_MIN,
        phi_ref_floor: float = SAGE_PHI_REF_FLOOR,
    ):
        self.beta = float(beta)
        self.lam = float(lam)
        self.rho = float(rho)
        self.m_min = float(m_min)
        self.phi_ref_floor = float(phi_ref_floor)
        self.v_t: float | None = None
        self.phi_ref: float | None = None
        self.steps = 0

    def update(self, slopes: np.ndarray, noise_vars: np.ndarray) -> dict[str, object]:
        """Compute SAGE batch reliability phi_t, relative multiplier m_t, and per-dir psi_k."""
        s = np.asarray(slopes, dtype=np.float64)
        tau2 = np.maximum(np.asarray(noise_vars, dtype=np.float64), 1e-18)
        k = max(1, len(s))

        # Eq. 6: observed second moment r_t^2 = ||s_t||_2^2 / K.
        r2 = float(np.sum(s * s) / k)
        tau2_bar = float(np.mean(tau2))

        # Eq. 9: noise-floor-corrected signal energy q_hat_t = max(r_t^2 - tau_t^2, rho).
        q_hat = max(r2 - tau2_bar, self.rho)

        # Eq. 10: temporal EMA tracking v_t = (1 - beta) v_{t-1} + beta q_hat_t.
        if self.v_t is None:
            self.v_t = q_hat
        else:
            self.v_t = (1.0 - self.beta) * self.v_t + self.beta * q_hat
        self.steps += 1

        # Eq. 12 & 19: bounded reliability score phi_t = v_t / (v_t + lam * tau_t^2).
        phi_t = float(self.v_t / (self.v_t + self.lam * tau2_bar))
        q_inst = max(r2 - tau2_bar, 0.0)
        phi_inst = float(q_inst / (q_inst + self.lam * tau2_bar)) if q_inst > 0.0 else 0.0

        # Eq. 13-14: warmup-referenced bounded shrinkage multiplier m_t in [m_min, 1].
        if self.phi_ref is None:
            self.phi_ref = max(phi_t, self.phi_ref_floor)
            m_t = 1.0
        else:
            m_t = float(np.clip(phi_t / max(self.phi_ref, 1e-12), self.m_min, 1.0))

        # Per-direction noise-aware shrinkage (Eq. 9 & 12 applied coordinate-wise to suppress pure noise).
        q_dir = np.maximum(s * s - tau2, 0.0)
        psi = np.where(q_dir > 0.0, q_dir / (q_dir + self.lam * tau2), 0.0)

        return {
            "r2": r2,
            "tau2_bar": tau2_bar,
            "q_hat": q_hat,
            "v_t": float(self.v_t),
            "phi_t": phi_t,
            "phi_inst": phi_inst,
            "m_t": m_t,
            "psi": psi,
        }


# ---------------------------------------------------------------------------
# Stage 4: Multiplicity-Adjusted Screen Guard & Disjoint `ep.fit` Cross-Check
# ---------------------------------------------------------------------------


def screen_guard_accepts(
    cand_gain: float,
    cand_se: float,
    parent_gain: float,
    parent_se: float,
    has_parent: bool,
    n_evals: int,
    min_gain_floor: float = 0.0,
) -> bool:
    """Multiplicity-adjusted paired-SE + SNR-preserving screening guard."""
    if not (math.isfinite(cand_gain) and math.isfinite(cand_se)) or cand_gain <= 0.0 or cand_se < 0.0:
        return False
    if min_gain_floor > 0.0 and cand_gain <= min_gain_floor:
        return False

    # Extreme-value multiplicity threshold against Winner's Curse across M adaptive evaluations.
    z_mult = max(EMPTY_SCREEN_Z_MIN, math.sqrt(2.0 * math.log(max(4.0, 2.0 * max(1, n_evals)))))
    parent_strong = has_parent and parent_gain > 0.0 and (parent_se <= 0.0 or parent_gain > 2.0 * parent_se)

    if not parent_strong:
        # Empty or unconfirmed parent: strict intact-control protection!
        if has_parent and cand_gain <= parent_gain + max(1e-6, COMPOSED_SE_GAIN_MULT * max(cand_se, parent_se)):
            return False
        if cand_se == 0.0:
            return cand_gain > 1e-6
        return cand_gain > z_mult * cand_se

    # Strong parent exists: require strict relative/SE margin AND preserve confirmation SNR.
    margin = max(
        COMPOSED_REL_GAIN_MIN * abs(parent_gain),
        COMPOSED_SE_GAIN_MULT * max(cand_se, parent_se),
        1e-6,
    )
    if cand_gain <= parent_gain + margin:
        return False
    if cand_se > 0.0 and cand_gain <= COMPOSED_SCREEN_Z_MIN * cand_se:
        return False
    if parent_se > 0.0 and cand_se > 0.0:
        parent_z = parent_gain / parent_se
        cand_z = cand_gain / cand_se
        if parent_z >= COMPOSED_SNR_FLOOR and cand_z < min(COMPOSED_SNR_FLOOR, COMPOSED_SNR_KEEP_FRAC * parent_z):
            return False
    return True


def fit_cross_validation_accepts(
    ep,
    cand_edits: dict,
    parent_edits: dict,
    has_parent: bool,
    parent_gain_screen: float,
    parent_se_screen: float,
    mode: str,
    parent_modified: bool,
    confirm_reserve: int,
) -> tuple[bool, dict]:
    """Verify candidate generalization on disjoint `ep.fit` (1-2 calls; never touches `ep.check`)."""
    fit_ids = _spread(ep.fit, min(len(ep.fit), len(ep.screen)))
    if len(fit_ids) < 2:
        return False, {"reason": "insufficient_fit_examples"}

    parent_strong = has_parent and parent_gain_screen > 0.0 and (
        parent_se_screen <= 0.0 or parent_gain_screen > 2.0 * parent_se_screen
    )
    need_parent_fit = bool(parent_strong and mode == "compact" and not parent_modified)
    needed_calls = 2 if need_parent_fit else 1
    if ep.passes + needed_calls + confirm_reserve > ep.cap or _time_remaining(ep) < TIME_RESERVE_CALL_SEC:
        return False, {"reason": "no_fit_cv_budget"}

    ep.install(cand_edits)
    s_cand, _ = ep.call(dict(type="evaluate", model="both"), fit_ids, reserve=confirm_reserve + (1 if need_parent_fit else 0))
    p_cand = s_cand["paired"]
    g_fit = p_cand.get("difference_edited_minus_original")
    se_fit = p_cand.get("standard_error")
    if g_fit is None or not math.isfinite(float(g_fit)):
        return False, {"reason": "nonfinite_fit_gain"}
    g_fit = float(g_fit)
    se_fit = float(se_fit) if (se_fit is not None and math.isfinite(float(se_fit))) else 0.0

    info = {"fit_n": int(len(fit_ids)), "fit_gain": g_fit, "fit_se": se_fit}
    if g_fit <= 0.0:
        return False, {**info, "reason": "nonpositive_fit_gain"}

    if not parent_strong:
        ok = (g_fit > 1e-6) if se_fit <= 0.0 else (g_fit > EMPTY_FIT_Z_MIN * se_fit)
        return ok, {**info, "reason": "ok_empty_fit" if ok else "failed_empty_fit_z"}

    # Strong parent exists: candidate must also show solid positive out-of-screen SNR.
    if se_fit > 0.0 and g_fit <= COMPOSED_FIT_Z_MIN * se_fit:
        return False, {**info, "reason": "failed_composed_fit_z"}

    if need_parent_fit and parent_edits:
        ep.install(parent_edits)
        s_par, _ = ep.call(dict(type="evaluate", model="both"), fit_ids, reserve=confirm_reserve)
        p_par = s_par["paired"]
        gp_fit = float(p_par.get("difference_edited_minus_original") or 0.0)
        sep_fit = float(p_par.get("standard_error") or 0.0)
        info["parent_fit_gain"] = gp_fit
        info["parent_fit_se"] = sep_fit
        # Added internal edit on top of unmodified parent must genuinely beat parent on disjoint fit!
        ok = bool(g_fit > gp_fit)
        return ok, {**info, "reason": "ok_compact_fit_beat" if ok else "failed_compact_fit_beat"}

    # Elastic or scaled parent: verify no split-divergence collapse relative to screen gain.
    ok = bool(g_fit >= 0.30 * parent_gain_screen)
    return ok, {**info, "reason": "ok_elastic_fit" if ok else "failed_elastic_fit_floor"}


# ---------------------------------------------------------------------------
# Stage 5: Scalar-Only SAGE-ZO Search Loop
# ---------------------------------------------------------------------------


def _next_orthogonal_batch(
    dim: int,
    k_want: int,
    queue: list[np.ndarray],
    momentum: np.ndarray,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Draw up to `k_want` mutually orthonormal unit directions prioritizing queue & momentum."""
    basis: list[np.ndarray] = []

    def _try_add(v: np.ndarray) -> bool:
        w = np.asarray(v, dtype=np.float64).copy()
        for b in basis:
            w -= float(np.dot(w, b)) * b
        nrm = float(np.linalg.norm(w))
        if nrm <= 1e-8:
            return False
        basis.append(w / nrm)
        return True

    while len(basis) < k_want and queue:
        cand = queue.pop(0)
        _try_add(cand)

    if len(basis) < k_want and float(np.linalg.norm(momentum)) > 1e-8:
        _try_add(momentum)

    attempts = 0
    while len(basis) < k_want and attempts < 4 * dim + 4:
        attempts += 1
        _try_add(rng.standard_normal(dim))

    return basis


def _scalar_sage_zo_search(
    ep,
    adapter: ElasticSAGEAdapter,
    seed: int,
    confirm_reserve: int,
    fit_cv_reserve: int,
    f_init: float,
    se_init: float,
    top_mod_score: float,
) -> dict:
    """Run scalar-only SAGE Noise-Aware Shrinkage ZO on `ep.screen` inside residual budget."""
    d = adapter.dim
    rng = np.random.default_rng(int(seed) + 72072)
    ctrl = SAGEShrinkageController()

    x_inc = np.zeros(d, dtype=np.float64)
    f_inc = float(f_init)
    se_inc = float(se_init)
    init_edits = adapter.to_edits(x_inc) or {}

    best_x = x_inc.copy()
    best_f = f_inc
    best_se = se_inc
    best_edits = init_edits

    cache: dict[str, tuple[float, float]] = {edits_digest(init_edits): (f_inc, se_inc)}
    stats = {
        "eval_calls": 0,
        "cache_hits": 0,
        "sage_iters": 0,
        "sage_trial_steps": 0,
        "landmark_probes": 0,
        "tied_pairs": 0,
        "early_clean_stop": False,
        "last_phi": 0.0,
        "last_m": 1.0,
    }
    reserve_total = confirm_reserve + fit_cv_reserve

    def calls_left() -> int:
        if _time_remaining(ep) < TIME_RESERVE_CALL_SEC:
            return 0
        return max(0, ep.cap - reserve_total - ep.passes)

    def eval_point(x: np.ndarray) -> tuple[float, float, dict | None, bool]:
        """Evaluate x on `ep.screen` using canonical SHA-256 edit cache. Returns (f, se, edits, ok)."""
        nonlocal best_x, best_f, best_se, best_edits
        xc = adapter.clip(x)
        edits = adapter.to_edits(xc)
        if edits is None:
            return -np.inf, np.inf, None, False
        dig = edits_digest(edits)
        if dig in cache:
            stats["cache_hits"] += 1
            fg, seg = cache[dig]
            return fg, seg, edits, True
        if calls_left() <= 0:
            return -np.inf, np.inf, None, False
        ep.install(edits)
        s, _ = ep.call(dict(type="evaluate", model="both"), ep.screen, reserve=reserve_total)
        p = s["paired"]
        raw_g = p.get("difference_edited_minus_original")
        raw_se = p.get("standard_error")
        if raw_g is None or not math.isfinite(float(raw_g)):
            return -np.inf, np.inf, None, False
        fg = float(raw_g)
        seg = float(raw_se) if (raw_se is not None and math.isfinite(float(raw_se))) else 0.0
        stats["eval_calls"] += 1
        cache[dig] = (fg, seg)

        # Monotonic best tracker (never discard a superior evaluated point).
        if (fg > best_f) or (fg == best_f and seg < best_se):
            best_x = xc.copy()
            best_f = fg
            best_se = seg
            best_edits = edits
        return fg, seg, edits, True

    # Construct prioritized direction queue:
    # 1) Elastic leader core/tail axes (or compact leader scale axis)
    # 2) Structural directional prior vector (if informative)
    # 3) Localized internal block coordinate axes in priority order
    dir_queue: list[np.ndarray] = []
    if adapter.plan.mode == "elastic":
        for j in (0, 1):
            e = np.zeros(d, dtype=np.float64)
            e[j] = 1.0
            dir_queue.append(e)
    if float(np.linalg.norm(adapter.prior_vec)) > 1e-8:
        dir_queue.append(adapter.prior_vec / float(np.linalg.norm(adapter.prior_vec)))
    for j in range(adapter.parent_dims, d):
        e = np.zeros(d, dtype=np.float64)
        e[j] = 1.0
        dir_queue.append(e)
    if adapter.plan.mode == "compact":
        e0 = np.zeros(d, dtype=np.float64)
        e0[0] = 1.0
        dir_queue.append(e0)

    mu = SAGE_MU_INIT
    momentum = np.zeros(d, dtype=np.float64)
    tested_landmarks: set[tuple[int, float]] = set()
    has_parent = bool(adapter.plan.mode != "standalone")
    max_outer_iters = min(32, max(4, calls_left() + 4))
    zero_eval_streak = 0

    for _outer in range(max_outer_iters):
        if calls_left() < 2:
            break
        evals_before_iter = stats["eval_calls"]
        rem_now = calls_left()
        # Use K=2 orthogonal directions when budget allows, else K=1.
        k_batch = 2 if (d >= 2 and rem_now >= 5) else 1
        dirs = _next_orthogonal_batch(d, k_batch, dir_queue, momentum, rng)
        if not dirs:
            break

        slopes: list[float] = []
        noise_vars: list[float] = []
        curvs: list[float] = []
        valid_dirs: list[np.ndarray] = []
        step_best_x = x_inc.copy()
        step_best_f = f_inc
        step_best_se = se_inc
        all_flat_ties = True

        for u in dirs:
            if calls_left() < 1:
                break
            x_p = adapter.clip(x_inc + mu * u)
            x_m = adapter.clip(x_inc - mu * u)
            h_p = float(np.linalg.norm(x_p - x_inc))
            h_m = float(np.linalg.norm(x_m - x_inc))
            if h_p <= 1e-6 and h_m <= 1e-6:
                continue

            fp, sep, ok_p = f_inc, se_inc, False
            fm, sem, ok_m = f_inc, se_inc, False

            if h_p > 1e-6 and calls_left() >= 1:
                fp, sep, _, ok_p = eval_point(x_p)
                if ok_p and fp > step_best_f:
                    step_best_x, step_best_f, step_best_se = x_p.copy(), fp, sep
            if h_m > 1e-6 and calls_left() >= 1:
                fm, sem, _, ok_m = eval_point(x_m)
                if ok_m and fm > step_best_f:
                    step_best_x, step_best_f, step_best_se = x_m.copy(), fm, sem

            if ok_p and ok_m:
                if abs(fp - f_inc) > 1e-12 or abs(fm - f_inc) > 1e-12:
                    all_flat_ties = False
                else:
                    stats["tied_pairs"] += 1
                denom = h_p + h_m
                slope = (fp - fm) / denom
                tau2 = (sep * sep + sem * sem) / (denom * denom) + 1e-12
                curv = 2.0 * ((fp - f_inc) / h_p + (fm - f_inc) / h_m) / denom
            elif ok_p:
                if abs(fp - f_inc) > 1e-12:
                    all_flat_ties = False
                slope = (fp - f_inc) / h_p
                tau2 = (sep * sep + se_inc * se_inc) / (h_p * h_p) + 1e-12
                curv = 0.0
            elif ok_m:
                if abs(fm - f_inc) > 1e-12:
                    all_flat_ties = False
                slope = (f_inc - fm) / h_m
                tau2 = (sem * sem + se_inc * se_inc) / (h_m * h_m) + 1e-12
                curv = 0.0
            else:
                continue

            slopes.append(float(slope))
            noise_vars.append(float(tau2))
            curvs.append(float(curv))
            valid_dirs.append(u)

        if not valid_dirs:
            break

        # Apply SAGE Noise-Aware Shrinkage (arXiv:2608.03277v1 Eqs. 6-19).
        s_arr = np.asarray(slopes, dtype=np.float64)
        tau2_arr = np.asarray(noise_vars, dtype=np.float64)
        sage = ctrl.update(s_arr, tau2_arr)
        m_t = float(sage["m_t"])
        phi_t = float(sage["phi_t"])
        psi_arr = np.asarray(sage["psi"], dtype=np.float64)
        stats["sage_iters"] += 1
        stats["last_phi"] = phi_t
        stats["last_m"] = m_t

        # Form curvature-bounded SAGE-shrunk trial step (zeroing pure-noise directions).
        delta_vec = np.zeros(d, dtype=np.float64)
        for u, sk, hk, psik in zip(valid_dirs, slopes, curvs, psi_arr):
            if psik <= 0.0 or abs(sk) <= 1e-12:
                continue
            if hk < -1e-6:
                raw_step = float(np.clip(-sk / hk, -1.5 * mu, 1.5 * mu))
            else:
                raw_step = math.copysign(1.25 * mu, sk)
            delta_vec += (m_t * float(psik) * raw_step) * u

        d_norm = float(np.linalg.norm(delta_vec))
        max_step_norm = 1.5 * mu
        if d_norm > max_step_norm:
            delta_vec *= max_step_norm / d_norm

        if d_norm > 0.05 * mu and calls_left() >= 1:
            x_trial = adapter.clip(x_inc + delta_vec)
            if float(np.linalg.norm(x_trial - x_inc)) > 0.05 * mu:
                ft, set_, _, ok_t = eval_point(x_trial)
                if ok_t:
                    stats["sage_trial_steps"] += 1
                    if ft > step_best_f:
                        step_best_x, step_best_f, step_best_se = x_trial.copy(), ft, set_

        # Targeted 1-call discrete fault landmark continuation when single coordinate has high SAGE SNR.
        if calls_left() >= 1:
            for u, sk, psik in zip(valid_dirs, slopes, psi_arr):
                if float(psik) < SAGE_LANDMARK_PSI_MIN or calls_left() < 1:
                    continue
                nz = np.flatnonzero(np.abs(u) > 0.98)
                if len(nz) != 1:
                    continue
                j = int(nz[0])
                sgn_s = sk * float(u[j])
                target_val = None
                if adapter.plan.mode == "elastic" and j == 1 and sgn_s < 0.0 and x_inc[j] > -0.8:
                    target_val = -1.0  # Exact elastic tail pruning!
                elif j >= adapter.parent_dims:
                    if sgn_s < 0.0:
                        if x_inc[j] > -0.6:
                            target_val = -1.0  # Exact alpha = 0.0 excision.
                        elif x_inc[j] > -1.6:
                            target_val = -2.0  # Exact alpha = -1.0 sign flip.
                    elif sgn_s > 0.0 and x_inc[j] < 2.2:
                        target_val = 3.0  # Exact alpha = 4.0 gain inversion.
                if target_val is not None and (j, target_val) not in tested_landmarks:
                    tested_landmarks.add((j, target_val))
                    x_land = x_inc.copy()
                    x_land[j] = target_val
                    fl, sel, _, ok_l = eval_point(x_land)
                    if ok_l:
                        stats["landmark_probes"] += 1
                        if fl > step_best_f:
                            step_best_x, step_best_f, step_best_se = x_land.copy(), fl, sel
                    break

        # Update incumbent, momentum, and smoothing radius.
        improved = step_best_f > f_inc + 1e-12
        if improved:
            step_move = step_best_x - x_inc
            momentum = 0.5 * momentum + 0.5 * step_move
            x_inc = step_best_x.copy()
            f_inc = step_best_f
            se_inc = step_best_se
            mu = min(SAGE_MU_MAX, mu * SAGE_EXPAND_GAIN)
        elif all_flat_ties:
            mu = min(SAGE_MU_MAX, mu * SAGE_EXPAND_TIE)
        else:
            mu = max(SAGE_MU_MIN, mu * SAGE_CONTRACT)

        # Early noise-floor abstention on clean checkpoints (only after every prioritized axis probed once).
        if (
            not has_parent
            and not dir_queue
            and top_mod_score < SAGE_CLEAN_MOD_SCORE_MAX
            and stats["sage_iters"] >= 3
            and phi_t < SAGE_CLEAN_PHI_STOP
            and (best_se <= 0.0 or best_f <= 1.5 * best_se)
        ):
            stats["early_clean_stop"] = True
            break

        if stats["eval_calls"] == evals_before_iter:
            zero_eval_streak += 1
            if zero_eval_streak >= 2:
                break
        else:
            zero_eval_streak = 0

    parent_modified = bool(
        adapter.parent_dims > 0 and float(np.max(np.abs(best_x[: adapter.parent_dims]))) > 1e-6
    )
    return {
        "x": best_x,
        "gain": best_f,
        "se": best_se,
        "edits": best_edits,
        "parent_modified": parent_modified,
        "stats": stats,
    }


# ---------------------------------------------------------------------------
# Stage 6: Residual-Budget Refinement Entry & Complete Round 00072 Pipeline
# ---------------------------------------------------------------------------


def sage_zo_refine(ep, seed: int, confirm_reserve: int = 1, min_gain_floor: float = 0.0) -> bool:
    """Run Elastic-Budget Localization + SAGE-ZO + Disjoint `ep.fit` Gate inside residual calls."""
    has_parent = bool(ep.leader)
    parent_leader = ep.leader.copy() if has_parent else {}
    parent_gain = float(ep.best[0]) if has_parent else 0.0
    parent_se = float(getattr(ep, "best_se", 0.0)) if has_parent else 0.0

    plan = build_elastic_leader_plan(parent_leader, ep.orig, ep.limit)
    parent_strong = has_parent and parent_gain > 0.0 and (parent_se <= 0.0 or parent_gain > 2.0 * parent_se)
    fit_cv_reserve = 2 if (parent_strong and plan.mode == "compact") else 1

    rem = ep.cap - confirm_reserve - ep.passes
    if rem < fit_cv_reserve + 3 or _time_remaining(ep) < TIME_RESERVE_STAGE_SEC or len(ep.fit) < 2:
        return False

    targets = discover_module_targets(ep.info)
    if not targets:
        return False

    # Use 2 charged replicated `fit` `channel_stats` reads only when >= 6 pre-CV calls remain.
    use_act_reads = bool(rem - fit_cv_reserve >= 6 and len(ep.fit) >= 2)
    packs = None
    if use_act_reads:
        dev_fields = ep.info.get("dev_fields", {})
        is_var_audio = ("lengths" in dev_fields) or (ep.objective in ("asr", "audio_reconstruction"))
        if is_var_audio:
            fit_sub = _spread(ep.fit, 2)
            halves = [fit_sub[:1], fit_sub[1:2]]
        else:
            n_diag = 32 if ep.objective == "classification" else 16
            fit_sub = _spread(ep.fit, min(len(ep.fit), n_diag))
            halves = [fit_sub[0::2], fit_sub[1::2]]
        if all(len(h) > 0 for h in halves):
            ep.install(parent_leader)
            mod_names = [t.module_name for t in targets]
            req = dict(
                type="read",
                model="edited" if parent_leader else "original",
                modules=mod_names,
                module_inputs=True,
                outputs=False,
                reduce="channel_stats",
            )
            _, p0 = ep.call(req, halves[0], reserve=confirm_reserve + fit_cv_reserve + 2)
            _, p1 = ep.call(req, halves[1], reserve=confirm_reserve + fit_cv_reserve + 1)
            packs = [p0, p1]
        else:
            use_act_reads = False

    eval_budget = ep.cap - confirm_reserve - fit_cv_reserve - ep.passes
    if eval_budget < 2:
        return False

    scored = score_cross_layer_anomalies(targets, ep.orig, packs=packs)
    if not scored:
        return False

    # Budget-adaptive dimension: avoid diluting small budgets over too many axes.
    parent_dims = 2 if plan.mode == "elastic" else (1 if plan.mode == "compact" else 0)
    max_dim = min(MAX_DIM, max(parent_dims + 1, (eval_budget + 2) // 3))
    max_int_blocks = max(0, max_dim - parent_dims)

    excluded = set(parent_leader.keys()) if has_parent else set()
    free_after_parent = max(0, ep.limit - edits_size(parent_leader)) if has_parent else ep.limit
    internal_budget = (
        free_after_parent + plan.tail_size
        if plan.mode == "elastic"
        else free_after_parent
    )
    zero_trim = free_after_parent if plan.mode == "elastic" else 0

    blocks = (
        allocate_localized_blocks(
            scored,
            total_budget=internal_budget,
            excluded_tensors=excluded,
            max_blocks=max_int_blocks,
            zero_trim_budget=zero_trim,
        )
        if max_int_blocks > 0 and internal_budget > 0
        else []
    )
    if not blocks and parent_dims == 0:
        return False

    needed_tensors = {n for b in blocks for n in b.tensor_names}
    orig_tensors = {name: np.asarray(ep.orig(name)) for name in needed_tensors}
    adapter = ElasticSAGEAdapter(blocks, orig_tensors, plan=plan, edit_limit=ep.limit)
    if adapter.dim < 1:
        return False

    _safe_log(
        ep,
        "sage_zo_start",
        mode=plan.mode,
        dim=adapter.dim,
        core_size=plan.core_size,
        tail_size=plan.tail_size,
        free_after_parent=free_after_parent,
        blocks=[b.label for b in blocks],
        top_mod_score=round(scored[0].mod_score, 4),
        used_act_reads=use_act_reads,
        eval_budget=eval_budget,
    )

    res = _scalar_sage_zo_search(
        ep,
        adapter,
        seed=seed,
        confirm_reserve=confirm_reserve,
        fit_cv_reserve=fit_cv_reserve,
        f_init=parent_gain,
        se_init=parent_se,
        top_mod_score=scored[0].mod_score,
    )

    cand_edits = res["edits"]
    cand_gain = float(res["gain"])
    cand_se = float(res["se"])
    changed_from_parent = bool(cand_edits and edits_digest(cand_edits) != edits_digest(parent_leader))
    screen_ok = bool(
        changed_from_parent
        and edits_size(cand_edits) <= ep.limit
        and screen_guard_accepts(
            cand_gain,
            cand_se,
            parent_gain,
            parent_se,
            has_parent=has_parent,
            n_evals=int(res["stats"]["eval_calls"]),
            min_gain_floor=min_gain_floor,
        )
    )

    fit_ok = False
    fit_info: dict = {}
    if screen_ok:
        fit_ok, fit_info = fit_cross_validation_accepts(
            ep,
            cand_edits=cand_edits,
            parent_edits=parent_leader,
            has_parent=has_parent,
            parent_gain_screen=parent_gain,
            parent_se_screen=parent_se,
            mode=plan.mode,
            parent_modified=bool(res["parent_modified"]),
            confirm_reserve=confirm_reserve,
        )

    adopted = bool(screen_ok and fit_ok)
    _safe_log(
        ep,
        "sage_zo_finish",
        mode=plan.mode,
        screen_ok=screen_ok,
        fit_ok=fit_ok,
        adopted=adopted,
        cand_gain=cand_gain,
        cand_se=cand_se,
        parent_gain=parent_gain,
        parent_se=parent_se,
        edited=edits_size(cand_edits) if cand_edits else 0,
        fit_cv=fit_info,
        **res["stats"],
    )

    if adopted:
        ep.best = (cand_gain, -cand_se, -edits_size(cand_edits))
        ep.best_se = cand_se
        ep.name = "sage_zo " + plan.mode
        ep.leader = cand_edits
        return True
    return False


def run_round_00072(api, seed: int = 1, max_passes: int = MAX_PASSES_HARD) -> dict:
    """Run frozen parent `moment-zo` verbatim, then residual-budget Elastic Localization + SAGE-ZO."""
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
        """Parent Episode subclass recording paired SE cleanly for SAGE-ZO and screening guard."""

        def __init__(self, api_obj, ep_seed, ep_max_passes):
            super().__init__(api_obj, ep_seed, ep_max_passes)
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
        "round_00072_config",
        method="moment_plus_elastic_sage_zo",
        track="structure_informed_zo",
        primary_source="https://arxiv.org/abs/2608.03277",
        max_dim=MAX_DIM,
        sage_beta=SAGE_BETA,
        sage_lambda=SAGE_LAMBDA,
        sage_m_min=SAGE_M_MIN,
        mu_bounds=[SAGE_MU_MIN, SAGE_MU_MAX],
        elastic_heavy_frac=ELASTIC_HEAVY_FRAC,
        elastic_tail_max_frac=ELASTIC_TAIL_MAX_FRAC,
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

        # --- Round 00072 single change: Residual-budget Elastic Localization + SAGE-ZO ---
        shot_q = float(getattr(ep, "shot_quality", 0.0))
        confirm_reserve = (
            max(1, (len(ep.check) + 383) // 384)
            if shot_q > max(ep.best[0], 0.0)
            else 1
        )
        sage_zo_refine(
            ep,
            seed=seed,
            confirm_reserve=confirm_reserve,
            min_gain_floor=shot_q if shot_q > max(ep.best[0], 0.0) else 0.0,
        )
    except BudgetStop:
        pass

    # Unmodified parent single locked confirmation (> 2 * SE on untouched ep.check).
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
