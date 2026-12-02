"""Round 00041 challenger: Structural-Onset Localization + Momentum Subspace Trust-Region ZO (MpSub).

Single coherent change on top of frozen parent `baselines/zo/moment-zo.pyz`:
Preserves the parent's entire interface, BN moment/margin, structural, and head-refit pipeline
verbatim. Whenever >= 5 pre-confirmation forward passes remain inside the hard 49-call ceiling,
runs one residual-budget refinement stage combining:

  1. Unified Structural-Onset Localization & Directional Prior (0-call static + 2-call `fit` read):
     - Zero-call precision-invariant structural scan across parameterized Conv/Linear/Norm/
       weight-norm (`original0`) modules (adapted from FWSP O1, Lin Yao, arXiv:2611.34612v2):
       per-channel log-RMS outlier dispersion, elementwise spike ratio, peer-role layer RMS
       shift, and exact-zero input-column erasure fraction. All features are BF16-rounding
       invariant (verified per arXiv:2611.23615).
     - Two charged `read(..., reduce="channel_stats", module_inputs=True, outputs=False)` calls
       on disjoint replicated `fit` halves (using 1 example per read when variable-length
       `"lengths"` is present in `dev_fields` to prevent cross-utterance length mismatch in
       3D Conv1d/GroupNorm stats). Computes peer-role Median/MAD z-scores of input-to-output
       log-RMS gain and first-onset replicated channel dispersion innovation.
     - Allocates up to K <= 6 strictly disjoint localized multiplicative blocks within the
       remaining edit cap (<= 3% or tighter task limit), plus a precision-invariant directional
       prior `v_prior` and (when composing on a compact parent leader) 1 zero-extra-edit-cost
       parent-delta coupling coordinate.
  2. Scalar-Only Momentum p-Dimensional Subspace Trust-Region ZO (MpSub; Wang, Yao & Xie,
     arXiv:2609.07666v1, Algorithm 1, p = min(2, d)):
     - Driven strictly by scalar paired screening scores (`evaluate(model="both")` on `ep.screen`,
       cached by canonical edit SHA-256 digest).
     - Maintains an orthonormal p-dimensional subspace frame D_k = [d_1, d_2] whose first axis
       preserves normalized momentum m_k / ||m_k||_2 from the most recent accepted step while
       d_2 provides orthogonalized coordinate/isotropic exploration.
     - Estimates the subspace gradient g_k by central differences at scale Delta_k, evaluates
       the linear trust-region trial step x^+ = clip(x_k + Delta_k * D_k g_k / ||g_k||_2), and
       adapts Delta_k in [Delta_min, Delta_max] via the predicted-vs-actual gain agreement
       ratio rho_k = (f^+ - f_0) / pred_k (eliminating hand-tuned learning rates), with
       flat-tie radius expansion for discrete metrics and targeted 1-call fault-landmark
       continuation (excision alpha=0, sign-flip alpha=-1, gain boost alpha=4) when confirmed
       by scalar descent direction.
  3. Scalar paired-SE screening guard protecting intact controls and strong parent leaders,
     followed by the parent's unmodified single locked > 2*SE confirmation on untouched `ep.check`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re

import numpy as np


# Hard episode & safety bounds (identical frozen policy for every task).
MAX_PASSES_HARD = 49
VALUE_BOUND = 1e4
SAFE_CLIP_BOUND = 9999.0
TIME_RESERVE_STAGE_SEC = 25.0
TIME_RESERVE_CALL_SEC = 15.0
MIN_RESIDUAL_BUDGET = 5

# Static structural scan bounds (fast CPU execution, BF16-invariant).
MAX_STATIC_TENSOR_NUMEL = 4_000_000
MAX_STATIC_TOTAL_NUMEL = 24_000_000
MAX_STATIC_MODULES = 200

# Localization & block allocation constants.
MAX_LOCALIZED_BLOCKS = 6
MAX_SPLIT_MODULES = 2
OUTLIER_LOG_DEV_MIN = 0.80
HINT_LOG_DEV_MIN = 0.65
ERASE_FRAC_MIN = 0.04
ERASE_FRAC_MAX = 0.85
ERASE_Z_MIN = 3.0

# Coordinate box: multiplier alpha = 1 + x in [-1.5, 5.0] covers sign-flip (-1.0),
# excision (0.0), and exact 0.25x -> 4.0x gain inversion (+4.0).
BOX_MIN = -2.5
BOX_MAX = 4.0
COUPLING_MIN = -1.0
COUPLING_MAX = 2.0
ZERO_BLOCK_SCALE = 0.1

# MpSub trust-region constants (arXiv:2609.07666v1, Alg. 1; fixed across all tasks).
MPSUB_P = 2
MPSUB_DELTA_INIT = 0.70
MPSUB_DELTA_MIN = 0.06
MPSUB_DELTA_MAX = 2.20
MPSUB_GAMMA_EXPAND = 1.60
MPSUB_GAMMA_CONTRACT = 0.50
MPSUB_ETA = 0.25
MPSUB_PROBE_REUSE_TOL = 0.05

# Scalar paired-SE screening guards against intact-control false positives and noisy swaps.
EMPTY_LEADER_Z_MIN = 2.20
COMPOSED_Z_MIN = 1.75
COMPOSED_REL_GAIN_MIN = 0.02
COMPOSED_SE_GAIN_MULT = 0.35
STANDALONE_Z_MIN = 2.00
STANDALONE_REL_GAIN_MIN = 0.05
STANDALONE_SE_GAIN_MULT = 0.50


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
class StaticProfile:
    """Zero-call BF16-rounding-invariant structural weight profile for one module."""

    w_abs_u: np.ndarray        # |log(row_rms) - median(log(row_rms))| per out channel
    w_signed_u: np.ndarray     # signed log(row_rms) - median(log(row_rms))
    w_spike_c: np.ndarray      # per-channel excess log(max|W_c| / med|W|)
    w_disp: float              # q90(w_abs_u)
    w_spike: float             # q95(w_spike_c)
    w_med_log_rms: float       # median(log(row_rms)) for cross-peer whole-layer gain
    zero_col_frac: float       # exact-zero input column fraction


@dataclass(frozen=True)
class ScoredModule:
    """Combined structural + activation-onset anomaly profile for one module."""

    target: ModuleTarget
    score: float
    z_gain: float
    z_disp: float
    z_wdisp: float
    z_wspike: float
    z_wgain: float
    z_erase: float
    signed_gain_dev: float
    signed_wgain_dev: float
    zero_col_frac: float
    channel_outlier: np.ndarray
    channel_signed_delta: np.ndarray
    channel_aligned: bool


@dataclass(frozen=True)
class IndexBlock:
    """One disjoint flat-index block inside a single parameter tensor."""

    tensor_name: str
    shape: tuple[int, ...]
    flat_indices: np.ndarray  # sorted unique int32 flat indices
    label: str
    priority: float = 0.0
    prior_hint_x: float = 0.0

    @property
    def numel(self) -> int:
        return int(len(self.flat_indices))


def edits_size(edits: dict[str, tuple[np.ndarray, np.ndarray]]) -> int:
    return sum(len(item[0]) for item in edits.values())


def edits_digest(edits: dict[str, tuple[np.ndarray, np.ndarray]]) -> str:
    h = hashlib.sha256()
    for name in sorted(edits):
        idx, vals = edits[name]
        h.update(name.encode("utf-8"))
        h.update(b"\x00")
        h.update(np.ascontiguousarray(idx, dtype=np.int32).tobytes())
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


def role_template(module_name: str) -> str:
    """Replace numeric layer indices with '#' while preserving sublayer structural roles."""
    return re.sub(r"(?<=\.)\d+(?=\.|$)", "#", module_name)


def channel_flat_indices(shape: tuple[int, ...], axis: int, channels: np.ndarray) -> np.ndarray:
    """Return sorted unique int32 flat indices for `channels` along `axis`."""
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
    """Enumerate parameterized Conv/Linear/Norm/weight-norm modules eligible for localization."""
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
    role_only: bool = False,
) -> tuple[dict[int, float], dict[int, float]]:
    """Robust Median/MAD z-scoring within structural role peers (size >= 3), else group/global."""
    if not raw:
        return {}, {}
    by_role: dict[tuple[str, str], list[int]] = {}
    by_group: dict[str, list[int]] = {}
    for idx in raw:
        by_role.setdefault(roles[idx], []).append(idx)
        by_group.setdefault(groups[idx], []).append(idx)

    g_med, g_scale = _mad_scale(np.array(list(raw.values()), dtype=np.float64), floor)
    group_stats: dict[str, tuple[float, float]] = {}
    for grp, idxs in by_group.items():
        group_stats[grp] = (
            _mad_scale(np.array([raw[i] for i in idxs], dtype=np.float64), floor)
            if len(idxs) >= 3
            else (g_med, g_scale)
        )

    z: dict[int, float] = {}
    signed_dev: dict[int, float] = {}
    for rkey, idxs in by_role.items():
        if len(idxs) >= 3:
            med, scale = _mad_scale(np.array([raw[i] for i in idxs], dtype=np.float64), floor)
        elif role_only:
            for i in idxs:
                z[i] = 0.0
                signed_dev[i] = 0.0
            continue
        else:
            med, scale = group_stats[rkey[1]]
        for i in idxs:
            diff = raw[i] - med
            signed_dev[i] = diff
            z[i] = abs(diff) / scale if two_sided else max(0.0, diff / scale)
    return z, signed_dev


def _replicated_channel_log_dev(e_a: np.ndarray, e_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lg_a, lg_b = np.log(e_a), np.log(e_b)
    da = lg_a - float(np.median(lg_a))
    db = lg_b - float(np.median(lg_b))
    same = (da * db) > 0.0
    mag = np.where(same, np.minimum(np.abs(da), np.abs(db)), 0.0)
    signed = np.where(same, np.sign(da) * mag, 0.0)
    return mag, signed


def profile_static_weights(
    targets: list[ModuleTarget],
    orig_loader,
) -> dict[int, StaticProfile]:
    """Zero-call BF16-rounding-invariant structural weight profile (FWSP O1 + erasure)."""
    if orig_loader is None or not targets:
        return {}
    eligible = [
        i
        for i, t in enumerate(targets)
        if 0 < int(math.prod(t.shape)) <= MAX_STATIC_TENSOR_NUMEL
    ]
    if len(eligible) > MAX_STATIC_MODULES:
        take = np.unique(np.linspace(0, len(eligible) - 1, MAX_STATIC_MODULES, dtype=int))
        eligible = [eligible[int(k)] for k in take]

    profiles: dict[int, StaticProfile] = {}
    scanned_numel = 0
    for i in eligible:
        t = targets[i]
        numel = int(math.prod(t.shape))
        if scanned_numel + numel > MAX_STATIC_TOTAL_NUMEL:
            continue
        try:
            raw = orig_loader(t.tensor_name)
        except Exception:
            continue
        w = np.asarray(raw, dtype=np.float64)
        if w.shape != t.shape or not np.isfinite(w).all():
            continue
        scanned_numel += numel

        moved = np.moveaxis(w, t.out_axis, 0)
        c_out = moved.shape[0]
        abs_moved = np.abs(moved)
        if moved.ndim == 1:
            rms = abs_moved + 1e-6
            ch_max = abs_moved
        else:
            reduce_axes = tuple(range(1, moved.ndim))
            rms = np.sqrt(np.mean(moved * moved, axis=reduce_axes)) + 1e-6
            ch_max = np.max(abs_moved, axis=reduce_axes)

        log_rms = np.log(rms)
        med_log_rms = float(np.median(log_rms))
        signed_u = log_rms - med_log_rms
        abs_u = np.abs(signed_u)

        # FWSP O1 elementwise spike ratio per output channel (BF16-rounding invariant).
        nonzero_abs = abs_moved[abs_moved > 0.0]
        if len(nonzero_abs) >= max(4, c_out):
            med_abs = float(np.median(nonzero_abs))
            log_ratio = np.log((ch_max + 1e-6) / (med_abs + 1e-6))
            spike_c = np.maximum(0.0, log_ratio - float(np.median(log_ratio)))
        else:
            spike_c = np.zeros(c_out, dtype=np.float64)

        # Exact-zero input-column erasure fraction (exact in FP32, FP16, and BF16).
        zero_col_frac = 0.0
        if (
            not t.is_weight_norm
            and t.in_axis is not None
            and t.in_axis < w.ndim
            and w.shape[t.in_axis] >= 8
        ):
            col_moved = np.moveaxis(np.abs(w), t.in_axis, 0)
            col_max = np.max(col_moved, axis=tuple(range(1, col_moved.ndim)))
            zero_col_frac = float(np.mean(col_max == 0.0))

        profiles[i] = StaticProfile(
            w_abs_u=abs_u,
            w_signed_u=signed_u,
            w_spike_c=spike_c,
            w_disp=float(np.quantile(abs_u, 0.90)),
            w_spike=float(np.quantile(spike_c, 0.95)),
            w_med_log_rms=med_log_rms,
            zero_col_frac=zero_col_frac,
        )
    return profiles


def score_structural_onset(
    targets: list[ModuleTarget],
    stats_a: dict[str, np.ndarray],
    stats_b: dict[str, np.ndarray],
    orig_loader=None,
) -> list[ScoredModule]:
    """Fuse 0-call structural profiles with 2-call replicated activation-onset statistics."""
    static_map = profile_static_weights(targets, orig_loader)

    measured = []
    gain_raw: dict[int, float] = {}
    disp_raw: dict[int, float] = {}
    wdisp_raw: dict[int, float] = {}
    wspike_raw: dict[int, float] = {}
    wgain_raw: dict[int, float] = {}
    erase_raw: dict[int, float] = {}
    roles: dict[int, tuple[str, str]] = {}
    groups: dict[int, str] = {}

    for i, target in enumerate(targets):
        m = target.module_name
        c_out = target.shape[target.out_axis]
        sp = static_map.get(i)

        has_act = False
        aligned = False
        a_c = np.zeros(c_out, dtype=np.float64)
        signed_a_c = np.zeros(c_out, dtype=np.float64)

        out_keys = (m + ":out:mean", m + ":out:var")
        if all(k in stats_a and k in stats_b for k in out_keys):
            mu_a = np.asarray(stats_a[m + ":out:mean"], dtype=np.float64)
            var_a = np.asarray(stats_a[m + ":out:var"], dtype=np.float64)
            mu_b = np.asarray(stats_b[m + ":out:mean"], dtype=np.float64)
            var_b = np.asarray(stats_b[m + ":out:var"], dtype=np.float64)
            if (
                mu_a.ndim == 1
                and len(mu_a) >= 1
                and mu_a.shape == mu_b.shape == var_a.shape == var_b.shape
                and np.isfinite(mu_a).all()
                and np.isfinite(var_a).all()
                and np.isfinite(mu_b).all()
                and np.isfinite(var_b).all()
            ):
                has_act = True
                e_a = np.sqrt(mu_a * mu_a + np.maximum(var_a, 0.0) + 1e-6)
                e_b = np.sqrt(mu_b * mu_b + np.maximum(var_b, 0.0) + 1e-6)
                e_out = 0.5 * (e_a + e_b)

                d_in = 0.0
                in_keys = (m + ":in:mean", m + ":in:var")
                if all(k in stats_a and k in stats_b for k in in_keys):
                    imu_a = np.asarray(stats_a[m + ":in:mean"], dtype=np.float64)
                    ivar_a = np.asarray(stats_a[m + ":in:var"], dtype=np.float64)
                    imu_b = np.asarray(stats_b[m + ":in:mean"], dtype=np.float64)
                    ivar_b = np.asarray(stats_b[m + ":in:var"], dtype=np.float64)
                    if (
                        imu_a.ndim == 1
                        and len(imu_a) >= 1
                        and imu_a.shape == imu_b.shape == ivar_a.shape == ivar_b.shape
                        and np.isfinite(imu_a).all()
                        and np.isfinite(ivar_a).all()
                        and np.isfinite(imu_b).all()
                        and np.isfinite(ivar_b).all()
                    ):
                        ein_a = np.sqrt(imu_a * imu_a + np.maximum(ivar_a, 0.0) + 1e-6)
                        ein_b = np.sqrt(imu_b * imu_b + np.maximum(ivar_b, 0.0) + 1e-6)
                        ein = 0.5 * (ein_a + ein_b)
                        gain_raw[i] = math.log(
                            (float(np.median(e_out)) + 1e-5) / (float(np.median(ein)) + 1e-5)
                        )
                        if len(ein_a) >= 2:
                            a_in, _ = _replicated_channel_log_dev(ein_a, ein_b)
                            d_in = float(np.quantile(a_in, 0.90))

                if len(mu_a) == c_out:
                    aligned = True
                    a_c, signed_a_c = _replicated_channel_log_dev(e_a, e_b)
                    # First-onset dispersion innovation suppresses downstream echoes.
                    disp_raw[i] = max(0.0, float(np.quantile(a_c, 0.90)) - 0.7 * d_in)

        if sp is not None and len(sp.w_abs_u) == c_out:
            wdisp_raw[i] = sp.w_disp
            wspike_raw[i] = sp.w_spike
            wgain_raw[i] = sp.w_med_log_rms
            erase_raw[i] = sp.zero_col_frac
            if aligned:
                ch_out = a_c + 0.60 * sp.w_abs_u + 0.25 * sp.w_spike_c
                # Prefer stronger replicated shift for directional sign, with weight RMS fallback.
                ch_signed = np.where(np.abs(signed_a_c) >= np.abs(sp.w_signed_u), signed_a_c, sp.w_signed_u)
            else:
                ch_out = sp.w_abs_u + 0.25 * sp.w_spike_c
                ch_signed = sp.w_signed_u
        elif has_act:
            ch_out = a_c
            ch_signed = signed_a_c
        else:
            continue

        roles[i] = (target.role_key, target.peer_group)
        groups[i] = target.peer_group
        measured.append((i, target, ch_out, ch_signed, aligned, sp.zero_col_frac if sp else 0.0))

    if not measured:
        return []

    z_gain, gain_dev = _hierarchical_peer_zscores(gain_raw, roles, groups, floor=0.25, two_sided=True)
    z_disp, _ = _hierarchical_peer_zscores(disp_raw, roles, groups, floor=0.25, two_sided=False)
    z_wdisp, _ = _hierarchical_peer_zscores(wdisp_raw, roles, groups, floor=0.25, two_sided=False)
    z_wspike, _ = _hierarchical_peer_zscores(wspike_raw, roles, groups, floor=0.35, two_sided=False)
    z_wgain, wgain_dev = _hierarchical_peer_zscores(
        wgain_raw, roles, groups, floor=0.25, two_sided=True, role_only=True
    )
    z_erase_raw, _ = _hierarchical_peer_zscores(erase_raw, roles, groups, floor=0.05, two_sided=False)

    scored: list[ScoredModule] = []
    for i, target, ch_out, ch_signed, aligned, z_col_frac in measured:
        zg = min(z_gain.get(i, 0.0), 12.0)
        zd = min(z_disp.get(i, 0.0), 12.0)
        zwd = min(z_wdisp.get(i, 0.0), 12.0)
        zws = min(z_wspike.get(i, 0.0), 6.0)
        zwg = min(z_wgain.get(i, 0.0), 10.0)
        ze = (
            min(z_erase_raw.get(i, 0.0), 10.0)
            if (ERASE_FRAC_MIN <= z_col_frac <= ERASE_FRAC_MAX and z_erase_raw.get(i, 0.0) >= ERASE_Z_MIN)
            else 0.0
        )
        total = zg + zd + 0.75 * zwd + 0.35 * zws + 0.65 * zwg + 0.80 * ze
        scored.append(
            ScoredModule(
                target=target,
                score=total,
                z_gain=zg,
                z_disp=zd,
                z_wdisp=zwd,
                z_wspike=zws,
                z_wgain=zwg,
                z_erase=ze,
                signed_gain_dev=gain_dev.get(i, 0.0),
                signed_wgain_dev=wgain_dev.get(i, 0.0),
                zero_col_frac=z_col_frac,
                channel_outlier=ch_out,
                channel_signed_delta=ch_signed,
                channel_aligned=aligned,
            )
        )
    scored.sort(key=lambda item: (-item.score, item.target.order))
    return scored


def _compute_prior_hint(
    signed_deltas: np.ndarray,
    signed_gain_dev: float,
    signed_wgain_dev: float,
    zero_col_frac: float,
    z_erase: float,
    is_outlier: bool,
) -> float:
    """Compute precision-invariant counter-scale directional prior x_prior = alpha - 1."""
    if is_outlier and len(signed_deltas) > 0:
        med = float(np.median(signed_deltas))
        if abs(med) >= HINT_LOG_DEV_MIN:
            return float(np.clip(math.exp(-med) - 1.0, -0.95, 3.0))
    if z_erase >= ERASE_Z_MIN and ERASE_FRAC_MIN <= zero_col_frac <= ERASE_FRAC_MAX:
        # Variance-restoring dropout compensation factor 1 / sqrt(1 - p_0) - 1.
        return float(np.clip((1.0 / math.sqrt(max(1.0 - zero_col_frac, 0.10))) - 1.0, 0.05, 1.5))
    if abs(signed_gain_dev) >= 0.85:
        return float(np.clip(math.exp(-signed_gain_dev) - 1.0, -0.90, 3.0))
    if abs(signed_wgain_dev) >= 0.85:
        return float(np.clip(math.exp(-signed_wgain_dev) - 1.0, -0.90, 3.0))
    return 0.0


def _fallback_blocks(
    tensors: list[tuple[str, tuple[int, ...]]],
    exclude_tensors: set[str],
    limit: int,
    seed: int,
    max_blocks: int,
) -> list[IndexBlock]:
    if limit <= 0 or max_blocks <= 0:
        return []
    eligible = [
        (name, sh, int(math.prod(sh)))
        for name, sh in tensors
        if name not in exclude_tensors and int(math.prod(sh)) > 0
    ]
    if not eligible:
        return []
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 41041]))
    chosen = [eligible[int(i)] for i in rng.permutation(len(eligible))[: min(max_blocks, len(eligible))]]
    remaining = int(limit)
    blocks: list[IndexBlock] = []
    for pos, (name, sh, numel) in enumerate(chosen):
        slots = len(chosen) - pos
        cap = remaining if slots == 1 else max(1, remaining // slots)
        size = min(numel, cap)
        if size <= 0 or size > remaining:
            continue
        start = int(rng.integers(0, numel - size + 1)) if numel > size else 0
        blocks.append(
            IndexBlock(name, sh, np.arange(start, start + size, dtype=np.int32), f"{name}[fallback]")
        )
        remaining -= size
        if remaining <= 0:
            break
    return blocks


def allocate_blocks(
    scored_modules: list[ScoredModule],
    tensors: list[tuple[str, tuple[int, ...]]],
    exclude_tensors: set[str],
    limit: int,
    seed: int,
    max_blocks: int = MAX_LOCALIZED_BLOCKS,
) -> list[IndexBlock]:
    """Allocate up to `max_blocks` strictly disjoint localized blocks within `limit`."""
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
        next_sc = scored_modules[idx_m + 1].score if (idx_m + 1) < len(scored_modules) else 0.0
        share = (
            0.70
            if (item.score >= 3.0 and item.score >= 1.8 * max(next_sc, 0.5))
            else (0.55 if item.score >= 2.5 else 0.40)
        )
        cap = (
            remaining
            if slots_left == 1
            else min(remaining, max(remaining // slots_left, int(remaining * share)))
        )
        if elems_per_ch > cap and elems_per_ch <= remaining:
            cap = elems_per_ch
        if elems_per_ch > cap:
            continue
        max_ch = min(c_out, cap // elems_per_ch)
        if max_ch < 1:
            continue

        order_ch = np.argsort(-item.channel_outlier, kind="stable")
        med_dev = float(np.median(item.channel_outlier))
        out_mask = item.channel_outlier >= max(OUTLIER_LOG_DEV_MIN, 2.0 * med_dev)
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
            cap2 = (
                rem_after
                if slots_after == 1
                else min(rem_after, max(rem_after // slots_after, int(rem_after * 0.35)))
            )
            max_ch2 = min(c_out - len(out_ch), cap2 // elems_per_ch)
            out_set = set(map(int, out_ch.tolist()))
            comp_ch = np.array(
                [int(c) for c in order_ch if int(c) not in out_set], dtype=np.int64
            )[:max_ch2]
            if (
                len(out_ch) >= 1
                and len(comp_ch) >= 1
                and (len(out_ch) + len(comp_ch)) * elems_per_ch <= remaining
            ):
                blocks.append(
                    IndexBlock(
                        t.tensor_name,
                        t.shape,
                        channel_flat_indices(t.shape, t.out_axis, out_ch),
                        f"{t.module_name}[outliers:{len(out_ch)}/{c_out}]",
                        item.score,
                        _compute_prior_hint(
                            item.channel_signed_delta[out_ch],
                            item.signed_gain_dev,
                            item.signed_wgain_dev,
                            item.zero_col_frac,
                            item.z_erase,
                            True,
                        ),
                    )
                )
                blocks.append(
                    IndexBlock(
                        t.tensor_name,
                        t.shape,
                        channel_flat_indices(t.shape, t.out_axis, comp_ch),
                        f"{t.module_name}[rest:{len(comp_ch)}/{c_out}]",
                        item.score * 0.9,
                        _compute_prior_hint(
                            item.channel_signed_delta[comp_ch],
                            item.signed_gain_dev,
                            item.signed_wgain_dev,
                            item.zero_col_frac,
                            item.z_erase,
                            False,
                        ),
                    )
                )
                remaining -= (len(out_ch) + len(comp_ch)) * elems_per_ch
                used_tensors.add(t.tensor_name)
                split_count += 1
                continue

        chosen_ch = order_ch[:max_ch]
        is_all = len(chosen_ch) == c_out
        blk = IndexBlock(
            t.tensor_name,
            t.shape,
            channel_flat_indices(t.shape, t.out_axis, chosen_ch),
            f"{t.module_name}[{'all' if is_all else f'top:{len(chosen_ch)}/{c_out}'}]",
            item.score,
            _compute_prior_hint(
                item.channel_signed_delta[chosen_ch],
                item.signed_gain_dev,
                item.signed_wgain_dev,
                item.zero_col_frac,
                item.z_erase,
                not is_all,
            ),
        )
        blocks.append(blk)
        remaining -= blk.numel
        used_tensors.add(t.tensor_name)

    if len(blocks) < min(2, target_n) and remaining > 0:
        blocks.extend(
            _fallback_blocks(tensors, used_tensors, remaining, seed, min(2, target_n) - len(blocks))
        )
    return blocks


class CoupledBlockAdapter:
    """Multiplicative coordinate adapter on disjoint blocks + optional zero-cost parent coupling."""

    def __init__(
        self,
        blocks: list[IndexBlock],
        originals: dict[str, np.ndarray],
        seed: int,
        base_ctx: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    ):
        self.blocks = list(blocks)
        self.base_ctx = dict(base_ctx) if base_ctx else {}
        self.has_coupling = bool(self.base_ctx)
        self.coupling_idx = len(self.blocks) if self.has_coupling else -1
        self.dim = len(self.blocks) + (1 if self.has_coupling else 0)
        self.box_lo = np.array(
            [BOX_MIN] * len(self.blocks) + ([COUPLING_MIN] if self.has_coupling else []),
            dtype=np.float64,
        )
        self.box_hi = np.array(
            [BOX_MAX] * len(self.blocks) + ([COUPLING_MAX] if self.has_coupling else []),
            dtype=np.float64,
        )

        self._orig_slices: list[np.ndarray] = []
        self._zero_dirs: list[np.ndarray | None] = []
        self._dtypes: dict[str, np.dtype] = {}
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 41042]))

        for blk in self.blocks:
            orig = np.asarray(originals[blk.tensor_name])
            self._dtypes[blk.tensor_name] = orig.dtype
            sl = orig.ravel()[blk.flat_indices].astype(np.float64, copy=True)
            self._orig_slices.append(sl)
            if float(np.max(np.abs(sl))) == 0.0:
                zdir = rng.choice(np.array([-1.0, 1.0]), size=len(sl))
                self._zero_dirs.append(zdir * ZERO_BLOCK_SCALE)
            else:
                self._zero_dirs.append(None)

        self._parent_base: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.dtype]] = {}
        for name, (ids, vals) in self.base_ctx.items():
            orig = np.asarray(originals[name])
            ids_i32 = np.asarray(ids, dtype=np.int32)
            o_sl = orig.ravel()[ids_i32].astype(np.float64)
            delta = np.asarray(vals, dtype=np.float64) - o_sl
            self._parent_base[name] = (ids_i32, o_sl, delta, orig.dtype)

    def clip_coords(self, x: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(x, dtype=np.float64), self.box_lo, self.box_hi)

    def to_edits(self, x: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
        vec = np.asarray(x, dtype=np.float64)
        if vec.shape != (self.dim,) or not np.isfinite(vec).all():
            return None
        edits: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        if self.has_coupling:
            scale = 1.0 + float(vec[self.coupling_idx])
            if abs(scale) > 1e-9:
                for name, (ids, o_sl, delta, dtype) in self._parent_base.items():
                    cand = np.clip(o_sl + scale * delta, -SAFE_CLIP_BOUND, SAFE_CLIP_BOUND)
                    if not np.isfinite(cand).all():
                        return None
                    vals = cand.astype(dtype)
                    if vals.size and np.max(np.abs(vals.astype(np.float32))) > VALUE_BOUND:
                        return None
                    mask = vals != o_sl.astype(dtype)
                    if np.any(mask):
                        edits[name] = (ids[mask], vals[mask])

        grouped: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        for j, blk in enumerate(self.blocks):
            c = float(vec[j])
            if abs(c) <= 1e-12:
                continue
            o_sl = self._orig_slices[j]
            zdir = self._zero_dirs[j]
            cand = (c * zdir) if zdir is not None else ((1.0 + c) * o_sl)
            cand = np.clip(cand, -SAFE_CLIP_BOUND, SAFE_CLIP_BOUND)
            if not np.isfinite(cand).all():
                return None
            dtype = self._dtypes[blk.tensor_name]
            vals = cand.astype(dtype)
            if vals.size and np.max(np.abs(vals.astype(np.float32))) > VALUE_BOUND:
                return None
            mask = vals != o_sl.astype(dtype)
            if np.any(mask):
                grouped.setdefault(blk.tensor_name, []).append((blk.flat_indices[mask], vals[mask]))

        for name, pieces in grouped.items():
            if len(pieces) == 1:
                edits[name] = pieces[0]
            else:
                all_ids = np.concatenate([p[0] for p in pieces])
                all_vals = np.concatenate([p[1] for p in pieces])
                order = np.argsort(all_ids)
                edits[name] = (all_ids[order], all_vals[order])
        return edits


class MpSubTrustRegion:
    """Momentum p-Dimensional Subspace Trust-Region ZO controller (arXiv:2609.07666v1, Alg. 1).

    Maintains:
      - momentum vector m_k from the most recent accepted step
      - trust-region radius Delta_k in [delta_min, delta_max]
      - orthonormal p-dimensional subspace frame D_k = [d_1, ..., d_p]
      - predicted-vs-actual gain agreement ratio rho_k = (f^+ - f_0) / pred_k
    """

    def __init__(
        self,
        dim: int,
        seed: int,
        p: int = MPSUB_P,
        delta_init: float = MPSUB_DELTA_INIT,
        delta_min: float = MPSUB_DELTA_MIN,
        delta_max: float = MPSUB_DELTA_MAX,
        gamma_expand: float = MPSUB_GAMMA_EXPAND,
        gamma_contract: float = MPSUB_GAMMA_CONTRACT,
        eta: float = MPSUB_ETA,
        init_prior: np.ndarray | None = None,
    ):
        self.dim = int(dim)
        self.p = max(1, min(int(p), self.dim))
        self.delta_init = float(np.clip(delta_init, delta_min, delta_max))
        self.delta = self.delta_init
        self.delta_min = float(delta_min)
        self.delta_max = float(delta_max)
        self.gamma_expand = float(gamma_expand)
        self.gamma_contract = float(gamma_contract)
        self.eta = float(eta)
        self.rng = np.random.default_rng(np.random.SeedSequence([int(seed), 41043]))
        self.momentum = np.zeros(self.dim, dtype=np.float64)
        self.init_prior = (
            np.asarray(init_prior, dtype=np.float64).copy()
            if init_prior is not None and float(np.linalg.norm(init_prior)) > 1e-9
            else None
        )
        self._prior_used = False
        self._axis_cursor = 0

    def _unit_random_orth(self, basis: list[np.ndarray]) -> np.ndarray:
        for _ in range(16):
            v = self.rng.normal(size=self.dim)
            for b in basis:
                v = v - float(np.dot(b, v)) * b
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-8:
                return v / nrm
        # Deterministic fallback orthogonal vector
        for j in range(self.dim):
            v = np.zeros(self.dim, dtype=np.float64)
            v[j] = 1.0
            for b in basis:
                v = v - float(np.dot(b, v)) * b
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-8:
                return v / nrm
        e0 = np.zeros(self.dim, dtype=np.float64)
        e0[0] = 1.0
        return e0

    def _next_coord_orth(self, basis: list[np.ndarray]) -> np.ndarray | None:
        while self._axis_cursor < self.dim:
            j = self._axis_cursor
            self._axis_cursor += 1
            v = np.zeros(self.dim, dtype=np.float64)
            v[j] = 1.0
            for b in basis:
                v = v - float(np.dot(b, v)) * b
            nrm = float(np.linalg.norm(v))
            if nrm > 0.20:
                return v / nrm
        return None

    def build_frame(self) -> np.ndarray:
        """Construct orthonormal subspace frame D_k of shape (dim, p)."""
        cols: list[np.ndarray] = []
        m_norm = float(np.linalg.norm(self.momentum))
        if m_norm > 1e-12:
            cols.append(self.momentum / m_norm)
        elif self.init_prior is not None and not self._prior_used:
            self._prior_used = True
            cols.append(self.init_prior / float(np.linalg.norm(self.init_prior)))
        else:
            c = self._next_coord_orth(cols)
            cols.append(c if c is not None else self._unit_random_orth(cols))

        while len(cols) < self.p:
            c = self._next_coord_orth(cols)
            cols.append(c if c is not None else self._unit_random_orth(cols))

        return np.column_stack(cols)  # shape (dim, p)

    def trial_step(
        self,
        x: np.ndarray,
        frame: np.ndarray,
        g_sub: np.ndarray,
        clip_fn,
    ) -> tuple[np.ndarray, float]:
        """Compute MpSub linear trust-region maximization trial iterate x^+ and pred_k."""
        gn = float(np.linalg.norm(g_sub))
        if gn <= 1e-12:
            return x.copy(), 0.0
        s_sub = self.delta * (g_sub / gn)
        x_trial = clip_fn(x + frame @ s_sub)
        actual_sub = frame.T @ (x_trial - x)
        pred = float(np.dot(g_sub, actual_sub))
        return x_trial, max(0.0, pred)

    def update_state(
        self,
        x_old: np.ndarray,
        f_old: float,
        x_win: np.ndarray,
        f_win: float,
        rho: float | None,
        all_flat_tie: bool,
    ) -> tuple[np.ndarray, float, bool]:
        """Apply MpSub Alg. 1 Step 4a (acceptance & momentum) and Step 4b (radius adaptation)."""
        accepted = math.isfinite(f_win) and (f_win > f_old)
        if accepted:
            step = x_win - x_old
            if float(np.linalg.norm(step)) > 1e-12:
                self.momentum = step
            x_new, f_new = x_win.copy(), float(f_win)
        else:
            x_new, f_new = x_old.copy(), float(f_old)

        # Avoid premature contraction while still scanning fresh initial blocks at origin.
        pre_discovery = (
            float(np.linalg.norm(self.momentum)) <= 1e-12
            and self._axis_cursor < self.dim
        )
        contract_floor = max(self.delta_min, 0.5 * self.delta_init) if pre_discovery else self.delta_min

        if rho is not None and math.isfinite(rho):
            if rho >= self.eta:
                self.delta = min(self.delta_max, self.delta * self.gamma_expand)
            elif accepted:
                self.delta = max(contract_floor, self.delta * 0.85)
            else:
                self.delta = max(contract_floor, self.delta * self.gamma_contract)
        elif all_flat_tie and not accepted:
            # Flat discrete plateau (e.g. classification accuracy ties): expand to resolve.
            self.delta = min(self.delta_max, self.delta * self.gamma_expand)
        elif accepted:
            self.delta = min(self.delta_max, self.delta * self.gamma_expand)
        else:
            self.delta = max(contract_floor, self.delta * self.gamma_contract)

        return x_new, f_new, accepted


def screening_guard_accepts(
    cand_gain: float,
    cand_se: float,
    parent_gain: float,
    parent_se: float,
    composed: bool,
) -> bool:
    """Scalar paired-SE guard protecting intact controls and strong parent leaders."""
    if not math.isfinite(cand_gain) or cand_gain <= 0.0:
        return False
    se_c = float(cand_se) if (cand_se is not None and math.isfinite(cand_se)) else 0.0
    se_p = float(parent_se) if (parent_se is not None and math.isfinite(parent_se)) else 0.0

    if parent_gain <= 0.0:
        return True if se_c <= 0.0 else (cand_gain > EMPTY_LEADER_Z_MIN * se_c)

    if composed:
        margin = max(COMPOSED_REL_GAIN_MIN * abs(parent_gain), COMPOSED_SE_GAIN_MULT * max(se_c, se_p))
        if cand_gain <= parent_gain + margin:
            return False
        return True if se_c <= 0.0 else (cand_gain > COMPOSED_Z_MIN * se_c)

    margin = max(STANDALONE_REL_GAIN_MIN * abs(parent_gain), STANDALONE_SE_GAIN_MULT * max(se_c, se_p))
    if cand_gain <= parent_gain + margin:
        return False
    return True if se_c <= 0.0 else (cand_gain > STANDALONE_Z_MIN * se_c)


def _spread(indices: np.ndarray, count: int) -> np.ndarray:
    arr = np.asarray(indices)
    if len(arr) <= count:
        return arr
    return arr[np.linspace(0, len(arr) - 1, count, dtype=int)]


def mpsub_refine(ep, seed: int, confirm_reserve: int = 1) -> dict:
    """Residual-budget refinement: Structural-Onset Localization + Scalar MpSub Trust-Region ZO."""
    rem = ep.cap - confirm_reserve - ep.passes
    time_rem = float(ep.api.usage().get("time_remaining_sec", 1500.0))
    if rem < MIN_RESIDUAL_BUDGET or time_rem < TIME_RESERVE_STAGE_SEC or len(ep.fit) < 4:
        return {"ran": False, "reason": "insufficient_residual_budget", "rem": int(rem)}

    parent_leader = ep.leader.copy() if ep.leader else {}
    parent_gain = float(ep.best[0]) if parent_leader else 0.0
    parent_se = float(getattr(ep, "best_se", 0.0)) if parent_leader else 0.0

    rem_edit = ep.limit - edits_size(parent_leader)
    if parent_leader and rem_edit >= max(64, int(0.20 * ep.limit)):
        base_ctx, base_gain, base_se, composed = parent_leader, parent_gain, parent_se, True
        edit_budget, exclude_tensors = rem_edit, set(base_ctx.keys())
    else:
        base_ctx, base_gain, base_se, composed = {}, 0.0, 0.0, False
        edit_budget, exclude_tensors = ep.limit, set()

    if edit_budget <= 0:
        return {"ran": False, "reason": "no_edit_budget"}

    targets = candidate_modules(ep.info, exclude_tensors=exclude_tensors)
    tensor_specs = [(t["name"], tuple(int(s) for s in t["shape"])) for t in ep.info.get("tensors", [])]
    if not targets:
        return {"ran": False, "reason": "no_candidate_modules"}

    # --- Stage 1: 0-call Structural + 2-call Replicated Activation-Onset Localization ---
    has_var_lengths = "lengths" in ep.info.get("dev_fields", {})
    if has_var_lengths:
        # 1 example per read prevents cross-utterance length mismatch on 3D Conv1d/GroupNorm stats.
        fit_sub = _spread(ep.fit, min(2, len(ep.fit)))
        idx_a, idx_b = fit_sub[:1], fit_sub[1:2]
    else:
        n_diag = (
            8
            if ep.objective in ("asr", "audio_reconstruction")
            else (16 if ep.objective in ("segmentation", "depth", "reconstruction", "denoising") else 32)
        )
        fit_sub = _spread(ep.fit, min(n_diag, len(ep.fit)))
        idx_a, idx_b = fit_sub[::2], fit_sub[1::2]

    if len(idx_a) == 0 or len(idx_b) == 0:
        return {"ran": False, "reason": "insufficient_fit_examples"}

    diag_model = "edited" if base_ctx else "original"
    ep.install(base_ctx)
    read_req = {
        "type": "read",
        "model": diag_model,
        "modules": [t.module_name for t in targets],
        "module_inputs": True,
        "outputs": False,
        "reduce": "channel_stats",
    }
    _, stats_a = ep.call(read_req, idx_a, reserve=confirm_reserve + 2)
    _, stats_b = ep.call(read_req, idx_b, reserve=confirm_reserve + 1)
    diag_calls = 2

    b_zo = ep.cap - confirm_reserve - ep.passes
    if b_zo < 2:
        return {"ran": True, "diag_calls": diag_calls, "zo_evals": 0, "reason": "no_zo_budget"}

    scored = score_structural_onset(targets, stats_a, stats_b, orig_loader=ep.orig)
    k_max = min(MAX_LOCALIZED_BLOCKS, max(2, b_zo // 2))
    blocks = allocate_blocks(scored, tensor_specs, exclude_tensors, edit_budget, seed, max_blocks=k_max)
    if not blocks:
        return {"ran": True, "diag_calls": diag_calls, "zo_evals": 0, "reason": "no_blocks"}

    needed = {b.tensor_name for b in blocks} | set(base_ctx.keys())
    originals = {name: ep.orig(name) for name in needed}
    adapter = CoupledBlockAdapter(blocks, originals, seed, base_ctx=base_ctx if composed else None)
    dim = adapter.dim

    _safe_log(
        ep,
        "round_00041_localization",
        composed=composed,
        has_coupling=adapter.has_coupling,
        base_gain=base_gain,
        diag_calls=diag_calls,
        zo_budget=b_zo,
        var_lengths=has_var_lengths,
        hooked_modules=len(targets),
        scored_modules=len(scored),
        top_modules=[
            {
                "module": s.target.module_name,
                "role": s.target.role_key,
                "score": round(s.score, 4),
                "z_gain": round(s.z_gain, 4),
                "z_disp": round(s.z_disp, 4),
                "z_wdisp": round(s.z_wdisp, 4),
                "z_wspike": round(s.z_wspike, 4),
                "z_wgain": round(s.z_wgain, 4),
                "z_erase": round(s.z_erase, 4),
                "aligned": s.channel_aligned,
            }
            for s in scored[:6]
        ],
        blocks=[
            {"label": b.label, "tensor": b.tensor_name, "numel": b.numel, "hint_x": round(b.prior_hint_x, 4)}
            for b in blocks
        ],
        total_block_params=sum(b.numel for b in blocks),
    )

    # --- Stage 2: Scalar-Only MpSub Momentum Subspace Trust-Region ZO ---
    score_cache: dict[str, tuple[float, float, float]] = {}
    base_digest = edits_digest(base_ctx)
    base_nll = float(-ep.best[1]) if composed else base_se
    score_cache[base_digest] = (base_gain, base_se, base_nll)
    distinct_digests: set[str] = set()
    zo_evals = 0
    cache_hits = 0
    tied_pairs = 0

    best_zo_gain, best_zo_se, best_zo_nll = base_gain, base_se, base_nll
    best_zo_edits, best_zo_label = base_ctx, "base"

    def can_spend() -> bool:
        if ep.passes >= ep.cap - confirm_reserve:
            return False
        return float(ep.api.usage().get("time_remaining_sec", 1500.0)) >= TIME_RESERVE_CALL_SEC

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
        if math.isfinite(gain) and (
            gain > best_zo_gain or (gain == best_zo_gain and nll_val < best_zo_nll)
        ):
            best_zo_gain, best_zo_se, best_zo_nll = gain, se_val, nll_val
            best_zo_edits, best_zo_label = combined, label
        return gain, se_val

    prior_vec = np.zeros(dim, dtype=np.float64)
    for j, blk in enumerate(blocks):
        prior_vec[j] = blk.prior_hint_x

    ctrl = MpSubTrustRegion(
        dim=dim,
        seed=seed,
        p=MPSUB_P,
        init_prior=prior_vec if float(np.linalg.norm(prior_vec)) > 0.2 else None,
    )
    x = np.zeros(dim, dtype=np.float64)
    inc_gain = base_gain
    tried_landmarks: list[set[str]] = [set() for _ in range(dim)]

    try:
        from solve import BudgetStop as _BudgetStop
    except ImportError:
        class _BudgetStop(Exception):
            pass

    def try_landmark(j: int, tag: str, target_val: float) -> bool:
        nonlocal x, inc_gain
        if j >= len(blocks) or tag in tried_landmarks[j] or not can_spend():
            return False
        if abs(target_val - x[j]) <= 0.08:
            return False
        tried_landmarks[j].add(tag)
        x_try = x.copy()
        x_try[j] = float(np.clip(target_val, adapter.box_lo[j], adapter.box_hi[j]))
        g_try, _ = eval_coords(x_try, f"mpsub_b{j}_{tag}")
        if math.isfinite(g_try) and g_try > inc_gain:
            step = x_try - x
            if float(np.linalg.norm(step)) > 1e-12:
                ctrl.momentum = step
            x, inc_gain = x_try, g_try
            return True
        return False

    tr_iters = 0
    tr_accepts = 0
    try:
        # Phase 2A: Optional 1-call structural/activation counter-scale warm-start.
        if float(np.max(np.abs(prior_vec))) >= 0.40 and b_zo >= 4 and can_spend():
            x_prior = adapter.clip_coords(prior_vec)
            g_prior, _ = eval_coords(x_prior, "mpsub_prior_warm")
            if math.isfinite(g_prior) and g_prior > inc_gain:
                ctrl.momentum = x_prior - x
                x, inc_gain = x_prior, g_prior
            elif adapter.has_coupling and b_zo >= 7 and can_spend():
                x_dec = x_prior.copy()
                x_dec[adapter.coupling_idx] = -1.0
                g_dec, _ = eval_coords(x_dec, "mpsub_prior_decoupled")
                if math.isfinite(g_dec) and g_dec > inc_gain:
                    ctrl.momentum = x_dec - x
                    x, inc_gain = x_dec, g_dec

        # Phase 2B: Main MpSub Trust-Region Loop (arXiv:2609.07666v1, Alg. 1).
        for it in range(1, 24):
            if not can_spend():
                break
            evals_before = zo_evals
            tr_iters += 1

            frame = ctrl.build_frame()  # (dim, p) orthonormal
            p_cur = frame.shape[1]
            g_sub = np.zeros(p_cur, dtype=np.float64)
            probes: list[tuple[np.ndarray, float]] = []
            all_flat_tie = True

            for i_dir in range(p_cur):
                if not can_spend():
                    break
                d_vec = frame[:, i_dir]
                xp = adapter.clip_coords(x + ctrl.delta * d_vec)
                xm = adapter.clip_coords(x - ctrl.delta * d_vec)
                step_p = float(np.linalg.norm(xp - x))
                step_m = float(np.linalg.norm(xm - x))

                fp = eval_coords(xp, f"mpsub_k{it}_d{i_dir}_p")[0] if step_p > 1e-6 else inc_gain
                if step_p > 1e-6 and math.isfinite(fp):
                    probes.append((xp, fp))
                    if fp != inc_gain:
                        all_flat_tie = False

                fm = (
                    eval_coords(xm, f"mpsub_k{it}_d{i_dir}_m")[0]
                    if (can_spend() and step_m > 1e-6)
                    else -math.inf
                )
                if step_m > 1e-6 and math.isfinite(fm):
                    probes.append((xm, fm))
                    if fm != inc_gain:
                        all_flat_tie = False

                span = float(np.linalg.norm(xp - xm))
                if math.isfinite(fp) and math.isfinite(fm) and span > 1e-6:
                    if fp == fm:
                        tied_pairs += 1
                    g_sub[i_dir] = (fp - fm) / span
                elif math.isfinite(fp) and step_p > 1e-6:
                    g_sub[i_dir] = (fp - inc_gain) / step_p
                elif math.isfinite(fm) and step_m > 1e-6:
                    g_sub[i_dir] = (inc_gain - fm) / step_m

            best_probe_x, best_probe_f = x.copy(), -math.inf
            for px, pf in probes:
                if pf > best_probe_f:
                    best_probe_x, best_probe_f = px, pf

            # Trust-region trial step x^+ = clip(x + Delta * D_k g_k / ||g_k||_2).
            x_trial, pred_k = ctrl.trial_step(x, frame, g_sub, adapter.clip_coords)
            rho_k: float | None = None
            f_trial = -math.inf
            if pred_k > 1e-12 and float(np.linalg.norm(x_trial - x)) > 1e-4:
                # Avoid burning a forward call if trial step coincides with an already-scored probe.
                near_probe = None
                for px, pf in probes:
                    if float(np.linalg.norm(x_trial - px)) <= MPSUB_PROBE_REUSE_TOL:
                        near_probe = (px, pf)
                        break
                if near_probe is not None:
                    x_trial, f_trial = near_probe
                    rho_k = (f_trial - inc_gain) / max(pred_k, 1e-12)
                elif can_spend():
                    f_trial, _ = eval_coords(x_trial, f"mpsub_k{it}_tr")
                    if math.isfinite(f_trial):
                        rho_k = (f_trial - inc_gain) / max(pred_k, 1e-12)
                        if f_trial != inc_gain:
                            all_flat_tie = False

            if math.isfinite(f_trial) and f_trial >= best_probe_f:
                x_win, f_win = x_trial, f_trial
            else:
                x_win, f_win = best_probe_x, best_probe_f

            all_flat_tie = len(probes) > 0 and all_flat_tie
            x_prev = x.copy()
            x, inc_gain, accepted = ctrl.update_state(x, inc_gain, x_win, f_win, rho_k, all_flat_tie)
            if accepted:
                tr_accepts += 1
                # Targeted 1-call fault-landmark continuation on the dominant moving block.
                delta_x = x[: len(blocks)] - x_prev[: len(blocks)]
                if len(delta_x) > 0:
                    dom_j = int(np.argmax(np.abs(delta_x)))
                    if delta_x[dom_j] < -0.15 and x[dom_j] < -0.20:
                        exc_ok = try_landmark(dom_j, "excise", -1.0)
                        if exc_ok or (dom_j < 2 and (ep.cap - confirm_reserve - ep.passes) >= 5):
                            try_landmark(dom_j, "sign_flip", -2.0)
                    elif delta_x[dom_j] > 0.25 and x[dom_j] > 0.45:
                        try_landmark(dom_j, "boost4", 3.0)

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
        ep.name = "round00041:" + best_zo_label
        ep.best = (best_zo_gain, -best_zo_nll, -edits_size(best_zo_edits))
        ep.best_se = best_zo_se
        adopted = True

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
        "tr_iters": tr_iters,
        "tr_accepts": tr_accepts,
        "final_delta": round(ctrl.delta, 4),
        "parent_gain": parent_gain,
        "best_zo_gain": best_zo_gain,
        "best_zo_se": best_zo_se,
        "adopted": adopted,
        "leader": ep.name,
    }
    _safe_log(ep, "round_00041_mpsub_done", **summary_out)
    return summary_out


def run_round_00041(api, seed: int = 1, max_passes: int = MAX_PASSES_HARD) -> dict:
    """Frozen parent `moment-zo` policy + residual-budget Structural-Onset MpSub stage."""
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
        "round_00041_config",
        method="moment_plus_structural_onset_mpsub",
        track="structure_informed_zo",
        primary_sources=[
            "https://arxiv.org/abs/2609.07666",
            "https://arxiv.org/abs/2611.34612",
        ],
        max_localized_blocks=MAX_LOCALIZED_BLOCKS,
        mpsub_p=MPSUB_P,
        mpsub_delta_init=MPSUB_DELTA_INIT,
        mpsub_delta_bounds=[MPSUB_DELTA_MIN, MPSUB_DELTA_MAX],
        mpsub_gamma=[MPSUB_GAMMA_CONTRACT, MPSUB_GAMMA_EXPAND],
        mpsub_eta=MPSUB_ETA,
        box=[BOX_MIN, BOX_MAX],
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

        # --- Round 00041 single change: Residual-budget Structural-Onset MpSub ---
        confirm_reserve = (
            max(1, (len(ep.check) + 383) // 384)
            if getattr(ep, "shot_quality", 0) > max(ep.best[0], 0)
            else 1
        )
        mpsub_refine(ep, seed=seed, confirm_reserve=confirm_reserve)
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
