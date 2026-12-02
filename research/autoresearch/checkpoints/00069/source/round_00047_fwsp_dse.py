"""Round 00047 challenger: FWSP-O1 Anomaly Localization + Elastic-Leader Extrapolation Direct Search (FWSP-DSE).

Single coherent change on top of frozen parent `baselines/zo/moment-zo.pyz`:
Preserves all 18 parent modules and the parent's full interface, BN moment/margin, structural,
and head-refit pipeline verbatim. Whenever >= 2 pre-confirmation forward passes remain inside
the strict 49-call ceiling (with >= 25 s remaining and >= 2 fit/screen/check examples), runs
one residual-budget refinement stage combining two fresh primary 2026 sources:

  1. FWSP Reference-Free Static Anomaly Scan + Operator O1 Magnitude-Box Projection
     + Active-State Replicated Activation Localization
     (Lin Yao, "Do We Really Need an LLM for Weight-Space Programming? A Unified Forward-Only
     Optimization Framework and Its Capability Boundaries", arXiv:2611.34612v2, Nov 2026,
     Sec. 3.2; BF16-rounding precision control per Aluguvelly, arXiv:2611.23615):
     - 0-call BF16-invariant static scan across parameterized Conv/Linear/Conv1D/Norm/weight-norm
       modules computing FWSP's single-weight spike ratio rho_k = max|W_k|/med|W_k|, row-norm
       ratio eta_k, cross-layer anomaly score S_anom(k), peer-role layer log-RMS shift z_{w-rms},
       and exact-zero input-column erasure fraction z_{zero_col}.
     - When a clear sparse single-weight spike is detected (rho_k / med(rho) >= 3.5 and rho_k >= 12),
       evaluates FWSP Operator O1 minimum-Frobenius clipping W* = Clip(W, -tau*med|W|, +tau*med|W|)
       in 1 forward pass.
     - When >= 6 pre-confirmation calls remain, issues 2 charged `fit` `channel_stats` reads
       WITH `ep.leader` active (`model="edited"` when composing, else `model="original"`), using
       n_diag=2 (1 example per half) on variable-length audio tasks to avoid Conv1d shape mismatch,
       and combines peer-role z-scores of input-to-output log-RMS gain, first-onset channel
       dispersion innovation, first-onset standardized DC/channel mean shift, and static cues.

  2. Reversible Elastic-Leader Block Parameterization (`ElasticLeaderAdapter`):
     - Always composes with an existing `ep.leader`, including budget-saturated (85-100% cap)
       token/readout leaders: partitions large 2D+ leaders into Core (top 75% by RMS-normalized
       |delta| + all 1D/bias entries) and Tail (bottom 25%) at 0 extra parameter cost, and
       provides strictly reversible on-demand Tail release (<= 15% of edit cap, dropping 0
       entries whenever internal coordinates are zero) so localized Norm gates and internal
       blocks compose cleanly within the hard 3% edit cap.

  3. Scalar-Only Extrapolation-Based Direct Search (DSE)
     (A. Palmieri, F. Rinaldi & S. Shashaani, "Extrapolation-based Direct Search for Nonsmooth
     Stochastic Zeroth-Order Optimization", arXiv:2607.29408v1, Jul 2026, Alg. 1 & Alg. 2):
     - Driven strictly by scalar paired screening gains & SEs (`evaluate(model="both")` on
       `ep.screen`, cached by canonical edit SHA-256 digest).
     - Polls structured localized axes followed by uniform unit-sphere / active-subspace
       directions using DSE Algorithm 2's opportunistic extrapolating line search
       (delta_i = gamma^{-i} delta_0 with gamma=0.5, i_bar=2, p=2), naturally traversing fault
       landmarks (0.5x, excision 0x, sign-flip -1x, 2x-3x boosts, 50%/100% tail suppression),
       with DSE contraction on real losses, tie-expansion on discrete accuracy plateaus, and a
       1-call collinear quadratic polish when a peak is bracketed.
     - Guarded by a strict scalar paired-SE screening gate before the parent's unmodified single
       locked `> 2 * SE` confirmation on untouched `ep.check`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from math import prod
import re
from typing import Callable

import numpy as np


MAX_WEIGHT_ABS = 9984.0
MIN_REMAINING_SEC = 25.0
MAX_STATIC_MODULES = 220
MAX_STATIC_ELEMENTS = 24_000_000
MAX_DIAG_MODULES = 96

# Frozen DSE (arXiv:2607.29408v1 Alg. 1-2) constants — identical for every task.
DSE_GAMMA = 0.5
DSE_DELTA0 = 0.5
DSE_DELTA_MIN = 0.0625
DSE_DELTA_MAX = 2.0
DSE_MAX_EXTRAP = 2  # Tests delta_0, 2*delta_0, 4*delta_0 (0.5 -> 1.0 -> 2.0).
DSE_ORDER_P = 2.0


def sparse(original: np.ndarray, candidate: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    values = np.clip(np.asarray(candidate, dtype=original.dtype), -1e4, 1e4)
    if values.shape != original.shape or not np.isfinite(values).all():
        return None
    indices = np.flatnonzero(values.ravel() != original.ravel()).astype(np.int32)
    return (indices, values.ravel()[indices]) if len(indices) else None


def size(edits: dict[str, tuple[np.ndarray, np.ndarray]]) -> int:
    return sum(len(item[0]) for item in edits.values())


def _make_tracked_episode(api, seed: int, max_passes: int):
    from adaptive import Episode

    class TrackedEpisode(Episode):
        """Exact parent Episode that also remembers the paired SE of `self.leader` (0 extra calls)."""

        def __init__(self, api_, seed_, max_passes_):
            super().__init__(api_, seed_, max_passes_)
            self.leader_se: float = 0.0

        def assess(self, label, edits):
            if not edits or size(edits) > self.limit:
                return None
            self.install(edits)
            s, _ = self.call(dict(type="evaluate", model="both"), self.screen)
            p = s["paired"]
            gain = p["difference_edited_minus_original"]
            se = float(p["standard_error"])
            value = (gain, -s["edited"].get("nll", se), -size(edits))
            self.log(
                "screen",
                proposal=label,
                gain=gain,
                se=se,
                edited=size(edits),
            )
            if gain > 0 and value > self.best:
                self.best, self.name, self.leader = value, label, edits
                self.leader_se = se
            return value

    return TrackedEpisode(api, seed, max_passes)


@dataclass(frozen=True)
class ModuleTarget:
    module_name: str
    kind: str
    kind_group: str
    role: str
    weight_name: str
    shape: tuple[int, ...]
    out_axis: int
    in_axis: int
    is_norm: bool
    is_weight_norm: bool
    order: int


@dataclass
class StaticModuleStats:
    target: ModuleTarget
    rho: float
    eta: float
    med_abs: float
    log_rms: float
    zero_col_frac: float
    channel_w_dev: np.ndarray
    s_anom: float = 1.0
    rho_ratio: float = 1.0
    z_w_rms: float = 0.0
    z_zero_col: float = 0.0


@dataclass
class LocalizedModule:
    target: ModuleTarget
    score: float
    static: StaticModuleStats
    z_gain: float
    z_disp: float
    z_mean: float
    delta_gain: float
    channel_score: np.ndarray
    channel_shift: np.ndarray


@dataclass(frozen=True)
class BlockSpec:
    label: str
    kind: str  # "leader_core", "leader_tail", "leader_all", "internal"
    tensor_name: str = ""
    bias_name: str = ""
    axis: int = 0
    indices: tuple[int, ...] = ()
    numel: int = 0
    hint: float = 0.0
    lo: float = -2.5
    hi: float = 4.0


def _peer_role(name: str) -> str:
    return re.sub(r"(?<=\.)\d+(?=\.|$)", "#", name)


def _kind_group(kind: str) -> str:
    kl = kind.lower()
    if "conv1d" in kl and kind == "Conv1D":
        return "linear"
    if "conv" in kl:
        return "conv"
    if "linear" in kl:
        return "linear"
    if "norm" in kl or "scale" in kl:
        return "norm"
    return "other"


def _robust_z_scores(values: np.ndarray, floor: float = 0.15) -> np.ndarray:
    if len(values) < 2:
        return np.zeros_like(values, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    med = float(np.median(v))
    mad = float(1.4826 * np.median(np.abs(v - med)))
    scale = max(mad, floor)
    return (v - med) / scale


def _group_robust_z(
    targets: list[ModuleTarget],
    values: np.ndarray,
    two_sided: bool = True,
    floor: float = 0.18,
) -> np.ndarray:
    """Hierarchical peer-role Median/MAD z-score with fallback to kind_group."""
    n = len(targets)
    out = np.zeros(n, dtype=np.float64)
    if n < 2:
        return out
    by_role: dict[tuple[str, tuple[int, ...]], list[int]] = {}
    by_group: dict[str, list[int]] = {}
    for idx, t in enumerate(targets):
        by_role.setdefault((t.role, t.shape), []).append(idx)
        by_group.setdefault(t.kind_group, []).append(idx)

    for idx, t in enumerate(targets):
        peers = by_role[(t.role, t.shape)]
        if len(peers) < 3:
            peers = by_group[t.kind_group]
        if len(peers) < 3:
            peers = list(range(n))
        pv = values[peers]
        med = float(np.median(pv))
        mad = float(1.4826 * np.median(np.abs(pv - med)))
        z = (float(values[idx]) - med) / max(mad, floor)
        out[idx] = abs(z) if two_sided else max(0.0, z)
    return out


def discover_module_targets(
    info: dict,
    shapes: dict[str, tuple[int, ...]],
) -> list[ModuleTarget]:
    """Enumerate parameterized Conv/Linear/Conv1D/Norm/weight-norm modules deterministically."""
    targets: list[ModuleTarget] = []
    for order, mod in enumerate(info.get("modules", [])):
        mname = mod["name"]
        kind = mod["type"]
        kg = _kind_group(kind)
        if kg == "other":
            continue
        wname = mname + ".weight"
        is_wn = False
        if wname not in shapes:
            gname = mname + ".parametrizations.weight.original0"
            if gname in shapes and kg == "conv":
                wname = gname
                is_wn = True
            else:
                continue
        shape = tuple(shapes[wname])
        if not shape or prod(shape) == 0:
            continue
        if kg == "norm":
            if len(shape) != 1 or shape[0] < 4:
                continue
            out_axis, in_axis = 0, 0
        elif is_wn:
            out_axis, in_axis = 0, 0
        elif kind == "Conv1D":
            if len(shape) != 2 or min(shape) < 2:
                continue
            out_axis, in_axis = 1, 0
        else:
            if len(shape) < 2 or shape[0] < 2:
                continue
            out_axis, in_axis = 0, 1
        targets.append(
            ModuleTarget(
                module_name=mname,
                kind=kind,
                kind_group=kg,
                role=_peer_role(mname),
                weight_name=wname,
                shape=shape,
                out_axis=out_axis,
                in_axis=in_axis,
                is_norm=(kg == "norm"),
                is_weight_norm=is_wn,
                order=order,
            )
        )
    if len(targets) > MAX_STATIC_MODULES:
        idx = np.unique(np.linspace(0, len(targets) - 1, MAX_STATIC_MODULES, dtype=int))
        targets = [targets[int(i)] for i in idx]
    return targets


def fwsp_static_scan(
    targets: list[ModuleTarget],
    get_weight: Callable[[str], np.ndarray],
) -> list[StaticModuleStats]:
    """Zero-call BF16-invariant FWSP Stage 1-2 static weight scan (arXiv:2611.34612v2 Sec. 3.2)."""
    stats: list[StaticModuleStats] = []
    scanned = 0
    for t in targets:
        n_el = prod(t.shape)
        if scanned + n_el > MAX_STATIC_ELEMENTS and len(stats) >= 16:
            continue
        w = np.asarray(get_weight(t.weight_name), dtype=np.float32)
        if not np.isfinite(w).all():
            continue
        scanned += n_el
        flat = np.abs(w.ravel())
        max_abs = float(flat.max()) if flat.size else 0.0
        if flat.size > 65536:
            step = max(1, flat.size // 65536)
            med_abs = float(np.median(flat[::step]))
        else:
            med_abs = float(np.median(flat)) if flat.size else 0.0
        rho = (max_abs / med_abs) if med_abs > 1e-5 else 1.0

        log_rms = float(np.log(np.sqrt(float(np.mean(w.astype(np.float64) ** 2))) + 1e-6))

        # Per-output-channel RMS and FWSP eta_k.
        if t.is_norm or t.is_weight_norm or w.ndim == 1:
            c_rms = np.abs(w.reshape(w.shape[0], -1)).mean(axis=1).astype(np.float64)
            zero_col_frac = 0.0
        else:
            w_out = np.moveaxis(w, t.out_axis, 0).reshape(w.shape[t.out_axis], -1)
            c_rms = np.sqrt(np.mean(w_out.astype(np.float64) ** 2, axis=1))
            w_in = np.moveaxis(w, t.in_axis, 0).reshape(w.shape[t.in_axis], -1)
            in_rms = np.sqrt(np.mean(w_in.astype(np.float64) ** 2, axis=1))
            in_med = float(np.median(in_rms))
            if in_med > 1e-5 and len(in_rms) >= 4:
                zero_col_frac = float(np.mean(in_rms <= 1e-4 * in_med))
            else:
                zero_col_frac = 0.0

        pos_c = c_rms[c_rms > 1e-7]
        med_c = float(np.median(pos_c)) if len(pos_c) else 0.0
        eta = (float(c_rms.max()) / med_c) if (med_c > 1e-6 and len(c_rms) >= 2) else 1.0
        log_c = np.log(np.maximum(c_rms, 1e-7))
        channel_w_dev = np.abs(_robust_z_scores(log_c, floor=0.18))

        stats.append(
            StaticModuleStats(
                target=t,
                rho=float(rho),
                eta=float(eta),
                med_abs=float(med_abs),
                log_rms=float(log_rms),
                zero_col_frac=float(zero_col_frac),
                channel_w_dev=channel_w_dev,
            )
        )

    if not stats:
        return []

    st_targets = [s.target for s in stats]
    rhos = np.array([s.rho for s in stats], dtype=np.float64)
    etas = np.array([s.eta for s in stats], dtype=np.float64)
    lrms = np.array([s.log_rms for s in stats], dtype=np.float64)
    zcols = np.array([s.zero_col_frac for s in stats], dtype=np.float64)

    z_w_rms = _group_robust_z(st_targets, lrms, two_sided=True, floor=0.20)
    z_zero_col = _group_robust_z(st_targets, zcols, two_sided=False, floor=0.05)

    # Compute peer-normalized FWSP S_anom(k) = max(rho_k / med(rho), eta_k / med(eta)).
    by_group: dict[str, list[int]] = {}
    for i, t in enumerate(st_targets):
        by_group.setdefault(t.kind_group, []).append(i)
    for i, s in enumerate(stats):
        peers = by_group[s.target.kind_group]
        if len(peers) < 3:
            peers = list(range(len(stats)))
        med_rho = max(float(np.median(rhos[peers])), 1.0)
        med_eta = max(float(np.median(etas[peers])), 1.0)
        rho_ratio = float(s.rho / med_rho)
        eta_ratio = float(s.eta / med_eta)
        s.rho_ratio = rho_ratio
        s.s_anom = max(rho_ratio, eta_ratio)
        s.z_w_rms = float(z_w_rms[i])
        s.z_zero_col = float(z_zero_col[i])
    return stats


def fwsp_o1_projection_edits(
    static_stats: list[StaticModuleStats],
    get_weight: Callable[[str], np.ndarray],
    limit: int,
    exclude_tensors: set[str] | None = None,
) -> tuple[str, dict[str, tuple[np.ndarray, np.ndarray]]] | None:
    """FWSP Operator O1: exact minimum-Frobenius magnitude-box clipping for sparse weight spikes.

    Fires ONLY on macroscopic peer-exceeding element spikes (rho_ratio >= 3.5 and rho >= 12.0),
    adapting threshold tau = max(8.0, 1.25 * peer_med_rho) so normal intact layers are never clipped.
    """
    excl = exclude_tensors or set()
    candidates = [
        s
        for s in static_stats
        if (not s.target.is_norm)
        and (s.target.weight_name not in excl)
        and s.rho_ratio >= 3.5
        and s.rho >= 12.0
        and s.med_abs > 1e-5
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda s: -s.rho_ratio)
    edits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    used = 0
    repaired_names: list[str] = []
    for s in candidates[:3]:
        peer_med_rho = s.rho / max(s.rho_ratio, 1e-6)
        tau = max(8.0, 1.25 * peer_med_rho)
        bound = min(MAX_WEIGHT_ABS, tau * s.med_abs)
        w = np.asarray(get_weight(s.target.weight_name))
        clipped = np.clip(w, -bound, bound).astype(w.dtype)
        part = sparse(w, clipped)
        if part is None:
            continue
        n_changed = len(part[0])
        # Only accept genuinely sparse spike clipping (<= 5% of that tensor and within budget).
        if n_changed > max(64, int(0.05 * w.size)) or used + n_changed > limit:
            continue
        edits[s.target.weight_name] = part
        used += n_changed
        repaired_names.append(s.target.module_name)
    if not edits:
        return None
    return ("FWSP-O1 clip " + ", ".join(repaired_names), edits)


def score_active_localization(
    static_stats: list[StaticModuleStats],
    pack_a: dict[str, np.ndarray] | None,
    pack_b: dict[str, np.ndarray] | None,
) -> list[LocalizedModule]:
    """Fuse 0-call FWSP static cues with 2-call active-state replicated activation statistics."""
    if not static_stats:
        return []
    targets = [s.target for s in static_stats]
    n = len(static_stats)
    raw_gain = np.zeros(n, dtype=np.float64)
    raw_disp = np.zeros(n, dtype=np.float64)
    raw_mean = np.zeros(n, dtype=np.float64)
    raw_d_in = np.zeros(n, dtype=np.float64)
    raw_d_out = np.zeros(n, dtype=np.float64)
    raw_dc_in = np.zeros(n, dtype=np.float64)
    raw_dc_out = np.zeros(n, dtype=np.float64)
    has_act = np.zeros(n, dtype=bool)
    ch_scores: list[np.ndarray] = []
    ch_shifts: list[np.ndarray] = []

    for i, st in enumerate(static_stats):
        t = st.target
        c_out = t.shape[t.out_axis]
        c_score = st.channel_w_dev.copy()
        c_shift = np.zeros(c_out, dtype=np.float64)

        if pack_a is not None and pack_b is not None:
            m = t.module_name
            keys = (f"{m}:in:mean", f"{m}:in:var", f"{m}:out:mean", f"{m}:out:var")
            if all(k in pack_a and k in pack_b for k in keys):
                im_a, iv_a, om_a, ov_a = (pack_a[k].astype(np.float64) for k in keys)
                im_b, iv_b, om_b, ov_b = (pack_b[k].astype(np.float64) for k in keys)
                if all(np.isfinite(arr).all() for arr in (im_a, iv_a, om_a, ov_a, im_b, iv_b, om_b, ov_b)):
                    has_act[i] = True
                    ei_a = np.sqrt(im_a**2 + np.maximum(iv_a, 0.0) + 1e-10)
                    ei_b = np.sqrt(im_b**2 + np.maximum(iv_b, 0.0) + 1e-10)
                    eo_a = np.sqrt(om_a**2 + np.maximum(ov_a, 0.0) + 1e-10)
                    eo_b = np.sqrt(om_b**2 + np.maximum(ov_b, 0.0) + 1e-10)

                    g_a = float(np.log((np.median(eo_a) + 1e-5) / (np.median(ei_a) + 1e-5)))
                    g_b = float(np.log((np.median(eo_b) + 1e-5) / (np.median(ei_b) + 1e-5)))
                    raw_gain[i] = 0.5 * (g_a + g_b)

                    # First-onset replicated channel log-RMS dispersion innovation.
                    def _rep_disp(ea: np.ndarray, eb: np.ndarray) -> tuple[float, np.ndarray]:
                        la = np.log(ea + 1e-5) - float(np.median(np.log(ea + 1e-5)))
                        lb = np.log(eb + 1e-5) - float(np.median(np.log(eb + 1e-5)))
                        same = (la * lb) > 0
                        rep = np.where(same, np.sign(la) * np.minimum(np.abs(la), np.abs(lb)), 0.0)
                        q90 = float(np.quantile(np.abs(rep), 0.90)) if rep.size else 0.0
                        return q90, rep

                    d_in, _ = _rep_disp(ei_a, ei_b)
                    d_out, rep_out = _rep_disp(eo_a, eo_b)
                    raw_d_in[i], raw_d_out[i] = d_in, d_out
                    raw_disp[i] = max(0.0, d_out - 0.70 * d_in)

                    # First-onset standardized DC & channel mean-shift (detects sign/mean shifts).
                    def _dc_shift(ma: np.ndarray, va: np.ndarray, mb: np.ndarray, vb: np.ndarray) -> tuple[float, np.ndarray]:
                        sa = np.sqrt(np.maximum(va, 0.0))
                        sb = np.sqrt(np.maximum(vb, 0.0))
                        fa = max(0.25 * float(np.median(sa)), 1e-5)
                        fb = max(0.25 * float(np.median(sb)), 1e-5)
                        ra = np.abs(ma) / np.maximum(sa, fa)
                        rb = np.abs(mb) / np.maximum(sb, fb)
                        dc = float(np.mean(np.minimum(ra, rb)))
                        ca = np.abs(ma - float(np.median(ma))) / max(float(np.median(sa)), 1e-5)
                        cb = np.abs(mb - float(np.median(mb))) / max(float(np.median(sb)), 1e-5)
                        return dc, np.minimum(ca, cb)

                    dc_in, _ = _dc_shift(im_a, iv_a, im_b, iv_b)
                    dc_out, ch_mu = _dc_shift(om_a, ov_a, om_b, ov_b)
                    raw_dc_in[i], raw_dc_out[i] = dc_in, dc_out
                    raw_mean[i] = max(0.0, dc_out - 0.70 * dc_in)

                    # Use activation channel scores when stats align with C_out (skips Conv1d [N,C,L]).
                    if len(rep_out) == c_out:
                        c_shift = rep_out
                        c_score = np.abs(rep_out) + 0.35 * ch_mu + 0.35 * st.channel_w_dev

        ch_scores.append(c_score)
        ch_shifts.append(c_shift)

    # Inter-nonlinearity onset attribution: if a sign flip before GELU/ReLU/SiLU creates a sudden
    # jump between module (i-1):out and module i:in, credit that innovation to the upstream origin (i-1).
    for i in range(1, n):
        if has_act[i] and has_act[i - 1]:
            disp_jump = max(0.0, raw_d_in[i] - 0.70 * raw_d_out[i - 1])
            dc_jump = max(0.0, raw_dc_in[i] - 0.70 * raw_dc_out[i - 1])
            raw_disp[i - 1] = max(raw_disp[i - 1], disp_jump)
            raw_mean[i - 1] = max(raw_mean[i - 1], dc_jump)

    # Peer-role robust z-scoring across observed modules.
    if has_act.any():
        act_idx = np.flatnonzero(has_act)
        act_targets = [targets[int(j)] for j in act_idx]
        zg_sub = _group_robust_z(act_targets, raw_gain[act_idx], two_sided=True, floor=0.20)
        zd_sub = _group_robust_z(act_targets, raw_disp[act_idx], two_sided=False, floor=0.15)
        zm_sub = _group_robust_z(act_targets, raw_mean[act_idx], two_sided=False, floor=0.15)
        # Signed peer-relative gain shift for analytical counter-scale hints.
        by_role: dict[tuple[str, tuple[int, ...]], list[int]] = {}
        by_grp: dict[str, list[int]] = {}
        for k_pos, orig_i in enumerate(act_idx):
            t = targets[int(orig_i)]
            by_role.setdefault((t.role, t.shape), []).append(k_pos)
            by_grp.setdefault(t.kind_group, []).append(k_pos)
        delta_gain_arr = np.zeros(n, dtype=np.float64)
        z_gain = np.zeros(n, dtype=np.float64)
        z_disp = np.zeros(n, dtype=np.float64)
        z_mean = np.zeros(n, dtype=np.float64)
        for k_pos, orig_i in enumerate(act_idx):
            t = targets[int(orig_i)]
            peers = by_role[(t.role, t.shape)]
            if len(peers) < 3:
                peers = by_grp[t.kind_group]
            med_g = float(np.median(raw_gain[act_idx[peers]]))
            delta_gain_arr[int(orig_i)] = float(raw_gain[int(orig_i)] - med_g)
            z_gain[int(orig_i)] = float(zg_sub[k_pos])
            z_disp[int(orig_i)] = float(zd_sub[k_pos])
            z_mean[int(orig_i)] = float(zm_sub[k_pos])
    else:
        delta_gain_arr = np.zeros(n, dtype=np.float64)
        z_gain = np.zeros(n, dtype=np.float64)
        z_disp = np.zeros(n, dtype=np.float64)
        z_mean = np.zeros(n, dtype=np.float64)

    localized: list[LocalizedModule] = []
    for i, st in enumerate(static_stats):
        anom_term = float(np.log1p(max(0.0, st.s_anom - 1.0)))
        total = (
            z_gain[i]
            + z_disp[i]
            + 0.85 * z_mean[i]
            + 0.65 * st.z_w_rms
            + 0.75 * st.z_zero_col
            + 0.50 * anom_term
        )
        localized.append(
            LocalizedModule(
                target=st.target,
                score=float(total),
                static=st,
                z_gain=float(z_gain[i]),
                z_disp=float(z_disp[i]),
                z_mean=float(z_mean[i]),
                delta_gain=float(delta_gain_arr[i]),
                channel_score=ch_scores[i],
                channel_shift=ch_shifts[i],
            )
        )
    localized.sort(key=lambda item: (-item.score, item.target.order))
    return localized


class ElasticLeaderAdapter:
    """Maps low-dimensional scalar coordinates x -> valid sparse edits <= ep.limit.

    When `leader` is non-empty:
      - Decomposes large 2D+ leaders into Core (top 75% by RMS-normalized |delta| + all 1D/bias)
        and Tail (bottom 25%) at zero extra edited parameters.
      - Provides strictly reversible on-demand Elastic Tail Release (<= 15% of ep.limit) so
        localized internal blocks compose cleanly even when `leader` occupies 85-100% of ep.limit.
      - At x == 0, emits `leader` bit-identically with 0 dropped entries.
    """

    def __init__(
        self,
        orig_fn: Callable[[str], np.ndarray],
        shapes: dict[str, tuple[int, ...]],
        limit: int,
        leader: dict[str, tuple[np.ndarray, np.ndarray]],
        blocks: list[BlockSpec],
    ):
        self.orig_fn = orig_fn
        self.shapes = shapes
        self.limit = int(limit)
        self.leader = leader
        self.blocks = blocks
        self.dim = len(blocks)

        # Partition leader entries into Core (protected) and Tail (importance-ordered, weakest first).
        self.leader_size = size(leader)
        self._core_by_tensor: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._tail_by_tensor: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        # Global ordered weak-to-strong tail slots: list of (tensor_name, local_pos_in_tail)
        self._tail_drop_order: list[tuple[str, int]] = []
        self.has_split_leader = any(b.kind == "leader_tail" for b in blocks)

        if leader:
            self._build_leader_partition()

    def _build_leader_partition(self) -> None:
        if not self.has_split_leader:
            for tname, (ids, vals) in self.leader.items():
                orig_flat = self.orig_fn(tname).ravel()
                o_vals = orig_flat[ids].astype(np.float64)
                deltas = vals.astype(np.float64) - o_vals
                self._core_by_tensor[tname] = (ids, o_vals, deltas)
            return

        # Collect 2D+ entries with RMS-normalized |delta| importance; 1D/bias stay in Core.
        scored_2d: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        total_2d = 0
        for tname, (ids, vals) in self.leader.items():
            orig = self.orig_fn(tname)
            o_vals = orig.ravel()[ids].astype(np.float64)
            deltas = vals.astype(np.float64) - o_vals
            if orig.ndim < 2 or len(ids) < 32:
                self._core_by_tensor[tname] = (ids, o_vals, deltas)
            else:
                rms = max(float(np.sqrt(np.mean(deltas**2))), 1e-8)
                imp = np.abs(deltas) / rms
                scored_2d.append((tname, ids, o_vals, deltas, imp))
                total_2d += len(ids)

        if total_2d == 0:
            return
        n_tail_target = total_2d // 4
        # Globally rank all 2D+ leader entries weakest-first so tail size is exact even under ties.
        global_rank: list[tuple[float, int, int]] = []
        for t_idx, (_, _, _, _, imp) in enumerate(scored_2d):
            for loc_i, score in enumerate(imp):
                global_rank.append((float(score), t_idx, loc_i))
        global_rank.sort(key=lambda item: (item[0], item[1], item[2]))
        tail_by_tidx: dict[int, set[int]] = {}
        for _, t_idx, loc_i in global_rank[:n_tail_target]:
            tail_by_tidx.setdefault(t_idx, set()).add(loc_i)

        # Preserve exact weakest-first drop order across tensors.
        t_local_map: dict[tuple[int, int], tuple[str, int]] = {}
        for t_idx, (tname, ids, o_vals, deltas, imp) in enumerate(scored_2d):
            t_set = tail_by_tidx.get(t_idx, set())
            is_tail = np.zeros(len(ids), dtype=bool)
            if t_set:
                is_tail[list(t_set)] = True
            core_mask = ~is_tail
            if core_mask.any():
                self._core_by_tensor[tname] = (ids[core_mask], o_vals[core_mask], deltas[core_mask])
            if is_tail.any():
                tail_positions = np.flatnonzero(is_tail)
                self._tail_by_tensor[tname] = (ids[tail_positions], o_vals[tail_positions], deltas[tail_positions])
                for new_pos, orig_pos in enumerate(tail_positions):
                    t_local_map[(t_idx, int(orig_pos))] = (tname, new_pos)

        self._tail_drop_order = [
            t_local_map[(t_idx, loc_i)]
            for _, t_idx, loc_i in global_rank[:n_tail_target]
            if (t_idx, loc_i) in t_local_map
        ]

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lo = np.array([b.lo for b in self.blocks], dtype=np.float64)
        hi = np.array([b.hi for b in self.blocks], dtype=np.float64)
        return lo, hi

    def hints(self) -> np.ndarray:
        return np.array([b.hint for b in self.blocks], dtype=np.float64)

    def clip(self, x: np.ndarray) -> np.ndarray:
        lo, hi = self.bounds()
        return np.clip(np.asarray(x, dtype=np.float64), lo, hi)

    def to_edits(self, x: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape != (self.dim,) or not np.isfinite(arr).all():
            return None
        arr = self.clip(arr)

        if np.all(np.abs(arr) < 1e-12):
            return dict(self.leader)

        # 1. Build internal block edits (co-scaling matched channel bias when present).
        internal_edits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        by_tensor: dict[str, list[tuple[BlockSpec, float]]] = {}
        by_bias: dict[str, list[tuple[BlockSpec, float]]] = {}
        for j, b in enumerate(self.blocks):
            if b.kind == "internal" and abs(arr[j]) > 1e-12:
                by_tensor.setdefault(b.tensor_name, []).append((b, float(arr[j])))
                if b.bias_name:
                    by_bias.setdefault(b.bias_name, []).append((b, float(arr[j])))

        for tname, items in by_tensor.items():
            orig = self.orig_fn(tname)
            cand = orig.astype(np.float64, copy=True)
            for b, xj in items:
                scale = 1.0 + xj
                if orig.ndim == 1:
                    cand[list(b.indices)] *= scale
                else:
                    sl = [slice(None)] * orig.ndim
                    sl[b.axis] = list(b.indices)
                    cand[tuple(sl)] *= scale
            cand = np.clip(cand, -MAX_WEIGHT_ABS, MAX_WEIGHT_ABS).astype(orig.dtype)
            part = sparse(orig, cand)
            if part is not None:
                internal_edits[tname] = part

        for bname, items in by_bias.items():
            orig = self.orig_fn(bname)
            cand = orig.astype(np.float64, copy=True)
            for b, xj in items:
                cand[list(b.indices)] *= 1.0 + xj
            cand = np.clip(cand, -MAX_WEIGHT_ABS, MAX_WEIGHT_ABS).astype(orig.dtype)
            part = sparse(orig, cand)
            if part is not None:
                internal_edits[bname] = part

        n_internal = size(internal_edits)
        if n_internal > self.limit:
            return None

        # 2. Build leader edits (Core + active Tail) with exact-budget reversible tail release.
        edits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if self.leader:
            x_core = 0.0
            x_tail = 0.0
            for j, b in enumerate(self.blocks):
                if b.kind in ("leader_core", "leader_all"):
                    x_core = float(arr[j])
                elif b.kind == "leader_tail":
                    x_tail = float(arr[j])

            core_scale = 1.0 + x_core
            tail_scale = 1.0 + x_tail

            # Exact count of active core entries + tail entries before elastic dropping.
            core_active = 0 if abs(core_scale) < 1e-12 else sum(len(v[0]) for v in self._core_by_tensor.values())
            tail_active = 0 if abs(tail_scale) < 1e-12 else sum(len(v[0]) for v in self._tail_by_tensor.values())
            need_drop = max(0, (core_active + tail_active + n_internal) - self.limit)
            if need_drop > tail_active:
                return None

            drop_by_tensor: dict[str, set[int]] = {}
            if need_drop > 0:
                for tname, local_i in self._tail_drop_order[:need_drop]:
                    drop_by_tensor.setdefault(tname, set()).add(local_i)

            all_leader_tensors = sorted(self._core_by_tensor.keys() | self._tail_by_tensor.keys())
            for tname in all_leader_tensors:
                orig = self.orig_fn(tname)
                parts_ids: list[np.ndarray] = []
                parts_vals: list[np.ndarray] = []
                if tname in self._core_by_tensor and abs(core_scale) >= 1e-12:
                    c_ids, c_o, c_d = self._core_by_tensor[tname]
                    c_new = np.clip(c_o + core_scale * c_d, -MAX_WEIGHT_ABS, MAX_WEIGHT_ABS).astype(orig.dtype)
                    parts_ids.append(c_ids)
                    parts_vals.append(c_new)
                if tname in self._tail_by_tensor and abs(tail_scale) >= 1e-12:
                    t_ids, t_o, t_d = self._tail_by_tensor[tname]
                    dropped = drop_by_tensor.get(tname)
                    if dropped:
                        keep = np.ones(len(t_ids), dtype=bool)
                        keep[list(dropped)] = False
                        t_ids, t_o, t_d = t_ids[keep], t_o[keep], t_d[keep]
                    if len(t_ids):
                        t_new = np.clip(t_o + tail_scale * t_d, -MAX_WEIGHT_ABS, MAX_WEIGHT_ABS).astype(orig.dtype)
                        parts_ids.append(t_ids)
                        parts_vals.append(t_new)
                if not parts_ids:
                    continue
                ids_all = np.concatenate(parts_ids) if len(parts_ids) > 1 else parts_ids[0]
                vals_all = np.concatenate(parts_vals) if len(parts_vals) > 1 else parts_vals[0]
                order = np.argsort(ids_all, kind="stable")
                ids_all = ids_all[order].astype(np.int32)
                vals_all = vals_all[order]
                diff = vals_all != orig.ravel()[ids_all]
                if diff.any():
                    edits[tname] = (ids_all[diff], vals_all[diff])

        edits.update(internal_edits)
        if size(edits) > self.limit:
            return None
        return edits


def allocate_elastic_blocks(
    localized: list[LocalizedModule],
    leader: dict[str, tuple[np.ndarray, np.ndarray]],
    orig_fn: Callable[[str], np.ndarray],
    limit: int,
    max_total_dim: int = 6,
    shapes: dict[str, tuple[int, ...]] | None = None,
) -> list[BlockSpec]:
    """Build up to 6 disjoint coordinates combining Elastic Leader + localized internal blocks."""
    blocks: list[BlockSpec] = []
    leader_tensors = set(leader.keys())
    used_leader = size(leader)
    shapes_map = shapes or {}

    def _bias_for(t: ModuleTarget) -> str:
        bname = t.module_name + ".bias"
        c_out = t.shape[t.out_axis]
        if (
            bname in shapes_map
            and shapes_map[bname] == (c_out,)
            and bname not in leader_tensors
        ):
            return bname
        return ""

    # Determine elastic budget available for internal blocks.
    tail_capacity = 0
    if leader:
        n_2d_leader = sum(len(v[0]) for k, v in leader.items() if orig_fn(k).ndim >= 2 and len(v[0]) >= 32)
        if used_leader >= 256 and n_2d_leader >= 128:
            blocks.append(BlockSpec("leader_core", "leader_core", lo=-1.0, hi=2.5, hint=0.0))
            blocks.append(BlockSpec("leader_tail", "leader_tail", lo=-1.0, hi=1.5, hint=0.0))
            tail_capacity = min(n_2d_leader // 4, int(0.15 * limit))
        else:
            blocks.append(BlockSpec("leader_all", "leader_all", lo=-1.0, hi=2.5, hint=0.0))

    free_raw = max(0, limit - used_leader)
    # Only draw elastic tail budget if natural free budget is tight (< 18% of cap).
    internal_cap = free_raw if free_raw >= int(0.18 * limit) else min(limit, free_raw + tail_capacity)
    max_int_blocks = max(0, max_total_dim - len(blocks))
    if max_int_blocks == 0 or internal_cap < 4 or not localized:
        return blocks

    elig = [loc for loc in localized if loc.target.weight_name not in leader_tensors]
    if not elig:
        return blocks

    int_blocks: list[BlockSpec] = []
    rem_cap = internal_cap

    # Priority 1: Reserve 1 compact high-leverage 1D Norm/Scale gate if clearly localized & fits.
    norm_cands = [
        loc
        for loc in elig
        if (loc.target.is_norm or loc.target.is_weight_norm)
        and prod(loc.target.shape) <= rem_cap
        and prod(loc.target.shape) <= max(2048, int(0.15 * internal_cap))
    ]
    used_tensors: set[str] = set()
    if norm_cands and max_int_blocks >= 2 and norm_cands[0].score >= 0.6:
        nc = norm_cands[0]
        c_out = nc.target.shape[nc.target.out_axis]
        bname = _bias_for(nc.target)
        cost = prod(nc.target.shape) + (c_out if bname else 0)
        if cost > rem_cap:
            bname = ""
            cost = prod(nc.target.shape)
        hint_v = float(np.clip(np.exp(-nc.delta_gain) - 1.0, -0.90, 2.5)) if abs(nc.delta_gain) >= 0.65 else 0.0
        int_blocks.append(
            BlockSpec(
                label=f"norm:{nc.target.module_name}",
                kind="internal",
                tensor_name=nc.target.weight_name,
                bias_name=bname,
                axis=nc.target.out_axis,
                indices=tuple(range(c_out)),
                numel=cost,
                hint=hint_v,
            )
        )
        rem_cap -= cost
        used_tensors.add(nc.target.weight_name)

    # Priority 2: Concentration-aware allocation across top localized 2D/Conv/Norm modules.
    pool = [loc for loc in elig if loc.target.weight_name not in used_tensors]
    if not pool or len(int_blocks) >= max_int_blocks or rem_cap < 4:
        return blocks + int_blocks

    # Check if top module strongly dominates (single-layer fault concentration).
    dominant = len(pool) == 1 or (pool[0].score >= 2.5 and pool[0].score >= 1.45 * max(pool[1].score, 0.5))

    for rank_i, loc in enumerate(pool):
        if len(int_blocks) >= max_int_blocks or rem_cap < 4:
            break
        t = loc.target
        c_out = t.shape[t.out_axis]
        bname = _bias_for(t)
        per_ch = max(1, prod(t.shape) // max(1, c_out)) + (1 if bname else 0)
        if per_ch > rem_cap:
            bname = ""
            per_ch = max(1, prod(t.shape) // max(1, c_out))
            if per_ch > rem_cap:
                continue
        left_slots = max_int_blocks - len(int_blocks)
        if rank_i == 0 and dominant:
            layer_cap = int(rem_cap * 0.88) if left_slots > 1 else rem_cap
        else:
            layer_cap = max(per_ch, rem_cap // max(1, min(left_slots, 3)))
        max_ch = min(c_out, layer_cap // per_ch)
        if max_ch <= 0:
            continue

        ch_sc = loc.channel_score
        ch_sh = loc.channel_shift
        order = np.argsort(-ch_sc, kind="stable")[:max_ch]

        # Decide whether to split into [outliers] + [rest] (only when genuine subset outliers exist).
        med_sc = float(np.median(ch_sc))
        mad_sc = float(1.4826 * np.median(np.abs(ch_sc - med_sc)))
        out_mask = ch_sc[order] > max(med_sc + 2.5 * max(mad_sc, 0.25), 1.5)
        n_out = int(out_mask.sum())
        can_split = (
            (len(int_blocks) + 2 <= max_int_blocks)
            and (max_ch >= 4)
            and (max(2, int(0.08 * max_ch)) <= n_out <= int(0.65 * max_ch))
        )

        def _hint_for(ch_ids: np.ndarray) -> float:
            if ch_sh.size == c_out and np.any(np.abs(ch_sh[ch_ids]) > 0.0):
                mean_sh = float(np.mean(ch_sh[ch_ids]))
                if abs(mean_sh) >= 0.65:
                    return float(np.clip(np.exp(-mean_sh) - 1.0, -0.95, 3.0))
            if abs(loc.delta_gain) >= 0.75:
                return float(np.clip(np.exp(-loc.delta_gain) - 1.0, -0.95, 3.0))
            return 0.0

        if can_split:
            out_ids = np.sort(order[out_mask])
            rest_ids = np.sort(order[~out_mask])
            int_blocks.append(
                BlockSpec(
                    label=f"{t.module_name}[out:{len(out_ids)}]",
                    kind="internal",
                    tensor_name=t.weight_name,
                    bias_name=bname,
                    axis=t.out_axis,
                    indices=tuple(int(k) for k in out_ids),
                    numel=len(out_ids) * per_ch,
                    hint=_hint_for(out_ids),
                )
            )
            int_blocks.append(
                BlockSpec(
                    label=f"{t.module_name}[rest:{len(rest_ids)}]",
                    kind="internal",
                    tensor_name=t.weight_name,
                    bias_name=bname,
                    axis=t.out_axis,
                    indices=tuple(int(k) for k in rest_ids),
                    numel=len(rest_ids) * per_ch,
                    hint=_hint_for(rest_ids),
                )
            )
            rem_cap -= max_ch * per_ch
        else:
            sel = np.sort(order)
            int_blocks.append(
                BlockSpec(
                    label=f"{t.module_name}[{len(sel)}/{c_out}]",
                    kind="internal",
                    tensor_name=t.weight_name,
                    bias_name=bname,
                    axis=t.out_axis,
                    indices=tuple(int(k) for k in sel),
                    numel=len(sel) * per_ch,
                    hint=_hint_for(sel),
                )
            )
            rem_cap -= len(sel) * per_ch
        used_tensors.add(t.weight_name)

    return blocks + int_blocks


def _edits_digest(edits: dict[str, tuple[np.ndarray, np.ndarray]]) -> str:
    h = hashlib.sha256()
    for k in sorted(edits):
        ids, vals = edits[k]
        h.update(k.encode("utf-8"))
        h.update(b"\0")
        h.update(np.ascontiguousarray(ids, dtype=np.int32).tobytes())
        h.update(np.ascontiguousarray(vals, dtype=np.float32).tobytes())
    return h.hexdigest()


def dse_scalar_search(
    eval_fn: Callable[[np.ndarray], tuple[float, float, bool] | tuple[float, float] | None],
    dim: int,
    lo: np.ndarray,
    hi: np.ndarray,
    hints: np.ndarray,
    prefer_sign: np.ndarray,
    f0: float,
    se0: float,
    max_evals: int,
    rng: np.random.Generator,
    allow_warmstart: bool = True,
) -> tuple[np.ndarray, float, float, dict]:
    """Scalar-only Extrapolation-Based Direct Search (arXiv:2607.29408v1, Alg. 1 & Alg. 2).

    Maximizes scalar objective f(x) using only (gain, se) returned by `eval_fn`.
    `eval_fn` may return `(gain, se)` or `(gain, se, was_cached)`.
    """
    x_cur = np.zeros(dim, dtype=np.float64)
    f_cur = float(f0)
    se_cur = float(se0)
    calls_used = 0
    queries_total = 0
    cache_hits = 0
    max_total_queries = max(8, max_evals * 3)
    ties = 0
    extrap_hits = 0
    last_bracket: tuple[np.ndarray, np.ndarray, float, float, float, float, float, float] | None = None

    def query(x_raw: np.ndarray) -> tuple[np.ndarray, float, float] | None:
        nonlocal calls_used, queries_total, cache_hits
        if calls_used >= max_evals or queries_total >= max_total_queries:
            return None
        xc = np.clip(x_raw, lo, hi)
        if np.linalg.norm(xc - x_cur) < 1e-10:
            return None
        res = eval_fn(xc)
        if res is None:
            return None
        queries_total += 1
        was_cached = bool(res[2]) if len(res) >= 3 else False
        if was_cached:
            cache_hits += 1
        else:
            calls_used += 1
        return xc, float(res[0]), float(res[1])

    def sufficient_increase(f_new: float, se_new: float, f_ref: float, se_ref: float, step: float) -> bool:
        se_sc = max(se_new, se_ref, 1e-6)
        eps = max(1e-6, 0.05 * se_sc)
        theta_eff = 1e-4 * max(abs(f_ref), se_sc, 1e-3)
        return (f_new - f_ref) >= max(eps, theta_eff * (step**DSE_ORDER_P))

    def stochastic_linesearch(
        direction: np.ndarray,
        delta: float,
    ) -> tuple[bool, float, float, bool]:
        """DSE Algorithm 2: opportunistic extrapolating line search along `direction`."""
        nonlocal x_cur, f_cur, se_cur, extrap_hits, last_bracket
        d_norm = float(np.linalg.norm(direction))
        if d_norm < 1e-12:
            return False, 0.0, delta, False
        d = direction / d_norm

        # Step i = 0: test x_cur + delta * d.
        q0 = query(x_cur + delta * d)
        if q0 is None:
            return False, 0.0, delta, False
        x0, f0_try, se0_try = q0
        if not sufficient_increase(f0_try, se0_try, f_cur, se_cur, delta):
            is_tie = abs(f0_try - f_cur) <= 1e-9
            return False, 0.0, delta, is_tie

        # Step i = 0 succeeded -> accept and extrapolate (delta_i = gamma^{-i} delta).
        base_x, base_f = x_cur.copy(), f_cur
        best_x, best_f, best_se, best_delta = x0, f0_try, se0_try, delta
        prev_t, prev_f = 0.0, base_f
        cur_t = float(np.linalg.norm(x0 - base_x))

        for i in range(1, DSE_MAX_EXTRAP + 1):
            if calls_used >= max_evals or queries_total >= max_total_queries:
                break
            d_i = delta * ((1.0 / DSE_GAMMA) ** i)
            x_try = np.clip(base_x + d_i * d, lo, hi)
            actual_t = float(np.linalg.norm(x_try - base_x))
            if actual_t <= cur_t + 1e-8:
                break
            qi = query(x_try)
            if qi is None:
                break
            xi, fi, sei = qi
            if sufficient_increase(fi, sei, best_f, best_se, d_i - best_delta):
                prev_t, prev_f = cur_t, best_f
                cur_t = actual_t
                best_x, best_f, best_se, best_delta = xi, fi, sei, d_i
                extrap_hits += 1
            else:
                if best_f > prev_f and best_f > fi and actual_t > cur_t > prev_t:
                    last_bracket = (base_x, d, prev_t, cur_t, actual_t, prev_f, best_f, fi)
                break

        x_cur, f_cur, se_cur = best_x, best_f, best_se
        next_delta = min(DSE_DELTA_MAX, max(best_delta, delta / DSE_GAMMA))
        return True, best_delta, next_delta, False

    # Phase A: optional 1-call analytical counter-scale warm-start (when strong hint exists).
    if allow_warmstart and calls_used < max_evals and float(np.max(np.abs(hints))) >= 0.45:
        qw = query(hints)
        if qw is not None:
            xw, fw, sew = qw
            if sufficient_increase(fw, sew, f_cur, se_cur, float(np.linalg.norm(xw - x_cur))):
                x_cur, f_cur, se_cur = xw, fw, sew

    # Phase B: Structured localized-axis poll with DSE Algorithm 2 extrapolation (fresh delta0 per axis).
    moved_axes: set[int] = set()
    for j in range(dim):
        if calls_used >= max_evals or queries_total >= max_total_queries:
            break
        e_j = np.zeros(dim, dtype=np.float64)
        e_j[j] = 1.0
        s_first = 1.0 if prefer_sign[j] >= 0 else -1.0
        ok, _, _, tie1 = stochastic_linesearch(s_first * e_j, DSE_DELTA0)
        if ok:
            moved_axes.add(j)
            continue
        if calls_used >= max_evals or queries_total >= max_total_queries:
            break
        ok2, _, _, tie2 = stochastic_linesearch((-s_first) * e_j, DSE_DELTA0)
        if ok2:
            moved_axes.add(j)
        elif tie1 and tie2:
            ties += 1

    # Phase C: Full DSE Algorithm 1 loop (random sphere + active-subspace polling) until budget ends.
    # Reserve 1 call for 1D collinear quadratic polish if a peak was bracketed.
    delta = DSE_DELTA0
    iter_k = 0
    while calls_used < max_evals and queries_total < max_total_queries:
        reserve_polish = 1 if (last_bracket is not None and calls_used + 1 == max_evals) else 0
        if calls_used >= max_evals - reserve_polish:
            break
        iter_k += 1
        dirs: list[np.ndarray] = []
        if iter_k % 2 == 1 and len(moved_axes) >= 2:
            v = np.zeros(dim, dtype=np.float64)
            for j in sorted(moved_axes):
                v[j] = rng.normal()
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-8:
                dirs.append(v / nrm)
        g = rng.normal(size=dim)
        gn = float(np.linalg.norm(g))
        if gn > 1e-8:
            dirs.append(g / gn)
        if not dirs:
            break

        round_ok = False
        round_all_ties = True
        for dvec in dirs:
            if calls_used >= max_evals - reserve_polish or queries_total >= max_total_queries:
                break
            ok, _, next_d, tie1 = stochastic_linesearch(dvec, delta)
            if ok:
                round_ok = True
                delta = next_d
                break
            round_all_ties = round_all_ties and tie1
            if calls_used >= max_evals - reserve_polish or queries_total >= max_total_queries:
                break
            ok2, _, next_d2, tie2 = stochastic_linesearch(-dvec, delta)
            if ok2:
                round_ok = True
                delta = next_d2
                break
            round_all_ties = round_all_ties and tie2

        if not round_ok:
            if round_all_ties:
                ties += 1
                delta = min(DSE_DELTA_MAX, delta / DSE_GAMMA)
            else:
                delta = max(DSE_DELTA_MIN, delta * DSE_GAMMA)

    # Phase D: Optional 1-call collinear 1D quadratic vertex polish on last bracketed peak.
    if last_bracket is not None and calls_used < max_evals and queries_total < max_total_queries:
        bx, bd, t0, t1, t2, y0, y1, y2 = last_bracket
        denom = (t1 - t0) * (y1 - y2) - (t1 - t2) * (y1 - y0)
        if abs(denom) > 1e-12:
            num = ((t1 - t0) ** 2) * (y1 - y2) - ((t1 - t2) ** 2) * (y1 - y0)
            t_star = t1 - 0.5 * num / denom
            if t0 < t_star < t2 and abs(t_star - t1) > 0.04 * (t2 - t0):
                qp = query(bx + t_star * bd)
                if qp is not None:
                    xp, fp, sep = qp
                    if fp > f_cur:
                        x_cur, f_cur, se_cur = xp, fp, sep

    stats = {
        "evals": calls_used,
        "cache_hits": cache_hits,
        "ties": ties,
        "extrap_hits": extrap_hits,
        "final_delta": round(float(delta), 4),
    }
    return x_cur, f_cur, se_cur, stats


def screening_guard_accepts(
    cand_gain: float,
    cand_se: float,
    parent_gain: float,
    parent_se: float,
    has_parent: bool,
    composed: bool,
) -> bool:
    """Strict scalar paired-SE screening guard protecting intact controls and strong parent leaders."""
    if not (np.isfinite(cand_gain) and np.isfinite(cand_se)) or cand_gain <= 0.0:
        return False
    se = max(float(cand_se), 0.0)
    if not has_parent:
        return cand_gain > 2.25 * se
    p_se = max(float(parent_se), 0.0)
    if composed:
        margin = max(0.02 * abs(parent_gain), 0.35 * max(se, p_se), 1e-6)
        return (cand_gain > parent_gain + margin) and (cand_gain > 1.75 * se)
    margin = max(0.05 * abs(parent_gain), 0.50 * max(se, p_se), 1e-6)
    return (cand_gain > parent_gain + margin) and (cand_gain > 2.0 * se)


def fwsp_dse_refine(ep, reserve: int) -> None:
    """Residual-budget refinement stage: FWSP-O1 + active localization + Elastic-Leader DSE."""
    from solve import BudgetStop, spread

    rem = ep.cap - reserve - ep.passes
    if rem < 2:
        return
    if ep.api.usage().get("time_remaining_sec", 1500) < MIN_REMAINING_SEC:
        return
    if min(len(ep.fit), len(ep.screen), len(ep.check)) < 2:
        return

    has_parent = bool(ep.leader)
    parent_gain = float(ep.best[0]) if has_parent else 0.0
    parent_se = float(ep.leader_se) if has_parent else 0.0
    parent_leader = dict(ep.leader)

    # Step 1: 0-call FWSP static scan.
    targets = discover_module_targets(ep.info, ep.shapes)
    if not targets:
        return
    static_stats = fwsp_static_scan(targets, ep.orig)
    if not static_stats:
        return

    # Optional 1-call FWSP Operator O1 clipping if a clear sparse element spike exists.
    o1_edits = None
    o1_cand = fwsp_o1_projection_edits(
        static_stats,
        ep.orig,
        limit=(ep.limit - size(parent_leader)) if has_parent else ep.limit,
        exclude_tensors=set(parent_leader.keys()) if has_parent else None,
    )
    o1_composed = False
    if o1_cand is not None:
        o1_label, o1_delta = o1_cand
        o1_edits = {**parent_leader, **o1_delta} if has_parent else o1_delta
        o1_composed = has_parent
    elif has_parent:
        o1_solo = fwsp_o1_projection_edits(static_stats, ep.orig, limit=ep.limit)
        if o1_solo is not None:
            o1_label, o1_edits = o1_solo
            o1_composed = False

    if o1_edits is not None and size(o1_edits) <= ep.limit:
        ep.install(o1_edits)
        s_o1, _ = ep.call(dict(type="evaluate", model="both"), ep.screen, reserve=reserve)
        p_o1 = s_o1["paired"]
        g_o1 = float(p_o1["difference_edited_minus_original"])
        se_o1 = float(p_o1["standard_error"])
        ep.log("round_00047_o1", label=o1_label, gain=g_o1, se=se_o1, edited=size(o1_edits))
        if screening_guard_accepts(g_o1, se_o1, parent_gain, parent_se, has_parent, o1_composed):
            ep.best = (g_o1, -s_o1["edited"].get("nll", se_o1), -size(o1_edits))
            ep.name = o1_label
            ep.leader = o1_edits
            ep.leader_se = se_o1
            has_parent = True
            parent_gain, parent_se, parent_leader = g_o1, se_o1, dict(o1_edits)

    # Recompute remaining pre-confirmation calls.
    rem = ep.cap - reserve - ep.passes
    if rem < 2:
        return

    # Step 2: 2-call active-state replicated activation localization (only if rem >= 6 and fit >= 4).
    pack_a, pack_b = None, None
    if rem >= 6 and len(ep.fit) >= 4:
        diag_targets = static_stats
        if len(diag_targets) > MAX_DIAG_MODULES:
            idx = np.unique(np.linspace(0, len(diag_targets) - 1, MAX_DIAG_MODULES, dtype=int))
            diag_targets = [diag_targets[int(i)] for i in idx]
        diag_mods = [s.target.module_name for s in diag_targets]
        is_var_audio = ("lengths" in ep.info.get("dev_fields", {})) or (
            ep.objective in ("asr", "audio_reconstruction")
        )
        if is_var_audio:
            n_diag = 2
        elif ep.objective == "classification":
            n_diag = min(32, len(ep.fit))
        else:
            n_diag = min(16, len(ep.fit))
        n_diag = max(2, (n_diag // 2) * 2)
        fit_sub = spread(ep.fit, n_diag)
        half_a, half_b = fit_sub[0::2], fit_sub[1::2]
        ep.install(parent_leader)
        req = dict(
            type="read",
            model="edited" if parent_leader else "original",
            modules=diag_mods,
            module_inputs=True,
            outputs=False,
            reduce="channel_stats",
        )
        _, pack_a = ep.call(req, half_a, reserve=reserve)
        _, pack_b = ep.call(req, half_b, reserve=reserve)

    localized = score_active_localization(static_stats, pack_a, pack_b)

    # Step 3: Elastic-Leader + localized internal block parameterization.
    blocks = allocate_elastic_blocks(
        localized, parent_leader, ep.orig, ep.limit, max_total_dim=6, shapes=ep.shapes
    )
    if not blocks:
        return
    adapter = ElasticLeaderAdapter(ep.orig, ep.shapes, ep.limit, parent_leader, blocks)
    lo, hi = adapter.bounds()
    hints = adapter.hints()

    # Initial preferred poll signs per axis (leader_core: +1, leader_tail: -1, internal: hint sign or -1).
    prefer_sign = np.empty(adapter.dim, dtype=np.float64)
    for j, b in enumerate(blocks):
        if b.kind in ("leader_core", "leader_all"):
            prefer_sign[j] = 1.0
        elif b.kind == "leader_tail":
            prefer_sign[j] = -1.0
        elif abs(b.hint) >= 0.20:
            prefer_sign[j] = 1.0 if b.hint > 0 else -1.0
        else:
            prefer_sign[j] = -1.0

    # Step 4: Scalar-only DSE search over `ep.screen` with canonical edit digest cache.
    rem_evals = ep.cap - reserve - ep.passes
    if rem_evals < 1:
        return

    cache: dict[str, tuple[float, float, float]] = {}
    if parent_leader:
        cache[_edits_digest(parent_leader)] = (parent_gain, parent_se, float(ep.best[1]))

    best_screen = (parent_gain, parent_se, float(ep.best[1]) if has_parent else -np.inf, parent_leader)
    best_x = np.zeros(adapter.dim, dtype=np.float64)

    def eval_scalar(x: np.ndarray) -> tuple[float, float, bool] | None:
        nonlocal best_screen, best_x
        edits = adapter.to_edits(x)
        if edits is None or size(edits) > ep.limit:
            return None
        if not edits:
            return (0.0, 0.0, True)
        dig = _edits_digest(edits)
        if dig in cache:
            g, se, _ = cache[dig]
            return (g, se, True)
        ep.install(edits)
        s, _ = ep.call(dict(type="evaluate", model="both"), ep.screen, reserve=reserve)
        p = s["paired"]
        g = float(p["difference_edited_minus_original"])
        se = float(p["standard_error"])
        tie_b = float(-s["edited"].get("nll", se))
        cache[dig] = (g, se, tie_b)
        if (g, tie_b, -size(edits)) > (best_screen[0], best_screen[2], -size(best_screen[3])):
            best_screen = (g, se, tie_b, edits)
            best_x = x.copy()
        return (g, se, False)

    # Run DSE strictly inside `rem_evals`.
    try:
        _, _, _, dse_stats = dse_scalar_search(
            eval_fn=eval_scalar,
            dim=adapter.dim,
            lo=lo,
            hi=hi,
            hints=hints,
            prefer_sign=prefer_sign,
            f0=parent_gain,
            se0=parent_se,
            max_evals=rem_evals,
            rng=ep.rng,
            allow_warmstart=(not has_parent) and (rem_evals >= 3),
        )
    except BudgetStop:
        dse_stats = {"evals": -1, "stopped": True}

    cand_gain, cand_se, cand_tie, cand_edits = best_screen
    adopted = False
    if cand_edits and cand_edits is not parent_leader:
        if screening_guard_accepts(
            cand_gain,
            cand_se,
            parent_gain,
            parent_se,
            has_parent=has_parent,
            composed=has_parent,
        ):
            ep.best = (cand_gain, cand_tie, -size(cand_edits))
            ep.name = "FWSP-DSE " + ("composed" if has_parent else "localized")
            ep.leader = cand_edits
            ep.leader_se = cand_se
            adopted = True

    ep.log(
        "round_00047_refine",
        dim=adapter.dim,
        blocks=[b.label for b in blocks],
        has_parent=has_parent,
        parent_gain=parent_gain,
        cand_gain=cand_gain,
        cand_se=cand_se,
        adopted=adopted,
        edited=size(ep.leader),
        dse=dse_stats,
    )


def run_round_00047(api, seed: int = 1, max_passes: int = 49) -> dict:
    """Complete episode: frozen parent `moment-zo` + Round 00047 FWSP-DSE + single locked confirm."""
    from adaptive import (
        branch_gates,
        classifier,
        moments as bn_moments,
        residual_groups,
        structural_priors,
    )
    from alignment import dual_encoder, metric_readout, symmetries
    from calibrated import dense_repairs, token_repairs
    from experiment import head_layout
    import fewshot
    from joint import scale_outliers
    from moment_repair import moments as moment_extra_proposals
    from proposals import embedding_anchor, peer_norms
    from solve import BudgetStop, spread
    from speech import ctc
    from structural import residual_bypass_candidates, structural_candidates

    ep = _make_tracked_episode(api, seed, min(49, max_passes))
    ep.margin_search = True
    ep.log(
        "round_00047_config",
        parent_sha256="47bb28e5e6175480cc89a7f1aaf809f8fd5b1421613e41d919c4c48d7455bca8",
        sources=["arXiv:2611.34612v2", "arXiv:2607.29408v1"],
        dse_gamma=DSE_GAMMA,
        dse_delta0=DSE_DELTA0,
        dse_max_extrap=DSE_MAX_EXTRAP,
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
        additional = moment_extra_proposals(ep)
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

        # Single Round 00047 addition: residual-budget FWSP-DSE refinement before locked confirmation.
        fewshot_reserve = (
            (len(ep.check) + 383) // 384
            if getattr(ep, "shot_quality", 0) > max(ep.best[0], 0)
            else 1
        )
        fwsp_dse_refine(ep, reserve=max(1, fewshot_reserve))
    except BudgetStop:
        pass

    # Unmodified parent single locked confirmation on untouched `ep.check`.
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
            accepted = (
                paired["difference_edited_minus_original"]
                > 2 * paired["standard_error"]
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
