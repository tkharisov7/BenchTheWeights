"""Round 00046 challenger: Inter-Layer Perturbation-Absorption Residual Localization + Elastic-Leader ZoAR.

Single coherent change on top of frozen parent `baselines/zo/moment-zo.pyz`:
Preserves all 18 parent modules and the parent's full interface, BN moment/margin, structural,
and head-refit pipeline verbatim. Whenever >= 2 pre-confirmation forward passes remain inside
the strict 49-call ceiling (with >= 25 s remaining and >= 2 fit/screen examples), runs one
residual-budget refinement stage combining three fresh primary 2025-2026 sources:

  1. Active-Residual-State Perturbation-Absorption Localization
     (arXiv:2606.15161v1, Sec. 3.5 & Sec. 4.1-4.2 Alg. 1; BF16 control per arXiv:2611.23615):
     - 0-call BF16-rounding-invariant static scan (peer-role layer weight log-RMS shift,
       channel log-RMS dispersion, and exact-zero input-column erasure; handles Linear,
       Conv1d/2d/3d, GPT-2 Conv1D, Norm/Scale, and weight-norm `original0` modules).
     - When >= 5 pre-confirm calls remain, runs 2 charged `fit` `channel_stats` reads WITH
       `ep.leader` installed (`model="edited"` when composing, else `model="original"`), using
       1 example per read half on variable-length audio tasks to avoid 3D Conv1d length
       mismatches. Computes peer-role Median/MAD z-scores of input-to-output log-RMS gain,
       first-onset replicated channel dispersion innovation, and first-onset DC/channel mean
       shift, then applies arXiv:2606.15161 Alg. 1's magnitude-normalized log-clip-center
       inter-layer amplification/absorption coupling correction across depth-ordered peers.

  2. Elastic-Leader Block Parameterization (`ElasticBlockAdapter`):
     - Always composes on an existing `ep.leader` instead of discarding budget-heavy leaders:
       decomposes large leaders into zero-extra-param Core (top 75%) and Tail (bottom 25%)
       scale coordinates and provides strictly reversible, on-demand Elastic Tail Release
       (<= 15% of edit cap, strictly from weakest 2D+ leader entries, releasing 0 entries when
       internal coordinates are zero) so compact localized internal blocks compose cleanly even
       on 98-100%-budget output-head leaders.

  3. Scalar-Only ZoAR + R-AdaZO Optimizer
     (ZoAR: Qiu et al., arXiv:2506.14460v1, ICML 2025, Sec. 3.3 & Alg. 1 Eq. 13;
      R-AdaZO: Shu et al., PMLR v267 / arXiv:2502.01014v1, ICML 2025):
     - Operates strictly on scalar paired screening gains (`evaluate(model="both")` on
       `ep.screen`, cached by canonical edit SHA-256). Combines axis/landmark discovery with
       Policy-Optimization experience-replay query reuse, importance-weighted averaged baseline
       variance reduction, R-AdaZO refined second-moment scale-invariant ascent (`v_t` from
       `m_t^2`), and tie-expanding / loss-shrinking radius adaptation.
     - Guarded by a strict scalar paired-SE gate before the parent's unmodified single locked
       `> 2 * SE` confirmation on untouched `ep.check`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from math import prod
import re
from typing import Callable

import numpy as np

from adaptive import (
    Episode,
    branch_gates,
    classifier,
    moments as bn_moments,
    residual_groups,
    size,
    sparse,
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


MAX_WEIGHT_ABS = 9984.0  # Safe margin below engine MAX_VALUE_ABS = 1e4 (incl. BF16/FP16).
MIN_TIME_REMAINING_SEC = 25.0
MAX_STATIC_MODULES = 160
MAX_STATIC_ELEMENTS = 25_000_000
MAX_DIAG_MODULES = 160
ABSORPTION_BETA = 0.25  # Magnitude-normalized coupling weight (arXiv:2606.15161 Alg. 1).
ABSORPTION_CLIP = math.log(3.0)  # L_0 = log(3) (arXiv:2606.15161 Eq. 3).


def _safe_json(value):
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, dict):
        return {str(k): _safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json(v) for v in value]
    return value


def _safe_log(ep: Episode, event: str, **details) -> None:
    ep.log(event, **{k: _safe_json(v) for k, v in details.items()})


def _edit_digest(edits: dict) -> str:
    h = hashlib.sha256()
    for name in sorted(edits):
        idx, vals = edits[name]
        h.update(name.encode("utf-8"))
        h.update(b"\x00")
        h.update(np.ascontiguousarray(idx, dtype=np.int32).tobytes())
        h.update(np.ascontiguousarray(vals, dtype=np.float32).tobytes())
    return h.hexdigest()


def _robust_mad_z(values: np.ndarray, two_sided: bool = False) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    out = np.zeros_like(arr)
    valid = np.isfinite(arr)
    if valid.sum() < 2:
        return out
    v = arr[valid]
    med = float(np.median(v))
    dev = np.abs(v - med) if two_sided else np.maximum(0.0, v - med)
    mad = 1.4826 * float(np.median(np.abs(v - med)))
    iqr = float(np.quantile(v, 0.75) - np.quantile(v, 0.25)) / 1.349
    scale = max(mad, 0.5 * iqr, 0.05 * max(abs(med), 1.0), 1e-4)
    out[valid] = np.clip(dev / scale, 0.0, 8.0)
    return out


# ---------------------------------------------------------------------------
# Stage 1: BF16-Invariant Structural + Active-Residual Perturbation-Absorption
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModuleTarget:
    module_name: str
    kind: str
    coarse_role: str
    peer_role: str
    weight_key: str
    bias_key: str | None
    shape: tuple[int, ...]
    out_axis: int
    in_axis: int | None
    is_norm: bool
    is_weight_norm_mag: bool
    depth_index: int
    depth_frac: float

    @property
    def out_dim(self) -> int:
        return int(self.shape[self.out_axis])

    @property
    def numel(self) -> int:
        return int(prod(self.shape))


@dataclass
class ScoredModule:
    target: ModuleTarget
    base_score: float
    final_score: float
    absorption_corr: float
    z_gain: float
    z_disp: float
    z_shift: float
    z_w_rms: float
    z_w_disp: float
    z_zero_col: float
    channel_score: np.ndarray
    channel_log_shift: np.ndarray
    layer_gain: float


def _role_of(name: str) -> str:
    return re.sub(r"(?<=\.)\d+(?=\.|$)", "#", name)


def discover_module_targets(info: dict) -> list[ModuleTarget]:
    """Discover editable Conv/Linear/Conv1D/Norm/weight-norm modules in forward order."""
    shapes = {t["name"]: tuple(int(s) for s in t["shape"]) for t in info["tensors"]}
    buffers = {b["name"] for b in info.get("buffers", [])}
    raw: list[tuple] = []
    for mod in info.get("modules", []):
        mname = mod["name"]
        kind = mod["type"]
        if any(tok in kind for tok in ("Embedding", "Dropout", "Pool", "ReLU", "GELU", "SiLU", "Softmax")):
            continue
        is_norm = ("Norm" in kind or "Scale" in kind) and "BatchNorm" not in kind
        is_bn = "BatchNorm" in kind
        is_conv_t = any(t in kind for t in ("ConvTranspose1d", "ConvTranspose2d", "ConvTranspose3d"))
        is_conv = is_conv_t or any(t in kind for t in ("Conv1d", "Conv2d", "Conv3d"))
        is_hf_conv1d = kind == "Conv1D"
        is_linear = kind == "Linear"
        if not (is_conv or is_hf_conv1d or is_linear or is_norm or is_bn):
            continue

        wkey = mname + ".weight"
        bkey = mname + ".bias" if (mname + ".bias" in shapes and mname + ".bias" not in buffers) else None
        is_wn_mag = False
        if wkey not in shapes:
            gkey = mname + ".parametrizations.weight.original0"
            vkey = mname + ".parametrizations.weight.original1"
            if gkey in shapes and vkey in shapes and gkey not in buffers:
                wkey = gkey
                is_wn_mag = True
            else:
                continue
        if wkey in buffers:
            continue
        sh = shapes[wkey]
        if not sh or prod(sh) < 4:
            continue
        if is_norm or is_bn:
            if len(sh) != 1:
                continue
            out_axis, in_axis = 0, None
            coarse = "norm"
        elif is_wn_mag:
            out_axis, in_axis = 0, None
            coarse = "conv_mag"
        elif is_hf_conv1d and len(sh) == 2:
            out_axis, in_axis = 1, 0
            coarse = "linear"
        elif is_linear and len(sh) == 2:
            out_axis, in_axis = 0, 1
            coarse = "linear"
        elif is_conv_t and len(sh) in (3, 4, 5):
            out_axis, in_axis = 1, 0
            coarse = "conv"
        elif is_conv and len(sh) in (3, 4, 5):
            out_axis, in_axis = 0, 1
            coarse = "conv"
        else:
            continue
        raw.append((mname, kind, coarse, _role_of(mname), wkey, bkey, sh, out_axis, in_axis, is_norm or is_bn, is_wn_mag))

    if len(raw) > MAX_STATIC_MODULES:
        idx = np.unique(np.linspace(0, len(raw) - 1, MAX_STATIC_MODULES, dtype=int))
        raw = [raw[int(i)] for i in idx]

    n_tot = max(1, len(raw) - 1)
    targets = []
    for i, item in enumerate(raw):
        mname, kind, coarse, role, wkey, bkey, sh, oa, ia, norm_f, wn_f = item
        targets.append(
            ModuleTarget(
                module_name=mname,
                kind=kind,
                coarse_role=coarse,
                peer_role=role,
                weight_key=wkey,
                bias_key=bkey,
                shape=sh,
                out_axis=oa,
                in_axis=ia,
                is_norm=norm_f,
                is_weight_norm_mag=wn_f,
                depth_index=i,
                depth_frac=float(i) / float(n_tot),
            )
        )
    return targets


def _sample_weight_stats(
    w: np.ndarray, out_axis: int, in_axis: int | None
) -> tuple[float, float, np.ndarray, float]:
    """BF16-rounding-invariant macroscopic RMS, dispersion, channel dev, and zero-col erasure."""
    arr = np.asarray(w, dtype=np.float32)
    if arr.ndim == 1:
        mag = np.abs(arr)
        med = max(float(np.median(mag)), 1e-6)
        log_dev = np.log(np.maximum(mag, 1e-6) / med)
        return math.log(med + 1e-6), float(np.quantile(np.abs(log_dev), 0.90)), np.abs(log_dev), 0.0

    moved = np.moveaxis(arr, out_axis, 0)
    c_out = moved.shape[0]
    flat = moved.reshape(c_out, -1)
    if flat.shape[1] > 4096:
        stride = max(1, flat.shape[1] // 4096)
        flat_s = flat[:, ::stride]
    else:
        flat_s = flat
    row_rms = np.sqrt(np.mean(flat_s * flat_s, axis=1) + 1e-12)
    med_rms = max(float(np.median(row_rms)), 1e-6)
    log_dev = np.log(np.maximum(row_rms, 1e-6) / med_rms)
    w_disp = float(np.quantile(np.abs(log_dev), 0.90))

    zero_frac = 0.0
    if in_axis is not None and arr.ndim >= 2:
        in_moved = np.moveaxis(arr, in_axis, 0)
        c_in = in_moved.shape[0]
        if c_in >= 4:
            in_flat = in_moved.reshape(c_in, -1)
            if in_flat.shape[1] > 2048:
                in_flat = in_flat[:, :: max(1, in_flat.shape[1] // 2048)]
            col_rms = np.sqrt(np.mean(in_flat * in_flat, axis=1) + 1e-12)
            med_col = float(np.median(col_rms))
            if med_col > 1e-5:
                zf = float(np.mean(col_rms < 1e-5 * med_col))
                if 0.05 <= zf <= 0.85:
                    zero_frac = zf
    return math.log(med_rms + 1e-6), w_disp, np.abs(log_dev), zero_frac


def _peer_groups(targets: list[ModuleTarget]) -> list[list[int]]:
    """Group targets by fine peer_role (>=3 members), falling back to (coarse_role, shape/ndim)."""
    by_role: dict[str, list[int]] = {}
    for i, t in enumerate(targets):
        by_role.setdefault(t.peer_role, []).append(i)

    groups: list[list[int]] = []
    leftover: list[int] = []
    for idxs in by_role.values():
        if len(idxs) >= 3:
            groups.append(sorted(idxs))
        else:
            leftover.extend(idxs)

    by_coarse: dict[str, list[int]] = {}
    for i in leftover:
        by_coarse.setdefault(targets[i].coarse_role, []).append(i)
    for idxs in by_coarse.values():
        groups.append(sorted(idxs))
    return groups


def score_absorption_localization(
    targets: list[ModuleTarget],
    pack_a: dict | None,
    pack_b: dict | None,
    get_weight: Callable[[str], np.ndarray],
) -> list[ScoredModule]:
    """Score modules with BF16-invariant static + active-residual activation signals
    and arXiv:2606.15161 Alg. 1 inter-layer perturbation-absorption coupling correction."""
    if not targets:
        return []
    n = len(targets)

    # 1. Zero-call static weight statistics (element-budgeted for fast CPU runtime).
    w_log_rms = np.full(n, np.nan, dtype=np.float64)
    w_disp = np.zeros(n, dtype=np.float64)
    w_zero = np.zeros(n, dtype=np.float64)
    w_ch_scores: list[np.ndarray] = []
    scanned = 0
    for i, t in enumerate(targets):
        c_out = t.out_dim
        if scanned + min(t.numel, 2_000_000) <= MAX_STATIC_ELEMENTS:
            w = get_weight(t.weight_key)
            lr, wd, ch_dev, zf = _sample_weight_stats(w, t.out_axis, t.in_axis)
            w_log_rms[i] = lr
            w_disp[i] = wd
            w_zero[i] = zf
            w_ch_scores.append(ch_dev.astype(np.float64))
            scanned += min(t.numel, 2_000_000)
        else:
            w_ch_scores.append(np.zeros(c_out, dtype=np.float64))

    # 2. Activation statistics from 2 replicated `fit` channel_stats reads (if available).
    raw_gain = np.full(n, np.nan, dtype=np.float64)
    raw_disp_innov = np.zeros(n, dtype=np.float64)
    raw_disp_out = np.zeros(n, dtype=np.float64)
    raw_shift_innov = np.zeros(n, dtype=np.float64)
    act_ch_scores: list[np.ndarray | None] = [None] * n
    act_ch_shifts: list[np.ndarray | None] = [None] * n

    if pack_a and pack_b:
        for i, t in enumerate(targets):
            m = t.module_name
            ko_m, ko_v = m + ":out:mean", m + ":out:var"
            ki_m, ki_v = m + ":in:mean", m + ":in:var"
            if not all(k in pack_a and k in pack_b for k in (ko_m, ko_v)):
                continue
            mo_a, vo_a = np.asarray(pack_a[ko_m], float), np.maximum(np.asarray(pack_a[ko_v], float), 0.0)
            mo_b, vo_b = np.asarray(pack_b[ko_m], float), np.maximum(np.asarray(pack_b[ko_v], float), 0.0)
            if mo_a.shape != mo_b.shape or not (
                np.isfinite(mo_a).all() and np.isfinite(vo_a).all()
                and np.isfinite(mo_b).all() and np.isfinite(vo_b).all()
            ):
                continue

            eo_a = np.sqrt(mo_a * mo_a + vo_a + 1e-8)
            eo_b = np.sqrt(mo_b * mo_b + vo_b + 1e-8)
            so_a = np.sqrt(vo_a + 1e-8)
            so_b = np.sqrt(vo_b + 1e-8)
            med_eo_a = max(float(np.median(eo_a)), 1e-5)
            med_eo_b = max(float(np.median(eo_b)), 1e-5)

            # Input stats for gain jump & downstream-echo suppression.
            d_in = 0.0
            s_dc_in = 0.0
            if all(k in pack_a and k in pack_b for k in (ki_m, ki_v)):
                mi_a, vi_a = np.asarray(pack_a[ki_m], float), np.maximum(np.asarray(pack_a[ki_v], float), 0.0)
                mi_b, vi_b = np.asarray(pack_b[ki_m], float), np.maximum(np.asarray(pack_b[ki_v], float), 0.0)
                if mi_a.shape == mi_b.shape and (
                    np.isfinite(mi_a).all() and np.isfinite(vi_a).all()
                    and np.isfinite(mi_b).all() and np.isfinite(vi_b).all()
                ):
                    ei_a = np.sqrt(mi_a * mi_a + vi_a + 1e-8)
                    ei_b = np.sqrt(mi_b * mi_b + vi_b + 1e-8)
                    si_a = np.sqrt(vi_a + 1e-8)
                    si_b = np.sqrt(vi_b + 1e-8)
                    med_ei_a = max(float(np.median(ei_a)), 1e-5)
                    med_ei_b = max(float(np.median(ei_b)), 1e-5)
                    raw_gain[i] = 0.5 * (
                        math.log((med_eo_a + 1e-5) / (med_ei_a + 1e-5))
                        + math.log((med_eo_b + 1e-5) / (med_ei_b + 1e-5))
                    )
                    di_a = np.log((ei_a + 1e-6) / (med_ei_a + 1e-6))
                    di_b = np.log((ei_b + 1e-6) / (med_ei_b + 1e-6))
                    ai = np.where(di_a * di_b > 0, np.minimum(np.abs(di_a), np.abs(di_b)), 0.0)
                    d_in = float(np.quantile(ai, 0.90))
                    denom_ia = np.maximum(si_a, max(0.25 * float(np.median(si_a)), 1e-5))
                    denom_ib = np.maximum(si_b, max(0.25 * float(np.median(si_b)), 1e-5))
                    s_dc_in = float(np.mean(np.minimum(np.abs(mi_a) / denom_ia, np.abs(mi_b) / denom_ib)))

            # Replicated output dispersion & DC/peer mean shift.
            do_a = np.log((eo_a + 1e-6) / (med_eo_a + 1e-6))
            do_b = np.log((eo_b + 1e-6) / (med_eo_b + 1e-6))
            ao = np.where(do_a * do_b > 0, np.minimum(np.abs(do_a), np.abs(do_b)), 0.0)
            d_out = float(np.quantile(ao, 0.90))
            raw_disp_out[i] = d_out
            raw_disp_innov[i] = max(0.0, d_out - 0.70 * d_in)

            denom_oa = np.maximum(so_a, max(0.25 * float(np.median(so_a)), 1e-5))
            denom_ob = np.maximum(so_b, max(0.25 * float(np.median(so_b)), 1e-5))
            s_dc_out = float(np.mean(np.minimum(np.abs(mo_a) / denom_oa, np.abs(mo_b) / denom_ob)))
            dc_innov = max(0.0, s_dc_out - 0.70 * s_dc_in)

            # Peer-centered channel mean shift (detects partial-channel sign/mean flips).
            cm_a = mo_a - float(np.median(mo_a))
            cm_b = mo_b - float(np.median(mo_b))
            sc_a = max(float(np.median(so_a)), 1e-5)
            sc_b = max(float(np.median(so_b)), 1e-5)
            ch_shift = np.where(cm_a * cm_b > 0, np.minimum(np.abs(cm_a) / sc_a, np.abs(cm_b) / sc_b), 0.0)
            raw_shift_innov[i] = max(dc_innov, 0.5 * float(np.quantile(ch_shift, 0.90)))

            # Only assign per-channel scores when stats dimension matches out_dim
            # (protects against 3D Conv1d [N, C, L] where _channel_dim reduces along L).
            if mo_a.shape == (t.out_dim,):
                signed_shift = np.where(do_a * do_b > 0, 0.5 * (do_a + do_b), 0.0)
                act_ch_scores[i] = ao + 0.35 * ch_shift
                act_ch_shifts[i] = signed_shift

    # 3. Peer-role robust Median/MAD z-scoring + Inter-Layer Perturbation-Absorption Correction.
    z_gain = np.zeros(n, dtype=np.float64)
    z_disp = np.zeros(n, dtype=np.float64)
    z_shift = np.zeros(n, dtype=np.float64)
    z_w_rms = np.zeros(n, dtype=np.float64)
    z_w_disp = np.zeros(n, dtype=np.float64)
    z_zero = np.zeros(n, dtype=np.float64)
    base_scores = np.zeros(n, dtype=np.float64)
    final_scores = np.zeros(n, dtype=np.float64)
    abs_corrs = np.zeros(n, dtype=np.float64)

    for group in _peer_groups(targets):
        g = np.asarray(group, dtype=int)
        z_gain[g] = _robust_mad_z(raw_gain[g], two_sided=True)
        z_disp[g] = _robust_mad_z(raw_disp_innov[g], two_sided=False)
        z_shift[g] = _robust_mad_z(raw_shift_innov[g], two_sided=False)
        z_w_rms[g] = _robust_mad_z(w_log_rms[g], two_sided=True)
        z_w_disp[g] = _robust_mad_z(w_disp[g], two_sided=False)
        z_zero[g] = np.clip(w_zero[g] * 10.0, 0.0, 8.0)

        s_base = (
            z_gain[g]
            + z_disp[g]
            + 0.80 * z_shift[g]
            + 0.65 * z_w_rms[g]
            + 0.50 * z_w_disp[g]
            + 0.85 * z_zero[g]
        )
        base_scores[g] = s_base

        # arXiv:2606.15161v1 Sec. 3.5 & Alg. 1 Eq. 3-4: Inter-Layer Perturbation-Absorption.
        # Compute forward drift amplification ratio r_l = median_{j > l}(D_j + eps) / (D_l + eps)
        # across depth-ordered peers with L >= 3. Positive log(r_l) indicates early layers whose
        # perturbations are amplified downstream; negative log(r_l) indicates absorbed/echo layers.
        if len(g) >= 3 and np.any(raw_disp_out[g] > 1e-4):
            d_prof = raw_disp_out[g]
            eps_d = max(0.10 * float(np.median(d_prof[d_prof > 0])), 1e-3)
            r_vals = np.ones(len(g), dtype=np.float64)
            for k in range(len(g) - 1):
                downstream = float(np.median(d_prof[k + 1 :]))
                r_vals[k] = (downstream + eps_d) / (d_prof[k] + eps_d)
            u_vals = np.clip(np.log(np.maximum(r_vals, 1e-6)), -ABSORPTION_CLIP, ABSORPTION_CLIP)
            delta = u_vals - float(np.mean(u_vals))
            delta_norm = float(np.linalg.norm(delta))
            s_centered_norm = float(np.linalg.norm(s_base - float(np.mean(s_base))))
            if delta_norm > 1e-8 and s_centered_norm > 1e-8:
                lam = ABSORPTION_BETA * (s_centered_norm / delta_norm)
                corr = lam * delta
                abs_corrs[g] = corr
                final_scores[g] = np.maximum(0.0, s_base + corr)
            else:
                final_scores[g] = s_base
        else:
            final_scores[g] = s_base

    scored: list[ScoredModule] = []
    for i, t in enumerate(targets):
        if act_ch_scores[i] is not None:
            ch_sc = act_ch_scores[i] + 0.35 * w_ch_scores[i]
            ch_sh = act_ch_shifts[i]
        else:
            ch_sc = w_ch_scores[i]
            ch_sh = np.zeros(t.out_dim, dtype=np.float64)
        lg = float(raw_gain[i]) if np.isfinite(raw_gain[i]) else 0.0
        scored.append(
            ScoredModule(
                target=t,
                base_score=float(base_scores[i]),
                final_score=float(final_scores[i]),
                absorption_corr=float(abs_corrs[i]),
                z_gain=float(z_gain[i]),
                z_disp=float(z_disp[i]),
                z_shift=float(z_shift[i]),
                z_w_rms=float(z_w_rms[i]),
                z_w_disp=float(z_w_disp[i]),
                z_zero_col=float(z_zero[i]),
                channel_score=ch_sc,
                channel_log_shift=ch_sh,
                layer_gain=lg,
            )
        )
    scored.sort(key=lambda s: (-s.final_score, -s.base_score, s.target.depth_index))
    return scored


# ---------------------------------------------------------------------------
# Stage 2: Elastic-Leader Block Allocation & Parameterization
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InternalBlock:
    label: str
    weight_key: str
    bias_key: str | None
    out_axis: int
    channels: np.ndarray  # sorted int32 output-channel indices
    cost: int
    hint: float  # analytical counter-scale hint in [-0.95, 3.0] or 0.0
    score: float


def _channel_cost(shape: tuple[int, ...], out_axis: int, has_bias: bool) -> int:
    return int(prod(shape) // shape[out_axis]) + (1 if has_bias else 0)


def _compute_elastic_release_plan(
    leader: dict, orig_fn: Callable[[str], np.ndarray], limit: int
) -> tuple[dict[str, np.ndarray], int]:
    """Precompute O(N) weakest-tail entry positions across large 2D+ tensors in `leader`.

    Returns (per_tensor_drop_order, max_release) where each array holds positions into
    `leader[name]` (sorted from weakest to strongest normalized |delta|).
    """
    if not leader:
        return {}, 0
    used = size(leader)
    free = max(0, limit - used)
    desired_room = min(limit, max(2048, int(0.15 * limit)))
    if free >= desired_room:
        return {}, 0

    candidates: list[tuple[str, np.ndarray, np.ndarray]] = []
    total_2d = 0
    for name in sorted(leader):
        idx, vals = leader[name]
        w0 = orig_fn(name)
        if w0.ndim < 2 or len(idx) < 2048:
            continue
        orig_vals = w0.ravel()[idx].astype(np.float32)
        rms = max(float(np.sqrt(np.mean(orig_vals * orig_vals) + 1e-12)), 1e-6)
        norm_delta = np.abs(vals.astype(np.float32) - orig_vals) / rms
        candidates.append((name, norm_delta, idx))
        total_2d += len(idx)

    if total_2d < 2048:
        return {}, 0
    max_release = min(int(0.15 * limit), total_2d // 4, desired_room - free)
    if max_release <= 0:
        return {}, 0

    # Allocate release quotas proportionally across eligible 2D+ leader tensors.
    plan: dict[str, np.ndarray] = {}
    remaining = max_release
    for i, (name, norm_delta, _) in enumerate(candidates):
        quota = (
            remaining
            if i == len(candidates) - 1
            else min(remaining, int(round(max_release * (len(norm_delta) / total_2d))))
        )
        quota = min(quota, len(norm_delta) // 3)
        if quota <= 0:
            continue
        if quota < len(norm_delta):
            part = np.argpartition(norm_delta, quota - 1)[:quota]
            order = part[np.argsort(norm_delta[part], kind="stable")]
        else:
            order = np.argsort(norm_delta, kind="stable")
        plan[name] = order.astype(np.int32)
        remaining -= len(order)
        if remaining <= 0:
            break
    return plan, sum(len(v) for v in plan.values())


def allocate_internal_blocks(
    scored: list[ScoredModule],
    leader: dict,
    internal_budget: int,
    max_blocks: int,
    tight_release: bool = False,
) -> list[InternalBlock]:
    """Allocate up to `max_blocks` strictly disjoint internal blocks with depth-half diversity
    and concentration-aware sizing inside `internal_budget`."""
    if internal_budget <= 0 or max_blocks <= 0 or not scored:
        return []
    excluded = set(leader.keys())
    eligible = [
        s
        for s in scored
        if s.target.weight_key not in excluded
        and (s.target.bias_key is None or s.target.bias_key not in excluded)
    ]
    if not eligible:
        return []

    # Depth-half diversity: if both early (<0.5) and late (>=0.5) halves have strong anomalies,
    # ensure both halves appear near the front so two-layer faults are jointly covered.
    ordered: list[ScoredModule] = []
    seen_mods: set[str] = set()
    early = [s for s in eligible if s.target.depth_frac < 0.5]
    late = [s for s in eligible if s.target.depth_frac >= 0.5]
    if early and late and early[0].final_score >= 1.5 and late[0].final_score >= 1.5:
        first_pair = sorted([early[0], late[0]], key=lambda s: -s.final_score)
        for s in first_pair:
            ordered.append(s)
            seen_mods.add(s.target.module_name)

    # Fill remaining ordered candidates from eligible before promoting adjacent norm gates.
    for s in eligible:
        if s.target.module_name not in seen_mods:
            ordered.append(s)
            seen_mods.add(s.target.module_name)

    # Adjacent full-channel Norm/Scale gate promotion:
    # Whenever a top-scoring 2D+ layer is too large to fit completely inside `internal_budget`,
    # promote the closest in-block / immediately adjacent 1D Norm/Scale (or weight-norm mag)
    # layer so 100% of that sub-block's channels can be attenuated/rescaled at ~1/50th the edit cost.
    block_idx_re = re.compile(r"(?:^|\.)(\d+)(?:\.|$)")

    def _block_nums(mname: str) -> tuple[str, ...]:
        return tuple(block_idx_re.findall(mname))

    norm_candidates = [
        s for s in eligible if (s.target.is_norm or s.target.is_weight_norm_mag)
    ]
    promoted_norms: list[ScoredModule] = []
    gate_gain_override: dict[str, float] = {}
    for s in ordered[:3]:
        t = s.target
        if t.is_norm or t.is_weight_norm_mag or s.final_score < 2.0:
            continue
        full_cost_s = t.out_dim * _channel_cost(t.shape, t.out_axis, t.bias_key is not None)
        if full_cost_s <= int(0.85 * internal_budget):
            continue
        s_nums = _block_nums(t.module_name)
        best_gate = None
        best_key = (999, 999, 999)
        for ns in norm_candidates:
            nt = ns.target
            ncost = nt.out_dim * _channel_cost(nt.shape, nt.out_axis, nt.bias_key is not None and not nt.is_weight_norm_mag)
            if ncost > internal_budget:
                continue
            dist = abs(nt.depth_index - t.depth_index)
            same_blk = bool(s_nums and _block_nums(nt.module_name) == s_nums)
            if not same_blk and dist > 3:
                continue
            # Prefer immediately preceding same-block norm gate (e.g. Pre-LN before MLP/Attn).
            rank_key = (0 if same_blk else 1, 0 if nt.depth_index < t.depth_index else 1, dist)
            if rank_key < best_key:
                best_key = rank_key
                best_gate = ns
        if best_gate is not None and best_gate.target.module_name not in gate_gain_override:
            promoted_norms.append(best_gate)
            gate_gain_override[best_gate.target.module_name] = s.layer_gain

    if promoted_norms:
        prom_names = {p.target.module_name for p in promoted_norms}
        ordered = promoted_norms + [s for s in ordered if s.target.module_name not in prom_names]
    else:
        norms = [s for s in eligible if (s.target.is_norm or s.target.is_weight_norm_mag)]
        if norms and ordered and not any(s.target.is_norm or s.target.is_weight_norm_mag for s in ordered[:max_blocks]):
            top_norm = norms[0]
            if top_norm.target.numel <= internal_budget:
                insert_pos = min(1 if tight_release else 2, len(ordered))
                ordered = [s for s in ordered if s.target.module_name != top_norm.target.module_name]
                ordered.insert(insert_pos, top_norm)

    # Deduplicate by weight_key while preserving order.
    dedup: list[ScoredModule] = []
    used_wkeys: set[str] = set()
    for s in ordered:
        if s.target.weight_key not in used_wkeys:
            used_wkeys.add(s.target.weight_key)
            dedup.append(s)

    blocks: list[InternalBlock] = []
    rem_budget = internal_budget
    dominant_single = (
        len(dedup) >= 1
        and dedup[0].final_score >= 2.5
        and (len(dedup) == 1 or dedup[0].final_score >= 1.65 * max(dedup[1].final_score, 1e-6))
    )
    n_strong = sum(1 for s in dedup[:max_blocks] if s.final_score >= 2.0)

    for s in dedup:
        if len(blocks) >= max_blocks or rem_budget <= 0:
            break
        t = s.target
        has_bias = t.bias_key is not None and not t.is_weight_norm_mag
        per_ch = _channel_cost(t.shape, t.out_axis, has_bias)
        if per_ch > rem_budget:
            # Try weight-only if dropping bias lets at least 1 channel fit.
            has_bias = False
            per_ch = _channel_cost(t.shape, t.out_axis, False)
            if per_ch > rem_budget:
                continue

        slots_left = max_blocks - len(blocks)
        full_cost = t.out_dim * per_ch
        if t.is_norm or t.is_weight_norm_mag:
            # Never fragment tiny 1D Norm/Scale gates into partial channels; require full vector.
            if full_cost > rem_budget:
                continue
            cap_here = full_cost
        elif dominant_single and len(blocks) == 0:
            cap_here = full_cost if full_cost <= rem_budget else min(rem_budget, int(0.92 * internal_budget))
        elif n_strong >= 2 and len(blocks) < 2:
            cap_here = min(rem_budget, max(per_ch, int(0.48 * internal_budget)))
        else:
            cap_here = min(rem_budget, max(per_ch, rem_budget // max(1, slots_left)))

        max_ch = min(t.out_dim, cap_here // per_ch)
        if max_ch <= 0:
            continue

        def _hint_for(ch_idx: np.ndarray) -> float:
            eff_gain = gate_gain_override.get(t.module_name, s.layer_gain)
            sh_vals = s.channel_log_shift[ch_idx] if len(s.channel_log_shift) == t.out_dim else np.zeros(1)
            med_sh = float(np.median(sh_vals)) if len(sh_vals) else 0.0
            if abs(med_sh) >= 0.65:
                return float(np.clip(math.exp(-med_sh) - 1.0, -0.95, 3.0))
            if abs(eff_gain) >= 0.85:
                return float(np.clip(math.exp(-eff_gain) - 1.0, -0.95, 3.0))
            return 0.0

        # Split into [outliers] + [rest] only when the anomaly is subset-concentrated
        # (not a whole-layer gain/RMS shift) and genuine multi-channel outliers exist.
        ch_sc = s.channel_score
        whole_layer_shift = (s.z_gain >= 2.0) or (s.z_w_rms >= 2.0) or (s.z_shift >= 2.5)
        can_split = (
            not t.is_norm
            and not t.is_weight_norm_mag
            and not whole_layer_shift
            and t.out_dim >= 8
            and slots_left >= 2
            and len(ch_sc) == t.out_dim
            and float(np.max(ch_sc)) > 0.0
        )
        did_split = False
        if can_split:
            med_c = float(np.median(ch_sc))
            mad_c = 1.4826 * float(np.median(np.abs(ch_sc - med_c)))
            thresh = max(med_c + 3.0 * mad_c, med_c + 0.35)
            outliers = np.flatnonzero(ch_sc > thresh).astype(np.int32)
            lo_cnt = max(2, int(0.08 * t.out_dim))
            hi_cnt = int(0.65 * t.out_dim)
            if lo_cnt <= len(outliers) <= hi_cnt and len(outliers) <= max_ch:
                order_out = outliers[np.argsort(-ch_sc[outliers], kind="stable")]
                out_sel = np.sort(order_out[:max_ch])
                cost_out = int(len(out_sel) * per_ch)
                blocks.append(
                    InternalBlock(
                        label=f"{t.module_name}[outliers:{len(out_sel)}/{t.out_dim}]",
                        weight_key=t.weight_key,
                        bias_key=t.bias_key if has_bias else None,
                        out_axis=t.out_axis,
                        channels=out_sel,
                        cost=cost_out,
                        hint=_hint_for(out_sel),
                        score=s.final_score,
                    )
                )
                rem_budget -= cost_out
                did_split = True

                # Include complement channels when splitting a dominant layer so no faulty
                # channels are stranded outside the search space.
                rest = np.setdiff1d(np.arange(t.out_dim, dtype=np.int32), out_sel)
                rem_cap = min(rem_budget, cap_here - cost_out)
                if len(rest) > 0 and rem_cap >= per_ch and len(blocks) < max_blocks and (dominant_single or n_strong <= 1):
                    k_rest = min(len(rest), rem_cap // per_ch)
                    rest_sel = np.sort(rest[np.argsort(-ch_sc[rest], kind="stable")[:k_rest]])
                    cost_rest = int(len(rest_sel) * per_ch)
                    blocks.append(
                        InternalBlock(
                            label=f"{t.module_name}[rest:{len(rest_sel)}/{t.out_dim}]",
                            weight_key=t.weight_key,
                            bias_key=t.bias_key if has_bias else None,
                            out_axis=t.out_axis,
                            channels=rest_sel,
                            cost=cost_rest,
                            hint=_hint_for(rest_sel),
                            score=s.final_score * 0.75,
                        )
                    )
                    rem_budget -= cost_rest

        if not did_split:
            if max_ch >= t.out_dim:
                sel = np.arange(t.out_dim, dtype=np.int32)
            else:
                sel = np.sort(np.argsort(-ch_sc, kind="stable")[:max_ch].astype(np.int32))
            cost_all = int(len(sel) * per_ch)
            blocks.append(
                InternalBlock(
                    label=f"{t.module_name}[{len(sel)}/{t.out_dim}]",
                    weight_key=t.weight_key,
                    bias_key=t.bias_key if has_bias else None,
                    out_axis=t.out_axis,
                    channels=sel,
                    cost=cost_all,
                    hint=_hint_for(sel),
                    score=s.final_score,
                )
            )
            rem_budget -= cost_all

    return blocks


class ElasticBlockAdapter:
    """Maps coordinate vector x in R^d to a strictly budget-safe sparse edit dictionary.

    - Coordinates 0..n_parent-1 scale `ep.leader` (either 1 unified scale or Core/Tail split)
      at ZERO extra edit cost; x = 0 reproduces `ep.leader` bit-for-bit.
    - Coordinates n_parent..d-1 multiplicatively scale disjoint internal blocks by (1 + x_j).
    - When `ep.leader` is budget-tight and internal coordinates are active, releases ONLY the
      exact minimum overflow of precomputed weakest 2D+ tail entries from `ep.leader`.
    """

    def __init__(
        self,
        orig_fn: Callable[[str], np.ndarray],
        limit: int,
        leader: dict,
        blocks: list[InternalBlock],
        split_parent_core_tail: bool,
        release_plan: dict[str, np.ndarray],
    ):
        self.orig_fn = orig_fn
        self.limit = int(limit)
        self.leader = leader
        self.blocks = blocks
        self.release_plan = release_plan
        self.used_leader = size(leader)

        # Parent coordinate layout.
        self.n_parent = 0
        self.core_masks: dict[str, np.ndarray] = {}
        self.coord_names: list[str] = []
        self.is_parent_coord: list[bool] = []
        self.is_tail_coord: list[bool] = []
        self.lo_bounds: list[float] = []
        self.hi_bounds: list[float] = []
        self.hints: list[float] = []

        if self.used_leader > 0:
            if split_parent_core_tail and self.used_leader >= 1024:
                self.n_parent = 2
                self._build_core_tail_masks()
                self.coord_names.extend(["parent_core", "parent_tail"])
                self.is_parent_coord.extend([True, True])
                self.is_tail_coord.extend([False, True])
                self.lo_bounds.extend([-1.0, -1.0])
                self.hi_bounds.extend([2.0, 2.0])
                self.hints.extend([0.0, 0.0])
            else:
                self.n_parent = 1
                self.coord_names.append("parent_scale")
                self.is_parent_coord.append(True)
                self.is_tail_coord.append(False)
                self.lo_bounds.append(-1.0)
                self.hi_bounds.append(2.0)
                self.hints.append(0.0)

        for blk in blocks:
            self.coord_names.append(blk.label)
            self.is_parent_coord.append(False)
            self.is_tail_coord.append(False)
            self.lo_bounds.append(-2.5)
            self.hi_bounds.append(4.0)
            self.hints.append(blk.hint)

        self.dim = len(self.coord_names)
        self.lo = np.asarray(self.lo_bounds, dtype=np.float64)
        self.hi = np.asarray(self.hi_bounds, dtype=np.float64)
        self.hint_vec = np.asarray(self.hints, dtype=np.float64)

        # Pre-cache leader original values at edited indices for fast vector scaling.
        self._leader_orig: dict[str, np.ndarray] = {}
        self._leader_delta: dict[str, np.ndarray] = {}
        self._leader_dtype: dict[str, np.dtype] = {}
        for name, (idx, vals) in self.leader.items():
            w0 = self.orig_fn(name)
            o = w0.ravel()[idx].astype(np.float32)
            self._leader_orig[name] = o
            self._leader_delta[name] = vals.astype(np.float32) - o
            self._leader_dtype[name] = w0.dtype

        # Precompute flat release priority list across tensors for O(overflow) dropping.
        self._release_total = sum(len(v) for v in self.release_plan.values())
        self._release_tensors = sorted(self.release_plan.keys())

    def _build_core_tail_masks(self) -> None:
        all_scores = []
        per_t: dict[str, np.ndarray] = {}
        for name in sorted(self.leader):
            idx, vals = self.leader[name]
            w0 = self.orig_fn(name)
            o = w0.ravel()[idx].astype(np.float32)
            rms = max(float(np.sqrt(np.mean(o * o) + 1e-12)), 1e-6)
            sc = np.abs(vals.astype(np.float32) - o) / rms
            per_t[name] = sc
            all_scores.append(sc)
        cat = np.concatenate(all_scores)
        thresh = float(np.quantile(cat, 0.25))
        for name, sc in per_t.items():
            self.core_masks[name] = sc >= thresh

    def clip(self, x: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(x, dtype=np.float64), self.lo, self.hi)

    def build_edits(self, x: np.ndarray) -> dict | None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape != (self.dim,) or not np.isfinite(arr).all():
            return None
        arr = self.clip(arr)

        # 1. Build internal block edits first so we know exact internal parameter demand.
        internal_arrays: dict[str, np.ndarray] = {}
        for k, blk in enumerate(self.blocks):
            xj = float(arr[self.n_parent + k])
            if abs(xj) <= 1e-7:
                continue
            alpha = 1.0 + xj
            w = internal_arrays.get(blk.weight_key)
            if w is None:
                w = self.orig_fn(blk.weight_key).copy(order="C")
                internal_arrays[blk.weight_key] = w
            sl = [slice(None)] * w.ndim
            sl[blk.out_axis] = blk.channels
            w[tuple(sl)] = np.clip(w[tuple(sl)].astype(np.float32) * alpha, -MAX_WEIGHT_ABS, MAX_WEIGHT_ABS).astype(w.dtype)
            if blk.bias_key is not None:
                b = internal_arrays.get(blk.bias_key)
                if b is None:
                    b = self.orig_fn(blk.bias_key).copy(order="C")
                    internal_arrays[blk.bias_key] = b
                b[blk.channels] = np.clip(
                    b[blk.channels].astype(np.float32) * alpha, -MAX_WEIGHT_ABS, MAX_WEIGHT_ABS
                ).astype(b.dtype)

        internal_edits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name, cand in internal_arrays.items():
            orig = self.orig_fn(name)
            if not np.isfinite(cand).all():
                return None
            part = sparse(orig, np.clip(cand, -MAX_WEIGHT_ABS, MAX_WEIGHT_ABS))
            if part is not None:
                internal_edits[name] = part
        internal_used = size(internal_edits)

        # 2. Build parent leader edits (exact at x_parent == 0, with on-demand elastic tail release).
        edits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if self.used_leader > 0:
            if self.n_parent == 2:
                x_core, x_tail = float(arr[0]), float(arr[1])
                s_core, s_tail = 1.0 + x_core, 1.0 + x_tail
                exact_parent = abs(x_core) <= 1e-7 and abs(x_tail) <= 1e-7
            else:
                x_core = float(arr[0])
                s_core, s_tail = 1.0 + x_core, 1.0 + x_core
                exact_parent = abs(x_core) <= 1e-7

            # Compute parent entries before elastic release.
            parent_parts: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            parent_used = 0
            for name, (idx, vals) in self.leader.items():
                if exact_parent:
                    new_vals = np.clip(vals, -MAX_WEIGHT_ABS, MAX_WEIGHT_ABS).astype(self._leader_dtype[name])
                    keep = np.ones(len(idx), dtype=bool)
                else:
                    o = self._leader_orig[name]
                    d = self._leader_delta[name]
                    if self.n_parent == 2:
                        cm = self.core_masks[name]
                        mult = np.where(cm, s_core, s_tail).astype(np.float32)
                    else:
                        mult = np.float32(s_core)
                    new_vals = np.clip(o + mult * d, -MAX_WEIGHT_ABS, MAX_WEIGHT_ABS).astype(self._leader_dtype[name])
                    keep = new_vals != o.astype(self._leader_dtype[name])
                if not np.isfinite(new_vals).all():
                    return None
                parent_parts[name] = (idx, new_vals, keep)
                parent_used += int(np.count_nonzero(keep))

            # Release ONLY exact overflow from precomputed weakest 2D+ tail positions.
            overflow = max(0, parent_used + internal_used - self.limit)
            if overflow > 0:
                if overflow > self._release_total:
                    return None
                rem_drop = overflow
                for name in self._release_tensors:
                    if rem_drop <= 0:
                        break
                    idx, new_vals, keep = parent_parts[name]
                    order = self.release_plan[name]
                    active_in_order = order[keep[order]]
                    take = min(rem_drop, len(active_in_order))
                    if take > 0:
                        keep = keep.copy()
                        keep[active_in_order[:take]] = False
                        parent_parts[name] = (idx, new_vals, keep)
                        rem_drop -= take
                if rem_drop > 0:
                    return None

            for name, (idx, new_vals, keep) in parent_parts.items():
                if keep.any():
                    edits[name] = (idx[keep], new_vals[keep])

        edits.update(internal_edits)
        if size(edits) > self.limit:
            return None
        return edits


# ---------------------------------------------------------------------------
# Stage 3: Scalar-Only ZoAR (arXiv:2506.14460) + R-AdaZO (arXiv:2502.01014)
# ---------------------------------------------------------------------------


@dataclass
class ZoARState:
    m: np.ndarray
    v: np.ndarray
    step: int = 0


def zoar_gradient_step(
    theta: np.ndarray,
    history: list[tuple[np.ndarray, float]],
    mu: float,
    eta: float,
    state: ZoARState,
    beta1: float = 0.60,
    beta2: float = 0.80,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Compute one ZoAR (arXiv:2506.14460 Alg. 1, Sec. 3.3, Eq. 13) + R-AdaZO
    (arXiv:2502.01014 / PMLR v267) ascent step from scalar query history H_t.

    Returns (delta_theta, grad_est, valid).
    """
    d = len(theta)
    if len(history) < 2 or d == 0:
        return np.zeros(d, dtype=np.float64), np.zeros(d, dtype=np.float64), False

    mu_eff = max(float(mu), 1e-4)
    sigma_is = max(2.0, math.sqrt(float(d)))

    xs = np.stack([p[0] for p in history], axis=0)
    ys = np.asarray([p[1] for p in history], dtype=np.float64)
    valid_y = np.isfinite(ys)
    if valid_y.sum() < 2:
        return np.zeros(d, dtype=np.float64), np.zeros(d, dtype=np.float64), False
    xs, ys = xs[valid_y], ys[valid_y]

    u_raw = (xs - theta[None, :]) / mu_eff
    norms_sq = np.sum(u_raw * u_raw, axis=1)
    weights = np.exp(-0.5 * norms_sq / (sigma_is * sigma_is))
    keep = weights >= 0.05
    if keep.sum() < 2:
        # Fallback to closest points in history if all were far.
        top_k = np.argsort(norms_sq)[: min(len(ys), max(3, d + 1))]
        u_raw, ys, weights = u_raw[top_k], ys[top_k], np.maximum(weights[top_k], 0.05)
    else:
        u_raw, ys, weights = u_raw[keep], ys[keep], weights[keep]

    w_sum = float(np.sum(weights))
    if w_sum <= 1e-12 or float(np.max(ys) - np.min(ys)) <= 1e-12:
        return np.zeros(d, dtype=np.float64), np.zeros(d, dtype=np.float64), False

    # Averaged policy baseline b_t (exact mean when weights equal, IS-weighted off-policy).
    b_t = float(np.sum(weights * ys) / w_sum)

    # Cap individual off-policy displacements to prevent huge leverage from far landmarks.
    u_norms = np.sqrt(np.sum(u_raw * u_raw, axis=1) + 1e-12)
    u_scaled = u_raw / np.maximum(1.0, u_norms / max(1.0, math.sqrt(float(d))))[:, None]

    # Exact ZoAR Eq. (13) normalization: 1 / (|H| - 1) generalizes to 1 / (sum(w) - max(w)).
    denom = max(w_sum - float(np.max(weights)), 1e-6)
    g_t = np.sum((weights * (ys - b_t) / mu_eff)[:, None] * u_scaled, axis=0) / denom
    if not np.isfinite(g_t).all() or float(np.linalg.norm(g_t)) <= 1e-12:
        return np.zeros(d, dtype=np.float64), np.zeros(d, dtype=np.float64), False

    # R-AdaZO (arXiv:2502.01014): variance-reduced 1st moment + refined 2nd moment on m_hat^2.
    # Global second-moment floor (0.25 * max(v_hat)) preserves exact objective-scale invariance
    # while preventing coordinate-wise noise amplification under ultra-low (5-15) step counts.
    state.step += 1
    state.m = beta1 * state.m + (1.0 - beta1) * g_t
    m_hat = state.m / (1.0 - beta1**state.step)
    state.v = beta2 * state.v + (1.0 - beta2) * (m_hat * m_hat)
    v_hat = state.v / (1.0 - beta2**state.step)

    v_max = max(float(np.max(v_hat)), 1e-24)
    zeta = 0.25 * v_max + 1e-24
    raw_step = float(eta) * m_hat / np.sqrt(v_hat + zeta)

    # Trust-region cap on step norm.
    step_cap = max(0.15, 1.25 * mu_eff)
    step_norm = float(np.linalg.norm(raw_step))
    if step_norm > step_cap:
        raw_step = raw_step * (step_cap / step_norm)
    return raw_step, g_t, True


def screening_guard_accepts(
    has_parent: bool,
    parent_gain: float,
    parent_se: float,
    cand_gain: float,
    cand_se: float,
) -> bool:
    """Strict scalar paired-SE guard protecting intact controls and confirmed parent leaders."""
    if not (math.isfinite(cand_gain) and math.isfinite(cand_se)) or cand_gain <= 0.0:
        return False
    se_c = max(0.0, float(cand_se))
    if not has_parent:
        if se_c > 0.0:
            return cand_gain > 2.25 * se_c
        return cand_gain > 1e-6
    se_p = max(0.0, float(parent_se)) if math.isfinite(parent_se) else 0.0
    margin = max(0.015 * abs(parent_gain), 0.30 * max(se_c, se_p), 1e-6)
    return (cand_gain > parent_gain + margin) and (cand_gain > 1.75 * se_c if se_c > 0.0 else True)


def scalar_zoar_search(
    adapter: ElasticBlockAdapter,
    eval_fn: Callable[[dict], tuple[float, float] | None],
    budget_left_fn: Callable[[], int],
    parent_gain: float,
    parent_se: float,
    seed: int,
) -> tuple[np.ndarray, dict | None, float, float, dict]:
    """Strictly scalar-only ZoAR + R-AdaZO search over `adapter`'s d <= 6 coordinates."""
    d = adapter.dim
    rng = np.random.default_rng(seed * 1009 + 46003)
    has_parent = adapter.used_leader > 0
    zero_x = np.zeros(d, dtype=np.float64)

    inc_x = zero_x.copy()
    inc_edits: dict | None = None
    inc_gain = float(parent_gain) if has_parent else 0.0
    inc_se = float(parent_se) if has_parent else 0.0
    best_found = False

    cache: dict[str, tuple[float, float]] = {}
    if has_parent:
        base_edits = adapter.build_edits(zero_x)
        if base_edits is not None:
            cache[_edit_digest(base_edits)] = (inc_gain, inc_se)

    history: list[tuple[np.ndarray, float]] = [(zero_x.copy(), inc_gain)]
    max_hist = max(10, 3 * d)
    stats = {"evals": 0, "cache_hits": 0, "ties": 0, "zoar_steps": 0, "zoar_improves": 0}

    def probe(x_cand: np.ndarray) -> tuple[float, float, bool] | None:
        nonlocal inc_x, inc_edits, inc_gain, inc_se, best_found
        xc = adapter.clip(x_cand)
        edits = adapter.build_edits(xc)
        if edits is None:
            return None
        if not edits:
            return 0.0, 0.0, False
        dig = _edit_digest(edits)
        if dig in cache:
            stats["cache_hits"] += 1
            g, se = cache[dig]
            return g, se, False
        if budget_left_fn() <= 0:
            return None
        res = eval_fn(edits)
        if res is None:
            return None
        g, se = float(res[0]), float(res[1])
        stats["evals"] += 1
        cache[dig] = (g, se)
        history.append((xc.copy(), g))
        if len(history) > max_hist:
            del history[:-max_hist]
        improved = g > inc_gain + 1e-12
        if improved:
            inc_x = xc.copy()
            inc_edits = edits
            inc_gain = g
            inc_se = se
            best_found = True
        elif abs(g - inc_gain) <= 1e-12:
            stats["ties"] += 1
        return g, se, improved

    # Phase A: Optional 1-call analytical counter-scale warm-start.
    if float(np.linalg.norm(adapter.hint_vec)) > 0.15 and budget_left_fn() >= 2:
        probe(adapter.hint_vec)

    # Phase B: Structured axis discovery + discrete fault landmarks (populates replay buffer H).
    coord_sens = np.zeros(d, dtype=np.float64)
    for j in range(d):
        if budget_left_fn() <= 0:
            break
        base_x = inc_x.copy()
        base_f = inc_gain

        if adapter.is_tail_coord[j]:
            # Test pruning noisy bottom-25% tail of parent leader directly.
            cand_prune = base_x.copy()
            cand_prune[j] = -1.0
            r_prune = probe(cand_prune)
            if r_prune is not None:
                coord_sens[j] = max(coord_sens[j], abs(r_prune[0] - base_f))
            continue

        tau = 0.35 if adapter.is_parent_coord[j] else 0.65
        xp = base_x.copy()
        xp[j] = base_x[j] + tau
        rp = probe(xp)
        fp = rp[0] if rp is not None else base_f

        xm = base_x.copy()
        xm[j] = base_x[j] - tau
        rm = probe(xm) if budget_left_fn() > 0 else None
        fm = rm[0] if rm is not None else base_f

        coord_sens[j] = max(abs(fp - base_f), abs(fm - base_f))

        # Targeted discrete fault landmarks (only on internal blocks!).
        if not adapter.is_parent_coord[j] and budget_left_fn() > 0:
            if fm > base_f + 1e-9 and fm >= fp:
                # Attenuation helped: test exact excision (alpha=0 => x=-1) and sign-flip (alpha=-1 => x=-2).
                xe = base_x.copy()
                xe[j] = -1.0
                re_ = probe(xe)
                if re_ is not None and re_[0] > fm + 1e-9 and budget_left_fn() > 0:
                    xs = base_x.copy()
                    xs[j] = -2.0
                    probe(xs)
            elif fp > base_f + 1e-9 and fp > fm:
                # Amplification helped: test 4x reversal landmark (x=3 => alpha=4).
                xb = base_x.copy()
                xb[j] = 3.0
                probe(xb)
            elif abs(fp - base_f) <= 1e-9 and abs(fm - base_f) <= 1e-9 and j < adapter.n_parent + 2:
                # Tie-expansion on discrete/flat metrics: probe exact bypass landmark.
                xe = base_x.copy()
                xe[j] = -1.0
                re_ = probe(xe)
                if re_ is not None:
                    coord_sens[j] = max(coord_sens[j], abs(re_[0] - base_f))

    # Phase C: Scalar-only ZoAR + R-AdaZO loop with Experience Replay & Averaged Baseline.
    theta = inc_x.copy()
    mu = 0.45
    eta = 0.40
    zoar_state = ZoARState(m=np.zeros(d, dtype=np.float64), v=np.zeros(d, dtype=np.float64))

    max_iters = 4 * max(1, budget_left_fn())
    no_eval_streak = 0
    for _ in range(max_iters):
        if budget_left_fn() < 2:
            break
        evals_before = stats["evals"]

        # K=2 antithetic probes when >= 4 calls remain, else K=1 (ZoAR Advantage d: reuse allows K=1).
        k_probes = 2 if budget_left_fn() >= 4 else 1
        sens_w = np.ones(d, dtype=np.float64)
        if float(np.max(coord_sens)) > 1e-9:
            sens_w = 0.35 + 0.65 * (coord_sens / float(np.max(coord_sens)))

        u = rng.normal(size=d) * sens_w
        unorm = float(np.linalg.norm(u))
        if unorm < 1e-9:
            u = np.ones(d, dtype=np.float64) / math.sqrt(float(d))
        else:
            u = u / unorm

        before_inc = inc_gain
        probe_gains = []
        r1 = probe(theta + mu * u)
        if r1 is not None:
            probe_gains.append(r1[0])
        if k_probes == 2 and budget_left_fn() >= 2:
            r2 = probe(theta - mu * u)
            if r2 is not None:
                probe_gains.append(r2[0])

        # Compute ZoAR + R-AdaZO ascent update from the entire recent query history H_t!
        if budget_left_fn() >= 1:
            delta, _, ok = zoar_gradient_step(theta, history, mu=mu, eta=eta, state=zoar_state)
            if ok:
                stats["zoar_steps"] += 1
                cand = adapter.clip(theta + delta)
                rc = probe(cand)
                if rc is not None:
                    probe_gains.append(rc[0])
                    if rc[0] > before_inc + 1e-12:
                        stats["zoar_improves"] += 1

        if stats["evals"] == evals_before:
            no_eval_streak += 1
            if no_eval_streak >= 3:
                break
            mu = float(rng.uniform(0.12, 1.35))
            continue
        no_eval_streak = 0

        # Tie-expanding / loss-shrinking radius & incumbent anchoring.
        if inc_gain > before_inc + 1e-12:
            theta = inc_x.copy()
            eta = min(0.85, eta * 1.15)
            mu = min(1.50, mu * 1.10)
        elif probe_gains and all(abs(pg - before_inc) <= 1e-12 for pg in probe_gains):
            # Flat discrete plateau -> expand probe radius to break ties.
            mu = min(1.80, mu * 1.60)
        else:
            theta = inc_x.copy()
            mu = max(0.08, mu * 0.65)
            eta = max(0.08, eta * 0.70)

    # Spend any single leftover call on one final ZoAR step from full history H_t.
    if budget_left_fn() == 1:
        delta, _, ok = zoar_gradient_step(inc_x, history, mu=mu, eta=eta, state=zoar_state)
        if ok:
            stats["zoar_steps"] += 1
            rc = probe(adapter.clip(inc_x + delta))
            if rc is not None and rc[2]:
                stats["zoar_improves"] += 1

    if not best_found:
        return zero_x, None, inc_gain, inc_se, stats
    return inc_x, inc_edits, inc_gain, inc_se, stats


# ---------------------------------------------------------------------------
# Residual-budget refinement & complete Round 00046 entry runner
# ---------------------------------------------------------------------------


def zoar_refine(ep: Episode, seed: int, confirm_reserve: int, parent_se: float) -> None:
    """Run Round 00046 residual-budget refinement strictly within remaining pre-confirm calls."""
    rem_total = (ep.cap - confirm_reserve) - ep.passes
    if rem_total < 2 or min(len(ep.fit), len(ep.screen)) < 2:
        return
    if ep.api.usage().get("time_remaining_sec", 1500.0) < MIN_TIME_REMAINING_SEC:
        return

    targets = discover_module_targets(ep.info)
    if not targets:
        return

    has_parent = bool(ep.leader)
    parent_gain = float(ep.best[0]) if has_parent else 0.0

    # Stage 1: 2-call Active-Residual-State channel_stats read (only if >= 5 calls remain).
    pack_a, pack_b = None, None
    diag_calls = 0
    if rem_total >= 5:
        try:
            # Install ep.leader so reads measure the active residual state!
            ep.install(ep.leader if has_parent else {})
            diag_mods = [t.module_name for t in targets[:MAX_DIAG_MODULES]]
            is_var_audio = (
                "lengths" in ep.info.get("dev_fields", {})
                or ep.objective in ("asr", "audio_reconstruction")
            )
            n_diag = 2 if is_var_audio else min(32, len(ep.fit))
            fit_sub = spread(ep.fit, n_diag)
            if len(fit_sub) >= 2:
                half_a, half_b = fit_sub[::2], fit_sub[1::2]
                req_base = dict(
                    type="read",
                    model="edited" if has_parent else "original",
                    modules=diag_mods,
                    module_inputs=True,
                    outputs=False,
                    reduce="channel_stats",
                )
                _, pack_a = ep.call(req_base, half_a, reserve=confirm_reserve)
                diag_calls += 1
                _, pack_b = ep.call(req_base, half_b, reserve=confirm_reserve)
                diag_calls += 1
        except BudgetStop:
            return

    scored = score_absorption_localization(targets, pack_a, pack_b, ep.orig)

    # Stage 2: Elastic-Leader Block Allocation.
    release_plan, max_release = _compute_elastic_release_plan(ep.leader, ep.orig, ep.limit)
    free = max(0, ep.limit - size(ep.leader))
    internal_budget = free + max_release

    rem_search = (ep.cap - confirm_reserve) - ep.passes
    split_core_tail = has_parent and size(ep.leader) >= 1024 and rem_search >= 9
    n_parent_coords = (2 if split_core_tail else 1) if has_parent else 0
    max_int_blocks = min(6 - n_parent_coords, max(1, rem_search // 2))
    blocks = allocate_internal_blocks(
        scored,
        ep.leader,
        internal_budget,
        max_blocks=max_int_blocks,
        tight_release=(max_release > 0),
    )

    adapter = ElasticBlockAdapter(
        orig_fn=ep.orig,
        limit=ep.limit,
        leader=ep.leader,
        blocks=blocks,
        split_parent_core_tail=split_core_tail,
        release_plan=release_plan,
    )
    if adapter.dim == 0:
        return

    _safe_log(
        ep,
        "round_00046_config",
        has_parent=has_parent,
        parent_edits=size(ep.leader),
        free_edits=free,
        max_release=max_release,
        diag_calls=diag_calls,
        rem_search=rem_search,
        dim=adapter.dim,
        coords=adapter.coord_names,
        top_scores=[round(s.final_score, 3) for s in scored[:4]],
    )

    def budget_left() -> int:
        if ep.api.usage().get("time_remaining_sec", 1500.0) < MIN_TIME_REMAINING_SEC:
            return 0
        return max(0, (ep.cap - confirm_reserve) - ep.passes)

    def eval_edits(edits: dict) -> tuple[float, float] | None:
        if not edits or size(edits) > ep.limit:
            return None
        try:
            ep.install(edits)
            s, _ = ep.call(dict(type="evaluate", model="both"), ep.screen, reserve=confirm_reserve)
        except BudgetStop:
            return None
        paired = s.get("paired", {})
        diff = paired.get("difference_edited_minus_original")
        se = paired.get("standard_error")
        if diff is None or se is None:
            return None
        diff_f, se_f = float(diff), float(se)
        if not (math.isfinite(diff_f) and math.isfinite(se_f)):
            return None
        _safe_log(
            ep,
            "zoar_screen",
            gain=diff_f,
            se=se_f,
            edited=size(edits),
        )
        return diff_f, se_f

    best_x, best_edits, best_gain, best_se, stats = scalar_zoar_search(
        adapter=adapter,
        eval_fn=eval_edits,
        budget_left_fn=budget_left,
        parent_gain=parent_gain,
        parent_se=parent_se,
        seed=seed,
    )

    adopted = (
        best_edits is not None
        and size(best_edits) <= ep.limit
        and screening_guard_accepts(has_parent, parent_gain, parent_se, best_gain, best_se)
    )
    _safe_log(
        ep,
        "round_00046_summary",
        adopted=adopted,
        parent_gain=parent_gain,
        parent_se=parent_se,
        best_gain=best_gain,
        best_se=best_se,
        best_edits=size(best_edits) if best_edits else 0,
        best_x=[round(float(v), 4) for v in best_x],
        **stats,
    )
    if adopted and best_edits is not None:
        ep.leader = best_edits
        ep.best = (best_gain, -best_se, -size(best_edits))
        ep.name = "round_00046_elastic_zoar"


def run_round_00046(api, seed: int = 1, max_passes: int = 49) -> dict:
    """Run frozen parent `moment-zo` stage verbatim + Round 00046 residual-budget ZoAR stage."""
    ep = Episode(api, seed, min(49, int(max_passes)))
    ep.margin_search = True
    leader_se = [0.0]

    # Non-intrusive wrapper around ep.assess to record exact paired SE of ep.leader.
    orig_assess = ep.assess

    def tracked_assess(label, edits):
        if not edits or size(edits) > ep.limit:
            return None
        prev_leader = ep.leader
        ep.install(edits)
        s, _ = ep.call(dict(type="evaluate", model="both"), ep.screen)
        p = s["paired"]
        gain = p["difference_edited_minus_original"]
        se = p["standard_error"]
        if gain is None or not math.isfinite(float(gain)):
            return None
        se_val = float(se) if (se is not None and math.isfinite(float(se))) else 0.0
        nll = s.get("edited", {}).get("nll", se_val)
        nll_val = float(nll) if (nll is not None and math.isfinite(float(nll))) else se_val
        value = (float(gain), -nll_val, -size(edits))
        _safe_log(ep, "screen", proposal=label, gain=float(gain), se=se_val, edited=size(edits))
        if float(gain) > 0 and value > ep.best:
            ep.best, ep.name, ep.leader = value, label, edits
            leader_se[0] = se_val
        elif ep.leader is prev_leader:
            pass
        return value

    _ = orig_assess
    ep.assess = tracked_assess  # type: ignore[method-assign]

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
            paired_hyp = {}
            for _, parts in priors[:4]:
                if (
                    not paired_hyp.keys().isdisjoint(parts)
                    or size(paired_hyp) + size(parts) > ep.limit
                ):
                    continue
                paired_hyp.update(parts)
            if paired_hyp and len(paired_hyp) > max(len(d) for _, d in priors[:4]):
                candidates.insert(1, ("paired structural hypothesis", paired_hyp))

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

        # --- Round 00046 single change: Perturbation-Absorption Localization + Elastic ZoAR ---
        confirm_reserve = (
            max(1, (len(ep.check) + 383) // 384)
            if getattr(ep, "shot_quality", 0) > max(ep.best[0], 0)
            else 1
        )
        zoar_refine(ep, seed=seed, confirm_reserve=confirm_reserve, parent_se=leader_se[0])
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
