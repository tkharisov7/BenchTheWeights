"""Round 00043 challenger: Elastic-Budget Cross-Layer Localization + Soft-MAP BUP-TR ZO.

Single coherent change on top of frozen parent `baselines/zo/moment-zo.pyz`:
Preserves the parent's entire interface, BN moment/margin, structural, and head-refit pipeline
verbatim. Whenever >= 4 pre-confirmation forward passes remain inside the hard 49-call ceiling,
runs one residual-budget refinement stage combining two fresh primary sources:

  1. Budget-Elastic Cross-Layer Calibrated Localization (0-call static + 2-call `fit` read):
     - Calibrates cross-layer competition via block-relative normalization & peer-role
       Median/MAD z-scoring (motivated by Global RKU, Qian, Qi & Chen, arXiv:2605.09008,
       and BF16-rounding-invariant structural cues, arXiv:2611.23615), combining:
       (i) input-to-output log-RMS gain, (ii) first-onset replicated channel dispersion
       innovation, (iii) first-onset standardized DC/channel mean-shift innovation, and
       (iv) peer-role weight log-RMS shift and exact-zero input-column erasure fraction.
     - Never discards a budget-saturated parent leader (`ep.leader` occupying >= 85% of the
       3% edit cap, common on token-head LM/MLM repairs): decomposes `ep.leader` into a
       protected high-magnitude core (+ all 1D/small biases/norms) and a magnitude-ranked
       elastic tail (0 extra edited parameters), enabling BOTH zero-cost core/tail/step
       re-calibration AND elastic parameter transfer to localized internal blocks (plus a
       dedicated compact Norm/Scale affine gate slot that fits inside tight free budgets).
  2. Scalar-Only Soft-MAP Bayesian Underdetermined Projection Trust-Region ZO (BUP-TR;
     Hu, Xie, Yuan & Zhang, arXiv:2605.30841v2, Sec. 3.1, 3.2.2, 3.3.2, 3.4.3 & Appendix D
     Eq. 115-116), with empirical-std scale normalization (Ye & Luo, arXiv:2602.01627):
     - Driven strictly by scalar paired screening gains & standard errors (`evaluate(model="both")`
       on `ep.screen`, cached by canonical edit SHA-256 digest).
     - Solves the exact closed-form constrained Soft-MAP quadratic completion with exact center
       interpolation `m_k(0) = f(x_k)` in full R^d (reusing ALL evaluated points even when
       underdetermined m << d(d+3)/2), weighted by the measured paired noise covariance
       `R_nc = diag((1 + ||s_i||^2) * (se_i^2 / f_scale^2 + sigma_0^2))`, structural diagonal-
       dominant prior precision `W_hat`, and accepted-model prior mean propagation `theta_pi`.
     - Computes exact Moré-Sorensen box-constrained trust-region steps, uses posterior
       predictive variance `phi(s)^T K^{-1} phi(s)` for MAP-poisedness geometry repair on
       cached/flat steps, and expands radius on discrete metric ties.
  3. Strict scalar paired-SE + SNR-preserving screening guard protecting intact controls and
     strong parent leaders, followed by the parent's unmodified single locked > 2*SE
     confirmation on untouched `ep.check`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re

import numpy as np


# Hard episode & safety bounds (identical frozen policy for every task).
MAX_PASSES_HARD = 49
SAFE_CLIP_BOUND = 9984.0  # Safe below 1e4 even under bf16 rounding.
TIME_RESERVE_STAGE_SEC = 25.0
TIME_RESERVE_CALL_SEC = 14.0
MIN_RESIDUAL_BUDGET = 4

# Static BF16-invariant structural scan bounds (fast CPU execution).
MAX_STATIC_TENSOR_NUMEL = 4_000_000
MAX_STATIC_TOTAL_NUMEL = 20_000_000
MAX_STATIC_MODULES = 200

# Localization & block allocation constants.
MAX_DIM = 6
MAX_SPLIT_MODULES = 2
OUTLIER_LOG_DEV_MIN = 0.80
HINT_LOG_DEV_MIN = 0.65
ERASE_FRAC_MIN = 0.04
ERASE_FRAC_MAX = 0.85
ERASE_Z_MIN = 3.0
ELASTIC_TAIL_MAX_FRAC = 0.32
SMALL_PARENT_TENSOR_CUTOFF = 4096

# Physical coordinate box: multiplier alpha = 1 + x in [-1.5, 5.0].
BOX_MIN = -2.5
BOX_MAX = 4.0
PARENT_MIN = -1.0
PARENT_MAX = 2.0
ZERO_BLOCK_SCALE = 0.1

# BUP-TR Soft-MAP constants (Hu et al., arXiv:2605.30841v2; fixed across all tasks).
TR_INIT_RADIUS = 0.65
TR_MIN_RADIUS = 0.08
TR_MAX_RADIUS = 2.00
TR_EXPAND_GOOD = 1.45
TR_EXPAND_MILD = 1.15
TR_TIE_EXPAND = 1.65
TR_CONTRACT = 0.50
BUPTR_SIGMA0 = 0.15
BUPTR_PRIOR_WG = 0.05
BUPTR_PRIOR_WDIAG = 0.25
BUPTR_PRIOR_WOFF = 1.00
BUPTR_PRIOR_DECAY = 0.50
BUPTR_KAPPA = 0.08
BUPTR_MAX_HISTORY = 24

# Strict scalar paired-SE + SNR-preserving screening guards.
EMPTY_LEADER_Z_MIN = 2.25
COMPOSED_Z_MIN = 1.85
COMPOSED_REL_GAIN_MIN = 0.015
COMPOSED_SE_GAIN_MULT = 0.20
COMPOSED_SNR_KEEP_FRAC = 0.85
COMPOSED_SNR_FLOOR = 2.50


@dataclass(frozen=True)
class ModuleTarget:
    """Mapping from a parameterized module to its editable weight (and optional norm bias)."""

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
    signed_delta: np.ndarray
    channel_score: np.ndarray
    used_activation: bool


@dataclass(frozen=True)
class IndexBlock:
    """Strictly disjoint set of flat parameter indices (1 tensor, or (weight, bias) for Norm gate)."""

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


# ---------------------------------------------------------------------------
# Safe numeric & hashing utilities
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
        h.update(np.ascontiguousarray(vals, dtype=np.float32).tobytes())
    return h.hexdigest()


def _safe_log(ep, event: str, **details) -> None:
    clean = {}
    for k, v in details.items():
        if isinstance(v, (np.floating, float)):
            fv = float(v)
            clean[k] = fv if math.isfinite(fv) else None
        elif isinstance(v, (np.integer,)):
            clean[k] = int(v)
        elif isinstance(v, (np.bool_,)):
            clean[k] = bool(v)
        else:
            clean[k] = v
    ep.log(event, **clean)


def _time_remaining(ep) -> float:
    return float(ep.api.usage().get("time_remaining_sec", 1500.0))


def _role_key(name: str) -> str:
    return re.sub(r"(?<=\.)\d+(?=\.|$)", "#", name)


def _mad_zscores(
    values: dict[int, float],
    groups: dict[int, tuple],
    *,
    two_sided: bool,
    floor: float,
) -> dict[int, float]:
    """Hierarchical peer-role Median/MAD robust z-scores (block-relative cross-layer calibration)."""
    if not values:
        return {}
    by_role: dict[tuple, list[int]] = {}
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
# Stage 1: Cross-Layer Calibrated Reference-Free Localization
# ---------------------------------------------------------------------------


def discover_module_targets(info: dict) -> list[ModuleTarget]:
    """Enumerate parameterized Conv, Linear, Conv1D, and Norm/Scale modules."""
    shapes = {t["name"]: tuple(t["shape"]) for t in info["tensors"]}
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
    return targets


def _static_weight_stats(
    targets: list[ModuleTarget], orig_fn
) -> tuple[dict[int, float], dict[int, float], dict[int, np.ndarray]]:
    """Zero-call BF16-rounding-invariant macroscopic weight profiles (arXiv:2611.23615)."""
    w_log_rms: dict[int, float] = {}
    zero_col_frac: dict[int, float] = {}
    chan_w_dev: dict[int, np.ndarray] = {}
    total_scanned = 0
    count_scanned = 0

    for idx, tgt in enumerate(targets):
        numel = int(np.prod(tgt.shape))
        if (
            count_scanned >= MAX_STATIC_MODULES
            or numel > MAX_STATIC_TENSOR_NUMEL
            or total_scanned + numel > MAX_STATIC_TOTAL_NUMEL
        ):
            continue
        w = np.asarray(orig_fn(tgt.tensor_name), dtype=np.float32)
        if not np.isfinite(w).all():
            continue
        total_scanned += numel
        count_scanned += 1

        w_out = np.moveaxis(w, tgt.out_axis, 0).reshape(tgt.shape[tgt.out_axis], -1)
        ch_rms = np.sqrt(np.mean(w_out.astype(np.float64) ** 2, axis=1) + 1e-10)
        log_ch = np.log(ch_rms)
        med_log = float(np.median(log_ch))
        w_log_rms[idx] = med_log
        chan_w_dev[idx] = np.abs(log_ch - med_log)

        if tgt.in_axis is not None and not tgt.is_weight_norm and tgt.shape[tgt.in_axis] >= 8:
            w_in = np.moveaxis(w, tgt.in_axis, 0).reshape(tgt.shape[tgt.in_axis], -1)
            in_rms = np.sqrt(np.mean(w_in.astype(np.float64) ** 2, axis=1))
            zero_col_frac[idx] = float(np.mean(in_rms < 1e-8))

    return w_log_rms, zero_col_frac, chan_w_dev


def _channel_activation_profile(
    mean_a: np.ndarray, var_a: np.ndarray, mean_b: np.ndarray, var_b: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Replicated signed log-RMS deviation, peer-centered shift, and DC mean-shift."""
    m0 = np.asarray(mean_a, dtype=np.float64)
    v0 = np.maximum(np.asarray(var_a, dtype=np.float64), 0.0)
    m1 = np.asarray(mean_b, dtype=np.float64)
    v1 = np.maximum(np.asarray(var_b, dtype=np.float64), 0.0)

    e0 = np.sqrt(m0 * m0 + v0 + 1e-6)
    e1 = np.sqrt(m1 * m1 + v1 + 1e-6)
    s0 = np.sqrt(v0 + 1e-6)
    s1 = np.sqrt(v1 + 1e-6)

    d0 = np.log(e0) - float(np.median(np.log(e0)))
    d1 = np.log(e1) - float(np.median(np.log(e1)))
    agree = (d0 * d1) > 0.0
    signed_delta = np.where(agree, np.sign(d0) * np.minimum(np.abs(d0), np.abs(d1)), 0.0)

    s_floor0 = max(float(np.median(s0)) * 0.25, 1e-5)
    s_floor1 = max(float(np.median(s1)) * 0.25, 1e-5)
    dc0 = np.abs(m0) / np.maximum(s0, s_floor0)
    dc1 = np.abs(m1) / np.maximum(s1, s_floor1)
    dc_shift = float(np.mean(np.minimum(np.minimum(dc0, dc1), 12.0)))

    zmu0 = np.abs(m0 - float(np.median(m0))) / max(float(np.median(s0)), 1e-5)
    zmu1 = np.abs(m1 - float(np.median(m1))) / max(float(np.median(s1)), 1e-5)
    ch_mu = np.minimum(np.minimum(zmu0, zmu1), 12.0)

    med_rms = 0.5 * (float(np.median(e0)) + float(np.median(e1)))
    return signed_delta, ch_mu, dc_shift, med_rms


def score_rku_localization(
    targets: list[ModuleTarget],
    pack_a: dict[str, np.ndarray],
    pack_b: dict[str, np.ndarray],
    orig_fn,
) -> list[ScoredModule]:
    """Score modules with block-relative cross-layer calibration (Global RKU + MAD + onset)."""
    if not targets:
        return []
    w_log_rms, zero_col_frac, chan_w_dev = _static_weight_stats(targets, orig_fn)

    groups: dict[int, tuple] = {}
    gain_vals: dict[int, float] = {}
    disp_vals: dict[int, float] = {}
    dc_vals: dict[int, float] = {}
    ch_mu_vals: dict[int, float] = {}
    per_mod: dict[int, tuple[np.ndarray, np.ndarray, bool]] = {}

    for idx, tgt in enumerate(targets):
        groups[idx] = ((tgt.role_key, tgt.shape), tgt.peer_group)
        c_out = tgt.shape[tgt.out_axis]
        ko_m, ko_v = tgt.module_name + ":out:mean", tgt.module_name + ":out:var"
        ki_m, ki_v = tgt.module_name + ":in:mean", tgt.module_name + ":in:var"

        has_out = all(k in p for p in (pack_a, pack_b) for k in (ko_m, ko_v))
        has_in = all(k in p for p in (pack_a, pack_b) for k in (ki_m, ki_v))

        used_act = False
        signed_delta = np.zeros(c_out, dtype=np.float64)
        ch_score = chan_w_dev.get(idx, np.zeros(c_out, dtype=np.float64)).copy()

        if has_out:
            om0, ov0 = pack_a[ko_m], pack_a[ko_v]
            om1, ov1 = pack_b[ko_m], pack_b[ko_v]
            if (
                om0.shape == ov0.shape == om1.shape == ov1.shape
                and np.isfinite(om0).all()
                and np.isfinite(ov0).all()
                and np.isfinite(om1).all()
                and np.isfinite(ov1).all()
            ):
                s_out, b_out, dc_out, med_out = _channel_activation_profile(om0, ov0, om1, ov1)
                q_disp_out = float(np.quantile(np.abs(s_out), 0.90))
                q_bch_out = float(np.quantile(b_out, 0.90))

                q_disp_in = 0.0
                q_bch_in = 0.0
                dc_in = 0.0
                if has_in:
                    im0, iv0 = pack_a[ki_m], pack_a[ki_v]
                    im1, iv1 = pack_b[ki_m], pack_b[ki_v]
                    if (
                        im0.shape == iv0.shape == im1.shape == iv1.shape
                        and np.isfinite(im0).all()
                        and np.isfinite(iv0).all()
                        and np.isfinite(im1).all()
                        and np.isfinite(iv1).all()
                    ):
                        s_in, b_in, dc_in, med_in = _channel_activation_profile(im0, iv0, im1, iv1)
                        q_disp_in = float(np.quantile(np.abs(s_in), 0.90))
                        q_bch_in = float(np.quantile(b_in, 0.90))
                        gain_vals[idx] = float(math.log((med_out + 1e-5) / (med_in + 1e-5)))

                if om0.shape == (c_out,):
                    # First-onset innovation suppresses downstream echoes of upstream faults.
                    disp_vals[idx] = max(0.0, q_disp_out - 0.70 * q_disp_in)
                    dc_vals[idx] = max(0.0, dc_out - 0.70 * dc_in)
                    ch_mu_vals[idx] = max(0.0, q_bch_out - 0.70 * q_bch_in)
                    signed_delta = s_out
                    # Block-relative normalized within-layer channel salience (Global RKU).
                    rel_s = np.abs(s_out) / max(float(np.median(np.abs(s_out))) + 0.15, 0.15)
                    w_dev = chan_w_dev.get(idx, np.zeros(c_out, dtype=np.float64))
                    rel_w = w_dev / max(float(np.median(w_dev)) + 0.15, 0.15)
                    ch_score = rel_s + 0.15 * b_out + 0.25 * rel_w
                    used_act = True
                elif idx in chan_w_dev:
                    # 3D Conv1d [N, C, L]: gain_vals is exact; channel ranking uses BF16-safe weight RMS.
                    disp_vals[idx] = float(np.quantile(chan_w_dev[idx], 0.90))

        per_mod[idx] = (signed_delta, ch_score, used_act)

    z_gain = _mad_zscores(gain_vals, groups, two_sided=True, floor=0.25)
    z_disp = _mad_zscores(disp_vals, groups, two_sided=False, floor=0.25)
    z_dc = _mad_zscores(dc_vals, groups, two_sided=False, floor=0.12)
    z_bch = _mad_zscores(ch_mu_vals, groups, two_sided=False, floor=0.45)
    z_wrms = _mad_zscores(w_log_rms, groups, two_sided=True, floor=0.25)
    z_zcol_raw = _mad_zscores(zero_col_frac, groups, two_sided=False, floor=0.05)

    gain_by_role: dict[tuple, list[float]] = {}
    gain_by_kind: dict[str, list[float]] = {}
    all_g = list(gain_vals.values())
    global_g_med = float(np.median(all_g)) if all_g else 0.0
    for idx, gval in gain_vals.items():
        rk, kind = groups[idx]
        gain_by_role.setdefault(rk, []).append(gval)
        gain_by_kind.setdefault(kind, []).append(gval)

    scored: list[ScoredModule] = []
    for idx, tgt in enumerate(targets):
        zg = z_gain.get(idx, 0.0)
        zd = z_disp.get(idx, 0.0)
        zdc = max(z_dc.get(idx, 0.0), 0.50 * z_bch.get(idx, 0.0))
        zw = z_wrms.get(idx, 0.0)
        frac = zero_col_frac.get(idx, 0.0)
        zz = (
            z_zcol_raw.get(idx, 0.0)
            if (ERASE_FRAC_MIN <= frac <= ERASE_FRAC_MAX and z_zcol_raw.get(idx, 0.0) >= ERASE_Z_MIN)
            else 0.0
        )
        mod_score = zg + zd + 0.85 * zdc + 0.60 * zw + 0.80 * zz

        gain_excess = 0.0
        if idx in gain_vals:
            rk, kind = groups[idx]
            if len(gain_by_role[rk]) >= 3:
                ref_g = float(np.median(gain_by_role[rk]))
            elif len(gain_by_kind[kind]) >= 3:
                ref_g = float(np.median(gain_by_kind[kind]))
            else:
                ref_g = global_g_med
            gain_excess = gain_vals[idx] - ref_g

        signed_delta, ch_score, used_act = per_mod[idx]
        scored.append(
            ScoredModule(
                target=tgt,
                mod_score=float(mod_score),
                z_gain=float(zg),
                z_disp=float(zd),
                z_dc=float(zdc),
                z_wrms=float(zw),
                z_zero_col=float(zz),
                gain_excess=float(gain_excess),
                signed_delta=signed_delta,
                channel_score=ch_score,
                used_activation=used_act,
            )
        )

    scored.sort(key=lambda s: (-s.mod_score, s.target.order))
    return scored


def _channel_flat_indices(shape: tuple[int, ...], out_axis: int, channels: np.ndarray) -> np.ndarray:
    ch = np.unique(np.asarray(channels, dtype=np.int64))
    grid = np.arange(int(np.prod(shape)), dtype=np.int32).reshape(shape)
    return np.sort(np.take(grid, ch, axis=out_axis).ravel()).astype(np.int32)


def _compute_block_hint(
    signed_delta: np.ndarray, channels: np.ndarray, gain_excess: float, used_act: bool
) -> float:
    shift = 0.0
    if used_act and len(channels) > 0:
        vals = signed_delta[channels]
        if len(vals) > 0 and np.any(vals != 0.0):
            med = float(np.median(vals))
            if abs(med) >= HINT_LOG_DEV_MIN:
                shift = med
    if shift == 0.0 and abs(gain_excess) >= 0.85:
        shift = gain_excess
    if shift == 0.0:
        return 0.0
    return float(np.clip(math.exp(-shift) - 1.0, -0.95, 3.0))


def _make_norm_gate_block(item: ScoredModule, used_tensors: set[str], budget: int) -> IndexBlock | None:
    tgt = item.target
    if tgt.tensor_name in used_tensors:
        return None
    w_numel = int(np.prod(tgt.shape))
    parts: list[tuple[str, np.ndarray]] = [(tgt.tensor_name, np.arange(w_numel, dtype=np.int32))]
    total = w_numel
    if tgt.bias_name and tgt.bias_name not in used_tensors and total + w_numel <= budget:
        parts.append((tgt.bias_name, np.arange(w_numel, dtype=np.int32)))
        total += w_numel
    if total > budget:
        return None
    c_out = tgt.shape[tgt.out_axis]
    hint_val = _compute_block_hint(
        item.signed_delta, np.arange(c_out, dtype=np.int64), item.gain_excess, item.used_activation
    )
    return IndexBlock(
        parts=tuple(parts),
        label=f"{tgt.module_name}[gate]",
        hint=hint_val,
        priority=item.mod_score + 0.15,
        is_compact_gate=True,
    )


def allocate_localized_blocks(
    scored: list[ScoredModule],
    total_budget: int,
    excluded_tensors: set[str],
    max_blocks: int,
    *,
    zero_trim_budget: int = 0,
) -> list[IndexBlock]:
    """Allocate up to `max_blocks` strictly disjoint blocks summing to <= `total_budget`.

    When `zero_trim_budget > 0` (tight free space beside a budget-saturated parent leader),
    reserves slot 0 for the highest-scoring compact module (typically a Norm/Scale gate or
    small layer) fitting inside `zero_trim_budget` with ZERO trimming of `ep.leader`.
    """
    if total_budget < 1 or max_blocks < 1:
        return []
    blocks: list[IndexBlock] = []
    remaining = int(total_budget)
    used_tensors = set(excluded_tensors)
    splits_used = 0

    def _module_whole_cost(it: ScoredModule) -> int:
        t = it.target
        c = int(np.prod(t.shape))
        if t.peer_group == "norm" and t.bias_name and t.bias_name not in used_tensors:
            c *= 2
        return c

    # Slot 0: If tight free space exists alongside a saturated parent leader, prioritize
    # the top compact module (Norm gate or small layer) that fits with ZERO trimming.
    if zero_trim_budget >= 16 and max_blocks >= 1:
        compact_best = None
        for it in scored:
            if it.target.tensor_name in used_tensors:
                continue
            w_numel = int(np.prod(it.target.shape))
            if w_numel <= zero_trim_budget and w_numel <= remaining:
                if compact_best is None or it.mod_score > compact_best.mod_score + 0.25:
                    compact_best = it
                # Strongly prefer an anomalous Norm/Scale gate if close in score (high leverage/param).
                if it.target.peer_group == "norm" and it.mod_score >= 0.8 * compact_best.mod_score:
                    compact_best = it
                    break
        if compact_best is not None:
            t = compact_best.target
            if t.peer_group == "norm":
                blk = _make_norm_gate_block(compact_best, used_tensors, min(zero_trim_budget, remaining))
            else:
                ids = np.arange(int(np.prod(t.shape)), dtype=np.int32)
                c_out = t.shape[t.out_axis]
                hint_v = _compute_block_hint(
                    compact_best.signed_delta, np.arange(c_out, dtype=np.int64), compact_best.gain_excess, compact_best.used_activation
                )
                blk = IndexBlock(
                    parts=((t.tensor_name, ids),),
                    label=f"{t.module_name}[compact]",
                    hint=hint_v,
                    priority=compact_best.mod_score + 0.25,
                    is_compact_gate=True,
                )
            if blk is not None and blk.numel <= remaining:
                blocks.append(blk)
                remaining -= blk.numel
                used_tensors.update(blk.tensor_names)

    # Count strongly anomalous eligible modules for concentration-aware allocation.
    strong_left = sum(
        1
        for it in scored
        if it.mod_score >= 2.5
        and it.target.tensor_name not in used_tensors
        and (int(np.prod(it.target.shape)) // it.target.shape[it.target.out_axis]) <= remaining
    )

    for item in scored:
        if len(blocks) >= max_blocks or remaining < 1:
            break
        tgt = item.target
        if tgt.tensor_name in used_tensors:
            continue

        if tgt.peer_group == "norm":
            blk = _make_norm_gate_block(item, used_tensors, remaining)
            if blk is not None:
                blocks.append(blk)
                remaining -= blk.numel
                used_tensors.update(blk.tensor_names)
            continue

        c_out = tgt.shape[tgt.out_axis]
        whole_numel = int(np.prod(tgt.shape))
        per_ch = whole_numel // c_out
        if per_ch < 1 or per_ch > remaining:
            continue

        slots_left = max_blocks - len(blocks)
        if item.mod_score >= 2.5 and strong_left <= 1:
            slot_cap = remaining if whole_numel <= remaining else min(remaining, int(remaining * 0.90))
        elif item.mod_score >= 2.5 and strong_left >= 2:
            slot_cap = min(remaining, max(remaining // strong_left, int(remaining * 0.48)))
        else:
            slot_cap = remaining if slots_left == 1 else min(remaining, max(remaining // slots_left, int(remaining * 0.42)))
        if item.mod_score >= 2.5:
            strong_left = max(0, strong_left - 1)

        max_ch = min(c_out, slot_cap // per_ch)
        if max_ch < 1:
            max_ch = min(c_out, remaining // per_ch)
        if max_ch < 1:
            continue

        ch_scores = item.channel_score
        disp_c = np.abs(item.signed_delta) if item.used_activation else ch_scores
        med_d = float(np.median(disp_c)) if len(disp_c) else 0.0
        outlier_mask = disp_c >= max(OUTLIER_LOG_DEV_MIN, 2.0 * med_d)
        n_out = int(np.sum(outlier_mask))

        min_subset = max(2, int(0.08 * c_out))
        max_subset = max(min_subset, int(0.65 * c_out))
        if (
            splits_used < MAX_SPLIT_MODULES
            and slots_left >= 2
            and c_out >= 8
            and min_subset <= n_out <= min(max_subset, c_out - 2)
        ):
            order_ch = np.argsort(-ch_scores, kind="stable")
            take_out = min(n_out, max_ch, c_out - 2)
            out_chs = order_ch[:take_out]
            out_ids = _channel_flat_indices(tgt.shape, tgt.out_axis, out_chs)
            if len(out_ids) <= remaining:
                hint_out = _compute_block_hint(item.signed_delta, out_chs, item.gain_excess, item.used_activation)
                blocks.append(
                    IndexBlock(
                        parts=((tgt.tensor_name, out_ids),),
                        label=f"{tgt.module_name}[outliers:{len(out_chs)}/{c_out}]",
                        hint=hint_out,
                        priority=item.mod_score + 0.5,
                    )
                )
                remaining -= len(out_ids)
                used_tensors.add(tgt.tensor_name)
                splits_used += 1

                slots_left2 = max_blocks - len(blocks)
                cap2 = remaining if slots_left2 == 1 else min(remaining, max(remaining // slots_left2, int(remaining * 0.45)))
                rest_ch = order_ch[take_out:]
                max_rest = min(len(rest_ch), cap2 // per_ch)
                if max_rest >= 1:
                    sel_rest = rest_ch[:max_rest]
                    rest_ids = _channel_flat_indices(tgt.shape, tgt.out_axis, sel_rest)
                    if len(rest_ids) <= remaining:
                        hint_rest = _compute_block_hint(item.signed_delta, sel_rest, item.gain_excess, item.used_activation)
                        blocks.append(
                            IndexBlock(
                                parts=((tgt.tensor_name, rest_ids),),
                                label=f"{tgt.module_name}[rest:{len(sel_rest)}/{c_out}]",
                                hint=hint_rest,
                                priority=item.mod_score,
                            )
                        )
                        remaining -= len(rest_ids)
                continue

        if max_ch >= c_out:
            ids = np.arange(whole_numel, dtype=np.int32)
            sel_chs = np.arange(c_out, dtype=np.int64)
            lbl = f"{tgt.module_name}[all]"
        else:
            sel_chs = np.argsort(-ch_scores, kind="stable")[:max_ch]
            ids = _channel_flat_indices(tgt.shape, tgt.out_axis, sel_chs)
            lbl = f"{tgt.module_name}[top:{len(sel_chs)}/{c_out}]"

        if len(ids) <= remaining:
            hint_val = _compute_block_hint(item.signed_delta, sel_chs, item.gain_excess, item.used_activation)
            blocks.append(
                IndexBlock(
                    parts=((tgt.tensor_name, ids),),
                    label=lbl,
                    hint=hint_val,
                    priority=item.mod_score,
                )
            )
            remaining -= len(ids)
            used_tensors.add(tgt.tensor_name)

    # Ensure at least one anomalous compact Norm/Scale gate is represented if none was selected yet
    # and a strong or adjacent Norm gate fits in remaining budget (or can replace the lowest-priority block).
    has_norm = any(b.is_compact_gate for b in blocks)
    if not has_norm and scored:
        top_order = scored[0].target.order
        norm_cands = [
            it
            for it in scored
            if it.target.peer_group == "norm"
            and it.target.tensor_name not in used_tensors
            and (it.mod_score >= 1.5 or abs(it.target.order - top_order) <= 3)
            and _module_whole_cost(it) <= max(remaining, total_budget // 8)
        ]
        if norm_cands:
            best_norm = norm_cands[0]
            if len(blocks) < max_blocks and _module_whole_cost(best_norm) <= remaining:
                blk = _make_norm_gate_block(best_norm, used_tensors, remaining)
                if blk is not None:
                    blocks.append(blk)
            elif len(blocks) >= 2 and _module_whole_cost(best_norm) <= remaining + blocks[-1].numel:
                dropped = blocks[-1]
                tmp_used = used_tensors - set(dropped.tensor_names)
                blk = _make_norm_gate_block(best_norm, tmp_used, remaining + dropped.numel)
                if blk is not None:
                    blocks[-1] = blk

    return blocks


# ---------------------------------------------------------------------------
# Elastic Leader Decomposition & Unified Block Adapter
# ---------------------------------------------------------------------------


@dataclass
class ElasticLeaderPlan:
    """Fast vectorized Core/Tail decomposition of an existing parent leader `ep.leader`."""

    mode: str  # "none" | "compact" | "elastic"
    core_tensors: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.dtype]]
    tail_tensors: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.dtype]]
    # tail_tensors[name] = (ids, orig_sub, delta, global_rank, dtype)
    # where global_rank in [0, tail_size) has 0 = LARGEST magnitude (kept first), tail_size-1 = SMALLEST (dropped first).
    core_size: int
    tail_size: int


def decompose_parent_leader(
    leader: dict[str, tuple[np.ndarray, np.ndarray]],
    orig_fn,
    edit_limit: int,
) -> ElasticLeaderPlan:
    """Decompose `ep.leader` into compact (1-coord) or elastic Core/Tail (2-coord) plan."""
    if not leader:
        return ElasticLeaderPlan("none", {}, {}, 0, 0)

    parent_used = edits_size(leader)
    free_after = edit_limit - parent_used
    is_saturated = free_after < max(128, int(0.15 * edit_limit))

    all_info: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.dtype, float]] = {}
    large_names: list[str] = []
    large_total = 0
    for name, (ids, vals) in leader.items():
        arr = orig_fn(name)
        ids_i = np.ascontiguousarray(ids, dtype=np.int32)
        orig_sub = arr.ravel()[ids_i].astype(np.float32, copy=True)
        delta = np.ascontiguousarray(vals, dtype=np.float32) - orig_sub
        rms = float(np.sqrt(np.mean(orig_sub.astype(np.float64) ** 2))) if len(orig_sub) else 0.0
        scale = max(rms, 1e-5)
        all_info[name] = (ids_i, orig_sub, delta, arr.dtype, scale)
        if arr.ndim >= 2 and len(ids_i) > SMALL_PARENT_TENSOR_CUTOFF:
            large_names.append(name)
            large_total += len(ids_i)

    # Compact parent OR too small to meaningfully partition -> single zero-trimming coupling axis.
    if (not is_saturated) or (large_total < 256):
        core_t = {n: (d[0], d[1], d[2], d[3]) for n, d in all_info.items()}
        return ElasticLeaderPlan("compact", core_t, {}, parent_used, 0)

    # Saturated parent with large >=2D edits: split large tensors into protected Core (~68%)
    # and magnitude-ranked elastic Tail (~32%), keeping all 1D/small tensors 100% in Core.
    tail_target = min(int(ELASTIC_TAIL_MAX_FRAC * parent_used), max(0, large_total - 64))
    if tail_target < 64:
        core_t = {n: (d[0], d[1], d[2], d[3]) for n, d in all_info.items()}
        return ElasticLeaderPlan("compact", core_t, {}, parent_used, 0)

    # Compute normalized delta magnitudes across large tensors in float32 (fast on 2.4M entries).
    scores_list = [np.abs(all_info[n][2]) / np.float32(all_info[n][4]) for n in large_names]
    all_scores = np.concatenate(scores_list) if len(scores_list) > 1 else scores_list[0]

    # Exact O(N) threshold via argpartition for bottom `tail_target` entries.
    tail_flat_idx = np.argpartition(all_scores, tail_target - 1)[:tail_target]
    # Sort ONLY the tail in DESCENDING magnitude so rank 0 is largest tail entry (dropped last)
    # and rank tail_target-1 is smallest tail entry (dropped first when transferring budget).
    tail_order = np.argsort(-all_scores[tail_flat_idx], kind="stable")
    tail_sorted_flat = tail_flat_idx[tail_order]

    # Build global rank array (-1 = core, 0..tail_target-1 = tail rank).
    rank_flat = np.full(len(all_scores), -1, dtype=np.int32)
    rank_flat[tail_sorted_flat] = np.arange(tail_target, dtype=np.int32)

    core_tensors: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.dtype]] = {}
    tail_tensors: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.dtype]] = {}
    core_size = 0
    tail_size = 0

    for name, (ids_i, orig_sub, delta, dtype, _) in all_info.items():
        if name not in large_names:
            core_tensors[name] = (ids_i, orig_sub, delta, dtype)
            core_size += len(ids_i)

    offset = 0
    for name in large_names:
        ids_i, orig_sub, delta, dtype, _ = all_info[name]
        n = len(ids_i)
        ranks = rank_flat[offset : offset + n]
        offset += n
        t_mask = ranks >= 0
        c_mask = ~t_mask
        if np.any(c_mask):
            core_tensors[name] = (ids_i[c_mask], orig_sub[c_mask], delta[c_mask], dtype)
            core_size += int(np.sum(c_mask))
        if np.any(t_mask):
            tail_tensors[name] = (
                ids_i[t_mask],
                orig_sub[t_mask],
                delta[t_mask],
                ranks[t_mask],
                dtype,
            )
            tail_size += int(np.sum(t_mask))

    return ElasticLeaderPlan("elastic", core_tensors, tail_tensors, core_size, tail_size)


class ElasticLeaderAdapter:
    """Unified low-dimensional coordinate adapter supporting compact & elastic parent composition.

    Coordinate ordering guarantees highest-leverage directions are always probed first:
      - mode == "none":    [int_0, int_1, ..., int_{k-1}]
      - mode == "compact": [int_0, parent_scale, int_1, ..., int_{k-1}]
      - mode == "elastic": [leader_core, leader_tail, int_0, ..., int_{k-1}]
    At x = 0, reproduces `ep.leader` bit-for-bit with zero trimming.
    """

    def __init__(
        self,
        blocks: list[IndexBlock],
        originals: dict[str, np.ndarray],
        seed: int,
        plan: ElasticLeaderPlan,
        edit_limit: int,
    ):
        self.blocks = list(blocks)
        self.plan = plan
        self.edit_limit = int(edit_limit)
        self.mode = plan.mode

        # Build coordinate index mapping.
        self.coord_roles: list[str] = []  # "core" | "tail" | "parent" | "internal"
        self.coord_block_idx: list[int] = []  # -1 for parent coords, else index into self.blocks
        self.core_idx = -1
        self.tail_idx = -1
        self.parent_idx = -1

        if self.mode == "elastic":
            self.core_idx = 0
            self.tail_idx = 1
            self.coord_roles.extend(["core", "tail"])
            self.coord_block_idx.extend([-1, -1])
            for bi in range(len(self.blocks)):
                self.coord_roles.append("internal")
                self.coord_block_idx.append(bi)
        elif self.mode == "compact":
            if self.blocks:
                self.coord_roles.append("internal")
                self.coord_block_idx.append(0)
            self.parent_idx = len(self.coord_roles)
            self.coord_roles.append("parent")
            self.coord_block_idx.append(-1)
            for bi in range(1, len(self.blocks)):
                self.coord_roles.append("internal")
                self.coord_block_idx.append(bi)
        else:
            for bi in range(len(self.blocks)):
                self.coord_roles.append("internal")
                self.coord_block_idx.append(bi)

        self.dim = len(self.coord_roles)
        self.lo = np.full(self.dim, BOX_MIN, dtype=np.float64)
        self.hi = np.full(self.dim, BOX_MAX, dtype=np.float64)
        for ci, role in enumerate(self.coord_roles):
            if role in ("core", "tail", "parent"):
                self.lo[ci] = PARENT_MIN
                self.hi[ci] = PARENT_MAX

        rng = np.random.default_rng(int(seed) + 43043)
        self._block_parts: list[list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.dtype]]] = []
        for blk in self.blocks:
            part_data = []
            for tname, ids in blk.parts:
                arr = originals[tname]
                orig_sub = arr.ravel()[ids].astype(np.float32, copy=True)
                zdir = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=len(orig_sub)) * ZERO_BLOCK_SCALE
                part_data.append((tname, ids, orig_sub, zdir, arr.dtype))
            self._block_parts.append(part_data)

    def clip(self, x: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(x, dtype=np.float64), self.lo, self.hi)

    def is_internal_coord(self, ci: int) -> bool:
        return self.coord_roles[ci] == "internal"

    def initial_hint(self) -> np.ndarray:
        h = np.zeros(self.dim, dtype=np.float64)
        for ci, bi in enumerate(self.coord_block_idx):
            if bi >= 0:
                h[ci] = self.blocks[bi].hint
        return self.clip(h)

    def to_edits(self, x: np.ndarray) -> dict | None:
        xv = np.asarray(x, dtype=np.float64)
        if xv.shape != (self.dim,) or not np.isfinite(xv).all():
            return None
        xv = self.clip(xv)

        # 1. Materialize active localized internal blocks.
        by_tensor: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        for ci, bi in enumerate(self.coord_block_idx):
            if bi < 0:
                continue
            xi = float(xv[ci])
            if abs(xi) < 1e-12:
                continue
            alpha = np.float32(1.0 + xi)
            xi32 = np.float32(xi)
            for tname, ids, orig_sub, zdir, dtype in self._block_parts[bi]:
                zero_mask = orig_sub == 0.0
                new_sub = np.where(zero_mask, xi32 * zdir, orig_sub * alpha)
                new_sub = np.clip(new_sub, -SAFE_CLIP_BOUND, SAFE_CLIP_BOUND).astype(dtype)
                by_tensor.setdefault(tname, []).append((ids, orig_sub, new_sub))

        edits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        int_used = 0
        for name, parts in by_tensor.items():
            if len(parts) == 1:
                ids, orig_sub, new_sub = parts[0]
            else:
                ids = np.concatenate([p[0] for p in parts])
                orig_sub = np.concatenate([p[1] for p in parts])
                new_sub = np.concatenate([p[2] for p in parts])
                order = np.argsort(ids, kind="stable")
                ids, orig_sub, new_sub = ids[order], orig_sub[order], new_sub[order]
            changed = new_sub != orig_sub
            if np.any(changed):
                c_ids = ids[changed].astype(np.int32)
                edits[name] = (c_ids, new_sub[changed])
                int_used += len(c_ids)

        if int_used > self.edit_limit:
            return None

        # 2. Materialize parent leader (compact or elastic Core + budget-bounded Tail).
        if self.mode == "compact":
            scale = np.float32(1.0 + float(xv[self.parent_idx]))
            if abs(float(scale)) > 1e-12:
                for name, (ids, orig_sub, delta, dtype) in self.plan.core_tensors.items():
                    new_sub = np.clip(orig_sub + scale * delta, -SAFE_CLIP_BOUND, SAFE_CLIP_BOUND).astype(dtype)
                    changed = new_sub != orig_sub
                    if np.any(changed):
                        edits[name] = (ids[changed].astype(np.int32), new_sub[changed])
        elif self.mode == "elastic":
            core_scale = np.float32(1.0 + float(xv[self.core_idx]))
            tail_scale = np.float32(1.0 + float(xv[self.tail_idx]))

            parent_by_tensor: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
            core_used = 0
            if abs(float(core_scale)) > 1e-12:
                for name, (ids, orig_sub, delta, dtype) in self.plan.core_tensors.items():
                    new_sub = np.clip(orig_sub + core_scale * delta, -SAFE_CLIP_BOUND, SAFE_CLIP_BOUND).astype(dtype)
                    changed = new_sub != orig_sub
                    if np.any(changed):
                        c_ids = ids[changed].astype(np.int32)
                        parent_by_tensor.setdefault(name, []).append((c_ids, new_sub[changed]))
                        core_used += len(c_ids)

            # Exact elastic budget transfer: keep up to `keep_tail` highest-magnitude tail entries.
            avail_tail = max(0, self.edit_limit - int_used - core_used)
            keep_tail = min(self.plan.tail_size, avail_tail)
            if keep_tail > 0 and abs(float(tail_scale)) > 1e-12:
                for name, (ids, orig_sub, delta, ranks, dtype) in self.plan.tail_tensors.items():
                    keep_m = ranks < keep_tail
                    if not np.any(keep_m):
                        continue
                    t_ids = ids[keep_m]
                    t_orig = orig_sub[keep_m]
                    new_sub = np.clip(t_orig + tail_scale * delta[keep_m], -SAFE_CLIP_BOUND, SAFE_CLIP_BOUND).astype(dtype)
                    changed = new_sub != t_orig
                    if np.any(changed):
                        parent_by_tensor.setdefault(name, []).append((t_ids[changed].astype(np.int32), new_sub[changed]))

            for name, parts in parent_by_tensor.items():
                if len(parts) == 1:
                    edits[name] = parts[0]
                else:
                    ids = np.concatenate([p[0] for p in parts])
                    vals = np.concatenate([p[1] for p in parts])
                    order = np.argsort(ids, kind="stable")
                    edits[name] = (ids[order].astype(np.int32), vals[order])

        if edits_size(edits) > self.edit_limit:
            return None
        return edits


# ---------------------------------------------------------------------------
# Stage 2: Scalar-Only Soft-MAP BUP-TR (arXiv:2605.30841v2)
# ---------------------------------------------------------------------------


def _quad_features(s: np.ndarray) -> np.ndarray:
    """Quadratic monomial basis phi(s) for exact center interpolation m(0)=f(x_k)."""
    sv = np.asarray(s, dtype=np.float64)
    single = sv.ndim == 1
    if single:
        sv = sv[None, :]
    m, d = sv.shape
    cols = [sv, 0.5 * sv * sv]
    if d >= 2:
        pairs = [sv[:, i] * sv[:, j] for i in range(d) for j in range(i + 1, d)]
        cols.append(np.column_stack(pairs))
    phi = np.hstack(cols)
    return phi[0] if single else phi


def _unpack_quad_theta(theta: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray]:
    g = theta[:d].copy()
    h = np.diag(theta[d : 2 * d])
    pos = 2 * d
    for i in range(d):
        for j in range(i + 1, d):
            h[i, j] = theta[pos]
            h[j, i] = theta[pos]
            pos += 1
    return g, h


def _pack_quad_theta(g: np.ndarray, h: np.ndarray) -> np.ndarray:
    d = len(g)
    parts = [np.asarray(g, dtype=np.float64), np.diag(h).astype(np.float64)]
    if d >= 2:
        off = [float(h[i, j]) for i in range(d) for j in range(i + 1, d)]
        parts.append(np.asarray(off, dtype=np.float64))
    return np.concatenate(parts)


def fit_buptr_soft_map(
    center: np.ndarray,
    f_center: float,
    history: list[tuple[np.ndarray, float, float]],
    radius: float,
    prior_mean: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """BUP-TR Constrained Soft-MAP Quadratic Completion with Exact Center Interpolation.

    Implements Hu et al. (arXiv:2605.30841v2, Appendix D Eq. 115-116):
      theta* = (Phi^T R_nc^{-1} Phi + W_hat)^{-1} (Phi^T R_nc^{-1} df + W_hat theta_pi)
    where exact center interpolation m_k(0) = f(x_k) is satisfied identically by centering
    displacements s_i = (y_i - x_k) / Delta_k and df_i = (f_i - f_k) / f_scale.
    Returns (g_k, H_k, K_inv, f_scale).
    """
    c = np.asarray(center, dtype=np.float64)
    d = len(c)
    q = d + d * (d + 1) // 2

    # Diagonal-dominant structural prior precision W_hat > 0.
    w_prior = np.empty(q, dtype=np.float64)
    w_prior[:d] = BUPTR_PRIOR_WG
    w_prior[d : 2 * d] = BUPTR_PRIOR_WDIAG
    if q > 2 * d:
        w_prior[2 * d :] = BUPTR_PRIOR_WOFF

    if prior_mean is None or len(prior_mean) != q or not np.isfinite(prior_mean).all():
        theta_pi = np.zeros(q, dtype=np.float64)
        # Mild concave diagonal prior prevents unbounded steps before curvature is measured.
        theta_pi[d : 2 * d] = -0.10
    else:
        theta_pi = np.asarray(prior_mean, dtype=np.float64)

    r = max(float(radius), 1e-3)
    # Gather non-center points sorted by distance to current center.
    pts, diffs, ses = [], [], []
    for xh, fh, seh in history:
        dist = float(np.linalg.norm(xh - c))
        if dist > 1e-8:
            pts.append((dist, xh - c, float(fh) - float(f_center), max(0.0, float(seh))))
    if not pts:
        k_inv = np.diag(1.0 / w_prior)
        g, h = _unpack_quad_theta(theta_pi, d)
        return g, h, k_inv, 1.0

    pts.sort(key=lambda item: item[0])
    pts = pts[:BUPTR_MAX_HISTORY]

    s_mat = np.asarray([p[1] / r for p in pts], dtype=np.float64)
    df_raw = np.asarray([p[2] for p in pts], dtype=np.float64)
    se_raw = np.asarray([p[3] for p in pts], dtype=np.float64)

    # Empirical-std + range scale normalization (Ye & Luo, arXiv:2602.01627): invariant to metric scale.
    emp_std = float(np.std(df_raw)) if len(df_raw) >= 2 else 0.0
    max_abs = float(np.max(np.abs(df_raw)))
    f_scale = max(emp_std, 0.5 * max_abs, 1e-8)
    df_norm = df_raw / f_scale
    se_norm = np.minimum(se_raw / f_scale, 5.0)

    # Noise-aware + locality observation precision R_nc^{-1}.
    sq_dist = np.sum(s_mat * s_mat, axis=1)
    r_inv = 1.0 / ((1.0 + sq_dist) * (se_norm * se_norm + BUPTR_SIGMA0 * BUPTR_SIGMA0))

    phi = _quad_features(s_mat)
    k_mat = (phi.T * r_inv) @ phi
    k_mat.flat[:: q + 1] += w_prior
    rhs = (phi.T * r_inv) @ df_norm + w_prior * theta_pi

    try:
        theta = np.linalg.solve(k_mat, rhs)
        k_inv = np.linalg.inv(k_mat)
    except np.linalg.LinAlgError:
        theta = theta_pi.copy()
        k_inv = np.diag(1.0 / w_prior)

    if not (np.isfinite(theta).all() and np.isfinite(k_inv).all()):
        theta = theta_pi.copy()
        k_inv = np.diag(1.0 / w_prior)

    g, h = _unpack_quad_theta(theta, d)
    return g, h, k_inv, f_scale


def solve_trust_region_box(
    g: np.ndarray,
    h: np.ndarray,
    center: np.ndarray,
    radius: float,
    lo: np.ndarray,
    hi: np.ndarray,
    kappa: float = BUPTR_KAPPA,
) -> tuple[np.ndarray, float]:
    """Maximize m(s) = g^T s + 0.5 s^T H s over ||s||_2 <= 1 and clip x_k + r*s to [lo, hi]."""
    g = np.asarray(g, dtype=np.float64)
    h = 0.5 * (np.asarray(h, dtype=np.float64) + np.asarray(h, dtype=np.float64).T)
    d = len(g)
    r = max(float(radius), 1e-3)
    g_norm = float(np.linalg.norm(g))
    if g_norm < 1e-12:
        return np.zeros(d, dtype=np.float64), 0.0

    # Minimize -m(s) = -g^T s + 0.5 s^T (-H) s subject to ||s||_2 <= 1.
    eigvals, eigvecs = np.linalg.eigh(-h)
    proj = eigvecs.T @ g

    # Exact Moré-Sorensen regularization: ensure (eigvals + mu) >= kappa and ||s(mu)||_2 <= 1.
    mu_min = max(0.0, float(-eigvals[0]) + kappa)

    def _step_for(mu: float) -> np.ndarray:
        denom = np.maximum(eigvals + mu, kappa)
        return eigvecs @ (proj / denom)

    s_cand = _step_for(mu_min)
    if float(np.linalg.norm(s_cand)) > 1.0:
        mu_lo = mu_min
        mu_hi = max(mu_min + 1.0, float(g_norm) + abs(float(eigvals[-1])) + 1.0)
        while float(np.linalg.norm(_step_for(mu_hi))) > 1.0 and mu_hi < 1e8:
            mu_hi *= 2.0
        for _ in range(20):
            mid = 0.5 * (mu_lo + mu_hi)
            if float(np.linalg.norm(_step_for(mid))) > 1.0:
                mu_lo = mid
            else:
                mu_hi = mid
        s_cand = _step_for(mu_hi)

    # Compare Newton/TR step with projected Cauchy ascent step inside the physical box.
    def _eval_clipped(s_raw: np.ndarray) -> tuple[np.ndarray, float]:
        x_new = np.clip(center + r * s_raw, lo, hi)
        s_eff = (x_new - center) / r
        m_val = float(g @ s_eff + 0.5 * (s_eff @ h @ s_eff))
        return s_eff, m_val

    s_best, m_best = _eval_clipped(s_cand)
    # Cauchy step along g inside ||s|| <= 1
    ghg = float(g @ h @ g)
    tau_c = 1.0 if ghg >= 0.0 else min(1.0, (g_norm * g_norm) / max(-ghg, 1e-12))
    s_cauchy = (tau_c / g_norm) * g
    s_c_eff, m_c = _eval_clipped(s_cauchy)
    if m_c > m_best:
        s_best, m_best = s_c_eff, m_c

    if m_best <= 0.0:
        # Small safe ascent fallback if clipping flipped quadratic value negative.
        s_small, m_small = _eval_clipped(0.25 * s_cauchy)
        if m_small > m_best:
            s_best, m_best = s_small, m_small

    return s_best, m_best


def screening_guard_accepts(
    gain: float,
    se: float,
    parent_gain: float,
    parent_se: float,
    has_parent: bool,
) -> bool:
    """Strict scalar paired-SE + SNR-preserving guard protecting intact controls & strong leaders."""
    if not (math.isfinite(gain) and math.isfinite(se)) or gain <= 0.0 or se < 0.0:
        return False
    if not has_parent:
        if se == 0.0:
            return gain > 1e-6
        return gain > EMPTY_LEADER_Z_MIN * se

    margin = max(COMPOSED_REL_GAIN_MIN * abs(parent_gain), COMPOSED_SE_GAIN_MULT * max(se, parent_se), 1e-6)
    if gain <= parent_gain + margin:
        return False
    if se > 0.0 and gain <= COMPOSED_Z_MIN * se:
        return False

    # Preserve confirmation SNR: never trade a rock-solid parent (>2.5*SE) for a noisy weak-SNR candidate.
    if parent_se > 0.0 and se > 0.0:
        parent_z = parent_gain / parent_se
        cand_z = gain / se
        if parent_z >= COMPOSED_SNR_FLOOR and cand_z < min(COMPOSED_SNR_FLOOR, COMPOSED_SNR_KEEP_FRAC * parent_z):
            return False
    return True


def _scalar_buptr_search(
    ep,
    adapter: ElasticLeaderAdapter,
    seed: int,
    confirm_reserve: int,
    f_init: float,
    se_init: float,
) -> dict:
    """Run scalar-only Soft-MAP BUP-TR optimization on `ep.screen` inside residual call budget."""
    d = adapter.dim
    rng = np.random.default_rng(int(seed) + 99043)
    x_inc = np.zeros(d, dtype=np.float64)
    f_inc = float(f_init)
    se_inc = float(se_init)
    best_edits = adapter.to_edits(x_inc) or {}

    edit_cache: dict[str, tuple[float, float]] = {edits_digest(best_edits): (f_inc, se_inc)}
    history: list[tuple[np.ndarray, float, float]] = [(x_inc.copy(), f_inc, se_inc)]

    stats = {
        "eval_calls": 0,
        "cache_hits": 0,
        "seed_probes": 0,
        "landmark_probes": 0,
        "buptr_steps": 0,
        "buptr_accepts": 0,
        "geom_repairs": 0,
        "ties": 0,
    }

    def remaining_calls() -> int:
        return max(0, ep.cap - confirm_reserve - ep.passes)

    def eval_point(x_vec: np.ndarray, tag: str) -> tuple[float, float, bool] | None:
        nonlocal x_inc, f_inc, se_inc, best_edits
        xc = adapter.clip(x_vec)
        edits = adapter.to_edits(xc)
        if edits is None or edits_size(edits) > ep.limit:
            return None
        key = edits_digest(edits)
        if key in edit_cache:
            stats["cache_hits"] += 1
            g_val, se_val = edit_cache[key]
            return g_val, se_val, False
        if remaining_calls() < 1 or _time_remaining(ep) < TIME_RESERVE_CALL_SEC:
            return None
        ep.install(edits)
        summary, _ = ep.call(dict(type="evaluate", model="both"), ep.screen, reserve=confirm_reserve)
        p = summary["paired"]
        raw_g = p.get("difference_edited_minus_original")
        raw_se = p.get("standard_error")
        if raw_g is None or not math.isfinite(float(raw_g)):
            return None
        g_val = float(raw_g)
        se_val = float(raw_se) if (raw_se is not None and math.isfinite(float(raw_se))) else 0.0
        stats["eval_calls"] += 1
        edit_cache[key] = (g_val, se_val)
        history.append((xc.copy(), g_val, se_val))
        _safe_log(ep, "buptr_screen", tag=tag, gain=g_val, se=se_val, edited=edits_size(edits))
        improved = g_val > f_inc + 1e-12
        if improved:
            x_inc = xc.copy()
            f_inc = g_val
            se_inc = se_val
            best_edits = edits
        return g_val, se_val, improved

    total_budget = remaining_calls()
    min_tr_calls = max(2, total_budget // 3) if total_budget >= 4 else max(1, total_budget // 2)

    # ------------------------------------------------------------------
    # Phase 1: Ultra-Lean Structured Seeding (guarantees >= min_tr_calls for BUP-TR)
    # ------------------------------------------------------------------
    h0 = adapter.initial_hint()
    if float(np.linalg.norm(h0)) > 1e-6 and remaining_calls() > min_tr_calls + 1:
        eval_point(h0, "hint_warmstart")
        stats["seed_probes"] += 1

    seeded_coords: set[int] = set()
    if adapter.mode == "elastic" and remaining_calls() > min_tr_calls:
        # 2-call joint parent-leader calibration: tests global boost AND core-vs-tail pruning.
        c_idx, t_idx = adapter.core_idx, adapter.tail_idx
        seeded_coords.update([c_idx, t_idx])
        p_up = x_inc.copy()
        p_up[c_idx], p_up[t_idx] = 0.50, 0.50
        res_up = eval_point(p_up, "leader_global_up")
        stats["seed_probes"] += 1
        if remaining_calls() > min_tr_calls:
            p_ct = x_inc.copy()
            if res_up is not None and res_up[2]:
                # Leader boost worked -> test keeping core boosted while damping noisy tail!
                p_ct[c_idx], p_ct[t_idx] = 0.60, -0.50
                eval_point(p_ct, "leader_core_boost_tail_damp")
            else:
                # Leader boost didn't help -> test shrinking leader + stronger tail pruning!
                p_ct[c_idx], p_ct[t_idx] = -0.35, -0.65
                eval_point(p_ct, "leader_shrink_tail_prune")
            stats["seed_probes"] += 1

    first_internal = next((i for i in range(d) if adapter.is_internal_coord(i)), -1)
    for j in range(d):
        if j in seeded_coords:
            continue
        if remaining_calls() <= min_tr_calls or _time_remaining(ep) < TIME_RESERVE_CALL_SEC:
            break
        base_x = x_inc.copy()
        base_f = f_inc
        is_int = adapter.is_internal_coord(j)
        rad = TR_INIT_RADIUS if is_int else 0.45
        sgn = -1.0 if is_int else 1.0

        cand = base_x.copy()
        cand[j] = float(np.clip(base_x[j] + sgn * rad, adapter.lo[j], adapter.hi[j]))
        if abs(cand[j] - base_x[j]) < 1e-6:
            cand[j] = float(np.clip(base_x[j] - sgn * rad, adapter.lo[j], adapter.hi[j]))
        res = eval_point(cand, f"seed_axis_{j}")
        stats["seed_probes"] += 1
        if res is None:
            continue
        f_probe, _, imp = res

        if is_int:
            if imp and remaining_calls() > min_tr_calls:
                # Immediate discrete fault-landmark check: excision (alpha=0) and sign-flip (alpha=-1).
                cand_ex = x_inc.copy()
                cand_ex[j] = -1.0
                res_ex = eval_point(cand_ex, f"landmark_{j}_excise")
                stats["landmark_probes"] += 1
                if (
                    res_ex is not None
                    and res_ex[0] >= f_probe - 1e-12
                    and remaining_calls() > min_tr_calls
                ):
                    cand_sf = x_inc.copy()
                    cand_sf[j] = -2.0
                    eval_point(cand_sf, f"landmark_{j}_signflip")
                    stats["landmark_probes"] += 1
            elif abs(f_probe - base_f) <= 1e-12:
                stats["ties"] += 1
                if remaining_calls() > min_tr_calls:
                    cand_ex = base_x.copy()
                    cand_ex[j] = -1.0
                    eval_point(cand_ex, f"tie_excise_{j}")
                    stats["landmark_probes"] += 1
            elif j == first_internal and f_probe < base_f - 1e-12 and remaining_calls() > min_tr_calls + 1:
                # Negative probe dropped score on top block -> test opposite positive gain immediately.
                cand_pos = base_x.copy()
                cand_pos[j] = float(np.clip(base_x[j] + rad, adapter.lo[j], adapter.hi[j]))
                res_pos = eval_point(cand_pos, f"seed_axis_{j}_pos")
                stats["seed_probes"] += 1
                if res_pos is not None and res_pos[2] and remaining_calls() > min_tr_calls:
                    cand_b4 = x_inc.copy()
                    cand_b4[j] = 3.0
                    eval_point(cand_b4, f"landmark_{j}_boost4")
                    stats["landmark_probes"] += 1

    # ------------------------------------------------------------------
    # Phase 2: Full-R^d Soft-MAP BUP-TR Trust-Region Loop (arXiv:2605.30841v2)
    # ------------------------------------------------------------------
    delta_k = TR_INIT_RADIUS
    prior_mean: np.ndarray | None = None
    stall_count = 0

    while remaining_calls() >= 1 and _time_remaining(ep) >= TIME_RESERVE_CALL_SEC:
        center = x_inc.copy()
        f_center = f_inc

        g_k, h_k, k_inv, f_scale = fit_buptr_soft_map(
            center, f_center, history, radius=delta_k, prior_mean=prior_mean
        )
        s_tr, m_pred = solve_trust_region_box(g_k, h_k, center, delta_k, adapter.lo, adapter.hi)
        trial = adapter.clip(center + delta_k * s_tr)

        # Check novelty of the trust-region trial point.
        trial_edits = adapter.to_edits(trial)
        is_novel = (
            trial_edits is not None
            and edits_size(trial_edits) <= ep.limit
            and edits_digest(trial_edits) not in edit_cache
            and float(np.linalg.norm(trial - center)) > 1e-4
        )
        tag = "buptr_step"

        if (not is_novel) or m_pred <= 1e-10:
            # BUP-TR Sec. 3.3.2 MAP-poisedness geometry repair:
            # pick the unseen feasible probe maximizing posterior predictive variance phi(s)^T K^{-1} phi(s).
            cands: list[np.ndarray] = []
            for j in range(d):
                for sgn in (-1.0, 1.0):
                    p = center.copy()
                    p[j] = float(np.clip(center[j] + sgn * delta_k, adapter.lo[j], adapter.hi[j]))
                    if abs(p[j] - center[j]) > 1e-4:
                        cands.append(p)
            # Also add discrete landmark candidates on top internal coordinates if unseen.
            for j in range(d):
                if adapter.is_internal_coord(j):
                    for lm in (-1.0, -2.0, 3.0):
                        p = center.copy()
                        p[j] = lm
                        if abs(p[j] - center[j]) > 1e-4:
                            cands.append(p)
            for _ in range(6):
                u = rng.normal(size=d)
                un = float(np.linalg.norm(u))
                if un > 1e-12:
                    p = adapter.clip(center + delta_k * (u / un))
                    if float(np.linalg.norm(p - center)) > 1e-4:
                        cands.append(p)

            best_var = -1.0
            best_geom = None
            for p in cands:
                pe = adapter.to_edits(p)
                if pe is None or edits_size(pe) > ep.limit or edits_digest(pe) in edit_cache:
                    continue
                sv = (p - center) / max(delta_k, 1e-3)
                phi_v = _quad_features(sv)
                pvar = float(phi_v @ k_inv @ phi_v)
                if pvar > best_var:
                    best_var = pvar
                    best_geom = p
            if best_geom is None:
                break
            trial = best_geom
            s_tr = (trial - center) / max(delta_k, 1e-3)
            m_pred = float(g_k @ s_tr + 0.5 * (s_tr @ h_k @ s_tr))
            tag = "buptr_geom"
            stats["geom_repairs"] += 1

        res = eval_point(trial, tag)
        if res is None:
            break
        stats["buptr_steps"] += 1
        f_trial, _, improved = res
        actual_gain = f_trial - f_center
        pred_gain_raw = m_pred * f_scale

        if improved:
            stats["buptr_accepts"] += 1
            stall_count = 0
            rho = actual_gain / pred_gain_raw if pred_gain_raw > 1e-12 else 0.5
            old_delta = delta_k
            if rho >= 0.70:
                delta_k = min(TR_MAX_RADIUS, delta_k * TR_EXPAND_GOOD)
            else:
                delta_k = min(TR_MAX_RADIUS, delta_k * TR_EXPAND_MILD)

            # Accepted-model prior propagation (BUP-TR Sec. 3.2.2): shift (g_k, H_k) to new center.
            scale_ratio = delta_k / max(old_delta, 1e-3)
            g_shift = scale_ratio * (g_k + h_k @ s_tr)
            h_shift = (scale_ratio * scale_ratio) * h_k
            prior_mean = BUPTR_PRIOR_DECAY * _pack_quad_theta(g_shift, h_shift)
        elif abs(actual_gain) <= 1e-12:
            # Exact discrete tie: expand radius rather than collapsing (learned from Exp 1 null).
            stats["ties"] += 1
            delta_k = min(TR_MAX_RADIUS, delta_k * TR_TIE_EXPAND)
            stall_count += 1
            if stall_count >= 5:
                break
        else:
            # Actual score decrease: contract trust region (new loss point curves Soft-MAP model).
            delta_k = max(TR_MIN_RADIUS, delta_k * TR_CONTRACT)
            stall_count += 1
            if delta_k <= TR_MIN_RADIUS + 1e-9 and stall_count >= 4:
                break

    return {
        "x": x_inc,
        "gain": f_inc,
        "se": se_inc,
        "edits": best_edits,
        "stats": stats,
    }


def buptr_refine(ep, seed: int, confirm_reserve: int = 1) -> bool:
    """Residual-budget Stage 1 (Cross-Layer Localization + Elastic Plan) + Stage 2 (Soft-MAP BUP-TR)."""
    from solve import spread

    remaining = ep.cap - confirm_reserve - ep.passes
    if (
        remaining < MIN_RESIDUAL_BUDGET
        or _time_remaining(ep) < TIME_RESERVE_STAGE_SEC
        or len(ep.fit) < 4
        or len(ep.screen) < 2
        or len(ep.check) < 2
    ):
        return False

    targets = discover_module_targets(ep.info)
    if not targets:
        return False

    has_parent = bool(ep.leader)
    parent_gain = float(ep.best[0]) if has_parent else 0.0
    parent_se = float(getattr(ep, "best_se", 0.0)) if has_parent else 0.0
    plan = decompose_parent_leader(ep.leader, ep.orig, ep.limit)

    # Spend 2 charged `fit` channel_stats reads when >= 6 passes remain (or whenever no parent exists);
    # for ultra-tight 4-5 residual passes WITH an existing parent, use 0-call static scan so all
    # 4-5 passes go straight into scalar BUP-TR leader + internal refinement.
    use_act_reads = (remaining >= 6) or (not has_parent)
    pack_a: dict[str, np.ndarray] = {}
    pack_b: dict[str, np.ndarray] = {}

    if use_act_reads:
        dev_fields = ep.info.get("dev_fields", {})
        if "lengths" in dev_fields or ep.objective in ("asr", "audio_reconstruction"):
            n_diag = 2
        elif ep.objective in ("segmentation", "depth", "reconstruction", "denoising"):
            n_diag = min(len(ep.fit), 16)
        else:
            n_diag = min(len(ep.fit), 32)
        if n_diag >= 2:
            fit_sub = np.asarray(spread(ep.fit, n_diag), dtype=int)
            half_a, half_b = fit_sub[::2], fit_sub[1::2]
            if len(half_a) > 0 and len(half_b) > 0:
                ep.install({})
                mod_names = [t.module_name for t in targets]
                try:
                    pack_a = ep.call(
                        dict(
                            type="read",
                            model="original",
                            modules=mod_names,
                            module_inputs=True,
                            outputs=False,
                            reduce="channel_stats",
                        ),
                        half_a,
                        reserve=confirm_reserve,
                    )[1]
                    pack_b = ep.call(
                        dict(
                            type="read",
                            model="original",
                            modules=mod_names,
                            module_inputs=True,
                            outputs=False,
                            reduce="channel_stats",
                        ),
                        half_b,
                        reserve=confirm_reserve,
                    )[1]
                except Exception:
                    return False

    eval_budget = ep.cap - confirm_reserve - ep.passes
    if eval_budget < 2:
        return False

    scored = score_rku_localization(targets, pack_a, pack_b, ep.orig)
    if not scored:
        return False

    # Budget-adaptive dimension: never dilute tiny budgets over too many axes.
    parent_dims = 2 if plan.mode == "elastic" else (1 if plan.mode == "compact" else 0)
    max_dim = min(MAX_DIM, max(parent_dims + 1, (eval_budget + 1) // 2))
    max_int_blocks = max(0, max_dim - parent_dims)

    excluded = set(ep.leader.keys()) if has_parent else set()
    free_after_parent = ep.limit - edits_size(ep.leader) if has_parent else ep.limit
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
    orig_tensors = {name: ep.orig(name) for name in needed_tensors}
    adapter = ElasticLeaderAdapter(blocks, orig_tensors, seed=seed, plan=plan, edit_limit=ep.limit)
    if adapter.dim < 1:
        return False

    _safe_log(
        ep,
        "buptr_start",
        mode=plan.mode,
        dim=adapter.dim,
        core_size=plan.core_size,
        tail_size=plan.tail_size,
        free_after_parent=free_after_parent,
        blocks=[b.label for b in blocks],
        top_mod_score=scored[0].mod_score,
        used_act_reads=use_act_reads,
        eval_budget=eval_budget,
    )

    result = _scalar_buptr_search(
        ep,
        adapter,
        seed=seed,
        confirm_reserve=confirm_reserve,
        f_init=parent_gain,
        se_init=parent_se,
    )
    cand_edits = result["edits"]
    cand_gain = float(result["gain"])
    cand_se = float(result["se"])
    accepted_screen = bool(
        cand_edits
        and edits_size(cand_edits) <= ep.limit
        and screening_guard_accepts(
            cand_gain, cand_se, parent_gain, parent_se, has_parent=has_parent
        )
    )

    _safe_log(
        ep,
        "buptr_finish",
        mode=plan.mode,
        accepted_screen=accepted_screen,
        cand_gain=cand_gain,
        cand_se=cand_se,
        parent_gain=parent_gain,
        parent_se=parent_se,
        edited=edits_size(cand_edits),
        **result["stats"],
    )

    if accepted_screen:
        ep.best = (cand_gain, -cand_se, -edits_size(cand_edits))
        ep.best_se = cand_se
        ep.name = "buptr " + plan.mode
        ep.leader = cand_edits
        return True
    return False


# ---------------------------------------------------------------------------
# Complete Round 00043 Entry Pipeline (Frozen Parent Moment+Margin + BUP-TR)
# ---------------------------------------------------------------------------


def run_round_00043(api, seed: int = 1, max_passes: int = MAX_PASSES_HARD) -> dict:
    """Run frozen parent `moment-zo` verbatim, then residual-budget Elastic Localization + BUP-TR."""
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
        """Parent Episode subclass recording paired SE cleanly for screening guard."""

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
        "round_00043_config",
        method="moment_plus_elastic_rku_buptr",
        track="structure_informed_zo",
        primary_sources=[
            "https://arxiv.org/abs/2605.30841",
            "https://arxiv.org/abs/2605.09008",
            "https://arxiv.org/abs/2602.01627",
        ],
        max_dim=MAX_DIM,
        elastic_tail_max_frac=ELASTIC_TAIL_MAX_FRAC,
        tr_radius_bounds=[TR_MIN_RADIUS, TR_MAX_RADIUS],
        buptr_priors=[BUPTR_PRIOR_WG, BUPTR_PRIOR_WDIAG, BUPTR_PRIOR_WOFF],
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

        # --- Round 00043 single change: Elastic-Budget Localization + Soft-MAP BUP-TR ---
        confirm_reserve = (
            max(1, (len(ep.check) + 383) // 384)
            if getattr(ep, "shot_quality", 0) > max(ep.best[0], 0)
            else 1
        )
        buptr_refine(ep, seed=seed, confirm_reserve=confirm_reserve)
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
