"""Round 00082 (`SplitSymPS-ZO`): Split-Screen Out-of-Sample Validated `SymPS-ZO`
+ Zero-Pass GQA & PyTorch `MultiheadAttention` Discrete Symmetries.

Single fixed rule across all 7 domains (0 raw reads, 0 task-ID rules, <= 49 forwards):
  1. Executes the ENTIRE unmodified parent `moment-zo` pipeline FIRST via `TrackedEpisode`.
  2. Residual Stage 1 (eta = 0 pre-committed Conservation-Law Discrete Symmetries & BN Cascade):
     Q<->K (MHA + GQA), fused QKV + PyTorch `in_proj_weight`, gate<->up, V<->O, fc1<->fc2
     Eq. 13 balancedness, residual-basis peers, non-BN Conv2d 8-dihedral spatial kernels (`0` raw bytes).
  3. Residual Stage 2 (Split-Screen Out-of-Sample Validated Low-DOF NWS Parabolic ZO):
     - Partitions `ep.screen` deterministically into strided `screen_opt` (67%) and untouched
       `screen_val` (33%) per Bates, Hastie, & Tibshirani (JASA 2024 / arXiv:2104.00673 Sec. 3.4).
     - Searches low-DOF Empirical-Bayes-shrunk NWS core/tail + localized internal blocks +
       non-monotone discrete `excise`/`signflip` landmarks strictly on `screen_opt` (<= 9 evals).
     - Validates the winning finalist strictly against `parent_leader` on the 100% untouched
       `screen_val` holdout before ever modifying `ep.leader` or calling locked `ep.check`.
  4. Single unmodified parent locked paired confirmation (`gain > 2 * SE` on reserved `ep.check`).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re

import numpy as np


# Hard episode & safety bounds (identical frozen policy for every task).
MAX_PASSES_HARD = 49
SAFE_CLIP_BOUND = 9984.0  # Exact in bf16/fp16 and strictly below 1e4.
TIME_RESERVE_STAGE_SEC = 25.0
TIME_RESERVE_CALL_SEC = 14.0
MIN_FULL_RESIDUAL_BUDGET = 5
MIN_LEAN_RESIDUAL_BUDGET = 2

# Static BF16-invariant structural scan bounds (fast CPU execution).
MAX_STATIC_TENSOR_NUMEL = 4_000_000
MAX_STATIC_TOTAL_NUMEL = 20_000_000
MAX_STATIC_MODULES = 200

# Localization & NWS budget-elastic allocation constants.
STRONG_PARENT_Z_MIN = 1.50
NWS_TAIL_FRAC = 0.25          # Bottom 25% of 2D+ parent entries form NWS non-influential tail.
NWS_MAX_CAP_FRAC = 0.25       # Max total internal budget carved via NWS tail trimming.
NWS_MAX_PARENT_TRIM_FRAC = 0.30  # Preserve >= 70% of strongest 2D+ parent entries.
NWS_MIN_SPLIT_NUMEL = 256     # Split parent into (core, tail) when >= 256 2D+ entries edited.
OUTLIER_LOG_DEV_MIN = 0.80
HINT_LOG_DEV_MIN = 0.65
ERASE_FRAC_MIN = 0.04
ERASE_FRAC_MAX = 0.85
ERASE_Z_MIN = 3.0
LEAN_STATIC_SCORE_MIN = 3.0

# Coordinate box bounds.
BOX_MIN = -2.5                # alpha = 1 + x in [-1.5, 5.0] covers sign-flip, excision, 4x boost.
BOX_MAX = 4.0
PARENT_CORE_MIN = -1.0
PARENT_CORE_MAX = 2.0
PARENT_TAIL_MIN = -1.0
PARENT_TAIL_MAX = 1.5
ZERO_BLOCK_SCALE = 0.1

# Grouped-MEAZO & curvature-guided ZO constants (fixed across all tasks).
INIT_RADIUS = 0.65
MIN_RADIUS = 0.08
MAX_RADIUS = 2.00
TIE_EXPAND = 1.65
RADIUS_EXPAND = 1.30
RADIUS_CONTRACT = 0.55
MEAZO_BETA = 0.70             # EMA decay for per-group scalar second moment v_j (arXiv:2605.03869).
MEAZO_EPS = 1e-6
MEAZO_STEP_ETA = 0.45
DIFF_CLAMP_SCALE = 4.0        # Relative clamp c_clamp on two-point difference (arXiv:2607.02988 Eq. 13).
HESS_KAPPA = 0.10
HESS_RIDGE = 1e-4

# Scalar paired-SE + Bates-Hastie-Tibshirani split-screen + Zrnic-Jordan post-selection guards.
MAX_STAGE2_SCREEN_EVALS = 12
MAX_STAGE2_OPT_EVALS = 9
EMPTY_LEADER_Z_MIN = 2.25
COMPOSED_Z_MIN = 2.00
COMPOSED_REL_GAIN_MIN = 0.020
COMPOSED_SE_GAIN_MULT = 0.45
COMPOSED_SNR_RATIO_MIN = 0.92
STANDALONE_Z_MIN = 2.10
STANDALONE_REL_GAIN_MIN = 0.04
STANDALONE_SE_GAIN_MULT = 0.55
SPLIT_VAL_COMPOSED_SE_MULT = 0.15
SPLIT_VAL_COMPOSED_Z_MIN = 1.50
SPLIT_VAL_STANDALONE_Z_MIN = 1.75
SPLIT_FULL_COMPOSED_SE_MULT = 0.40


@dataclass(frozen=True)
class ModuleTarget:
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
class ScoredModule:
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
    tensor_name: str
    shape: tuple[int, ...]
    indices: np.ndarray
    label: str
    group_kind: str  # "norm" | "internal"
    hint: float = 0.0
    priority: float = 0.0

    @property
    def numel(self) -> int:
        return int(len(self.indices))


# ---------------------------------------------------------------------------
# Basic safe utilities
# ---------------------------------------------------------------------------


def edits_size(edits: dict) -> int:
    return sum(len(item[0]) for item in edits.values())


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
        elif isinstance(v, np.integer):
            clean[k] = int(v)
        elif isinstance(v, np.bool_):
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
    """Hierarchical peer-role Median/MAD robust z-scores (50% breakdown point)."""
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
            out[idx] = 0.0
            continue
        arr = np.array([values[j] for j in peers], dtype=np.float64)
        med = float(np.median(arr))
        mad = 1.4826 * float(np.median(np.abs(arr - med)))
        scale = max(mad, floor)
        diff = abs(val - med) if two_sided else max(0.0, val - med)
        out[idx] = float(min(diff / scale, 12.0))
    return out


# ---------------------------------------------------------------------------
# Stage 1: Repair-Aware Residual-State & BF16-Invariant Localization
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
                alt = next(
                    (
                        f"{name}.{fld}"
                        for fld in ("gamma", "lambda1", "weight_g")
                        if f"{name}.{fld}" in shapes
                    ),
                    None,
                )
                if alt is None:
                    continue
                wname = alt
                out_axis, in_axis = 0, None

        if wname in seen_tensors:
            continue
        shape = shapes[wname]
        if not shape or out_axis >= len(shape) or shape[out_axis] < 2:
            continue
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
                in_axis=in_axis if (in_axis is not None and in_axis < len(shape)) else None,
                is_weight_norm=is_wn,
                order=order,
            )
        )
        order += 1
    return targets


def _static_weight_stats(
    targets: list[ModuleTarget],
    orig_fn,
) -> tuple[dict[int, float], dict[int, float], dict[int, np.ndarray]]:
    """Bounded zero-call BF16-invariant macroscopic weight RMS & zero-column scan."""
    wrms_log: dict[int, float] = {}
    zero_col_frac: dict[int, float] = {}
    ch_wdev: dict[int, np.ndarray] = {}
    total_scanned = 0
    scanned_mods = 0
    for idx, t in enumerate(targets):
        numel = int(math.prod(t.shape))
        if (
            numel > MAX_STATIC_TENSOR_NUMEL
            or total_scanned + numel > MAX_STATIC_TOTAL_NUMEL
            or scanned_mods >= MAX_STATIC_MODULES
        ):
            continue
        arr = np.asarray(orig_fn(t.tensor_name), dtype=np.float32)
        if arr.shape != t.shape or not np.isfinite(arr).all():
            continue
        total_scanned += numel
        scanned_mods += 1
        rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
        # Kaiming/Brock fan-in normalization (ICLR 2021): invariant across 32/64/128/256/512 widths!
        if arr.ndim >= 2:
            fan_in = max(1, int(numel) // max(1, int(t.shape[t.out_axis])))
            wrms_log[idx] = float(np.log(rms * math.sqrt(fan_in) + 1e-6))
        else:
            wrms_log[idx] = float(np.log(rms + 1e-6))

        # Per-output-channel weight log-RMS deviation (BF16-invariant macroscopic cue).
        c_out = t.shape[t.out_axis]
        moved_out = np.moveaxis(arr, t.out_axis, 0).reshape(c_out, -1)
        ch_rms = np.sqrt(np.mean(moved_out.astype(np.float64) ** 2, axis=1) + 1e-12)
        log_ch = np.log(ch_rms + 1e-6)
        ch_wdev[idx] = np.abs(log_ch - float(np.median(log_ch)))

        if t.in_axis is not None and arr.ndim >= 2 and t.shape[t.in_axis] >= 8:
            moved_in = np.moveaxis(arr, t.in_axis, 0).reshape(t.shape[t.in_axis], -1)
            col_max = np.max(np.abs(moved_in), axis=1)
            zero_col_frac[idx] = float(np.mean(col_max == 0.0))
    return wrms_log, zero_col_frac, ch_wdev


def score_residual_localization(
    targets: list[ModuleTarget],
    pack_a: dict[str, np.ndarray] | None,
    pack_b: dict[str, np.ndarray] | None,
    orig_fn,
) -> list[ScoredModule]:
    """Combine repair-aware activation statistics with BF16-invariant static weight stats."""
    groups = {i: ((t.role_key, t.module_type, t.shape[2:]), t.peer_group) for i, t in enumerate(targets)}
    wrms_log, zero_col_frac, ch_wdev = _static_weight_stats(targets, orig_fn)

    gain_vals: dict[int, float] = {}
    disp_vals: dict[int, float] = {}
    dc_vals: dict[int, float] = {}
    per_mod_signed: dict[int, np.ndarray] = {}
    per_mod_chscore: dict[int, np.ndarray] = {}
    used_act: dict[int, bool] = {}

    if pack_a is not None and pack_b is not None:
        for idx, t in enumerate(targets):
            c_out = t.shape[t.out_axis]
            om_a = pack_a.get(t.module_name + ":out:mean")
            ov_a = pack_a.get(t.module_name + ":out:var")
            om_b = pack_b.get(t.module_name + ":out:mean")
            ov_b = pack_b.get(t.module_name + ":out:var")
            if (
                om_a is None
                or ov_a is None
                or om_b is None
                or ov_b is None
                or om_a.ndim != 1
                or om_b.ndim != 1
                or om_a.shape != ov_a.shape
                or om_b.shape != ov_b.shape
                or om_a.size < 2
                or om_b.size < 2
            ):
                continue
            mu_a = np.asarray(om_a, dtype=np.float64)
            mu_b = np.asarray(om_b, dtype=np.float64)
            va_a = np.maximum(np.asarray(ov_a, dtype=np.float64), 0.0)
            va_b = np.maximum(np.asarray(ov_b, dtype=np.float64), 0.0)
            if not (np.isfinite(mu_a).all() and np.isfinite(mu_b).all() and np.isfinite(va_a).all() and np.isfinite(va_b).all()):
                continue

            sd_a = np.sqrt(va_a + 1e-6)
            sd_b = np.sqrt(va_b + 1e-6)
            rms_a = np.sqrt(mu_a * mu_a + va_a + 1e-6)
            rms_b = np.sqrt(mu_b * mu_b + va_b + 1e-6)

            # Input-to-output median log-RMS gain works even for 3D Conv1d [N, C, L] where
            # engine._channel_dim reduces along length L != C_out (also safe when L_a != L_b).
            im_a = pack_a.get(t.module_name + ":in:mean")
            iv_a = pack_a.get(t.module_name + ":in:var")
            im_b = pack_b.get(t.module_name + ":in:mean")
            iv_b = pack_b.get(t.module_name + ":in:var")
            has_in = (
                im_a is not None
                and iv_a is not None
                and im_b is not None
                and iv_b is not None
                and im_a.ndim == 1
                and im_b.ndim == 1
                and im_a.shape == iv_a.shape
                and im_b.shape == iv_b.shape
                and im_a.size >= 2
                and im_b.size >= 2
            )
            d_in = 0.0
            s_dc_in = 0.0
            ch_in_q90 = 0.0
            if has_in:
                imu_a = np.asarray(im_a, dtype=np.float64)
                imu_b = np.asarray(im_b, dtype=np.float64)
                iva_a = np.maximum(np.asarray(iv_a, dtype=np.float64), 0.0)
                iva_b = np.maximum(np.asarray(iv_b, dtype=np.float64), 0.0)
                if np.isfinite(imu_a).all() and np.isfinite(imu_b).all() and np.isfinite(iva_a).all() and np.isfinite(iva_b).all():
                    irms_a = np.sqrt(imu_a * imu_a + iva_a + 1e-6)
                    irms_b = np.sqrt(imu_b * imu_b + iva_b + 1e-6)
                    g_a = math.log((float(np.median(rms_a)) + 1e-5) / (float(np.median(irms_a)) + 1e-5))
                    g_b = math.log((float(np.median(rms_b)) + 1e-5) / (float(np.median(irms_b)) + 1e-5))
                    gain_vals[idx] = 0.5 * (g_a + g_b)
                    used_act[idx] = True
                    if im_a.shape == im_b.shape:
                        isd_a = np.sqrt(iva_a + 1e-6)
                        isd_b = np.sqrt(iva_b + 1e-6)
                        ila = np.log(irms_a)
                        ilb = np.log(irms_b)
                        ida = ila - float(np.median(ila))
                        idb = ilb - float(np.median(ilb))
                        id_rep = np.where((ida * idb) > 0.0, np.minimum(np.abs(ida), np.abs(idb)), 0.0)
                        d_in = float(np.quantile(id_rep, 0.90))
                        isd_fl_a = max(0.25 * float(np.median(isd_a)), 1e-5)
                        isd_fl_b = max(0.25 * float(np.median(isd_b)), 1e-5)
                        s_dc_in = float(
                            np.mean(
                                np.minimum(
                                    np.abs(imu_a) / np.maximum(isd_a, isd_fl_a),
                                    np.abs(imu_b) / np.maximum(isd_b, isd_fl_b),
                                )
                            )
                        )
                        ich_a = np.abs(imu_a - float(np.median(imu_a))) / max(float(np.median(isd_a)), 1e-5)
                        ich_b = np.abs(imu_b - float(np.median(imu_b))) / max(float(np.median(isd_b)), 1e-5)
                        ch_in_q90 = float(np.quantile(np.minimum(ich_a, ich_b), 0.90))

            # Channel-aligned dispersion & DC mean-shift require exact (c_out,) match on both halves.
            if om_a.shape != (c_out,) or om_b.shape != (c_out,):
                continue

            la = np.log(rms_a)
            lb = np.log(rms_b)
            da = la - float(np.median(la))
            db = lb - float(np.median(lb))
            same_sign = (da * db) > 0.0
            signed_delta = np.where(same_sign, np.sign(da) * np.minimum(np.abs(da), np.abs(db)), 0.0)
            abs_delta = np.abs(signed_delta)
            d_out = float(np.quantile(abs_delta, 0.90))

            # Standardized DC mean-shift & within-layer channel shift (both first-onset echo-suppressed).
            sd_fl_a = max(0.25 * float(np.median(sd_a)), 1e-5)
            sd_fl_b = max(0.25 * float(np.median(sd_b)), 1e-5)
            dc_a = np.abs(mu_a) / np.maximum(sd_a, sd_fl_a)
            dc_b = np.abs(mu_b) / np.maximum(sd_b, sd_fl_b)
            s_dc_out = float(np.mean(np.minimum(dc_a, dc_b)))

            ch_shift_a = np.abs(mu_a - float(np.median(mu_a))) / max(float(np.median(sd_a)), 1e-5)
            ch_shift_b = np.abs(mu_b - float(np.median(mu_b))) / max(float(np.median(sd_b)), 1e-5)
            ch_shift = np.minimum(ch_shift_a, ch_shift_b)
            ch_out_q90 = float(np.quantile(ch_shift, 0.90))

            disp_vals[idx] = max(0.0, d_out - 0.70 * d_in)
            dc_vals[idx] = max(0.0, s_dc_out - 0.70 * s_dc_in) + 0.35 * max(0.0, ch_out_q90 - 0.70 * ch_in_q90)
            wdev = ch_wdev.get(idx, np.zeros(c_out, dtype=np.float64))
            per_mod_signed[idx] = signed_delta
            per_mod_chscore[idx] = abs_delta + 0.35 * ch_shift + 0.35 * wdev
            used_act[idx] = True

    z_gain = _mad_zscores(gain_vals, groups, two_sided=True, floor=0.22)
    z_disp = _mad_zscores(disp_vals, groups, two_sided=False, floor=0.20)
    z_dc = _mad_zscores(dc_vals, groups, two_sided=False, floor=0.25)
    z_wrms = _mad_zscores(wrms_log, groups, two_sided=True, floor=0.22)
    z_zero_raw = _mad_zscores(zero_col_frac, groups, two_sided=False, floor=0.04)

    # Signed gain excess relative to peer-role median for analytical counter-scale hints.
    gain_med_by_role: dict[tuple, float] = {}
    by_role_g: dict[tuple, list[float]] = {}
    for idx, val in gain_vals.items():
        by_role_g.setdefault(groups[idx][0], []).append(val)
    for rk, vals in by_role_g.items():
        gain_med_by_role[rk] = float(np.median(vals))
    global_gain_med = float(np.median(list(gain_vals.values()))) if gain_vals else 0.0

    scored: list[ScoredModule] = []
    for idx, t in enumerate(targets):
        if idx not in used_act and idx not in wrms_log and idx not in zero_col_frac:
            continue
        zg = float(z_gain.get(idx, 0.0))
        zd = float(z_disp.get(idx, 0.0))
        zdc = float(z_dc.get(idx, 0.0))
        zw = float(z_wrms.get(idx, 0.0))
        zfrac_m = float(zero_col_frac.get(idx, 0.0))
        zz = float(z_zero_raw.get(idx, 0.0))
        zz = zz if (ERASE_FRAC_MIN <= zfrac_m <= ERASE_FRAC_MAX and zz >= ERASE_Z_MIN) else 0.0
        mod_score = zg + zd + 0.80 * zdc + 0.65 * zw + 0.80 * zz
        c_out = t.shape[t.out_axis]
        signed_d = per_mod_signed.get(idx, np.zeros(c_out, dtype=np.float64))
        ch_sc = per_mod_chscore.get(idx, ch_wdev.get(idx, np.zeros(c_out, dtype=np.float64)))
        g_exc = 0.0
        if idx in gain_vals:
            rk = groups[idx][0]
            ref_g = gain_med_by_role[rk] if len(by_role_g.get(rk, ())) >= 3 else global_gain_med
            g_exc = float(gain_vals[idx] - ref_g)
        scored.append(
            ScoredModule(
                target=t,
                mod_score=float(mod_score),
                z_gain=zg,
                z_disp=zd,
                z_dc=zdc,
                z_wrms=zw,
                z_zero_col=zz,
                gain_excess=g_exc,
                signed_delta=signed_d,
                channel_score=ch_sc,
                used_activation=bool(used_act.get(idx, False)),
            )
        )

    scored.sort(key=lambda s: (-s.mod_score, s.target.order))
    return scored


# ---------------------------------------------------------------------------
# Stage 2: NWS-Trimmed Budget-Elastic Block Allocation & Adapter
# ---------------------------------------------------------------------------


def _channel_flat_indices(shape: tuple[int, ...], out_axis: int, channels: np.ndarray) -> np.ndarray:
    c_out = shape[out_axis]
    ch = np.unique(np.asarray(channels, dtype=np.int64))
    ch = ch[(ch >= 0) & (ch < c_out)]
    if len(ch) == 0:
        return np.empty(0, dtype=np.int32)
    stride_inner = int(math.prod(shape[out_axis + 1 :])) if out_axis + 1 < len(shape) else 1
    outer = int(math.prod(shape[:out_axis])) if out_axis > 0 else 1
    inner_off = np.arange(stride_inner, dtype=np.int64)
    ch_off = (ch[:, None] * stride_inner + inner_off[None, :]).ravel()
    if outer == 1:
        return ch_off.astype(np.int32)
    outer_stride = c_out * stride_inner
    outer_off = np.arange(outer, dtype=np.int64) * outer_stride
    return (outer_off[:, None] + ch_off[None, :]).ravel().astype(np.int32)


def _block_hint(sm: ScoredModule, channels: np.ndarray, is_whole: bool) -> float:
    if is_whole and abs(sm.gain_excess) >= HINT_LOG_DEV_MIN and sm.z_gain >= 2.0:
        return float(np.clip(math.exp(-sm.gain_excess) - 1.0, -0.90, 3.0))
    if len(channels) > 0 and len(sm.signed_delta) == sm.target.shape[sm.target.out_axis]:
        vals = sm.signed_delta[channels]
        med = float(np.median(vals))
        if abs(med) >= HINT_LOG_DEV_MIN and float(np.mean(np.sign(vals) == np.sign(med))) >= 0.70:
            return float(np.clip(math.exp(-med) - 1.0, -0.90, 3.0))
    return 0.0


def allocate_elastic_blocks(
    scored: list[ScoredModule],
    budget: int,
    excluded_tensors: set[str],
    *,
    max_blocks: int,
    reserve_norm_slot: bool = False,
) -> list[IndexBlock]:
    """Allocate strictly disjoint localized internal blocks with optional compact 1D Norm reservation."""
    if budget <= 0 or max_blocks <= 0 or not scored:
        return []

    eligible = [s for s in scored if s.target.tensor_name not in excluded_tensors]
    if not eligible:
        return []

    blocks: list[IndexBlock] = []
    used_tensors: set[str] = set()
    remaining = int(budget)

    # Optionally reserve 1 ultra-compact 1D Norm/Scale gate slot (costs <1% of cap) so
    # budget-saturated parent leaders always get a zero/minimal-trim internal residual gate.
    reserved_norm: ScoredModule | None = None
    if reserve_norm_slot and max_blocks >= 2:
        norm_cap = max(2048, budget // 4)
        for s in eligible:
            if s.target.peer_group == "norm" and len(s.target.shape) == 1 and int(s.target.shape[0]) <= min(norm_cap, remaining):
                reserved_norm = s
                break

    # Dominance-ratio concentration rule: avoid fragmenting a single dominant faulty layer
    # just because 1-2 background layers happen to have moderate z ~ 2.5 in a deep network.
    main_eligible = [
        s for s in eligible
        if reserved_norm is None or s.target.tensor_name != reserved_norm.target.tensor_name
    ]
    top1_score = main_eligible[0].mod_score if len(main_eligible) >= 1 else 0.0
    top2_score = main_eligible[1].mod_score if len(main_eligible) >= 2 else 0.0
    is_single_dominant = top1_score >= max(2.5, 1.45 * top2_score)
    is_multi_strong = (not is_single_dominant) and (top2_score >= 2.5)
    main_slots = max_blocks - (1 if reserved_norm is not None else 0)
    if reserved_norm is not None:
        remaining -= int(reserved_norm.target.shape[0])

    for s in eligible:
        if len(blocks) >= main_slots or remaining <= 0:
            break
        t = s.target
        if t.tensor_name in used_tensors or (reserved_norm is not None and t.tensor_name == reserved_norm.target.tensor_name):
            continue
        c_out = t.shape[t.out_axis]
        per_ch = int(math.prod(t.shape)) // c_out
        if per_ch > remaining:
            continue

        slots_left = max(1, main_slots - len(blocks))
        full_numel = int(math.prod(t.shape))
        if len(blocks) == 0 and is_single_dominant:
            # Give a single dominant faulty layer its whole tensor if it fits, else up to 90% of budget.
            slot_cap = full_numel if full_numel <= remaining else min(remaining, max(int(0.90 * remaining), remaining // slots_left))
        elif is_multi_strong:
            slot_cap = min(remaining, max(int(0.55 * remaining), remaining // slots_left))
        else:
            slot_cap = min(remaining, max(int(0.65 * remaining), remaining // slots_left))
        if slots_left == 1:
            slot_cap = remaining

        max_ch = min(c_out, slot_cap // per_ch)
        if max_ch <= 0:
            continue

        # Split into [outliers] + [complement] only when genuine subset outliers exist.
        abs_d = np.abs(s.signed_delta) if len(s.signed_delta) == c_out else np.zeros(c_out)
        out_mask = abs_d >= max(OUTLIER_LOG_DEV_MIN, 2.0 * float(np.median(abs_d))) if c_out >= 8 else np.zeros(c_out, dtype=bool)
        n_out = int(np.sum(out_mask))
        can_split = (
            len(blocks) == 0
            and slots_left >= 2
            and c_out >= 8
            and max(2, int(0.08 * c_out)) <= n_out <= int(0.65 * c_out)
            and n_out < max_ch
        )
        if can_split:
            order_ch = np.argsort(-s.channel_score, kind="stable")
            out_ch = np.sort(order_ch[: min(n_out, max_ch - 1)])
            rest_ch = np.sort(order_ch[len(out_ch) : max_ch])
            ids_out = _channel_flat_indices(t.shape, t.out_axis, out_ch)
            ids_rest = _channel_flat_indices(t.shape, t.out_axis, rest_ch)
            if len(ids_out) > 0 and len(ids_rest) > 0 and len(ids_out) + len(ids_rest) <= remaining:
                blocks.append(
                    IndexBlock(
                        tensor_name=t.tensor_name,
                        shape=t.shape,
                        indices=ids_out,
                        label=f"{t.module_name}[outliers:{len(out_ch)}/{c_out}]",
                        group_kind="norm" if t.peer_group == "norm" else "internal",
                        hint=_block_hint(s, out_ch, is_whole=False),
                        priority=s.mod_score + 0.25,
                    )
                )
                blocks.append(
                    IndexBlock(
                        tensor_name=t.tensor_name,
                        shape=t.shape,
                        indices=ids_rest,
                        label=f"{t.module_name}[rest:{len(rest_ch)}/{c_out}]",
                        group_kind="norm" if t.peer_group == "norm" else "internal",
                        hint=_block_hint(s, rest_ch, is_whole=False),
                        priority=s.mod_score,
                    )
                )
                remaining -= len(ids_out) + len(ids_rest)
                used_tensors.add(t.tensor_name)
                continue

        is_whole = max_ch == c_out
        if is_whole:
            chosen_ch = np.arange(c_out, dtype=np.int64)
            ids = np.arange(int(math.prod(t.shape)), dtype=np.int32)
            lbl = f"{t.module_name}[all]"
        else:
            chosen_ch = np.sort(np.argsort(-s.channel_score, kind="stable")[:max_ch])
            ids = _channel_flat_indices(t.shape, t.out_axis, chosen_ch)
            lbl = f"{t.module_name}[top:{len(chosen_ch)}/{c_out}]"
        if len(ids) > 0 and len(ids) <= remaining:
            blocks.append(
                IndexBlock(
                    tensor_name=t.tensor_name,
                    shape=t.shape,
                    indices=ids,
                    label=lbl,
                    group_kind="norm" if t.peer_group == "norm" else "internal",
                    hint=_block_hint(s, chosen_ch, is_whole=is_whole),
                    priority=s.mod_score,
                )
            )
            remaining -= len(ids)
            used_tensors.add(t.tensor_name)

    if reserved_norm is not None:
        t = reserved_norm.target
        ids = np.arange(int(t.shape[0]), dtype=np.int32)
        norm_block = IndexBlock(
            tensor_name=t.tensor_name,
            shape=t.shape,
            indices=ids,
            label=f"{t.module_name}[norm_gate]",
            group_kind="norm",
            hint=_block_hint(reserved_norm, np.arange(int(t.shape[0])), is_whole=True),
            priority=reserved_norm.mod_score + 0.10,
        )
        # Place compact Norm gate at slot 0 when top 2D anomaly is moderate (budget-saturated
        # leaders benefit from minimal-trim 1D Norm gating first), else slot 1.
        insert_pos = 0 if (not blocks or blocks[0].priority < 3.5) else 1
        blocks.insert(insert_pos, norm_block)

    return blocks


class NWSElasticAdapter:
    """Maps low-dim ZO coordinates to feasible edits with on-demand NWS tail trimming (arXiv:2607.02988 Eq. 5)."""

    def __init__(
        self,
        blocks: list[IndexBlock],
        orig_tensors: dict[str, np.ndarray],
        limit: int,
        base_ctx: dict | None = None,
    ):
        self.blocks = list(blocks)
        self.orig = orig_tensors
        self.limit = int(limit)
        self.base_ctx = dict(base_ctx) if base_ctx else {}
        self.has_parent = bool(self.base_ctx)

        # Precompute tensor-RMS-normalized importance ranking over 2D+ parent entries for NWS.
        self._parent_1d: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._parent_2d: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        # Global ascending importance order across all 2D+ parent entries: (entry_tensor_idx, local_pos)
        global_imp_chunks: list[np.ndarray] = []
        global_tidx_chunks: list[np.ndarray] = []
        global_lpos_chunks: list[np.ndarray] = []
        self.trimmable_2d = 0

        for name in sorted(self.base_ctx):
            ids, vals = self.base_ctx[name]
            ids_i = np.asarray(ids, dtype=np.int32)
            vals_f = np.asarray(vals, dtype=np.float32)
            orig_arr = self.orig[name]
            orig_flat = orig_arr.ravel()[ids_i].astype(np.float64)
            delta = vals_f.astype(np.float64) - orig_flat
            if orig_arr.ndim < 2:
                self._parent_1d[name] = (ids_i, orig_flat, delta)
            else:
                rms = max(float(np.sqrt(np.mean(orig_arr.astype(np.float64) ** 2))), 1e-5)
                imp = np.abs(delta) / rms
                tidx = len(self._parent_2d)
                self._parent_2d.append((name, ids_i, orig_flat, delta, imp))
                global_imp_chunks.append(imp)
                global_tidx_chunks.append(np.full(len(ids_i), tidx, dtype=np.int32))
                global_lpos_chunks.append(np.arange(len(ids_i), dtype=np.int32))
                self.trimmable_2d += len(ids_i)

        if self.trimmable_2d > 0:
            all_imp = np.concatenate(global_imp_chunks)
            all_tidx = np.concatenate(global_tidx_chunks)
            all_lpos = np.concatenate(global_lpos_chunks)
            order = np.argsort(all_imp, kind="stable")
            self._asc_tidx = all_tidx[order]
            self._asc_lpos = all_lpos[order]
            self._n_tail = int(round(NWS_TAIL_FRAC * self.trimmable_2d)) if self.trimmable_2d >= NWS_MIN_SPLIT_NUMEL else 0
            # Build per-tensor boolean tail masks (True = bottom 25% NWS non-influential tail).
            self._tail_masks = [np.zeros(len(item[1]), dtype=bool) for item in self._parent_2d]
            if self._n_tail > 0:
                t_tidx = self._asc_tidx[: self._n_tail]
                t_lpos = self._asc_lpos[: self._n_tail]
                for ti in range(len(self._parent_2d)):
                    sel = t_lpos[t_tidx == ti]
                    if len(sel):
                        self._tail_masks[ti][sel] = True
        else:
            self._asc_tidx = np.empty(0, dtype=np.int32)
            self._asc_lpos = np.empty(0, dtype=np.int32)
            self._n_tail = 0
            self._tail_masks = []

        self.n_internal = len(self.blocks)
        self.core_idx: int | None = self.n_internal if self.has_parent else None
        self.tail_idx: int | None = (self.n_internal + 1) if (self.has_parent and self._n_tail > 0) else None
        self.dim = self.n_internal + (1 if self.core_idx is not None else 0) + (1 if self.tail_idx is not None else 0)

        lo = [BOX_MIN] * self.n_internal
        hi = [BOX_MAX] * self.n_internal
        if self.core_idx is not None:
            lo.append(PARENT_CORE_MIN)
            hi.append(PARENT_CORE_MAX)
        if self.tail_idx is not None:
            lo.append(PARENT_TAIL_MIN)
            hi.append(PARENT_TAIL_MAX)
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)

    def clip(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape != (self.dim,) or not np.isfinite(arr).all():
            return np.zeros(self.dim, dtype=np.float64)
        return np.clip(arr, self.lo, self.hi)

    def initial_hint(self) -> np.ndarray:
        h = np.zeros(self.dim, dtype=np.float64)
        for j, blk in enumerate(self.blocks):
            h[j] = float(np.clip(blk.hint, self.lo[j], self.hi[j]))
        return h

    def to_edits(self, x: np.ndarray) -> dict | None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape != (self.dim,) or not np.isfinite(arr).all():
            return None
        arr = np.clip(arr, self.lo, self.hi)

        # 1. Internal block edits (strictly disjoint from each other and from parent tensors).
        edits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        grouped_int: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        for j, blk in enumerate(self.blocks):
            xj = float(arr[j])
            if abs(xj) <= 1e-8:
                continue
            orig_t = self.orig[blk.tensor_name]
            base_vals = orig_t.ravel()[blk.indices].astype(np.float64)
            if float(np.max(np.abs(base_vals))) < 1e-12:
                new_vals = np.full(len(blk.indices), xj * ZERO_BLOCK_SCALE, dtype=np.float64)
            else:
                new_vals = base_vals * (1.0 + xj)
            new_vals = np.clip(new_vals, -SAFE_CLIP_BOUND, SAFE_CLIP_BOUND).astype(orig_t.dtype)
            if not np.isfinite(new_vals).all():
                return None
            diff = new_vals != orig_t.ravel()[blk.indices]
            if np.any(diff):
                grouped_int.setdefault(blk.tensor_name, []).append((blk.indices[diff], new_vals[diff]))

        used_int = 0
        for tname, pieces in grouped_int.items():
            if len(pieces) == 1:
                ids_c, vals_c = pieces[0]
            else:
                ids_c = np.concatenate([p[0] for p in pieces])
                vals_c = np.concatenate([p[1] for p in pieces])
                ord_i = np.argsort(ids_c)
                ids_c, vals_c = ids_c[ord_i], vals_c[ord_i]
            edits[tname] = (ids_c.astype(np.int32), vals_c)
            used_int += len(ids_c)

        if used_int > self.limit:
            return None

        # 2. Parent task-vector edits with NWS core/tail scaling & on-demand overflow trimming.
        if self.has_parent:
            x_core = float(arr[self.core_idx]) if self.core_idx is not None else 0.0
            x_tail = float(arr[self.tail_idx]) if self.tail_idx is not None else x_core
            suppress_tail = (self.tail_idx is not None and x_tail <= -0.999) or (self.tail_idx is None and x_core <= -0.999)
            suppress_core = x_core <= -0.999

            # Preserve exact unmodified base_ctx at (0, 0) whenever no overflow trimming is needed.
            parent_1d_edits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            used_1d = 0
            if not suppress_core:
                for tname, (ids_i, orig_flat, delta) in self._parent_1d.items():
                    orig_t = self.orig[tname]
                    if abs(x_core) <= 1e-8:
                        raw_ids, raw_vals = self.base_ctx[tname]
                        parent_1d_edits[tname] = (raw_ids, raw_vals)
                        used_1d += len(raw_ids)
                    else:
                        nv = np.clip(orig_flat + (1.0 + x_core) * delta, -SAFE_CLIP_BOUND, SAFE_CLIP_BOUND).astype(orig_t.dtype)
                        if not np.isfinite(nv).all():
                            return None
                        mask = nv != orig_t.ravel()[ids_i]
                        if np.any(mask):
                            parent_1d_edits[tname] = (ids_i[mask], nv[mask])
                            used_1d += int(np.sum(mask))

            # Count active 2D+ entries before overflow trimming.
            keep_2d_masks: list[np.ndarray] = []
            active_2d = 0
            for ti, (tname, ids_i, orig_flat, delta, _) in enumerate(self._parent_2d):
                km = np.ones(len(ids_i), dtype=bool)
                if suppress_core:
                    km &= self._tail_masks[ti] if self._n_tail > 0 else False
                if suppress_tail and self._n_tail > 0:
                    km &= ~self._tail_masks[ti]
                keep_2d_masks.append(km)
                active_2d += int(np.sum(km))

            # Exact on-demand NWS overflow trimming (vectorized): drop lowest-importance active 2D+ entries.
            overflow = (used_int + used_1d + active_2d) - self.limit
            if overflow > 0:
                if overflow > active_2d:
                    return None
                if not suppress_core and not suppress_tail:
                    drop_tidx = self._asc_tidx[:overflow]
                    drop_lpos = self._asc_lpos[:overflow]
                else:
                    active_flags = np.empty(len(self._asc_tidx), dtype=bool)
                    for ti in range(len(self._parent_2d)):
                        m_ti = self._asc_tidx == ti
                        active_flags[m_ti] = keep_2d_masks[ti][self._asc_lpos[m_ti]]
                    active_pos = np.flatnonzero(active_flags)[:overflow]
                    if len(active_pos) < overflow:
                        return None
                    drop_tidx = self._asc_tidx[active_pos]
                    drop_lpos = self._asc_lpos[active_pos]
                for ti in range(len(self._parent_2d)):
                    sel = drop_lpos[drop_tidx == ti]
                    if len(sel):
                        keep_2d_masks[ti][sel] = False

            edits.update(parent_1d_edits)
            for ti, (tname, ids_i, orig_flat, delta, _) in enumerate(self._parent_2d):
                km = keep_2d_masks[ti]
                if not np.any(km):
                    continue
                orig_t = self.orig[tname]
                if abs(x_core) <= 1e-8 and abs(x_tail) <= 1e-8 and np.all(km):
                    edits[tname] = self.base_ctx[tname]
                    continue
                if self._n_tail > 0 and self.tail_idx is not None:
                    mult = np.where(self._tail_masks[ti][km], 1.0 + x_tail, 1.0 + x_core)
                else:
                    mult = 1.0 + x_core
                sel_ids = ids_i[km]
                nv = np.clip(orig_flat[km] + mult * delta[km], -SAFE_CLIP_BOUND, SAFE_CLIP_BOUND).astype(orig_t.dtype)
                if not np.isfinite(nv).all():
                    return None
                diff = nv != orig_t.ravel()[sel_ids]
                if np.any(diff):
                    edits[tname] = (sel_ids[diff], nv[diff])

        if edits_size(edits) > self.limit:
            return None
        return edits


# ---------------------------------------------------------------------------
# Stage 3: Scalar-Only Grouped-MEAZO + Curvature-Guided ZO Optimizer
# ---------------------------------------------------------------------------


def fit_1d_parabola_opt(
    x_neg: float,
    f_neg: float,
    x_mid: float,
    f_mid: float,
    x_pos: float,
    f_pos: float,
    lo: float,
    hi: float,
) -> tuple[float | None, float, float]:
    """Exact 1D quadratic fit through 3 collinear points; returns (opt_x, slope, curv)."""
    if not (x_neg < x_mid < x_pos):
        return None, 0.0, 0.0
    dx1 = x_mid - x_neg
    dx2 = x_pos - x_mid
    s1 = (f_mid - f_neg) / dx1
    s2 = (f_pos - f_mid) / dx2
    curv = 2.0 * (s2 - s1) / (x_pos - x_neg)
    slope = (s1 * dx2 + s2 * dx1) / (x_pos - x_neg)
    if curv < -1e-9:
        x_star = float(np.clip(x_mid - slope / curv, lo, hi))
        return x_star, float(slope), float(curv)
    return None, float(slope), float(curv)


def fit_2d_quadratic_step(
    pts: np.ndarray,
    vals: np.ndarray,
    f0: float,
    g_hat: np.ndarray,
    *,
    step_cap: float,
    radius: float,
) -> tuple[np.ndarray, bool]:
    """Scale-invariant 2D weighted least-squares quadratic ascent step with eigenvalue floor."""
    g = np.asarray(g_hat, dtype=np.float64)
    gnorm = float(np.linalg.norm(g))
    if gnorm < 1e-12:
        return np.zeros(2, dtype=np.float64), False
    rad = max(float(radius), 1e-4)
    if len(pts) < 2:
        step = g * (min(step_cap, rad) / gnorm)
        return step, False

    u = np.asarray(pts, dtype=np.float64) / rad
    df = np.asarray(vals, dtype=np.float64) - float(f0)
    g_loc = g * rad
    f_scale = max(float(np.max(np.abs(df))), float(np.linalg.norm(g_loc)), 1e-9)
    fn = df / f_scale
    gn = g_loc / f_scale

    phi = np.column_stack([0.5 * u[:, 0] ** 2, u[:, 0] * u[:, 1], 0.5 * u[:, 1] ** 2])
    q = fn - u @ gn
    w = 1.0 / (1.0 + np.sum(u * u, axis=1))
    gram = (phi.T * w) @ phi + HESS_RIDGE * np.eye(3)
    rhs = (phi.T * w) @ q
    try:
        h = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        return g * (min(step_cap, rad) / gnorm), False
    if not np.isfinite(h).all():
        return g * (min(step_cap, rad) / gnorm), False

    A = np.array([[h[0], h[1]], [h[1], h[2]]], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(-A)
    reg_eigs = np.maximum(np.abs(eigvals), HESS_KAPPA)
    u_step = eigvecs @ ((eigvecs.T @ gn) / reg_eigs)
    if float(np.dot(u_step, gn)) <= 0.0:
        u_step = gn / max(float(np.linalg.norm(gn)), 1e-9)
    step = u_step * rad
    snorm = float(np.linalg.norm(step))
    if snorm > step_cap:
        step *= step_cap / snorm
    return step, True


def eb_shrink_step(x_base: float, x_target: float, delta_f: float, se: float) -> float | None:
    """Empirical-Bayes SNR shrinkage on continuous 1D parabolic steps (blocks noise extrapolation)."""
    if not (math.isfinite(x_base) and math.isfinite(x_target) and math.isfinite(delta_f)):
        return None
    se_pos = max(0.0, float(se)) if math.isfinite(se) else 0.0
    if se_pos > 1e-12:
        snr2 = (float(delta_f) ** 2) / (se_pos ** 2)
        if snr2 <= 1.0:
            return None
        lam = max(0.0, snr2 - 1.0) / (snr2 + 1.0)
    else:
        lam = 1.0 if abs(delta_f) > 1e-12 else 0.0
    if lam <= 0.05:
        return None
    return float(x_base + lam * (x_target - x_base))


def _is_discrete_sym_leader(name: str) -> bool:
    return (name or "").startswith(
        (
            "staged_sym_",
            "staged_bn_",
            "qk_",
            "gqa_",
            "mha_",
            "fqkv_",
            "gu_",
            "vo_",
            "fc_bal_",
            "conv_bal_",
            "peer_",
            "conv_dihedral_",
            "loo_",
        )
    )


def screening_guard_accepts(
    cand_gain: float,
    cand_se: float,
    parent_gain: float,
    parent_se: float,
    *,
    has_parent: bool,
    is_composed: bool,
    n_queries: int = 1,
) -> bool:
    """Zrnic & Jordan (2023 Thm. 2) query-adjusted post-selection guard protecting fresh transfer."""
    if not (math.isfinite(cand_gain) and math.isfinite(cand_se) and cand_gain > 0.0):
        return False
    se_c = max(0.0, float(cand_se))
    se_p = max(0.0, float(parent_se))
    eta = 0.5 * math.log(max(2, int(n_queries)))
    if not has_parent:
        z_empty = math.sqrt(EMPTY_LEADER_Z_MIN ** 2 + 1.5 * eta)
        return (cand_gain > z_empty * se_c) if se_c > 0.0 else (cand_gain > 1e-6)
    if is_composed:
        se_mult = COMPOSED_SE_GAIN_MULT * math.sqrt(1.0 + eta)
        margin = max(COMPOSED_REL_GAIN_MIN * abs(parent_gain), se_mult * max(se_c, se_p), 1e-7)
        if cand_gain <= parent_gain + margin:
            return False
        z_floor = math.sqrt(COMPOSED_Z_MIN ** 2 + eta)
        if se_c > 0.0 and cand_gain <= z_floor * se_c:
            return False
        if se_p > 1e-12 and se_c > 1e-12 and parent_gain > 0.0:
            p_z = parent_gain / se_p
            if (cand_gain / se_c) < min(COMPOSED_SNR_RATIO_MIN * p_z, 3.0):
                return False
        return True
    # Standalone replacement of weak parent leader.
    se_mult = STANDALONE_SE_GAIN_MULT * math.sqrt(1.0 + eta)
    margin = max(STANDALONE_REL_GAIN_MIN * abs(parent_gain), se_mult * max(se_c, se_p), 1e-7)
    if cand_gain <= parent_gain + margin:
        return False
    z_solo = math.sqrt(STANDALONE_Z_MIN ** 2 + eta)
    return (cand_gain > z_solo * se_c) if se_c > 0.0 else True


def split_screen_val_accepts(
    opt_g_c: float,
    opt_se_c: float,
    val_g_c: float,
    val_se_c: float,
    opt_g_p: float,
    opt_se_p: float,
    val_g_p: float,
    val_se_p: float,
    *,
    n_opt: int,
    n_val: int,
    has_parent: bool,
) -> tuple[bool, float, float]:
    """Bates, Hastie & Tibshirani (JASA 2024 Sec. 3.4) unbiased out-of-sample split-screen gate."""
    if not all(math.isfinite(v) for v in (opt_g_c, opt_se_c, val_g_c, val_se_c)):
        return False, 0.0, 0.0
    total = max(1, int(n_opt) + int(n_val))
    w_o = float(n_opt) / total
    w_v = float(n_val) / total
    g_full_c = w_o * opt_g_c + w_v * val_g_c
    se_full_c = math.sqrt((w_o * max(0.0, opt_se_c)) ** 2 + (w_v * max(0.0, val_se_c)) ** 2)
    if g_full_c <= 0.0 or val_g_c <= 0.0:
        return False, g_full_c, se_full_c
    if not has_parent:
        val_ok = (val_g_c > SPLIT_VAL_STANDALONE_Z_MIN * val_se_c) if val_se_c > 0.0 else (val_g_c > 1e-6)
        full_ok = (g_full_c > EMPTY_LEADER_Z_MIN * se_full_c) if se_full_c > 0.0 else (g_full_c > 1e-6)
        return bool(val_ok and full_ok), g_full_c, se_full_c

    if not all(math.isfinite(v) for v in (opt_g_p, opt_se_p, val_g_p, val_se_p)):
        return False, g_full_c, se_full_c
    g_full_p = w_o * opt_g_p + w_v * val_g_p
    se_full_p = math.sqrt((w_o * max(0.0, opt_se_p)) ** 2 + (w_v * max(0.0, val_se_p)) ** 2)
    # 1. Untouched screen_val MUST strictly confirm gain over parent (eliminates screen_opt overfitting!).
    val_margin = max(SPLIT_VAL_COMPOSED_SE_MULT * max(val_se_c, val_se_p), 1e-7)
    if val_g_c <= val_g_p + val_margin:
        return False, g_full_c, se_full_c
    if val_se_c > 0.0 and val_g_c <= SPLIT_VAL_COMPOSED_Z_MIN * val_se_c:
        return False, g_full_c, se_full_c
    # 2. Exact pooled full-screen gain must beat parent cleanly with strong SNR.
    full_margin = max(COMPOSED_REL_GAIN_MIN * abs(g_full_p), SPLIT_FULL_COMPOSED_SE_MULT * max(se_full_c, se_full_p), 1e-7)
    if g_full_c <= g_full_p + full_margin:
        return False, g_full_c, se_full_c
    if se_full_c > 0.0 and g_full_c <= COMPOSED_Z_MIN * se_full_c:
        return False, g_full_c, se_full_c
    return True, g_full_c, se_full_c


def _eval_paired_split(ep, edits: dict, ids: np.ndarray, reserve: int) -> tuple[float, float] | None:
    if not edits or edits_size(edits) > ep.limit:
        return None
    if ep.cap - reserve - ep.passes < 1 or _time_remaining(ep) < TIME_RESERVE_CALL_SEC:
        return None
    ep.install(edits)
    summary, _ = ep.call(dict(type="evaluate", model="both"), ids, reserve=reserve)
    p = summary["paired"]
    raw_g = p.get("difference_edited_minus_original")
    raw_se = p.get("standard_error")
    if raw_g is None or not math.isfinite(float(raw_g)):
        return None
    gv = float(raw_g)
    sv = float(raw_se) if (raw_se is not None and math.isfinite(float(raw_se))) else 0.0
    return gv, sv


def _low_dof_eb_nws_search(
    ep,
    adapter: NWSElasticAdapter,
    *,
    seed: int,
    confirm_reserve: int,
    f_init: float,
    se_init: float,
    eval_ids: np.ndarray | None = None,
    max_evals: int = MAX_STAGE2_SCREEN_EVALS,
    skip_parent_core: bool = False,
    shared_se_cache: dict[str, tuple[float, float]] | None = None,
) -> dict:
    """Low-DOF Empirical-Bayes-shrunk 1D parabolic + discrete landmark search on `eval_ids`."""
    d = adapter.dim
    target_ids = ep.screen if eval_ids is None else eval_ids
    x_inc = np.zeros(d, dtype=np.float64)
    f_inc = float(f_init)
    se_inc = float(se_init)
    best_edits = adapter.to_edits(x_inc) or {}
    edit_cache: dict[str, tuple[float, float]] = dict(shared_se_cache or {})
    if best_edits:
        edit_cache[edits_digest(best_edits)] = (f_inc, se_inc)

    g_est = np.zeros(d, dtype=np.float64)
    h_est = np.zeros(d, dtype=np.float64)
    sens = np.zeros(d, dtype=np.float64)
    v_ema = np.zeros(d, dtype=np.float64)
    v_steps = np.zeros(d, dtype=np.int32)
    radii = np.full(d, INIT_RADIUS, dtype=np.float64)
    pinned = np.zeros(d, dtype=bool)

    stats = {
        "eval_calls": 0,
        "cache_hits": 0,
        "parent_probes": 0,
        "axis_probes": 0,
        "landmark_probes": 0,
        "eb_shrunk_steps": 0,
        "joint_steps": 0,
        "ties": 0,
    }

    def remaining_calls() -> int:
        return max(
            0,
            min(
                ep.cap - confirm_reserve - ep.passes,
                int(max_evals) - stats["eval_calls"],
            ),
        )

    def update_v(idx: int, grad_val: float) -> None:
        v_steps[idx] += 1
        v_ema[idx] = MEAZO_BETA * v_ema[idx] + (1.0 - MEAZO_BETA) * (grad_val * grad_val)

    def v_hat(idx: int) -> float:
        if v_steps[idx] <= 0:
            return 1.0
        return float(v_ema[idx] / max(1.0 - MEAZO_BETA ** int(v_steps[idx]), 1e-6))

    def eval_point(x_vec: np.ndarray, tag: str) -> tuple[float, float, bool] | None:
        nonlocal x_inc, f_inc, se_inc, best_edits
        xc = adapter.clip(x_vec)
        edits = adapter.to_edits(xc)
        if edits is None or edits_size(edits) > ep.limit:
            return None
        key = edits_digest(edits)
        if key in edit_cache:
            stats["cache_hits"] += 1
            gv, sv = edit_cache[key]
            return gv, sv, False
        if remaining_calls() < 1 or _time_remaining(ep) < TIME_RESERVE_CALL_SEC:
            return None
        ep.install(edits)
        summary, _ = ep.call(dict(type="evaluate", model="both"), target_ids, reserve=confirm_reserve)
        p = summary["paired"]
        raw_g = p.get("difference_edited_minus_original")
        raw_se = p.get("standard_error")
        if raw_g is None or not math.isfinite(float(raw_g)):
            return None
        gv = float(raw_g)
        sv = float(raw_se) if (raw_se is not None and math.isfinite(float(raw_se))) else 0.0
        stats["eval_calls"] += 1
        edit_cache[key] = (gv, sv)
        if shared_se_cache is not None and eval_ids is None:
            shared_se_cache[key] = (gv, sv)
        _safe_log(ep, "splitsymps_stage2_opt", tag=tag, gain=gv, se=sv, edited=edits_size(edits))
        improved = gv > f_inc + 1e-12
        if improved:
            x_inc = xc.copy()
            f_inc = gv
            se_inc = sv
            best_edits = edits
        return gv, sv, improved

    # ------------------------------------------------------------------
    # Phase 2a: Parent Core Exact 1D Parabolic (EB-shrunk) + NWS Tail Drop
    # ------------------------------------------------------------------
    if adapter.core_idx is not None and not skip_parent_core and remaining_calls() >= 2:
        ci = adapter.core_idx
        f0_p = f_inc
        se0_p = se_inc
        c_pos = x_inc.copy()
        c_pos[ci] = 0.45
        r_pos = eval_point(c_pos, "parent_core_pos")
        stats["parent_probes"] += 1
        c_neg = x_inc.copy()
        c_neg[ci] = -0.35
        r_neg = eval_point(c_neg, "parent_core_neg") if remaining_calls() >= 1 else None
        if r_neg is not None:
            stats["parent_probes"] += 1

        if r_pos is not None and r_neg is not None:
            x_star, slp, crv = fit_1d_parabola_opt(
                -0.35, r_neg[0], 0.0, f0_p, 0.45, r_pos[0], adapter.lo[ci], adapter.hi[ci]
            )
            g_est[ci] = slp
            h_est[ci] = crv
            sens[ci] = max(abs(r_pos[0] - f0_p), abs(r_neg[0] - f0_p))
            update_v(ci, slp)
            if remaining_calls() >= 1:
                raw_target = None
                best_delta = max(r_pos[0] - f0_p, r_neg[0] - f0_p)
                ref_se = max(se0_p, r_pos[1], r_neg[1])
                if x_star is not None and abs(x_star - x_inc[ci]) >= 0.12 and best_delta > 1e-12:
                    raw_target = x_star
                elif r_pos[0] > max(f0_p, r_neg[0]) + 1e-12 and crv >= -1e-9:
                    raw_target = 1.05
                elif r_neg[0] > max(f0_p, r_pos[0]) + 1e-12 and crv >= -1e-9:
                    raw_target = -0.70
                if raw_target is not None:
                    shrunk = eb_shrink_step(float(x_inc[ci]), float(raw_target), best_delta, ref_se)
                    if shrunk is not None and abs(shrunk - x_inc[ci]) >= 0.10:
                        c_opt = x_inc.copy()
                        c_opt[ci] = float(np.clip(shrunk, adapter.lo[ci], adapter.hi[ci]))
                        eval_point(c_opt, "parent_core_eb_opt")
                        stats["parent_probes"] += 1
                        stats["eb_shrunk_steps"] += 1

        # NWS non-influential tail suppression (drop bottom 25% estimation noise).
        if adapter.tail_idx is not None and remaining_calls() >= 1:
            ti = adapter.tail_idx
            base_f_t = f_inc
            c_nws = x_inc.copy()
            c_nws[ti] = -1.0
            r_nws = eval_point(c_nws, "parent_nws_tail_drop")
            stats["parent_probes"] += 1
            if r_nws is not None:
                slp_t = (base_f_t - r_nws[0]) / 1.0
                g_est[ti] = slp_t
                sens[ti] = abs(r_nws[0] - base_f_t)
                update_v(ti, slp_t)
                if r_nws[0] > base_f_t + 1e-12:
                    pinned[ti] = True

    # Optional 1-call analytical counter-scale warm-start on strong onset blocks.
    h0 = adapter.initial_hint()
    if adapter.n_internal > 0 and float(np.linalg.norm(h0[: adapter.n_internal])) > 1e-6 and remaining_calls() >= 3:
        cand_h = x_inc.copy()
        cand_h[: adapter.n_internal] = h0[: adapter.n_internal]
        eval_point(cand_h, "hint_warmstart")

    # ------------------------------------------------------------------
    # Phase 2b: Localized 1D Axis Scaling (EB-shrunk) + Discrete Landmarks
    # ------------------------------------------------------------------
    for j in range(adapter.n_internal):
        if remaining_calls() < 1 or _time_remaining(ep) < TIME_RESERVE_CALL_SEC:
            break
        base_x = x_inc.copy()
        base_f = f_inc
        base_se = se_inc
        rad = float(radii[j])
        f_neg = f_pos = x_neg = x_pos = None
        se_neg = se_pos = base_se

        for sgn in (-1.0, 1.0):
            if remaining_calls() < 1:
                break
            cand = base_x.copy()
            cand[j] = float(np.clip(base_x[j] + sgn * rad, adapter.lo[j], adapter.hi[j]))
            if abs(cand[j] - base_x[j]) < 1e-6:
                continue
            res = eval_point(cand, f"axis_{j}_{'pos' if sgn > 0 else 'neg'}")
            stats["axis_probes"] += 1
            if res is None:
                continue
            if sgn < 0:
                f_neg, se_neg, x_neg = res[0], res[1], cand[j]
            else:
                f_pos, se_pos, x_pos = res[0], res[1], cand[j]

        if f_neg is not None and f_pos is not None and abs(f_neg - base_f) < 1e-12 and abs(f_pos - base_f) < 1e-12:
            stats["ties"] += 1
            radii[j] = min(MAX_RADIUS, rad * TIE_EXPAND)
            if remaining_calls() >= 2:
                cand_ex = base_x.copy()
                cand_ex[j] = -1.0
                res_ex = eval_point(cand_ex, f"axis_{j}_tie_excise")
                stats["landmark_probes"] += 1
                if res_ex is not None and res_ex[0] > base_f + 1e-12:
                    f_neg, se_neg, x_neg = res_ex[0], res_ex[1], -1.0
                elif j == 0 and res_ex is not None and abs(res_ex[0] - base_f) < 1e-12 and remaining_calls() >= 1:
                    cand_sf = base_x.copy()
                    cand_sf[j] = -2.0
                    res_sf = eval_point(cand_sf, f"axis_{j}_tie_signflip")
                    stats["landmark_probes"] += 1
                    if res_sf is not None and res_sf[0] > base_f + 1e-12:
                        f_neg, se_neg, x_neg = res_sf[0], res_sf[1], -2.0
                        pinned[j] = True

        if f_pos is not None and f_neg is not None and x_neg < base_x[j] < x_pos:
            x_opt_j, slp, crv = fit_1d_parabola_opt(
                x_neg, f_neg, base_x[j], base_f, x_pos, f_pos, adapter.lo[j], adapter.hi[j]
            )
            g_est[j] = slp
            h_est[j] = crv
            sens[j] = max(abs(f_pos - base_f), abs(f_neg - base_f))
            update_v(j, slp)
            best_d_j = max(f_pos - base_f, f_neg - base_f)
            if x_opt_j is not None and best_d_j > 1e-12 and remaining_calls() >= 1:
                shrunk_j = eb_shrink_step(float(x_inc[j]), float(x_opt_j), best_d_j, max(base_se, se_neg, se_pos))
                if shrunk_j is not None and abs(shrunk_j - x_inc[j]) >= 0.15:
                    c_eb = x_inc.copy()
                    c_eb[j] = float(np.clip(shrunk_j, adapter.lo[j], adapter.hi[j]))
                    eval_point(c_eb, f"axis_{j}_eb_opt")
                    stats["eb_shrunk_steps"] += 1
        elif f_neg is not None and abs(x_neg - base_x[j]) > 1e-8:
            slp = (f_neg - base_f) / (x_neg - base_x[j])
            g_est[j] = slp
            sens[j] = abs(f_neg - base_f)
            update_v(j, slp)
        elif f_pos is not None and abs(x_pos - base_x[j]) > 1e-8:
            slp = (f_pos - base_f) / (x_pos - base_x[j])
            g_est[j] = slp
            sens[j] = abs(f_pos - base_f)
            update_v(j, slp)

        # Targeted discrete fault-landmark checks (excise=-1, signflip=-2, boost4=+3).
        # Includes non-monotone discrete check on top-2 localized anomalies when shrinking beats growing.
        if remaining_calls() >= 1:
            prefer_shrink = (
                f_neg is not None
                and (
                    f_neg > base_f + 1e-12
                    or (j <= 1 and f_pos is not None and f_neg >= f_pos - 1e-12)
                )
            )
            if prefer_shrink:
                cand_ex = x_inc.copy()
                cand_ex[j] = -1.0
                res_ex = eval_point(cand_ex, f"landmark_{j}_excise")
                stats["landmark_probes"] += 1
                if res_ex is not None and res_ex[2]:
                    pinned[j] = True
                if remaining_calls() >= 1 and (
                    (res_ex is not None and res_ex[0] >= f_neg - 1e-12)
                    or (f_pos is not None and f_neg > f_pos + 1e-6)
                    or (j == 0 and res_ex is not None and abs(res_ex[0] - base_f) < 1e-12)
                ):
                    cand_sf = x_inc.copy()
                    cand_sf[j] = -2.0
                    res_sf = eval_point(cand_sf, f"landmark_{j}_signflip")
                    stats["landmark_probes"] += 1
                    if res_sf is not None and res_sf[2]:
                        pinned[j] = True
            elif f_pos is not None and f_pos > base_f + 1e-12:
                cand_b4 = x_inc.copy()
                cand_b4[j] = 3.0
                res_b4 = eval_point(cand_b4, f"landmark_{j}_boost4")
                stats["landmark_probes"] += 1
                if res_b4 is not None and res_b4[2]:
                    pinned[j] = True

    # ------------------------------------------------------------------
    # Phase 2c: At Most ONE Coupled Joint Step on Top <= 2 Significant Axes
    # (High-DOF Phase 4b 4-pair Hessian & Phase 4c 6D Grouped-MEAZO REMOVED!)
    # ------------------------------------------------------------------
    se_ref = max(se_inc, float(se_init), 1e-8)
    sig_axes = sorted(
        [j for j in range(d) if (not pinned[j]) and sens[j] > max(0.5 * se_ref, 1e-6) and abs(g_est[j]) > 1e-12],
        key=lambda j: -sens[j],
    )[:2]
    if len(sig_axes) >= 2 and remaining_calls() >= 1 and _time_remaining(ep) >= TIME_RESERVE_CALL_SEC:
        delta_joint = np.zeros(d, dtype=np.float64)
        for j in sig_axes:
            denom = max(-h_est[j], math.sqrt(v_hat(j)) + MEAZO_EPS)
            raw_step = float(np.clip(MEAZO_STEP_ETA * g_est[j] / denom, -0.75, 0.75))
            shrunk = eb_shrink_step(0.0, raw_step, float(sens[j]), se_ref)
            if shrunk is not None:
                delta_joint[j] = shrunk
        if float(np.linalg.norm(delta_joint)) > 0.05:
            cand_j = adapter.clip(x_inc + delta_joint)
            eval_point(cand_j, "coupled_eb_joint")
            stats["joint_steps"] += 1

    return {
        "x": x_inc,
        "gain": f_inc,
        "se": se_inc,
        "edits": best_edits,
        "stats": stats,
    }


def symps_low_dof_refine(
    ep,
    seed: int,
    confirm_reserve: int = 1,
    *,
    skip_parent_core: bool = False,
    shared_se_cache: dict[str, tuple[float, float]] | None = None,
) -> bool:
    """Residual Stage 2: Post-Selection-Stabilized Low-DOF NWS Parabolic + Landmark ZO."""
    from solve import BudgetStop, spread

    remaining = ep.cap - confirm_reserve - ep.passes
    if (
        remaining < MIN_LEAN_RESIDUAL_BUDGET
        or _time_remaining(ep) < TIME_RESERVE_STAGE_SEC
        or len(ep.fit) < 2
        or len(ep.screen) < 2
        or len(ep.check) < 2
    ):
        return False

    has_parent = bool(ep.leader)
    parent_gain = float(ep.best[0]) if has_parent else 0.0
    parent_se = float(getattr(ep, "best_se", 0.0)) if has_parent else 0.0
    parent_z = (
        parent_gain / parent_se
        if parent_se > 1e-12
        else (float("inf") if parent_gain > 0.0 else 0.0)
    )
    has_strong_parent = has_parent and parent_z >= STRONG_PARENT_Z_MIN

    targets = discover_module_targets(ep.info)
    scored: list[ScoredModule] = []
    used_diag = False

    # Tier 2 (remaining >= 5): 2-call repair-aware residual-state channel_stats localization.
    if remaining >= MIN_FULL_RESIDUAL_BUDGET and targets and len(ep.fit) >= 2:
        dev_fields = ep.info.get("dev_fields", {})
        if "lengths" in dev_fields or ep.objective in ("asr", "audio_reconstruction"):
            n_diag = 2
        elif ep.objective in ("segmentation", "depth", "reconstruction", "denoising"):
            n_diag = min(len(ep.fit), 16)
        else:
            n_diag = min(len(ep.fit), 32)

        pack_a = pack_b = None
        if n_diag >= 2:
            fit_sub = np.asarray(spread(ep.fit, n_diag), dtype=int)
            half_a, half_b = fit_sub[::2], fit_sub[1::2]
            if len(half_a) > 0 and len(half_b) > 0:
                if has_strong_parent:
                    ep.install(ep.leader)
                    read_model = "edited"
                else:
                    ep.install({})
                    read_model = "original"
                mod_names = [t.module_name for t in targets]
                try:
                    pack_a = ep.call(
                        dict(
                            type="read",
                            model=read_model,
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
                            model=read_model,
                            modules=mod_names,
                            module_inputs=True,
                            outputs=False,
                            reduce="channel_stats",
                        ),
                        half_b,
                        reserve=confirm_reserve,
                    )[1]
                    used_diag = True
                except BudgetStop:
                    raise
                except Exception:
                    pack_a = pack_b = None
        scored = score_residual_localization(targets, pack_a, pack_b, ep.orig)
    elif targets:
        # Tier 1 (2 <= remaining <= 4): 0-call static scan (only active on strong parent or strong static outlier).
        scored = score_residual_localization(targets, None, None, ep.orig)

    eval_budget = ep.cap - confirm_reserve - ep.passes
    if eval_budget < 2:
        return False

    if has_strong_parent:
        base_ctx = ep.leader
        excluded = set(ep.leader.keys())
        parent_used = edits_size(ep.leader)
        free_cap = max(0, ep.limit - parent_used)
        trimmable_2d = sum(len(v[0]) for k, v in ep.leader.items() if ep.orig(k).ndim >= 2)
        max_trim = min(
            max(0, int(NWS_MAX_CAP_FRAC * ep.limit) - free_cap),
            int(NWS_MAX_PARENT_TRIM_FRAC * trimmable_2d),
        )
        internal_budget = free_cap + max_trim

        if remaining < MIN_FULL_RESIDUAL_BUDGET:
            # Ultra-lean mode (2-4 calls): pure 0-extra-param NWS parent core/tail polish.
            blocks = []
        else:
            max_blocks = 2 if eval_budget <= 8 else 3
            blocks = allocate_elastic_blocks(
                scored,
                internal_budget,
                excluded,
                max_blocks=max_blocks,
                reserve_norm_slot=True,
            )
        f_init, se_init = parent_gain, parent_se
        is_composed = True
    else:
        # Standalone mode (empty or weak parent leader).
        if not used_diag and (not scored or scored[0].mod_score < LEAN_STATIC_SCORE_MIN):
            return False
        base_ctx = {}
        excluded = set()
        max_blocks = 2 if eval_budget <= 4 else 3
        blocks = allocate_elastic_blocks(
            scored,
            ep.limit,
            excluded,
            max_blocks=max_blocks,
            reserve_norm_slot=False,
        )
        if not blocks:
            return False
        f_init, se_init = 0.0, 0.0
        is_composed = False

    orig_tensors = {name: ep.orig(name) for name in ({b.tensor_name for b in blocks} | set(base_ctx.keys()))}
    adapter = NWSElasticAdapter(blocks, orig_tensors, limit=ep.limit, base_ctx=base_ctx)
    if adapter.dim == 0:
        return False

    # Split-Screen Out-of-Sample Validation (Bates, Hastie & Tibshirani JASA 2024 Sec. 3.4):
    # Search ONLY on strided 67% `screen_opt`, validate finalist strictly on untouched 33% `screen_val`!
    use_split_screen = (len(ep.screen) >= 12) and (eval_budget >= (6 if has_parent else 5))
    if use_split_screen:
        idx_s = np.arange(len(ep.screen))
        screen_val = ep.screen[idx_s % 3 == 2]
        screen_opt = ep.screen[idx_s % 3 != 2]
        val_reserve = 2 if has_parent else 1
        search_reserve = confirm_reserve + val_reserve
        parent_opt_g, parent_opt_se = 0.0, 0.0
        if has_parent:
            p_opt = _eval_paired_split(ep, ep.leader, screen_opt, reserve=search_reserve)
            if p_opt is None:
                use_split_screen = False
            else:
                parent_opt_g, parent_opt_se = p_opt
        if use_split_screen:
            f_search_init = parent_opt_g if is_composed else 0.0
            se_search_init = parent_opt_se if is_composed else 0.0
            _safe_log(
                ep,
                "splitsymps_stage2_start",
                mode="composed" if is_composed else "standalone",
                split_screen=True,
                n_opt=int(len(screen_opt)),
                n_val=int(len(screen_val)),
                used_diag=used_diag,
                skip_parent_core=skip_parent_core,
                dim=adapter.dim,
                has_tail=adapter.tail_idx is not None,
                blocks=[b.label for b in blocks],
                top_mod_score=scored[0].mod_score if scored else 0.0,
                remaining_budget=ep.cap - search_reserve - ep.passes,
            )
            result = _low_dof_eb_nws_search(
                ep,
                adapter,
                seed=seed,
                confirm_reserve=search_reserve,
                f_init=f_search_init,
                se_init=se_search_init,
                eval_ids=screen_opt,
                max_evals=MAX_STAGE2_OPT_EVALS,
                skip_parent_core=skip_parent_core,
                shared_se_cache=None,
            )
            cand_edits = result["edits"]
            cand_gain_opt = float(result["gain"])
            cand_se_opt = float(result["se"])
            n_queries = max(1, int(result["stats"]["eval_calls"]))
            changed_from_parent = (not has_parent) or (edits_digest(cand_edits) != edits_digest(ep.leader))
            opt_ok = bool(
                cand_edits
                and changed_from_parent
                and edits_size(cand_edits) <= ep.limit
                and screening_guard_accepts(
                    cand_gain_opt,
                    cand_se_opt,
                    parent_opt_g,
                    parent_opt_se,
                    has_parent=has_parent,
                    is_composed=is_composed,
                    n_queries=n_queries,
                )
            )
            accepted_screen = False
            final_gain, final_se = cand_gain_opt, cand_se_opt
            val_g_c = val_se_c = val_g_p = val_se_p = 0.0
            val_checked = False
            if opt_ok:
                vc = _eval_paired_split(ep, cand_edits, screen_val, reserve=confirm_reserve)
                vp = (
                    _eval_paired_split(ep, ep.leader, screen_val, reserve=confirm_reserve)
                    if (has_parent and vc is not None)
                    else (0.0, 0.0)
                )
                if vc is not None and vp is not None:
                    val_checked = True
                    val_g_c, val_se_c = vc
                    val_g_p, val_se_p = vp
                    accepted_screen, final_gain, final_se = split_screen_val_accepts(
                        cand_gain_opt,
                        cand_se_opt,
                        val_g_c,
                        val_se_c,
                        parent_opt_g,
                        parent_opt_se,
                        val_g_p,
                        val_se_p,
                        n_opt=len(screen_opt),
                        n_val=len(screen_val),
                        has_parent=has_parent,
                    )
            _safe_log(
                ep,
                "splitsymps_stage2_finish",
                mode="composed" if is_composed else "standalone",
                split_screen=True,
                opt_ok=opt_ok,
                val_checked=val_checked,
                accepted_screen=accepted_screen,
                opt_gain=cand_gain_opt,
                val_gain=val_g_c,
                val_parent_gain=val_g_p,
                pooled_gain=final_gain,
                pooled_se=final_se,
                n_queries=n_queries,
                edited=edits_size(cand_edits),
                **result["stats"],
            )
            if accepted_screen:
                ep.best = (final_gain, -final_se, -edits_size(cand_edits))
                ep.best_se = final_se
                ep.name = "splitsymps_zo " + ("composed" if is_composed else "standalone")
                ep.leader = cand_edits
                return True
            return False

    # Ultra-lean fallback (< 5-6 passes left): strictly tighter post-selection guard, no multi-axis chase.
    _safe_log(
        ep,
        "splitsymps_stage2_start",
        mode="composed" if is_composed else "standalone",
        split_screen=False,
        used_diag=used_diag,
        skip_parent_core=skip_parent_core,
        dim=adapter.dim,
        has_tail=adapter.tail_idx is not None,
        blocks=[b.label for b in blocks],
        top_mod_score=scored[0].mod_score if scored else 0.0,
        remaining_budget=eval_budget,
    )
    result = _low_dof_eb_nws_search(
        ep,
        adapter,
        seed=seed,
        confirm_reserve=confirm_reserve,
        f_init=f_init,
        se_init=se_init,
        eval_ids=None,
        max_evals=min(4, MAX_STAGE2_OPT_EVALS),
        skip_parent_core=skip_parent_core,
        shared_se_cache=shared_se_cache,
    )
    cand_edits = result["edits"]
    cand_gain = float(result["gain"])
    cand_se = float(result["se"])
    n_queries = max(6, int(result["stats"]["eval_calls"]))
    changed_from_parent = (not has_parent) or (edits_digest(cand_edits) != edits_digest(ep.leader))
    accepted_screen = bool(
        cand_edits
        and changed_from_parent
        and edits_size(cand_edits) <= ep.limit
        and screening_guard_accepts(
            cand_gain,
            cand_se,
            parent_gain,
            parent_se,
            has_parent=has_parent,
            is_composed=is_composed,
            n_queries=n_queries,
        )
    )
    _safe_log(
        ep,
        "splitsymps_stage2_finish",
        mode="composed" if is_composed else "standalone",
        split_screen=False,
        accepted_screen=accepted_screen,
        cand_gain=cand_gain,
        cand_se=cand_se,
        parent_gain=parent_gain,
        parent_se=parent_se,
        n_queries=n_queries,
        edited=edits_size(cand_edits),
        **result["stats"],
    )
    if accepted_screen:
        ep.best = (cand_gain, -cand_se, -edits_size(cand_edits))
        ep.best_se = cand_se
        ep.name = "splitsymps_zo " + ("composed" if is_composed else "standalone")
        ep.leader = cand_edits
        return True
    return False


# ---------------------------------------------------------------------------
# Complete Round 00082 Entry Pipeline (Parent FIRST + Stage 1 Sym + Stage 2 SplitSymPS-ZO)
# ---------------------------------------------------------------------------


def run_round_00082(api, seed: int = 1, max_passes: int = MAX_PASSES_HARD) -> dict:
    """Run verbatim parent FIRST, then eta=0 Stage 1 Symmetries, then Split-Screen SymPS-ZO."""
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
    import moment_repair
    from proposals import embedding_anchor, peer_norms
    from round_00082_stage1_sym import (
        _bn_layers_from_packs,
        _discover_structural_pairs,
        run_weight_symmetry_stage_residual,
    )
    from solve import BudgetStop, spread
    from speech import ctc
    from structural import residual_bypass_candidates, structural_candidates

    eval_cache: dict[str, tuple] = {}
    se_cache: dict[str, tuple[float, float]] = {}

    class TrackedEpisode(Episode):
        """Parent Episode subclass recording exact paired SE & screen cache."""

        def __init__(self, api_obj, ep_seed, ep_max_passes):
            super().__init__(api_obj, ep_seed, ep_max_passes)
            self.best_se = 0.0

        def assess(self, label, edits):
            if not edits or size(edits) > self.limit:
                return None
            dig = edits_digest(edits)
            if dig in eval_cache:
                return eval_cache[dig]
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
            eval_cache[dig] = value
            se_cache[dig] = (gain, se_val)
            _safe_log(self, "screen", proposal=label, gain=gain, se=se_val, edited=size(edits))
            if gain > 0 and value > self.best:
                self.best, self.name, self.leader = value, label, edits
                self.best_se = se_val
            return value

    ep = TrackedEpisode(api, seed, min(MAX_PASSES_HARD, int(max_passes)))
    ep.margin_search = True
    _safe_log(
        ep,
        "round_00082_config",
        method="splitsymps_zo",
        track="structure_informed_zo",
        primary_sources=[
            "https://arxiv.org/abs/2104.00673",
            "https://arxiv.org/abs/2011.09462",
            "https://arxiv.org/abs/2012.04728",
        ],
        max_stage2_opt_evals=MAX_STAGE2_OPT_EVALS,
        cap=ep.cap,
        edit_limit=ep.limit,
    )

    layout = None
    if ep.objective == "classification":
        try:
            layout = head_layout(ep.info)
        except ValueError:
            pass
    s1_cov: dict[str, object] = {}
    s2_accepted = False
    try:
        if min(len(ep.fit), len(ep.screen), len(ep.check)) < 2:
            raise BudgetStop
        pairs_info = _discover_structural_pairs(ep)
        bn_orig_packs: list[dict[str, np.ndarray]] = []
        bn_fit_ids: np.ndarray | None = None

        priors = bn_moments(ep) + symmetries(ep) + structural_priors(ep)
        if pairs_info["bn_pairs"]:
            bn_halves = np.array_split(spread(ep.fit, 24), 2)
            bn_fit_ids = np.concatenate(bn_halves)
            bn_mods = sorted({n for pair in pairs_info["bn_pairs"] for n in pair})
            bn_orig_packs = [ep.read(ids, bn_mods, True, True, False) for ids in bn_halves]
            bn_layers_raw = _bn_layers_from_packs(ep, pairs_info["bn_pairs"], bn_orig_packs)
            bn_layers_severe = [row for row in bn_layers_raw if row[1] > 0.015]
            scored_bn = []
            for row in bn_layers_severe:
                scored_bn.extend(moment_repair.output_permutations(ep, *row[2:]))
            if bn_layers_severe:
                prev_bn = 0.03
                ranked_bn = []
                for row in bn_layers_severe:
                    ranked_bn.append((row[1] + max(0.0, row[1] - prev_bn), row))
                    prev_bn = 0.5 * prev_bn + 0.5 * row[1]
                top_bn = [r[0] for _, r in sorted(ranked_bn, key=lambda x: -x[0])[:4]]
                orders_bn = list(dict.fromkeys([bn_layers_severe[0][0], *top_bn]))
                by_id = {r[0]: r for r in bn_layers_severe}
                for idx in orders_bn[:4]:
                    _, _, name_bn, mean_a, sd_a, mu_a, ref_a = by_id[idx]
                    scored_bn.extend(
                        moment_repair.input_repairs(ep, name_bn, mean_a, sd_a, mu_a, ref_a, bn_halves)
                    )
            scored_bn.sort(key=lambda row: -row[0])
            additional = []
            seen_lbl = set()
            for _, lbl, edits in scored_bn:
                if lbl in seen_lbl:
                    continue
                seen_lbl.add(lbl)
                additional.append((lbl, edits))
            joined = {}
            used = []
            for lbl, edits in additional:
                if not joined.keys().isdisjoint(edits) or size(joined) + size(edits) > ep.limit:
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

        ep.install({})
        confirm_reserve = (
            max(1, (len(ep.check) + 383) // 384)
            if getattr(ep, "shot_quality", 0) > max(ep.best[0], 0)
            else 1
        )

        # --- Stage 1 (eta = 0): Zero-Pass Conservation-Law Discrete Symmetries & BN Cascade ---
        parent_best = ep.best
        parent_leader = dict(ep.leader)
        s1_cov = run_weight_symmetry_stage_residual(
            ep,
            pairs_info=pairs_info,
            bn_orig_packs=bn_orig_packs,
            bn_fit_ids=bn_fit_ids,
            parent_best=parent_best,
            parent_leader=parent_leader,
            eval_cache=eval_cache,
            conf_reserve=confirm_reserve,
        )

        # --- Stage 2 (eta > 0): Post-Selection-Stabilized Low-DOF NWS Parabolic ZO ---
        s2_accepted = symps_low_dof_refine(
            ep,
            seed=seed,
            confirm_reserve=confirm_reserve,
            skip_parent_core=_is_discrete_sym_leader(ep.name),
            shared_se_cache=se_cache,
        )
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
    _safe_log(
        ep,
        "coverage_summary",
        objective=ep.objective,
        stage1=s1_cov,
        stage2_accepted=s2_accepted,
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
