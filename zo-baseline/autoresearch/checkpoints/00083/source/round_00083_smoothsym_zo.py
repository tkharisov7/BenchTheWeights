"""Round 00083 (`SmoothSym-ZO`): Closed-Form Diagonal Per-Channel, Bias, Norm & Sparse-Spike
Repair on Top of `SymPS-ZO` (Zero-Pass Conservation-Law Symmetries + Low-DOF NWS Parabolic ZO).

Single fixed rule across all 7 domains (0 raw reads, 0 task-ID rules, <= 49 forwards):
  1. Executes the ENTIRE unmodified parent `moment-zo` pipeline FIRST via `TrackedEpisode`
     (recording exact paired `best_se` and reusing BN fit packs at 0 extra passes).
  2. Residual Stage 1 (eta = 0 pre-committed Conservation-Law Discrete Symmetries, GQA/in_proj_weight,
     BN Cascade, plus strictly peer-gated Sparse Elementwise Weight-Spike & 1D Norm/Bias Sanitizers).
  3. Residual Stage 2A (0 extra reads, 0 continuous DOF — SmoothQuant ICML 2023 / arXiv:2211.10438
     Eq. 3-4 Diagonal Per-Channel Equalization & Excision, Input-Column Equalization & Excision,
     Replicated `.bias` DC-Shift Cancellation, and Extended Residual Branch-Gate Fallback):
     Reuses Stage 2's disjoint-fit `channel_stats` `(pack_a, pack_b)` with strict peer-outlier &
     onset gating and Zrnic & Jordan Thm. 2 query-adjusted screening guard.
  4. Residual Stage 2B (eta > 0 Post-Selection-Stabilized Low-DOF NWS Parabolic + Landmark ZO):
     Restores Round 00081's full-`ep.screen` Zrnic-Jordan guard & Empirical-Bayes step shrinkage
     with variable-length audio safeguard and non-monotone j=0 sign-flip landmark check.
  5. Single unmodified parent locked paired confirmation (`gain > 2 * SE` on reserved `ep.check`).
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

# Scalar paired-SE + Zrnic & Jordan (2023 Thm. 2) post-selection confidence inflation guards.
MAX_STAGE2_SCREEN_EVALS = 12
MAX_STAGE2A_SCREEN_EVALS = 3
SMOOTHQUANT_RATIO_MIN = 1.0 / 32.0
SMOOTHQUANT_RATIO_MAX = 32.0
SMOOTHQUANT_OUT_LOG_DEV_MIN = 1.35
SMOOTHQUANT_OUT_EXPLODE_MIN = 1.75
SMOOTHQUANT_MAX_CH_FRAC = 0.40
BIAS_DC_Z_MIN = 4.0
EXTENDED_BRANCH_NORM_LEAVES = frozenset(
    {
        "layernorm_before",
        "layernorm_after",
        "attention_norm",
        "ffn_norm",
        "layer_norm1",
        "layer_norm2",
        "encoder_attn_layer_norm",
        "ln1",
        "ln2",
        "gn1",
        "gn2",
        "norm_1",
        "norm_2",
    }
)
AUDIO_VARLEN_DEV_FIELDS = frozenset(
    {"audio", "lengths", "input_values", "input_features", "waveform"}
)
EMPTY_LEADER_Z_MIN = 2.25
COMPOSED_Z_MIN = 2.00
COMPOSED_REL_GAIN_MIN = 0.020
COMPOSED_SE_GAIN_MULT = 0.45
COMPOSED_SNR_RATIO_MIN = 0.92
STANDALONE_Z_MIN = 2.10
STANDALONE_REL_GAIN_MIN = 0.04
STANDALONE_SE_GAIN_MULT = 0.55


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


@dataclass(frozen=True)
class ClosedFormCandidate:
    label: str
    family: str
    module_name: str
    edits: dict[str, tuple[np.ndarray, np.ndarray]]
    priority: float


def _is_discrete_sym_leader(name: str) -> bool:
    return (name or "").startswith(
        (
            "staged_sym_",
            "staged_bn_",
            "qk_",
            "fqkv_",
            "gu_",
            "vo_",
            "fc_bal_",
            "conv_bal_",
            "peer_",
            "conv_dihedral_",
            "loo_",
            "sparse_spike_",
            "static_norm_",
            "static_peer_",
            "static_bias_",
            "with_parent_sparse_",
            "with_parent_static_",
            "smoothsym_s2a ",
        )
    )


def _channel_scale_edits(
    ep,
    target: ModuleTarget,
    channels: np.ndarray,
    ratios: np.ndarray,
    *,
    excluded_tensors: set[str],
    limit: int,
    include_bias: bool = True,
) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    """Build exact per-channel diagonal scaling/excision edits along target.out_axis (and paired .bias)."""
    if target.tensor_name in excluded_tensors or channels.size == 0 or limit < 1:
        return None
    w = np.asarray(ep.orig(target.tensor_name), dtype=np.float32)
    shape = tuple(w.shape)
    c_out = shape[target.out_axis]
    elems_per_ch = max(1, int(w.size // max(c_out, 1)))
    max_ch = limit // elems_per_ch
    if max_ch < 1:
        return None
    ch = np.asarray(channels, dtype=np.int64)
    rt = np.asarray(ratios, dtype=np.float64)
    if ch.size > max_ch:
        # Prioritize channels with largest deviation from unity scaling.
        mag = np.where(rt <= 1e-9, 100.0, np.abs(np.log(np.maximum(rt, 1e-9))))
        top_sel = np.argsort(-mag, kind="stable")[:max_ch]
        ch = ch[top_sel]
        rt = rt[top_sel]
    order = np.argsort(ch)
    ch = ch[order]
    rt = rt[order]

    # Vectorized flat-index construction along target.out_axis.
    w_flat = w.ravel()
    w_new = w.copy()
    sl_prefix = (slice(None),) * target.out_axis
    for ci, ri in zip(ch.tolist(), rt.tolist()):
        idx_tup = sl_prefix + (ci,)
        if ri == 0.0:
            w_new[idx_tup] = 0.0
        else:
            w_new[idx_tup] = np.clip(
                w_new[idx_tup].astype(np.float64) * ri, -SAFE_CLIP_BOUND, SAFE_CLIP_BOUND
            ).astype(np.float32)
    w_new_flat = w_new.ravel()
    if not np.isfinite(w_new_flat).all():
        return None
    changed = np.flatnonzero(np.abs(w_new_flat - w_flat) > 1e-7).astype(np.int32)
    if changed.size < 1 or changed.size > limit:
        return None
    edits: dict[str, tuple[np.ndarray, np.ndarray]] = {
        target.tensor_name: (changed, w_new_flat[changed].astype(np.float32))
    }

    if include_bias and not target.is_weight_norm:
        bname = target.module_name + ".bias"
        if (
            bname in ep.shapes
            and bname not in excluded_tensors
            and len(ep.shapes[bname]) == 1
            and ep.shapes[bname][0] == c_out
        ):
            b_orig = np.asarray(ep.orig(bname), dtype=np.float32).ravel()
            b_new = b_orig.copy()
            for ci, ri in zip(ch.tolist(), rt.tolist()):
                if ri == 0.0:
                    b_new[ci] = 0.0
                else:
                    b_new[ci] = float(
                        np.clip(float(b_orig[ci]) * ri, -SAFE_CLIP_BOUND, SAFE_CLIP_BOUND)
                    )
            if np.isfinite(b_new).all():
                b_chg = np.flatnonzero(np.abs(b_new - b_orig) > 1e-7).astype(np.int32)
                if b_chg.size > 0 and changed.size + b_chg.size <= limit:
                    edits[bname] = (b_chg, b_new[b_chg].astype(np.float32))
    return edits if 0 < edits_size(edits) <= limit else None


def _input_column_scale_edits(
    ep,
    target: ModuleTarget,
    in_channels: np.ndarray,
    ratios: np.ndarray,
    *,
    excluded_tensors: set[str],
    limit: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    """Build exact SmoothQuant Eq. 3 input-column diagonal scaling/excision edits along target.in_axis."""
    if (
        target.in_axis is None
        or target.is_weight_norm
        or target.tensor_name in excluded_tensors
        or in_channels.size == 0
        or limit < 1
    ):
        return None
    w = np.asarray(ep.orig(target.tensor_name), dtype=np.float32)
    if w.ndim < 2 or target.in_axis >= w.ndim:
        return None
    c_in = w.shape[target.in_axis]
    elems_per_col = max(1, int(w.size // max(c_in, 1)))
    max_col = limit // elems_per_col
    if max_col < 1:
        return None
    cols = np.asarray(in_channels, dtype=np.int64)
    rt = np.asarray(ratios, dtype=np.float64)
    if cols.size > max_col:
        mag = np.where(rt <= 1e-9, 100.0, np.abs(np.log(np.maximum(rt, 1e-9))))
        top_sel = np.argsort(-mag, kind="stable")[:max_col]
        cols = cols[top_sel]
        rt = rt[top_sel]
    order = np.argsort(cols)
    cols = cols[order]
    rt = rt[order]

    w_flat = w.ravel()
    w_new = w.copy()
    sl_prefix = (slice(None),) * target.in_axis
    for ci, ri in zip(cols.tolist(), rt.tolist()):
        idx_tup = sl_prefix + (ci,)
        if ri == 0.0:
            w_new[idx_tup] = 0.0
        else:
            w_new[idx_tup] = np.clip(
                w_new[idx_tup].astype(np.float64) * ri, -SAFE_CLIP_BOUND, SAFE_CLIP_BOUND
            ).astype(np.float32)
    w_new_flat = w_new.ravel()
    if not np.isfinite(w_new_flat).all():
        return None
    changed = np.flatnonzero(np.abs(w_new_flat - w_flat) > 1e-7).astype(np.int32)
    if changed.size < 1 or changed.size > limit:
        return None
    return {target.tensor_name: (changed, w_new_flat[changed].astype(np.float32))}


def _bias_only_edits(
    ep,
    bias_name: str,
    target_vec: np.ndarray,
    *,
    excluded_tensors: set[str],
    limit: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    if bias_name in excluded_tensors or bias_name not in ep.shapes or limit < 1:
        return None
    orig_b = np.asarray(ep.orig(bias_name), dtype=np.float32).ravel()
    tgt = np.clip(np.asarray(target_vec, dtype=np.float64), -SAFE_CLIP_BOUND, SAFE_CLIP_BOUND)
    if tgt.shape != orig_b.shape or not np.isfinite(tgt).all():
        return None
    chg = np.flatnonzero(np.abs(tgt - orig_b.astype(np.float64)) > 1e-6).astype(np.int32)
    if chg.size < 1 or chg.size > limit:
        return None
    return {bias_name: (chg, tgt[chg].astype(np.float32))}


def _build_closed_form_smoothquant_repairs(
    ep,
    scored: list[ScoredModule],
    pack_a: dict[str, np.ndarray] | None,
    pack_b: dict[str, np.ndarray] | None,
    *,
    excluded_tensors: set[str],
    edit_limit: int,
    allow_ext_branch_gate: bool,
) -> list[ClosedFormCandidate]:
    """Generate 0-DOF SmoothQuant diagonal equalization/excision, replicated bias DC cancellation,
    input-column equalization, and extended residual branch-gate candidates from existing stats."""
    if not scored or edit_limit < 1:
        return []
    cands: list[ClosedFormCandidate] = []

    for sm in scored[:3]:
        t = sm.target
        c_out = t.shape[t.out_axis]
        has_act_out = False
        mu_a = mu_b = sd_a = sd_b = None
        has_act_in = False
        imu_a = imu_b = isd_a = isd_b = None
        in_rep_mag = None
        in_med_dc = 0.0
        in_dc_q95 = 0.0

        if pack_a is not None and pack_b is not None:
            om_a = pack_a.get(t.module_name + ":out:mean")
            ov_a = pack_a.get(t.module_name + ":out:var")
            om_b = pack_b.get(t.module_name + ":out:mean")
            ov_b = pack_b.get(t.module_name + ":out:var")
            if (
                om_a is not None
                and ov_a is not None
                and om_b is not None
                and ov_b is not None
                and om_a.ndim == 1
                and om_b.ndim == 1
                and om_a.size == c_out
                and om_b.size == c_out
                and ov_a.shape == om_a.shape
                and ov_b.shape == om_b.shape
            ):
                mu_a = np.asarray(om_a, dtype=np.float64)
                mu_b = np.asarray(om_b, dtype=np.float64)
                va_a = np.maximum(np.asarray(ov_a, dtype=np.float64), 0.0)
                va_b = np.maximum(np.asarray(ov_b, dtype=np.float64), 0.0)
                if np.isfinite(mu_a).all() and np.isfinite(mu_b).all() and np.isfinite(va_a).all() and np.isfinite(va_b).all():
                    sd_a = np.sqrt(va_a + 1e-6)
                    sd_b = np.sqrt(va_b + 1e-6)
                    has_act_out = True

            im_a = pack_a.get(t.module_name + ":in:mean")
            iv_a = pack_a.get(t.module_name + ":in:var")
            im_b = pack_b.get(t.module_name + ":in:mean")
            iv_b = pack_b.get(t.module_name + ":in:var")
            if (
                im_a is not None
                and iv_a is not None
                and im_b is not None
                and iv_b is not None
                and im_a.ndim == 1
                and im_b.ndim == 1
                and im_a.shape == im_b.shape
                and im_a.shape == iv_a.shape
                and im_b.shape == iv_b.shape
                and im_a.size >= 2
            ):
                imu_a = np.asarray(im_a, dtype=np.float64)
                imu_b = np.asarray(im_b, dtype=np.float64)
                iva_a = np.maximum(np.asarray(iv_a, dtype=np.float64), 0.0)
                iva_b = np.maximum(np.asarray(iv_b, dtype=np.float64), 0.0)
                if np.isfinite(imu_a).all() and np.isfinite(imu_b).all() and np.isfinite(iva_a).all() and np.isfinite(iva_b).all():
                    isd_a = np.sqrt(iva_a + 1e-6)
                    isd_b = np.sqrt(iva_b + 1e-6)
                    ila = np.log(isd_a)
                    ilb = np.log(isd_b)
                    ida = ila - float(np.median(ila))
                    idb = ilb - float(np.median(ilb))
                    in_rep_mag = np.where((ida * idb) > 0.0, np.minimum(np.abs(ida), np.abs(idb)), 0.0)
                    in_med_dc = 0.5 * (abs(float(np.median(imu_a))) + abs(float(np.median(imu_b))))
                    isd_avg = np.sqrt(isd_a * isd_b)
                    isd_med = max(float(np.median(isd_avg)), 1e-4)
                    iscale = np.maximum(isd_avg, 0.25 * isd_med)
                    idca = (imu_a - float(np.median(imu_a))) / iscale
                    idcb = (imu_b - float(np.median(imu_b))) / iscale
                    idc_rep = np.where((idca * idcb) > 0.0, np.minimum(np.abs(idca), np.abs(idcb)), 0.0)
                    in_dc_q95 = float(np.quantile(idc_rep, 0.95))
                    has_act_in = True

        # 2A-1. SmoothQuant Output-Channel Diagonal Variance Equalization & Excision.
        if (
            has_act_out
            and t.tensor_name not in excluded_tensors
            and (sm.z_disp >= 2.5 or sm.z_wrms >= 2.5 or sm.z_gain >= 2.5)
        ):
            la = np.log(sd_a)
            lb = np.log(sd_b)
            dev_a = la - float(np.median(la))
            dev_b = lb - float(np.median(lb))
            rep_mag = np.where((dev_a * dev_b) > 0.0, np.minimum(np.abs(dev_a), np.abs(dev_b)), 0.0)
            mask = rep_mag > SMOOTHQUANT_OUT_LOG_DEV_MIN
            n_mask = int(mask.sum())
            if 1 <= n_mask <= max(1, int(SMOOTHQUANT_MAX_CH_FRAC * c_out)):
                onset_ok = True
                if has_act_in and in_rep_mag is not None:
                    med_out_dev = float(np.median(rep_mag[mask]))
                    in_q95 = float(np.quantile(in_rep_mag, 0.95))
                    if med_out_dev <= in_q95 + 0.35:
                        onset_ok = False
                    elif in_rep_mag.size == c_out:
                        # Block innocent same-width downstream pass-through of inherited channel spikes.
                        inherited_frac = float(np.mean(in_rep_mag[mask] > 0.75 * rep_mag[mask]))
                        if inherited_frac >= 0.5 and float(np.max(rep_mag[mask])) <= float(np.max(in_rep_mag)) + 0.35:
                            onset_ok = False
                if onset_ok:
                    sd_avg = np.sqrt(sd_a * sd_b)
                    clean_sd = sd_avg[~mask]
                    target_sd = float(np.median(clean_sd)) if clean_sd.size > 0 else float(np.median(sd_avg))
                    ch_idx = np.flatnonzero(mask)
                    ratios = np.clip(
                        target_sd / np.maximum(sd_avg[ch_idx], 1e-6),
                        SMOOTHQUANT_RATIO_MIN,
                        SMOOTHQUANT_RATIO_MAX,
                    )
                    ed_eq = _channel_scale_edits(
                        ep, t, ch_idx, ratios, excluded_tensors=excluded_tensors, limit=edit_limit
                    )
                    if ed_eq is not None:
                        cands.append(
                            ClosedFormCandidate(
                                label=f"smoothquant_out_eq:{t.module_name}",
                                family="smoothquant_out_eq",
                                module_name=t.module_name,
                                edits=ed_eq,
                                priority=float(sm.mod_score + float(np.max(rep_mag[mask]))),
                            )
                        )
                    exp_mask = (dev_a > SMOOTHQUANT_OUT_EXPLODE_MIN) & (dev_b > SMOOTHQUANT_OUT_EXPLODE_MIN)
                    n_exp = int(exp_mask.sum())
                    if 1 <= n_exp <= max(1, int(0.35 * c_out)):
                        exp_idx = np.flatnonzero(exp_mask)
                        ed_ex = _channel_scale_edits(
                            ep,
                            t,
                            exp_idx,
                            np.zeros(exp_idx.size, dtype=np.float64),
                            excluded_tensors=excluded_tensors,
                            limit=edit_limit,
                        )
                        if ed_ex is not None:
                            cands.append(
                                ClosedFormCandidate(
                                    label=f"smoothquant_out_excise:{t.module_name}",
                                    family="smoothquant_out_excise",
                                    module_name=t.module_name,
                                    edits=ed_ex,
                                    priority=float(sm.mod_score + 0.90 * float(np.max(rep_mag[exp_mask]))),
                                )
                            )

        # 2A-2. SmoothQuant Input-Column Diagonal Equalization & Excision (Eq. 3-4 on W[:, j]).
        if (
            t.in_axis is not None
            and not t.is_weight_norm
            and len(t.shape) >= 2
            and t.tensor_name not in excluded_tensors
            and int(np.prod(t.shape)) <= MAX_STATIC_TENSOR_NUMEL
            and t.shape[t.in_axis] >= 8
            and (sm.z_gain >= 2.5 or sm.z_disp >= 2.5 or sm.z_wrms >= 2.5)
        ):
            w_arr = np.asarray(ep.orig(t.tensor_name), dtype=np.float32)
            if np.isfinite(w_arr).all():
                w_in = np.moveaxis(w_arr, t.in_axis, 0)
                c_in = w_in.shape[0]
                col_rms = np.sqrt(
                    np.mean(w_in.astype(np.float64) ** 2, axis=tuple(range(1, w_in.ndim))) + 1e-12
                )
                pos = col_rms > 1e-9
                if int(pos.sum()) >= c_in // 2:
                    logs = np.log(np.maximum(col_rms, 1e-12))
                    med = float(np.median(logs[pos]))
                    mad = float(np.median(np.abs(logs[pos] - med)))
                    dev = logs - med
                    thr = max(math.log(2.8), 5.5 * 1.4826 * mad)
                    col_mask = pos & (np.abs(dev) > thr)
                    n_cm = int(col_mask.sum())
                    if 1 <= n_cm <= max(1, int(0.35 * c_in)):
                        col_idx = np.flatnonzero(col_mask)
                        col_ratios = np.clip(
                            np.exp(-dev[col_idx]), SMOOTHQUANT_RATIO_MIN, SMOOTHQUANT_RATIO_MAX
                        )
                        ed_in_eq = _input_column_scale_edits(
                            ep, t, col_idx, col_ratios, excluded_tensors=excluded_tensors, limit=edit_limit
                        )
                        if ed_in_eq is not None:
                            cands.append(
                                ClosedFormCandidate(
                                    label=f"smoothquant_in_eq:{t.module_name}",
                                    family="smoothquant_in_eq",
                                    module_name=t.module_name,
                                    edits=ed_in_eq,
                                    priority=float(sm.mod_score + 0.85 * float(np.max(np.abs(dev[col_mask])))),
                                )
                            )
                        exp_col = pos & (dev > max(math.log(4.5), 6.5 * 1.4826 * mad))
                        n_ec = int(exp_col.sum())
                        if 1 <= n_ec <= max(1, int(0.30 * c_in)):
                            ec_idx = np.flatnonzero(exp_col)
                            ed_in_ex = _input_column_scale_edits(
                                ep,
                                t,
                                ec_idx,
                                np.zeros(ec_idx.size, dtype=np.float64),
                                excluded_tensors=excluded_tensors,
                                limit=edit_limit,
                            )
                            if ed_in_ex is not None:
                                cands.append(
                                    ClosedFormCandidate(
                                        label=f"smoothquant_in_excise:{t.module_name}",
                                        family="smoothquant_in_excise",
                                        module_name=t.module_name,
                                        edits=ed_in_ex,
                                        priority=float(sm.mod_score + 0.80 * float(np.max(dev[exp_col]))),
                                    )
                                )

        # 2A-3. Replicated .bias DC-Shift Cancellation (0 extra reads, <= c_out params).
        bname = t.module_name + ".bias"
        if (
            has_act_out
            and bname in ep.shapes
            and bname not in excluded_tensors
            and len(ep.shapes[bname]) == 1
            and ep.shapes[bname][0] == c_out
        ):
            orig_b = np.asarray(ep.orig(bname), dtype=np.float64).ravel()
            if np.isfinite(orig_b).all():
                mu_avg = 0.5 * (mu_a + mu_b)
                sd_avg = np.sqrt(sd_a * sd_b)
                med_sd = max(float(np.median(sd_avg)), 1e-4)
                if sm.z_dc >= 3.0:
                    med_a = float(np.median(mu_a))
                    med_b = float(np.median(mu_b))
                    if med_a * med_b > 0.0:
                        med_avg = 0.5 * (med_a + med_b)
                        if abs(med_avg) > 3.0 * med_sd and (
                            not has_act_in or abs(med_avg) > 2.0 * max(in_med_dc, 1e-4)
                        ):
                            ed_uni = _bias_only_edits(
                                ep, bname, orig_b - med_avg, excluded_tensors=excluded_tensors, limit=edit_limit
                            )
                            if ed_uni is not None:
                                cands.append(
                                    ClosedFormCandidate(
                                        label=f"bias_uniform_cancel:{t.module_name}",
                                        family="bias_dc_cancel",
                                        module_name=t.module_name,
                                        edits=ed_uni,
                                        priority=float(sm.mod_score + 1.2 + sm.z_dc * 0.25),
                                    )
                                )
                            ed_bz = _bias_only_edits(
                                ep, bname, np.zeros_like(orig_b), excluded_tensors=excluded_tensors, limit=edit_limit
                            )
                            if ed_bz is not None:
                                cands.append(
                                    ClosedFormCandidate(
                                        label=f"bias_zero:{t.module_name}",
                                        family="bias_dc_cancel",
                                        module_name=t.module_name,
                                        edits=ed_bz,
                                        priority=float(sm.mod_score + 0.9 + sm.z_dc * 0.20),
                                    )
                                )

                if sm.z_dc >= 2.5 or sm.z_disp >= 2.5:
                    scale_ch = np.maximum(sd_avg, 0.25 * med_sd)
                    dc_a = (mu_a - float(np.median(mu_a))) / scale_ch
                    dc_b = (mu_b - float(np.median(mu_b))) / scale_ch
                    dc_rep = np.where((dc_a * dc_b) > 0.0, np.minimum(np.abs(dc_a), np.abs(dc_b)), 0.0)
                    dc_mask = dc_rep > BIAS_DC_Z_MIN
                    n_dc = int(dc_mask.sum())
                    if 1 <= n_dc <= max(1, int(0.45 * c_out)):
                        max_dc = float(np.max(dc_rep[dc_mask]))
                        if (not has_act_in) or (max_dc > in_dc_q95 + 1.5):
                            b_cancel = orig_b.copy()
                            b_cancel[dc_mask] = orig_b[dc_mask] - mu_avg[dc_mask]
                            ed_dc = _bias_only_edits(
                                ep, bname, b_cancel, excluded_tensors=excluded_tensors, limit=edit_limit
                            )
                            if ed_dc is not None:
                                cands.append(
                                    ClosedFormCandidate(
                                        label=f"bias_dc_cancel:{t.module_name}",
                                        family="bias_dc_cancel",
                                        module_name=t.module_name,
                                        edits=ed_dc,
                                        priority=float(sm.mod_score + 1.1 + min(max_dc, 10.0) * 0.25),
                                    )
                                )

    # 2A-4. Extended Residual Branch-Gate Fallback (norms missed by parent's branch_gates).
    if allow_ext_branch_gate:
        seen_norms: set[str] = set()
        for sm in scored[:2]:
            if sm.mod_score < 4.0:
                continue
            mname = sm.target.module_name
            m_match = re.search(r"^(.*?(?:^|\.)\d+)(?:\.|$)", mname)
            if not m_match:
                continue
            blk_prefix = m_match.group(1)
            for mod_info in ep.info.get("modules", []):
                n_mod = mod_info["name"]
                n_type = mod_info["type"]
                if n_mod in seen_norms or "Norm" not in n_type:
                    continue
                if not (n_mod == mname or n_mod.startswith(blk_prefix + ".")):
                    continue
                leaf = n_mod.rsplit(".", 1)[-1].lower()
                if leaf not in EXTENDED_BRANCH_NORM_LEAVES:
                    continue
                wkey = n_mod + ".weight"
                if wkey not in ep.shapes or wkey in excluded_tensors or len(ep.shapes[wkey]) != 1:
                    continue
                e_gate: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                for k_suf in (".weight", ".bias"):
                    k_full = n_mod + k_suf
                    if k_full in ep.shapes and k_full not in excluded_tensors and len(ep.shapes[k_full]) == 1:
                        orig_g = np.asarray(ep.orig(k_full), dtype=np.float32).ravel()
                        nz = np.flatnonzero(orig_g != 0.0).astype(np.int32)
                        if nz.size > 0:
                            e_gate[k_full] = (nz, np.zeros(nz.size, dtype=np.float32))
                if e_gate and edits_size(e_gate) <= edit_limit:
                    seen_norms.add(n_mod)
                    cands.append(
                        ClosedFormCandidate(
                            label=f"ext_branch_gate:{n_mod}",
                            family="ext_branch_gate",
                            module_name=n_mod,
                            edits=e_gate,
                            priority=float(sm.mod_score + 0.5),
                        )
                    )
                    break

    dedup: list[ClosedFormCandidate] = []
    seen_digs: set[str] = set()
    for cand in sorted(cands, key=lambda c: (-c.priority, edits_size(c.edits))):
        dig = edits_digest(cand.edits)
        if dig not in seen_digs:
            seen_digs.add(dig)
            dedup.append(cand)
    return dedup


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


def _low_dof_eb_nws_search(
    ep,
    adapter: NWSElasticAdapter,
    *,
    seed: int,
    confirm_reserve: int,
    f_init: float,
    se_init: float,
    skip_parent_core: bool = False,
    shared_se_cache: dict[str, tuple[float, float]] | None = None,
    max_screen_evals: int = MAX_STAGE2_SCREEN_EVALS,
) -> dict:
    """Low-DOF Empirical-Bayes-shrunk 1D parabolic + discrete landmark search (NO 6D random ZO)."""
    d = adapter.dim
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
                max_screen_evals - stats["eval_calls"],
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
        summary, _ = ep.call(dict(type="evaluate", model="both"), ep.screen, reserve=confirm_reserve)
        p = summary["paired"]
        raw_g = p.get("difference_edited_minus_original")
        raw_se = p.get("standard_error")
        if raw_g is None or not math.isfinite(float(raw_g)):
            return None
        gv = float(raw_g)
        sv = float(raw_se) if (raw_se is not None and math.isfinite(float(raw_se))) else 0.0
        stats["eval_calls"] += 1
        edit_cache[key] = (gv, sv)
        if shared_se_cache is not None:
            shared_se_cache[key] = (gv, sv)
        _safe_log(ep, "symps_stage2_screen", tag=tag, gain=gv, se=sv, edited=edits_size(edits))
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
        if remaining_calls() >= 1:
            if f_neg is not None and f_neg > base_f + 1e-12:
                cand_ex = x_inc.copy()
                cand_ex[j] = -1.0
                res_ex = eval_point(cand_ex, f"landmark_{j}_excise")
                stats["landmark_probes"] += 1
                if res_ex is not None and res_ex[2]:
                    pinned[j] = True
                if remaining_calls() >= 1 and (
                    (res_ex is not None and res_ex[0] >= f_neg - 1e-12)
                    or (f_pos is not None and f_neg > f_pos + 1e-6)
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
            elif (
                j == 0
                and f_neg is not None
                and f_pos is not None
                and f_neg > f_pos + 1e-6
                and remaining_calls() >= 2
            ):
                # Non-monotone serial-layer sign-flip check on primary axis.
                cand_sf = x_inc.copy()
                cand_sf[j] = -2.0
                res_sf = eval_point(cand_sf, f"landmark_{j}_nonmono_signflip")
                stats["landmark_probes"] += 1
                if res_sf is not None and res_sf[2]:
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
    pack_a = pack_b = None

    # Tier 2 (remaining >= 5): 2-call repair-aware residual-state channel_stats localization.
    if remaining >= MIN_FULL_RESIDUAL_BUDGET and targets and len(ep.fit) >= 2:
        dev_fields = ep.info.get("dev_fields", {})
        if (
            bool(AUDIO_VARLEN_DEV_FIELDS & set(dev_fields.keys()))
            or ep.objective in ("asr", "audio_reconstruction", "audio_classification")
        ):
            n_diag = 2
        elif ep.objective in ("segmentation", "depth", "reconstruction", "denoising"):
            n_diag = min(len(ep.fit), 16)
        else:
            n_diag = min(len(ep.fit), 32)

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

    # ------------------------------------------------------------------
    # Stage 2A (0 extra reads, 0 continuous DOF): SmoothQuant Diagonal Equalization/Excision,
    # Input-Column Equalization, Replicated Bias DC-Shift Cancellation & Extended Branch Gates.
    # ------------------------------------------------------------------
    s2a_accepted = False
    s2a_evals = 0
    if scored and _time_remaining(ep) >= TIME_RESERVE_CALL_SEC:
        excluded_s2a = set(ep.leader.keys()) if has_strong_parent else set()
        s2a_cands = _build_closed_form_smoothquant_repairs(
            ep,
            scored,
            pack_a,
            pack_b,
            excluded_tensors=excluded_s2a,
            edit_limit=ep.limit,
            allow_ext_branch_gate=(not has_strong_parent and eval_budget >= 6),
        )
        if s2a_cands:
            if s2a_cands[0].priority >= 6.0 and eval_budget >= 3:
                s2a_cap = min(MAX_STAGE2A_SCREEN_EVALS, max(1, eval_budget - 3))
            else:
                s2a_cap = min(MAX_STAGE2A_SCREEN_EVALS, max(0, eval_budget - 4))
            if s2a_cap >= 1:
                from round_00083_stage1_sym import _compose_ties_elastic

                best_s2a: tuple[float, float, str, dict[str, tuple[np.ndarray, np.ndarray]]] | None = None
                for cand in s2a_cands:
                    if (
                        s2a_evals >= s2a_cap
                        or ep.cap - confirm_reserve - ep.passes < 1
                        or _time_remaining(ep) < TIME_RESERVE_CALL_SEC
                    ):
                        break
                    if has_strong_parent:
                        trial_edits, comp_mode = _compose_ties_elastic(ep, ep.leader, cand.edits, ep.limit)
                        if trial_edits is None or comp_mode not in ("ctx_direct", "ctx_ties"):
                            continue
                    else:
                        trial_edits = cand.edits
                    if not trial_edits or edits_size(trial_edits) > ep.limit:
                        continue
                    dig = edits_digest(trial_edits)
                    if shared_se_cache is not None and dig in shared_se_cache:
                        gv, sv = shared_se_cache[dig]
                    else:
                        ep.install(trial_edits)
                        summary, _ = ep.call(
                            dict(type="evaluate", model="both"), ep.screen, reserve=confirm_reserve
                        )
                        p = summary["paired"]
                        raw_g = p.get("difference_edited_minus_original")
                        raw_se = p.get("standard_error")
                        if raw_g is None or not math.isfinite(float(raw_g)):
                            continue
                        gv = float(raw_g)
                        sv = float(raw_se) if (raw_se is not None and math.isfinite(float(raw_se))) else 0.0
                        s2a_evals += 1
                        if shared_se_cache is not None:
                            shared_se_cache[dig] = (gv, sv)
                        _safe_log(
                            ep,
                            "smoothsym_s2a_screen",
                            proposal=cand.label,
                            family=cand.family,
                            gain=gv,
                            se=sv,
                            edited=edits_size(trial_edits),
                        )
                    if best_s2a is None or gv > best_s2a[0] + 1e-12:
                        best_s2a = (gv, sv, cand.label, trial_edits)

                if best_s2a is not None:
                    g_2a, se_2a, lbl_2a, edits_2a = best_s2a
                    changed_2a = (not has_parent) or (edits_digest(edits_2a) != edits_digest(ep.leader))
                    if changed_2a and screening_guard_accepts(
                        g_2a,
                        se_2a,
                        parent_gain,
                        parent_se,
                        has_parent=has_parent,
                        is_composed=has_strong_parent,
                        n_queries=max(1, s2a_evals),
                    ):
                        ep.best = (g_2a, -se_2a, -edits_size(edits_2a))
                        ep.best_se = se_2a
                        ep.name = "smoothsym_s2a " + lbl_2a
                        ep.leader = edits_2a
                        s2a_accepted = True
                        has_parent = True
                        parent_gain = g_2a
                        parent_se = se_2a
                        parent_z = (
                            parent_gain / parent_se
                            if parent_se > 1e-12
                            else (float("inf") if parent_gain > 0.0 else 0.0)
                        )
                        has_strong_parent = parent_z >= STRONG_PARENT_Z_MIN
                        skip_parent_core = True
                        _safe_log(
                            ep,
                            "smoothsym_s2a_accept",
                            proposal=lbl_2a,
                            gain=g_2a,
                            se=se_2a,
                            s2a_evals=s2a_evals,
                            edited=edits_size(edits_2a),
                        )

    eval_budget = ep.cap - confirm_reserve - ep.passes
    if eval_budget < 2:
        return s2a_accepted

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
        return s2a_accepted

    _safe_log(
        ep,
        "symps_stage2_start",
        mode="composed" if is_composed else "standalone",
        used_diag=used_diag,
        s2a_accepted=s2a_accepted,
        s2a_evals=s2a_evals,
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
        skip_parent_core=skip_parent_core,
        shared_se_cache=shared_se_cache,
        max_screen_evals=max(2, MAX_STAGE2_SCREEN_EVALS - s2a_evals),
    )
    cand_edits = result["edits"]
    cand_gain = float(result["gain"])
    cand_se = float(result["se"])
    n_queries = max(1, s2a_evals + int(result["stats"]["eval_calls"]))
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
        "symps_stage2_finish",
        mode="composed" if is_composed else "standalone",
        accepted_screen=accepted_screen,
        s2a_accepted=s2a_accepted,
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
        ep.name = "smoothsym_zo " + ("composed" if is_composed else "standalone")
        ep.leader = cand_edits
        return True
    return s2a_accepted


# ---------------------------------------------------------------------------
# Complete Round 00083 Entry Pipeline (Parent FIRST + Stage 1 + Stage 2A SmoothQuant + Stage 2B)
# ---------------------------------------------------------------------------


def run_round_00083(api, seed: int = 1, max_passes: int = MAX_PASSES_HARD) -> dict:
    """Run verbatim parent FIRST, then eta=0 Stage 1 Symmetries/Sanitizers, then Stage 2A/2B SmoothSym-ZO."""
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
    from round_00083_stage1_sym import (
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
        "round_00083_config",
        method="smoothsym_zo",
        track="structure_informed_zo",
        primary_sources=[
            "https://arxiv.org/abs/2211.10438",
            "https://arxiv.org/abs/2011.09462",
            "https://arxiv.org/abs/2012.04728",
            "https://arxiv.org/abs/2306.01708",
        ],
        max_stage2_evals=MAX_STAGE2_SCREEN_EVALS,
        max_stage2a_evals=MAX_STAGE2A_SCREEN_EVALS,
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

        # --- Stage 1 (eta = 0): Zero-Pass Conservation-Law Discrete Symmetries, BN Cascade & Static Sanitizers ---
        parent_best = ep.best
        parent_se_frozen = float(ep.best_se)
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
            parent_se=parent_se_frozen,
            se_cache=se_cache,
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
