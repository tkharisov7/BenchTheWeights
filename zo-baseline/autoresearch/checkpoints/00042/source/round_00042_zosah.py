"""Round 00042 challenger: Reference-Free BLINK-Shift Localization + 2D Subspace Approximate Hessian ZO (ZO-SAH).

Single coherent change on top of frozen parent `baselines/zo/moment-zo.pyz`:
Preserves the parent's entire interface, BN moment/margin, structural, and head-refit pipeline
verbatim. Whenever >= 5 pre-confirmation forward passes remain inside the hard 49-call ceiling,
runs one residual-budget refinement stage combining two fresh primary sources:

  1. Reference-Free Activation-Shift & Structural Localization (0-call static + 2-call `fit` read):
     - Adapts BLINK's standardized per-channel activation mean-shift integrity score
       (Khan, Malhotra & Gupta, arXiv:2609.06781v1, Sec. 3.1 Eq. 1-2) to arbitrary BN-free
       and BN architectures using two replicated `fit`-split `channel_stats` reads (with 1
       example per read half on variable-length audio tasks to avoid cross-utterance length
       mismatch in 3D Conv1d `channel_stats`).
     - Combines peer-role Median/MAD z-scores of: (i) input-to-output log-RMS gain,
       (ii) first-onset replicated channel log-RMS dispersion innovation (suppressing
       downstream echoes), (iii) first-onset BLINK standardized mean-shift innovation, and
       (iv) zero-call BF16-rounding-invariant (arXiv:2611.23615) peer-role weight log-RMS
       shift and exact-zero input-column erasure fraction.
     - Allocates up to K <= 6 strictly disjoint localized multiplicative blocks within the
       remaining edit cap (<= 3% or tighter task limit), plus (when composing on a compact
       parent leader) 1 zero-extra-edit-cost parent-delta coupling coordinate.
  2. Scalar-Only 2D Subspace Approximate Hessian ZO (ZO-SAH; Kim, Lee, Lee & Kim,
     arXiv:2507.06125, Sec. 4 Eq. 3-7 & Algorithm 1):
     - Driven strictly by scalar paired screening gains (`evaluate(model="both")` on
       `ep.screen`, cached by canonical edit SHA-256 digest).
     - Fits 2D local quadratic polynomials in active coordinate pairs (reusing cached
       evaluations across steps in the same 2D subspace per ZO-SAH Eq. 7), solves the
       exact 3x3 least-squares Hessian system (Eq. 5-6) on scale-normalized gains, enforces
       positive definiteness via absolute-eigenvalue + clipping regularization
       (`lambda_bar = max(|lambda|, kappa)`, `kappa = 0.1`), and takes trust-region-bounded
       second-order ascent steps capturing off-diagonal cross-block coupling (such as an
       internal layer coupled with a parent readout delta, or two simultaneously corrupted
       layers), complemented by discrete fault-landmark checks (excision alpha=0, sign-flip
       alpha=-1, boost alpha=4) and flat-tie radius expansion.
  3. Strict scalar paired-SE screening guard protecting intact controls and strong parent
     leaders, followed by the parent's unmodified single locked > 2*SE confirmation on
     untouched `ep.check`.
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
SAFE_CLIP_BOUND = 9984.0  # Safe below 1e4 even under bf16 rounding.
TIME_RESERVE_STAGE_SEC = 25.0
TIME_RESERVE_CALL_SEC = 14.0
MIN_RESIDUAL_BUDGET = 5

# Static BF16-invariant structural scan bounds (fast CPU execution).
MAX_STATIC_TENSOR_NUMEL = 4_000_000
MAX_STATIC_TOTAL_NUMEL = 20_000_000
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
# excision (0.0), and 0.25x -> 4.0x gain inversion (+4.0).
BOX_MIN = -2.5
BOX_MAX = 4.0
COUPLING_MIN = -1.0
COUPLING_MAX = 2.0
ZERO_BLOCK_SCALE = 0.1

# ZO-SAH constants (Kim et al., arXiv:2507.06125, Sec. 4 & Alg. 1; fixed across all tasks).
ZOSAH_INIT_RADIUS = 0.65
ZOSAH_MIN_RADIUS = 0.08
ZOSAH_MAX_RADIUS = 2.00
ZOSAH_KAPPA = 0.10        # Eigenvalue clipping floor (Sec. 4, fixed at 0.1 on scale-normalized f).
ZOSAH_RIDGE = 1e-4        # Regularizer on 3x3 monomial Gram matrix Phi^T W Phi.
ZOSAH_SWITCH_PERIOD = 2   # Subspace switching period T (Alg. 1) for cached evaluation reuse.
ZOSAH_EXPAND = 1.35
ZOSAH_TIE_EXPAND = 1.65
ZOSAH_CONTRACT = 0.50

# Scalar paired-SE screening guards against intact-control false positives and noisy swaps.
EMPTY_LEADER_Z_MIN = 2.25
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
class ScoredModule:
    """Reference-free BLINK-shift + structural anomaly summary for one module."""

    target: ModuleTarget
    mod_score: float
    z_gain: float
    z_disp: float
    z_blink_mu: float
    z_wrms: float
    z_zero_col: float
    gain_excess: float
    signed_delta: np.ndarray   # Replicated signed log-RMS deviation (shape [C_out])
    channel_score: np.ndarray  # Positive anomaly score per output channel (shape [C_out])
    used_activation: bool


@dataclass(frozen=True)
class IndexBlock:
    """Strictly disjoint set of flat parameter indices scaled by one coordinate."""

    tensor_name: str
    shape: tuple[int, ...]
    indices: np.ndarray
    label: str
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


def _mad_zscores(values: dict[int, float], groups: dict[int, tuple], *, two_sided: bool, floor: float) -> dict[int, float]:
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
            peers = all_ids
        arr = np.array([values[j] for j in peers], dtype=np.float64)
        med = float(np.median(arr))
        mad = 1.4826 * float(np.median(np.abs(arr - med)))
        scale = max(mad, floor)
        diff = abs(val - med) if two_sided else max(0.0, val - med)
        out[idx] = float(min(diff / scale, 12.0))
    return out


# ---------------------------------------------------------------------------
# Stage 1: Reference-Free BLINK-Shift + BF16-Invariant Structural Localization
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
            )
        )
        order += 1
    return targets


def _static_weight_stats(
    targets: list[ModuleTarget], orig_fn
) -> tuple[dict[int, float], dict[int, float], dict[int, np.ndarray]]:
    """Zero-call BF16-rounding-invariant macroscopic weight profiles."""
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

        # Move out_axis to 0 -> [C_out, rest]
        w_out = np.moveaxis(w, tgt.out_axis, 0).reshape(tgt.shape[tgt.out_axis], -1)
        ch_rms = np.sqrt(np.mean(w_out.astype(np.float64) ** 2, axis=1) + 1e-10)
        log_ch = np.log(ch_rms)
        med_log = float(np.median(log_ch))
        w_log_rms[idx] = med_log
        chan_w_dev[idx] = np.abs(log_ch - med_log)

        if tgt.in_axis is not None and not tgt.is_weight_norm and tgt.shape[tgt.in_axis] >= 8:
            w_in = np.moveaxis(w, tgt.in_axis, 0).reshape(tgt.shape[tgt.in_axis], -1)
            in_rms = np.sqrt(np.mean(w_in.astype(np.float64) ** 2, axis=1))
            frac = float(np.mean(in_rms < 1e-8))
            zero_col_frac[idx] = frac

    return w_log_rms, zero_col_frac, chan_w_dev


def _channel_rms_and_blink(mean_a: np.ndarray, var_a: np.ndarray, mean_b: np.ndarray, var_b: np.ndarray):
    """Compute replicated signed log-RMS deviation and BLINK standardized mean-shift."""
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

    # BLINK-adapted reference-free standardized mean-shift (arXiv:2609.06781v1, Sec. 3.1 Eq. 2):
    # (1) Per-channel peer-centered shift for subset-channel ranking;
    # (2) Layer-level standardized DC shift S_l = mean_c |mu_c| / sigma_c (with mu_ref = 0)
    #     so whole-layer mean/sign-flip shifts are NOT cancelled by subtracting median(mu).
    s_floor0 = max(float(np.median(s0)) * 0.25, 1e-5)
    s_floor1 = max(float(np.median(s1)) * 0.25, 1e-5)
    zmu_dc0 = np.abs(m0) / np.maximum(s0, s_floor0)
    zmu_dc1 = np.abs(m1) / np.maximum(s1, s_floor1)
    blink_dc = float(np.mean(np.minimum(np.minimum(zmu_dc0, zmu_dc1), 12.0)))

    zmu0 = np.abs(m0 - float(np.median(m0))) / max(float(np.median(s0)), 1e-5)
    zmu1 = np.abs(m1 - float(np.median(m1))) / max(float(np.median(s1)), 1e-5)
    blink_mu = np.minimum(np.minimum(zmu0, zmu1), 12.0)

    med_rms = 0.5 * (float(np.median(e0)) + float(np.median(e1)))
    return signed_delta, blink_mu, blink_dc, med_rms


def score_blink_shift_localization(
    targets: list[ModuleTarget],
    pack_a: dict[str, np.ndarray],
    pack_b: dict[str, np.ndarray],
    orig_fn,
) -> list[ScoredModule]:
    """Score modules via 2-call BLINK activation-shift + BF16-invariant weight profiles."""
    if not targets:
        return []
    w_log_rms, zero_col_frac, chan_w_dev = _static_weight_stats(targets, orig_fn)

    groups: dict[int, tuple] = {}
    gain_vals: dict[int, float] = {}
    disp_vals: dict[int, float] = {}
    blink_dc_vals: dict[int, float] = {}
    blink_ch_vals: dict[int, float] = {}
    per_mod_data: dict[int, tuple[np.ndarray, np.ndarray, bool]] = {}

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
                s_out, b_out, dc_out, med_out = _channel_rms_and_blink(om0, ov0, om1, ov1)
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
                        s_in, b_in, dc_in, med_in = _channel_rms_and_blink(im0, iv0, im1, iv1)
                        q_disp_in = float(np.quantile(np.abs(s_in), 0.90))
                        q_bch_in = float(np.quantile(b_in, 0.90))
                        gain_vals[idx] = float(math.log((med_out + 1e-5) / (med_in + 1e-5)))

                if om0.shape == (c_out,):
                    # First-onset innovation suppresses downstream echoes of upstream faults.
                    disp_vals[idx] = max(0.0, q_disp_out - 0.70 * q_disp_in)
                    blink_dc_vals[idx] = max(0.0, dc_out - 0.70 * dc_in)
                    blink_ch_vals[idx] = max(0.0, q_bch_out - 0.70 * q_bch_in)
                    signed_delta = s_out
                    ch_score = np.abs(s_out) + 0.15 * b_out + 0.25 * chan_w_dev.get(
                        idx, np.zeros(c_out, dtype=np.float64)
                    )
                    used_act = True
                else:
                    # 3D Conv1d [N, C, L] where engine channel_stats reduces over L:
                    # layer-level gain_vals[idx] is still exact; channel ranking uses BF16-safe weight RMS.
                    if idx in chan_w_dev:
                        disp_vals[idx] = float(np.quantile(chan_w_dev[idx], 0.90))

        per_mod_data[idx] = (signed_delta, ch_score, used_act)

    z_gain = _mad_zscores(gain_vals, groups, two_sided=True, floor=0.25)
    z_disp = _mad_zscores(disp_vals, groups, two_sided=False, floor=0.25)
    z_blink_dc = _mad_zscores(blink_dc_vals, groups, two_sided=False, floor=0.12)
    z_blink_ch = _mad_zscores(blink_ch_vals, groups, two_sided=False, floor=0.45)
    z_wrms = _mad_zscores(w_log_rms, groups, two_sided=True, floor=0.25)
    z_zcol_raw = _mad_zscores(zero_col_frac, groups, two_sided=False, floor=0.05)

    # Peer median gain per group for signed counter-scale gain hints.
    gain_med_by_role: dict[tuple, float] = {}
    gain_med_by_kind: dict[str, float] = {}
    all_g = list(gain_vals.values())
    global_g_med = float(np.median(all_g)) if all_g else 0.0
    for idx in gain_vals:
        rk, kind = groups[idx]
        gain_med_by_role.setdefault(rk, []).append(gain_vals[idx])
        gain_med_by_kind.setdefault(kind, []).append(gain_vals[idx])

    scored: list[ScoredModule] = []
    for idx, tgt in enumerate(targets):
        zg = z_gain.get(idx, 0.0)
        zd = z_disp.get(idx, 0.0)
        zb = max(z_blink_dc.get(idx, 0.0), 0.50 * z_blink_ch.get(idx, 0.0))
        zw = z_wrms.get(idx, 0.0)
        frac = zero_col_frac.get(idx, 0.0)
        zz = z_zcol_raw.get(idx, 0.0) if (ERASE_FRAC_MIN <= frac <= ERASE_FRAC_MAX and z_zcol_raw.get(idx, 0.0) >= ERASE_Z_MIN) else 0.0

        mod_score = zg + zd + 0.85 * zb + 0.60 * zw + 0.80 * zz

        gain_excess = 0.0
        if idx in gain_vals:
            rk, kind = groups[idx]
            if len(gain_med_by_role[rk]) >= 3:
                ref_g = float(np.median(gain_med_by_role[rk]))
            elif len(gain_med_by_kind[kind]) >= 3:
                ref_g = float(np.median(gain_med_by_kind[kind]))
            else:
                ref_g = global_g_med
            gain_excess = gain_vals[idx] - ref_g

        signed_delta, ch_score, used_act = per_mod_data[idx]
        scored.append(
            ScoredModule(
                target=tgt,
                mod_score=float(mod_score),
                z_gain=float(zg),
                z_disp=float(zd),
                z_blink_mu=float(zb),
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
    """Return sorted flat int32 indices for selected output channels along `out_axis`."""
    ch = np.unique(np.asarray(channels, dtype=np.int64))
    grid = np.arange(int(np.prod(shape)), dtype=np.int32).reshape(shape)
    sliced = np.take(grid, ch, axis=out_axis)
    return np.sort(sliced.ravel()).astype(np.int32)


def _compute_block_hint(signed_delta: np.ndarray, channels: np.ndarray, gain_excess: float, used_act: bool) -> float:
    """Compute a bounded counter-scale directional hint x = exp(-shift) - 1."""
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


def allocate_localized_blocks(
    scored: list[ScoredModule],
    budget: int,
    excluded_tensors: set[str],
    max_blocks: int = MAX_LOCALIZED_BLOCKS,
) -> list[IndexBlock]:
    """Allocate up to `max_blocks` strictly disjoint localized multiplicative blocks."""
    if budget < 1 or max_blocks < 1:
        return []
    blocks: list[IndexBlock] = []
    remaining = int(budget)
    used_tensors = set(excluded_tensors)
    splits_used = 0

    # Count strongly anomalous eligible modules so budget concentrates on dominant faults
    # while still sharing cleanly when multiple layers are simultaneously corrupted.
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
        c_out = tgt.shape[tgt.out_axis]
        whole_numel = int(np.prod(tgt.shape))
        per_ch = whole_numel // c_out
        if per_ch < 1 or per_ch > remaining:
            continue

        slots_left = max_blocks - len(blocks)
        if item.mod_score >= 2.5 and strong_left <= 1:
            # Single dominant anomalous module: allow whole-layer coverage up to 90% of budget.
            slot_cap = remaining if whole_numel <= remaining else min(remaining, int(remaining * 0.90))
        elif item.mod_score >= 2.5 and strong_left >= 2:
            # Multiple simultaneous anomalous modules: share budget equitably across strong faults.
            slot_cap = min(remaining, max(remaining // strong_left, int(remaining * 0.48)))
        else:
            slot_cap = remaining if slots_left == 1 else min(remaining, max(remaining // slots_left, int(remaining * 0.40)))
        if item.mod_score >= 2.5:
            strong_left = max(0, strong_left - 1)

        max_ch = min(c_out, slot_cap // per_ch)
        if max_ch < 1:
            max_ch = min(c_out, remaining // per_ch)
        if max_ch < 1:
            continue

        ch_scores = item.channel_score
        # Detect genuine subset-channel outliers strictly from log-RMS dispersion (not DC noise).
        disp_c = np.abs(item.signed_delta) if item.used_activation else ch_scores
        med_d = float(np.median(disp_c)) if len(disp_c) else 0.0
        outlier_mask = disp_c >= max(OUTLIER_LOG_DEV_MIN, 2.0 * med_d)
        n_out = int(np.sum(outlier_mask))

        # Split up to MAX_SPLIT_MODULES modules ONLY when a genuine multi-channel subset outlier exists
        # (never fragment a uniform whole-layer fault over a single stray channel).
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
                        tensor_name=tgt.tensor_name,
                        shape=tgt.shape,
                        indices=out_ids,
                        label=f"{tgt.module_name}[outliers:{len(out_chs)}/{c_out}]",
                        hint=hint_out,
                        priority=item.mod_score + 0.5,
                    )
                )
                remaining -= len(out_ids)
                used_tensors.add(tgt.tensor_name)
                splits_used += 1

                # Complement block for remaining channels if budget permits.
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
                                tensor_name=tgt.tensor_name,
                                shape=tgt.shape,
                                indices=rest_ids,
                                label=f"{tgt.module_name}[rest:{len(sel_rest)}/{c_out}]",
                                hint=hint_rest,
                                priority=item.mod_score,
                            )
                        )
                        remaining -= len(rest_ids)
                continue

        # Single block for this module (whole tensor if it fits, else top channels).
        if max_ch >= c_out:
            ids = np.arange(int(np.prod(tgt.shape)), dtype=np.int32)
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
                    tensor_name=tgt.tensor_name,
                    shape=tgt.shape,
                    indices=ids,
                    label=lbl,
                    hint=hint_val,
                    priority=item.mod_score,
                )
            )
            remaining -= len(ids)
            used_tensors.add(tgt.tensor_name)

    return blocks


# ---------------------------------------------------------------------------
# Coupled Block Adapter (Disjoint Internal Blocks + Zero-Extra-Edit Parent Coupling)
# ---------------------------------------------------------------------------


class CoupledBlockAdapter:
    """Maps low-dimensional x in R^d to sparse weight edits within budget."""

    def __init__(
        self,
        blocks: list[IndexBlock],
        originals: dict[str, np.ndarray],
        seed: int,
        base_ctx: dict | None = None,
    ):
        self.blocks = list(blocks)
        self.base_ctx = dict(base_ctx) if base_ctx else {}
        self.has_coupling = bool(self.base_ctx)
        self.coupling_idx = len(self.blocks) if self.has_coupling else -1
        self.dim = len(self.blocks) + (1 if self.has_coupling else 0)

        self.lo = np.full(self.dim, BOX_MIN, dtype=np.float64)
        self.hi = np.full(self.dim, BOX_MAX, dtype=np.float64)
        if self.has_coupling:
            self.lo[self.coupling_idx] = COUPLING_MIN
            self.hi[self.coupling_idx] = COUPLING_MAX

        rng = np.random.default_rng(int(seed) + 42042)
        self._block_orig: list[np.ndarray] = []
        self._block_zero_dir: list[np.ndarray] = []
        self._tensor_dtype: dict[str, np.dtype] = {}
        for blk in self.blocks:
            arr = originals[blk.tensor_name]
            self._tensor_dtype[blk.tensor_name] = arr.dtype
            vals = arr.ravel()[blk.indices].astype(np.float32, copy=True)
            self._block_orig.append(vals)
            # Additive fallback only for exact-zero entries (e.g. zeroed bias/erased weights).
            zdir = (rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=len(vals)) * ZERO_BLOCK_SCALE)
            self._block_zero_dir.append(zdir)

        self._ctx_orig: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.dtype]] = {}
        for name, (ids, vals) in self.base_ctx.items():
            arr = originals[name]
            orig_sub = arr.ravel()[ids].astype(np.float32, copy=True)
            delta = vals.astype(np.float32) - orig_sub
            self._ctx_orig[name] = (ids, orig_sub, delta, arr.dtype)

    def clip(self, x: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(x, dtype=np.float64), self.lo, self.hi)

    def initial_hint(self) -> np.ndarray:
        h = np.zeros(self.dim, dtype=np.float64)
        for i, blk in enumerate(self.blocks):
            h[i] = blk.hint
        return self.clip(h)

    def to_edits(self, x: np.ndarray) -> dict | None:
        xv = np.asarray(x, dtype=np.float64)
        if xv.shape != (self.dim,) or not np.isfinite(xv).all():
            return None
        xv = self.clip(xv)

        by_tensor: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        for i, blk in enumerate(self.blocks):
            xi = float(xv[i])
            if abs(xi) < 1e-12:
                continue
            orig_sub = self._block_orig[i]
            alpha = 1.0 + xi
            zero_mask = orig_sub == 0.0
            new_sub = np.where(zero_mask, xi * self._block_zero_dir[i], orig_sub * alpha)
            new_sub = np.clip(new_sub, -SAFE_CLIP_BOUND, SAFE_CLIP_BOUND).astype(self._tensor_dtype[blk.tensor_name])
            by_tensor.setdefault(blk.tensor_name, []).append((blk.indices, orig_sub, new_sub))

        edits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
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
                edits[name] = (ids[changed].astype(np.int32), new_sub[changed])

        if self.has_coupling:
            xc = float(xv[self.coupling_idx])
            scale = 1.0 + xc
            if abs(scale) > 1e-12:
                for name, (ids, orig_sub, delta, dtype) in self._ctx_orig.items():
                    new_sub = np.clip(orig_sub + scale * delta, -SAFE_CLIP_BOUND, SAFE_CLIP_BOUND).astype(dtype)
                    changed = new_sub != orig_sub
                    if np.any(changed):
                        edits[name] = (ids[changed].astype(np.int32), new_sub[changed])

        return edits


# ---------------------------------------------------------------------------
# Stage 2: Scalar-Only 2D Subspace Approximate Hessian ZO (ZO-SAH, arXiv:2507.06125)
# ---------------------------------------------------------------------------


def fit_zosah_2d_step(
    theta_pts: np.ndarray,
    f_vals: np.ndarray,
    f0: float,
    g_hat: np.ndarray,
    step_cap: float,
    radius: float,
    kappa: float = ZOSAH_KAPPA,
    ridge: float = ZOSAH_RIDGE,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """ZO-SAH 2D quadratic Hessian fit (Eq. 5-6) and regularized Newton ascent step (Sec. 4).

    Maximizes f(theta) near theta = 0 (equivalent to minimizing -f with Hessian -A):
      - Scale-normalizes objective differences so `kappa = 0.1` is metric-scale invariant.
      - Solves (Phi^T W Phi + ridge * I_3) h = Phi^T W q for A = [[h0, h1], [h1, h2]].
      - Eigendecomposes -A = sum_i lam_i e_i e_i^T, replaces lam_i -> max(|lam_i|, kappa),
        and computes Delta_theta = H_bar^{-1} g_hat, clamped to ||Delta_theta||_2 <= step_cap.
    Returns (delta_theta, A_normalized, used_hessian).
    """
    g = np.asarray(g_hat, dtype=np.float64).reshape(2)
    pts = np.asarray(theta_pts, dtype=np.float64).reshape(-1, 2)
    fv = np.asarray(f_vals, dtype=np.float64).reshape(-1)
    g_norm = float(np.linalg.norm(g))
    if g_norm < 1e-12:
        return np.zeros(2, dtype=np.float64), np.zeros((2, 2), dtype=np.float64), False

    r = max(float(radius), 1e-3)
    diffs = fv - float(f0)
    f_scale = max(float(np.max(np.abs(diffs))) if len(diffs) else 0.0, g_norm * r, 1e-9)
    # Dimensionless coordinates u = theta / r make kappa=0.1 invariant to both metric and radius scale.
    gn = (g * r) / f_scale

    if len(pts) < 3:
        step = (gn / max(float(np.linalg.norm(gn)), 1e-12)) * min(step_cap, r)
        return step, np.zeros((2, 2), dtype=np.float64), False

    u = pts / r
    u1, u2 = u[:, 0], u[:, 1]
    phi = np.column_stack([0.5 * u1 * u1, u1 * u2, 0.5 * u2 * u2])
    q = (diffs / f_scale) - (u @ gn)

    # Distance weighting prioritizes local curvature around the current incumbent.
    w = 1.0 / (1.0 + u1 * u1 + u2 * u2)
    gram = (phi.T * w) @ phi
    gram.flat[::4] += ridge
    rhs = (phi.T * w) @ q
    try:
        h = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        step = (gn / max(float(np.linalg.norm(gn)), 1e-12)) * min(step_cap, r)
        return step, np.zeros((2, 2), dtype=np.float64), False

    if not np.isfinite(h).all():
        step = (gn / max(float(np.linalg.norm(gn)), 1e-12)) * min(step_cap, r)
        return step, np.zeros((2, 2), dtype=np.float64), False

    # A is the dimensionless Hessian of f (maximization); loss Hessian is H_loss = -A.
    a_mat = np.array([[h[0], h[1]], [h[1], h[2]]], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(-a_mat)
    # ZO-SAH Sec. 4: absolute-eigenvalue + clipping regularization bar_lam = max(|lam|, kappa).
    bar_lam = np.maximum(np.abs(eigvals), kappa)
    proj = eigvecs.T @ gn
    delta_u = eigvecs @ (proj / bar_lam)
    if not np.isfinite(delta_u).all() or float(np.dot(delta_u, gn)) <= 0.0:
        delta_u = gn
    delta = delta_u * r

    d_norm = float(np.linalg.norm(delta))
    if d_norm > step_cap and d_norm > 1e-12:
        delta = delta * (step_cap / d_norm)
    return delta, a_mat, True


def screening_guard_accepts(
    gain: float,
    se: float,
    parent_gain: float,
    parent_se: float,
    has_parent: bool,
    is_composed: bool,
) -> bool:
    """Strict scalar paired-SE guard protecting intact controls and strong parent leaders."""
    if not (math.isfinite(gain) and math.isfinite(se)) or gain <= 0.0 or se < 0.0:
        return False
    if not has_parent:
        if se == 0.0:
            return gain > 1e-6
        return gain > EMPTY_LEADER_Z_MIN * se

    if is_composed:
        margin = max(COMPOSED_REL_GAIN_MIN * abs(parent_gain), COMPOSED_SE_GAIN_MULT * max(se, parent_se), 1e-6)
        z_ok = (gain > 1e-6) if se == 0.0 else (gain > COMPOSED_Z_MIN * se)
        return z_ok and (gain > parent_gain + margin)

    margin = max(STANDALONE_REL_GAIN_MIN * abs(parent_gain), STANDALONE_SE_GAIN_MULT * max(se, parent_se), 1e-6)
    z_ok = (gain > 1e-6) if se == 0.0 else (gain > STANDALONE_Z_MIN * se)
    return z_ok and (gain > parent_gain + margin)


def _scalar_zosah_search(
    ep,
    adapter: CoupledBlockAdapter,
    seed: int,
    confirm_reserve: int,
    f_init: float,
    se_init: float,
) -> dict:
    """Run scalar-only ZO-SAH optimization on `ep.screen` inside remaining call budget."""
    d = adapter.dim
    rng = np.random.default_rng(int(seed) + 99042)
    x_inc = np.zeros(d, dtype=np.float64)
    f_inc = float(f_init)
    se_inc = float(se_init)
    best_edits = adapter.to_edits(x_inc) or {}

    # Canonical edit cache -> (gain, se) and coordinate history -> [(x, f)].
    edit_cache: dict[str, tuple[float, float]] = {edits_digest(best_edits): (f_inc, se_inc)}
    coord_history: list[tuple[np.ndarray, float]] = [(x_inc.copy(), f_inc)]

    stats = {
        "eval_calls": 0,
        "cache_hits": 0,
        "axis_probes": 0,
        "landmark_probes": 0,
        "zosah_steps": 0,
        "zosah_accepts": 0,
        "ties": 0,
    }

    def remaining_calls() -> int:
        return max(0, ep.cap - confirm_reserve - ep.passes)

    def eval_point(x_vec: np.ndarray, tag: str) -> tuple[float, float, bool] | None:
        """Evaluate scalar paired gain on `ep.screen`. Returns (gain, se, improved)."""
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
        coord_history.append((xc.copy(), g_val))
        _safe_log(ep, "zosah_screen", tag=tag, gain=g_val, se=se_val, edited=edits_size(edits))
        improved = g_val > f_inc + 1e-12
        if improved:
            x_inc = xc.copy()
            f_inc = g_val
            se_inc = se_val
            best_edits = edits
        return g_val, se_val, improved

    # Phase A: Optional 1-call analytical counter-scale warm-start from localization hints.
    h0 = adapter.initial_hint()
    if float(np.linalg.norm(h0)) > 1e-6 and remaining_calls() >= 2:
        eval_point(h0, "hint_warmstart")

    # Phase B: Axis discovery + discrete fault-landmark cascade + cache population.
    axis_grad = np.zeros(d, dtype=np.float64)
    axis_sens = np.zeros(d, dtype=np.float64)
    axis_radius = np.full(d, ZOSAH_INIT_RADIUS, dtype=np.float64)

    # Probe internal blocks in priority order, plus parent coupling axis if present.
    scan_order = list(range(d))
    for j in scan_order:
        if remaining_calls() < 1 or _time_remaining(ep) < TIME_RESERVE_CALL_SEC:
            break
        base_x = x_inc.copy()
        base_f = f_inc
        rad = float(axis_radius[j])

        # Try negative probe first for internal blocks (gain reduction / excision / sign flip
        # are the most frequent directions), positive first for coupling axis.
        signs = (-1.0, 1.0) if j != adapter.coupling_idx else (1.0, -1.0)
        f_neg = None
        f_pos = None
        x_neg = None
        x_pos = None

        for sgn in signs:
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
                f_neg, x_neg = res[0], cand[j]
            else:
                f_pos, x_pos = res[0], cand[j]

        # Flat-tie check for discrete metrics: widen probe once if both sides tied identically.
        if (
            f_neg is not None
            and f_pos is not None
            and abs(f_neg - base_f) < 1e-12
            and abs(f_pos - base_f) < 1e-12
        ):
            stats["ties"] += 1
            axis_radius[j] = min(ZOSAH_MAX_RADIUS, rad * ZOSAH_TIE_EXPAND)
            if remaining_calls() >= 2 and j != adapter.coupling_idx:
                cand_ex = base_x.copy()
                cand_ex[j] = -1.0
                res_ex = eval_point(cand_ex, f"axis_{j}_tie_excise")
                stats["landmark_probes"] += 1
                if res_ex is not None and res_ex[0] > base_f + 1e-12:
                    f_neg, x_neg = res_ex[0], -1.0

        # Estimate 1D slope & sensitivity from evaluated axis points.
        if f_pos is not None and f_neg is not None and abs(x_pos - x_neg) > 1e-8:
            axis_grad[j] = (f_pos - f_neg) / (x_pos - x_neg)
            axis_sens[j] = max(abs(f_pos - base_f), abs(f_neg - base_f))
        elif f_neg is not None and abs(x_neg - base_x[j]) > 1e-8:
            axis_grad[j] = (f_neg - base_f) / (x_neg - base_x[j])
            axis_sens[j] = abs(f_neg - base_f)
        elif f_pos is not None and abs(x_pos - base_x[j]) > 1e-8:
            axis_grad[j] = (f_pos - base_f) / (x_pos - base_x[j])
            axis_sens[j] = abs(f_pos - base_f)

        # Targeted 1-2 call fault-landmark cascade when negative or strong positive slope appears.
        if j != adapter.coupling_idx and remaining_calls() >= 1:
            if f_neg is not None and f_neg > base_f + 1e-12:
                # Excision (alpha = 0)
                cand_ex = x_inc.copy()
                cand_ex[j] = -1.0
                res_ex = eval_point(cand_ex, f"landmark_{j}_excise")
                stats["landmark_probes"] += 1
                # Sign-flip (alpha = -1) if excision helped or negative slope remains strong
                if remaining_calls() >= 1 and (
                    (res_ex is not None and res_ex[0] >= f_neg - 1e-12)
                    or (f_pos is not None and f_neg > f_pos + 1e-6)
                ):
                    cand_sf = x_inc.copy()
                    cand_sf[j] = -2.0
                    eval_point(cand_sf, f"landmark_{j}_signflip")
                    stats["landmark_probes"] += 1
            elif f_pos is not None and f_pos > base_f + 1e-12 and remaining_calls() >= 1:
                # Strong gain attenuation recovery (alpha = 4.0)
                cand_b4 = x_inc.copy()
                cand_b4[j] = 3.0
                eval_point(cand_b4, f"landmark_{j}_boost4")
                stats["landmark_probes"] += 1

    # Phase C: 2D Subspace Approximate Hessian ZO-SAH loop (arXiv:2507.06125, Alg. 1).
    if d >= 2 and remaining_calls() >= 2:
        # Rank coordinates by measured scalar sensitivity, breaking ties by localization priority.
        priorities = np.array([b.priority for b in adapter.blocks] + ([0.0] if adapter.has_coupling else []))
        ranked_axes = sorted(range(d), key=lambda idx: (-axis_sens[idx], -priorities[idx], idx))

        # Construct ordered list of 2D subspaces W_j = span(e_a, e_b):
        # Prioritize (top internal block, coupling) when composing, plus top active internal pairs.
        subspace_pairs: list[tuple[int, int]] = []
        if adapter.has_coupling:
            top_int = [idx for idx in ranked_axes if idx != adapter.coupling_idx]
            if top_int:
                subspace_pairs.append((top_int[0], adapter.coupling_idx))
        for i_pos in range(len(ranked_axes)):
            for k_pos in range(i_pos + 1, len(ranked_axes)):
                pair = (ranked_axes[i_pos], ranked_axes[k_pos])
                if pair not in subspace_pairs and (pair[1], pair[0]) not in subspace_pairs:
                    subspace_pairs.append(pair)
                if len(subspace_pairs) >= 6:
                    break
            if len(subspace_pairs) >= 6:
                break

        pair_ptr = 0
        steps_in_pair = 0
        delta_k = ZOSAH_INIT_RADIUS

        while remaining_calls() >= 2 and _time_remaining(ep) >= TIME_RESERVE_CALL_SEC and subspace_pairs:
            a, b = subspace_pairs[pair_ptr % len(subspace_pairs)]
            center = x_inc.copy()
            f_center = f_inc

            # Gather cached evaluations lying in the exact 2D affine slice center + span(e_a, e_b).
            def slice_points(c_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                pts_2d, vals_2d = [], []
                for xh, fh in coord_history:
                    diff = xh - c_vec
                    # Zero outside {a, b}
                    if all(abs(diff[k]) < 1e-9 for k in range(d) if k != a and k != b):
                        if abs(diff[a]) + abs(diff[b]) > 1e-8:
                            pts_2d.append([diff[a], diff[b]])
                            vals_2d.append(fh)
                if not pts_2d:
                    return np.empty((0, 2), dtype=np.float64), np.empty((0,), dtype=np.float64)
                return np.asarray(pts_2d, dtype=np.float64), np.asarray(vals_2d, dtype=np.float64)

            # 1. Estimate 2D subspace gradient g_hat via finite differences (reusing cache if near).
            g_hat = np.zeros(2, dtype=np.float64)
            step_evals_tied = True
            for local_idx, coord in enumerate((a, b)):
                pts_s, vals_s = slice_points(center)
                # Look for an existing pure-axis point in the slice within [0.15*delta_k, 2.0*delta_k].
                other = 1 - local_idx
                axis_mask = (np.abs(pts_s[:, other]) < 1e-8) & (np.abs(pts_s[:, local_idx]) >= 0.15 * delta_k) & (np.abs(pts_s[:, local_idx]) <= 2.2 * delta_k) if len(pts_s) else np.array([], dtype=bool)
                if len(pts_s) and np.any(axis_mask):
                    sub_t = pts_s[axis_mask, local_idx]
                    sub_f = vals_s[axis_mask]
                    # Prefer central difference if both + and - exist, else nearest forward/backward diff.
                    pos_m = sub_t > 0
                    neg_m = sub_t < 0
                    if np.any(pos_m) and np.any(neg_m):
                        ip = int(np.argmin(np.abs(sub_t[pos_m] - delta_k)))
                        ineg = int(np.argmin(np.abs(sub_t[neg_m] + delta_k)))
                        tp, fp = float(sub_t[pos_m][ip]), float(sub_f[pos_m][ip])
                        tn, fn = float(sub_t[neg_m][ineg]), float(sub_f[neg_m][ineg])
                        g_hat[local_idx] = (fp - fn) / (tp - tn)
                        if abs(fp - f_center) > 1e-12 or abs(fn - f_center) > 1e-12:
                            step_evals_tied = False
                    else:
                        ib = int(np.argmin(np.abs(np.abs(sub_t) - delta_k)))
                        tb, fb = float(sub_t[ib]), float(sub_f[ib])
                        g_hat[local_idx] = (fb - f_center) / tb
                        if abs(fb - f_center) > 1e-12:
                            step_evals_tied = False
                elif remaining_calls() >= 2:
                    sgn = -1.0 if axis_grad[coord] < 0 else 1.0
                    cand = center.copy()
                    cand[coord] = float(np.clip(center[coord] + sgn * delta_k, adapter.lo[coord], adapter.hi[coord]))
                    if abs(cand[coord] - center[coord]) < 1e-6:
                        cand[coord] = float(np.clip(center[coord] - sgn * delta_k, adapter.lo[coord], adapter.hi[coord]))
                    res = eval_point(cand, f"zosah_fd_{a}_{b}_c{coord}")
                    if res is not None and abs(cand[coord] - center[coord]) > 1e-8:
                        g_hat[local_idx] = (res[0] - f_center) / (cand[coord] - center[coord])
                        if abs(res[0] - f_center) > 1e-12:
                            step_evals_tied = False

            # 2. Ensure at least one off-axis cross-interaction point for the 3x3 Hessian fit.
            pts_s, vals_s = slice_points(center)
            has_cross = bool(len(pts_s) and np.any((np.abs(pts_s[:, 0]) > 1e-6) & (np.abs(pts_s[:, 1]) > 1e-6)))
            if not has_cross and remaining_calls() >= 2:
                sa = -1.0 if (g_hat[0] < 0 or (g_hat[0] == 0 and axis_grad[a] < 0)) else 1.0
                sb = -1.0 if (g_hat[1] < 0 or (g_hat[1] == 0 and axis_grad[b] < 0)) else 1.0
                cross = center.copy()
                cross[a] = float(np.clip(center[a] + sa * delta_k, adapter.lo[a], adapter.hi[a]))
                cross[b] = float(np.clip(center[b] + sb * delta_k, adapter.lo[b], adapter.hi[b]))
                res_c = eval_point(cross, f"zosah_cross_{a}_{b}")
                if res_c is not None and abs(res_c[0] - f_center) > 1e-12:
                    step_evals_tied = False
                pts_s, vals_s = slice_points(center)

            # Keep (center, f_center, g_hat, pts_s) mutually consistent for the quadratic fit.
            # If gradient vanished identically, expand on ties or switch 2D subspace.
            if float(np.linalg.norm(g_hat)) < 1e-12:
                if step_evals_tied:
                    stats["ties"] += 1
                    delta_k = min(ZOSAH_MAX_RADIUS, delta_k * ZOSAH_TIE_EXPAND)
                pair_ptr += 1
                steps_in_pair = 0
                if pair_ptr >= len(subspace_pairs) * 2:
                    break
                continue

            # 3. Fit ZO-SAH 2D quadratic Hessian and evaluate regularized Newton step.
            step_cap = min(2.2 * delta_k, 2.5)
            d_theta, _, used_h = fit_zosah_2d_step(
                pts_s, vals_s, f_center, g_hat, step_cap=step_cap, radius=delta_k
            )
            if float(np.linalg.norm(d_theta)) < 1e-6 or remaining_calls() < 1:
                pair_ptr += 1
                steps_in_pair = 0
                continue

            trial = center.copy()
            trial[a] = float(np.clip(center[a] + d_theta[0], adapter.lo[a], adapter.hi[a]))
            trial[b] = float(np.clip(center[b] + d_theta[1], adapter.lo[b], adapter.hi[b]))
            res_step = eval_point(trial, f"zosah_newton_{a}_{b}")
            stats["zosah_steps"] += 1

            if res_step is not None and res_step[2]:
                stats["zosah_accepts"] += 1
                delta_k = min(ZOSAH_MAX_RADIUS, delta_k * ZOSAH_EXPAND)
                steps_in_pair += 1
                if steps_in_pair >= ZOSAH_SWITCH_PERIOD:
                    pair_ptr += 1
                    steps_in_pair = 0
            else:
                # Try damped half-step if Newton overshot, else contract & switch subspace.
                improved_half = False
                if used_h and remaining_calls() >= 1:
                    half = center.copy()
                    half[a] = float(np.clip(center[a] + 0.45 * d_theta[0], adapter.lo[a], adapter.hi[a]))
                    half[b] = float(np.clip(center[b] + 0.45 * d_theta[1], adapter.lo[b], adapter.hi[b]))
                    res_h = eval_point(half, f"zosah_half_{a}_{b}")
                    if res_h is not None and res_h[2]:
                        stats["zosah_accepts"] += 1
                        improved_half = True
                if not improved_half:
                    delta_k = max(ZOSAH_MIN_RADIUS, delta_k * ZOSAH_CONTRACT)
                    pair_ptr += 1
                    steps_in_pair = 0
                else:
                    steps_in_pair += 1
                    if steps_in_pair >= ZOSAH_SWITCH_PERIOD:
                        pair_ptr += 1
                        steps_in_pair = 0
                if pair_ptr >= len(subspace_pairs) * 3 and delta_k <= ZOSAH_MIN_RADIUS + 1e-9:
                    break

    elif d == 1 and remaining_calls() >= 1:
        # 1D fallback quadratic Newton polish if only 1 localized block fits in the edit cap.
        pts_1d = [xh[0] - x_inc[0] for xh, _ in coord_history if abs(xh[0] - x_inc[0]) > 1e-8]
        vals_1d = [fh for xh, fh in coord_history if abs(xh[0] - x_inc[0]) > 1e-8]
        if len(pts_1d) >= 2 and abs(axis_grad[0]) > 1e-12:
            t = np.asarray(pts_1d, dtype=np.float64)
            y = np.asarray(vals_1d, dtype=np.float64) - f_inc
            scale = max(float(np.max(np.abs(y))), abs(axis_grad[0]) * 0.5, 1e-9)
            gn = axis_grad[0] / scale
            q = (y / scale) - t * gn
            a11 = float(np.dot(0.5 * t * t, q) / max(float(np.dot(0.5 * t * t, 0.5 * t * t)) + ZOSAH_RIDGE, 1e-12))
            step = float(np.clip(gn / max(abs(-a11), ZOSAH_KAPPA), -1.5, 1.5))
            cand = np.array([np.clip(x_inc[0] + step, adapter.lo[0], adapter.hi[0])], dtype=np.float64)
            eval_point(cand, "zosah_1d_newton")

    return {
        "x": x_inc,
        "gain": f_inc,
        "se": se_inc,
        "edits": best_edits,
        "stats": stats,
    }


def zosah_refine(ep, seed: int, confirm_reserve: int = 1) -> bool:
    """Residual-budget Stage 1 (BLINK-Shift Localization) + Stage 2 (Scalar ZO-SAH)."""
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

    # Variable-length audio safety: 1 example per read half prevents cross-utterance length
    # mismatch in engine.py's 3D channel_stats accumulator.
    dev_fields = ep.info.get("dev_fields", {})
    if "lengths" in dev_fields or ep.objective in ("asr", "audio_reconstruction"):
        n_diag = 2
    elif ep.objective in ("segmentation", "depth", "reconstruction", "denoising"):
        n_diag = min(len(ep.fit), 16)
    else:
        n_diag = min(len(ep.fit), 32)
    if n_diag < 2:
        return False

    fit_sub = np.asarray(spread(ep.fit, n_diag), dtype=int)
    half_a, half_b = fit_sub[::2], fit_sub[1::2]
    if len(half_a) == 0 or len(half_b) == 0:
        return False

    # 2 charged `fit` channel_stats reads on the original damaged checkpoint.
    ep.install({})
    mod_names = [t.module_name for t in targets]
    try:
        pack_a = ep.call(
            dict(type="read", model="original", modules=mod_names, module_inputs=True, outputs=False, reduce="channel_stats"),
            half_a,
            reserve=confirm_reserve,
        )[1]
        pack_b = ep.call(
            dict(type="read", model="original", modules=mod_names, module_inputs=True, outputs=False, reduce="channel_stats"),
            half_b,
            reserve=confirm_reserve,
        )[1]
    except Exception:
        return False

    scored = score_blink_shift_localization(targets, pack_a, pack_b, ep.orig)
    if not scored:
        return False

    has_parent = bool(ep.leader)
    parent_gain = float(ep.best[0]) if has_parent else 0.0
    parent_se = float(getattr(ep, "best_se", 0.0)) if has_parent else 0.0
    parent_used = edits_size(ep.leader) if has_parent else 0
    free_after_parent = ep.limit - parent_used

    is_composed = has_parent and free_after_parent >= max(64, int(0.20 * ep.limit))
    if is_composed:
        base_ctx = ep.leader
        block_budget = free_after_parent
        excluded = set(ep.leader.keys())
        max_blocks = MAX_LOCALIZED_BLOCKS - 1  # Reserve 1 coordinate for parent coupling.
        f_init, se_init = parent_gain, parent_se
    else:
        base_ctx = {}
        block_budget = ep.limit
        excluded = set()
        max_blocks = MAX_LOCALIZED_BLOCKS
        f_init, se_init = 0.0, 0.0

    blocks = allocate_localized_blocks(scored, block_budget, excluded, max_blocks=max_blocks)
    if not blocks:
        return False

    orig_tensors = {name: ep.orig(name) for name in ({b.tensor_name for b in blocks} | set(base_ctx.keys()))}
    adapter = CoupledBlockAdapter(blocks, orig_tensors, seed=seed, base_ctx=base_ctx)

    _safe_log(
        ep,
        "zosah_start",
        mode="composed" if is_composed else "standalone",
        dim=adapter.dim,
        blocks=[b.label for b in blocks],
        top_mod_score=scored[0].mod_score,
        remaining_budget=ep.cap - confirm_reserve - ep.passes,
    )

    result = _scalar_zosah_search(
        ep, adapter, seed=seed, confirm_reserve=confirm_reserve, f_init=f_init, se_init=se_init
    )
    cand_edits = result["edits"]
    cand_gain = float(result["gain"])
    cand_se = float(result["se"])
    accepted_screen = bool(
        cand_edits
        and edits_size(cand_edits) <= ep.limit
        and screening_guard_accepts(
            cand_gain, cand_se, parent_gain, parent_se, has_parent=has_parent, is_composed=is_composed
        )
    )

    _safe_log(
        ep,
        "zosah_finish",
        mode="composed" if is_composed else "standalone",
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
        ep.name = "zosah " + ("composed" if is_composed else "standalone")
        ep.leader = cand_edits
        return True
    return False


# ---------------------------------------------------------------------------
# Complete Round 00042 Entry Pipeline (Frozen Parent Moment+Margin + ZO-SAH)
# ---------------------------------------------------------------------------


def run_round_00042(api, seed: int = 1, max_passes: int = MAX_PASSES_HARD) -> dict:
    """Run frozen parent `moment-zo` verbatim, then residual-budget BLINK-Shift + ZO-SAH."""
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
        """Parent Episode subclass recording paired SE safely for screening guard."""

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
        "round_00042_config",
        method="moment_plus_blink_shift_zosah",
        track="structure_informed_zo",
        primary_sources=[
            "https://arxiv.org/abs/2507.06125",
            "https://arxiv.org/abs/2609.06781",
        ],
        max_localized_blocks=MAX_LOCALIZED_BLOCKS,
        zosah_kappa=ZOSAH_KAPPA,
        zosah_switch_period=ZOSAH_SWITCH_PERIOD,
        zosah_radius_bounds=[ZOSAH_MIN_RADIUS, ZOSAH_MAX_RADIUS],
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

        # --- Round 00042 single change: Residual-budget BLINK-Shift + ZO-SAH ---
        confirm_reserve = (
            max(1, (len(ep.check) + 383) // 384)
            if getattr(ep, "shot_quality", 0) > max(ep.best[0], 0)
            else 1
        )
        zosah_refine(ep, seed=seed, confirm_reserve=confirm_reserve)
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
