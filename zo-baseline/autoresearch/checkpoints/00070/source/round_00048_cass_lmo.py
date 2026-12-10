"""Round 00048 challenger: CASS Contribution-Aware Localization & Delta Filtering + Parameter-Free AdaNAGED (l_inf-LMO) ZO.

Single coherent change on top of frozen parent `baselines/zo/moment-zo.pyz`:
Preserves all 18 parent modules and the entire parent interface, BN moment/margin, structural,
and head-refit pipeline verbatim. Whenever >= 4 pre-confirmation forward passes remain inside
the hard 49-call ceiling, runs one residual-budget refinement stage unifying two fresh 2026
primary sources:

  1. CASS — Contribution-Aware Structured Sparsity (Li et al., arXiv:2609.34184v1, Sec. 3.2 Eq. 3
     & Sec. 4.1-4.2; BF16-rounding precision control per Aluguvelly, arXiv:2611.23615):
     - (a) Residual-State CASS Localization (0-call BF16-invariant static scan + 2-call `fit`
       `channel_stats` reads with `ep.leader` installed when non-empty): computes input-to-output
       log-RMS gain, first-onset CASS contribution & output log-RMS dispersion innovation,
       first-onset layer DC mean-shift innovation, peer-role weight log-RMS shift, and active-input
       exact-zero column erasure across Conv1d/Conv1D/Conv2d/Linear/Norm/weight-norm modules.
     - (b) CASS Structured Delta Filtering for budget-heavy parent leaders (`size(ep.leader) > 55%`
       of `ep.limit`, as on bert/chemberta/gpt-2): scores each touched structural slice (columns
       or rows) of `tau = W_leader - W_0` by its CASS functional contribution `||tau_g||_2 * s_g^act`,
       partitioning `ep.leader` into `tau_core` (<= 55% of `ep.limit`) and `tau_tail`. Unlocks
       BOTH 0-extra-edit in-place leader denoising/rescaling AND joint composition of `tau_core`
       with localized internal fault repairs inside the freed >= 45% edit cap.
  2. AdaNAGED / ZO-LMO — Parameter-Free Non-Euclidean l_inf-LMO Zeroth-Order Optimization
     (Bystrov, Medyakov, Bylinkin & Beznosikov, arXiv:2606.14970v2, Sec. 3-4 Eq. 5-6):
     - Operates strictly on scalar paired screening gains (`evaluate(model="both")` on `ep.screen`,
       cached by canonical edit SHA-256 digest) over box-constrained coordinates x in B subset R^d.
     - Uses l_inf Linear Minimization Oracle steps `lmo(g) = +gamma_t * sign(m_t)` with
       parameter-free step radius `gamma_t = gamma_0 / sqrt(1 + S_t)` adapted from trajectory
       local smoothness estimates `L_t = ||g_t - g_{t-1}||_1 / ||x_t - x_{t-1}||_inf` in the
       exact `(l_inf, l_1)` dual norm pair, paired with discrete fault landmarks (excision alpha=0,
       sign-flip alpha=-1, boost alpha=4) and flat-tie smoothing-radius expansion.
  3. Strict scalar paired-SE screening guard protecting intact controls and strong parent
     leaders, followed by the parent's unmodified single locked > 2*SE confirmation on
     untouched `ep.check`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re

import numpy as np


# Hard episode & safety bounds (identical frozen policy for every task).
MAX_PASSES_HARD = 49
SAFE_CLIP_BOUND = 9984.0  # Safe strictly below 1e4 even under bf16/fp16 rounding.
TIME_RESERVE_STAGE_SEC = 25.0
TIME_RESERVE_CALL_SEC = 14.0
MIN_RESIDUAL_BUDGET = 4

# Bounded static BF16-invariant scan for fast CPU execution on large checkpoints.
MAX_STATIC_TENSOR_NUMEL = 4_000_000
MAX_STATIC_TOTAL_NUMEL = 20_000_000
MAX_STATIC_MODULES = 180
MAX_READ_MODULES = 256

# CASS localization & structured delta filtering constants.
HEAVY_LEADER_FRAC = 0.55
CORE_CAP_FRAC = 0.55
CORE_RETENTION_MIN = 0.50
MAX_LOCALIZED_BLOCKS = 6
MAX_SPLIT_MODULES = 2
OUTLIER_LOG_DEV_MIN = 0.75
HINT_LOG_DEV_MIN = 0.65
ERASE_FRAC_MIN = 0.04
ERASE_FRAC_MAX = 0.85
ERASE_Z_MIN = 3.0

# Coordinate bounds: multiplier alpha = 1 + x in [-1.5, 5.0] covers sign-flip (-1),
# excision (0), and 0.25x -> 4.0x gain recovery (+4).
BOX_MIN = -2.5
BOX_MAX = 4.0
LEADER_MIN = -1.0
LEADER_MAX = 2.0

# AdaNAGED / ZO-LMO constants (Bystrov et al., arXiv:2606.14970v2, Sec. 3-4; fixed across tasks).
LMO_INIT_RADIUS = 0.65
LMO_MIN_RADIUS = 0.06
LMO_MAX_RADIUS = 1.80
LMO_GAMMA_INIT = 0.70
LMO_TIE_EXPAND = 1.60
LMO_MOMENTUM = 0.50
LMO_ACTIVE_FRAC = 0.05

# Scalar paired-SE screening guards against intact-control false positives and noisy swaps.
EMPTY_LEADER_Z_MIN = 2.25
COMPOSED_Z_MIN = 1.75
COMPOSED_REL_GAIN_MIN = 0.015
COMPOSED_SE_GAIN_MULT = 0.30
STANDALONE_Z_MIN = 2.00
STANDALONE_REL_GAIN_MIN = 0.05
STANDALONE_SE_GAIN_MULT = 0.50


@dataclass(frozen=True)
class ModuleTarget:
    """Parameterized module mapped to its editable weight tensor and channel axes."""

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
    """Reference-free CASS localization summary for one module."""

    target: ModuleTarget
    score: float
    z_gain: float
    z_disp: float
    z_dc: float
    z_w_rms: float
    z_erase: float
    log_gain: float
    out_log_dev: np.ndarray | None
    w_row_log_dev: np.ndarray | None
    has_erasure: bool


@dataclass(frozen=True)
class BlockSpec:
    """One strictly disjoint localized multiplicative weight block."""

    tensor_name: str
    flat_indices: np.ndarray  # int32 sorted unique indices
    log_dev_hint: float
    label: str


@dataclass(frozen=True)
class EvalOutcome:
    """Scalar paired screening outcome."""

    gain: float
    se: float
    nll_neg: float
    edited_count: int
    edits: dict[str, tuple[np.ndarray, np.ndarray]]
    label: str


def _safe_json_value(v):
    if isinstance(v, (float, np.floating)):
        fv = float(v)
        return fv if math.isfinite(fv) else None
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    return v


def _safe_log(ep, event: str, **details) -> None:
    clean = {k: _safe_json_value(v) for k, v in details.items()}
    ep.log(event, **clean)


def _edit_size(edits: dict[str, tuple[np.ndarray, np.ndarray]]) -> int:
    return sum(len(item[0]) for item in edits.values())


def _canonical_edit_digest(edits: dict[str, tuple[np.ndarray, np.ndarray]]) -> str:
    h = hashlib.sha256()
    for name in sorted(edits):
        idx, vals = edits[name]
        h.update(name.encode("utf-8"))
        h.update(b":")
        h.update(np.ascontiguousarray(idx, dtype=np.int32).tobytes())
        h.update(np.ascontiguousarray(vals, dtype=np.float32).tobytes())
    return h.hexdigest()


def _role_key(module_name: str, peer_group: str) -> str:
    return f"{peer_group}:{re.sub(r'(?<=\.)\d+(?=\.|$)', '#', module_name)}"


def _robust_z_by_group(values: np.ndarray, groups: list[str], fallback_groups: list[str]) -> np.ndarray:
    """Compute robust Median/MAD z-scores within peer-role groups (fallback to coarse group)."""
    n = len(values)
    z = np.zeros(n, dtype=np.float64)
    if n < 2:
        return z
    by_g: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        by_g.setdefault(g, []).append(i)
    by_fb: dict[str, list[int]] = {}
    for i, g in enumerate(fallback_groups):
        by_fb.setdefault(g, []).append(i)

    for i in range(n):
        v = values[i]
        if not np.isfinite(v):
            continue
        idxs = by_g[groups[i]]
        if len(idxs) < 3:
            idxs = by_fb[fallback_groups[i]]
        if len(idxs) < 3:
            idxs = list(range(n))
        peer_vals = values[idxs]
        peer_vals = peer_vals[np.isfinite(peer_vals)]
        if len(peer_vals) < 3:
            continue
        med = float(np.median(peer_vals))
        mad = 1.4826 * float(np.median(np.abs(peer_vals - med)))
        scale = max(mad, 0.08)
        z[i] = abs(float(v) - med) / scale
    return np.clip(z, 0.0, 12.0)


def _signed_robust_z_by_group(values: np.ndarray, groups: list[str], fallback_groups: list[str]) -> np.ndarray:
    """Upper-tail robust Median/MAD z-scores (positive anomalies only)."""
    n = len(values)
    z = np.zeros(n, dtype=np.float64)
    if n < 2:
        return z
    by_g: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        by_g.setdefault(g, []).append(i)
    by_fb: dict[str, list[int]] = {}
    for i, g in enumerate(fallback_groups):
        by_fb.setdefault(g, []).append(i)

    for i in range(n):
        v = values[i]
        if not np.isfinite(v):
            continue
        idxs = by_g[groups[i]]
        if len(idxs) < 3:
            idxs = by_fb[fallback_groups[i]]
        if len(idxs) < 3:
            idxs = list(range(n))
        peer_vals = values[idxs]
        peer_vals = peer_vals[np.isfinite(peer_vals)]
        if len(peer_vals) < 3:
            continue
        med = float(np.median(peer_vals))
        mad = 1.4826 * float(np.median(np.abs(peer_vals - med)))
        scale = max(mad, 0.08)
        z[i] = max(0.0, (float(v) - med) / scale)
    return np.clip(z, 0.0, 12.0)


def discover_module_targets(info: dict) -> list[ModuleTarget]:
    """Discover editable Conv/Linear/Conv1D/Norm/weight-norm modules from public model metadata."""
    shapes = {t["name"]: tuple(t["shape"]) for t in info["tensors"]}
    targets: list[ModuleTarget] = []
    seen_tensors: set[str] = set()

    for order, mod in enumerate(info["modules"]):
        name = mod["name"]
        mtype = mod["type"]
        if not name:
            continue
        w_direct = name + ".weight"
        w_orig0 = name + ".parametrizations.weight.original0"
        w_orig1 = name + ".parametrizations.weight.original1"

        is_wn = False
        if w_orig0 in shapes and w_orig1 in shapes:
            # Weight-normalized Conv/Linear: scaling original0 controls channel gain without cancellation.
            tname = w_orig0
            is_wn = True
        elif w_direct in shapes:
            tname = w_direct
        else:
            continue

        if tname in seen_tensors:
            continue
        shape = shapes[tname]
        if not shape or int(np.prod(shape)) < 2:
            continue

        if mtype == "Conv1D" and len(shape) == 2:
            # HuggingFace GPT-2 Conv1D stores weights transposed as (in_features, out_features).
            peer_group, out_axis, in_axis = "linear", 1, 0
        elif "Conv" in mtype and "Transpose" not in mtype and len(shape) >= 3:
            peer_group = "conv"
            out_axis = 0
            in_axis = None if is_wn else 1
        elif "Linear" in mtype and len(shape) == 2:
            peer_group = "linear"
            out_axis = 0
            in_axis = None if is_wn else 1
        elif ("Norm" in mtype or "Scale" in mtype) and len(shape) == 1:
            peer_group, out_axis, in_axis = "norm", 0, None
        else:
            continue

        seen_tensors.add(tname)
        targets.append(
            ModuleTarget(
                module_name=name,
                module_type=mtype,
                peer_group=peer_group,
                role_key=_role_key(name, peer_group),
                tensor_name=tname,
                shape=shape,
                out_axis=out_axis,
                in_axis=in_axis,
                is_weight_norm=is_wn,
                order=order,
            )
        )
    return targets


def _extract_rms_and_dc(pack: dict, key_prefix: str) -> tuple[np.ndarray | None, float, float, float]:
    """Return (channel_rms, scalar_log_rms, upper_log_disp, dc_shift) from channel_stats."""
    mk, vk = key_prefix + ":mean", key_prefix + ":var"
    if mk not in pack or vk not in pack:
        return None, float("nan"), float("nan"), float("nan")
    mu = np.asarray(pack[mk], dtype=np.float64).ravel()
    var = np.maximum(np.asarray(pack[vk], dtype=np.float64).ravel(), 0.0)
    if mu.size == 0 or not (np.isfinite(mu).all() and np.isfinite(var).all()):
        return None, float("nan"), float("nan"), float("nan")
    rms = np.sqrt(mu * mu + var + 1e-12)
    scalar_rms = float(np.sqrt(np.mean(mu * mu + var) + 1e-12))
    log_rms = np.log(rms + 1e-6)
    if rms.size >= 4:
        disp = float(np.quantile(log_rms, 0.90) - np.median(log_rms))
    else:
        disp = 0.0
    sd = np.sqrt(var)
    sd_floor = max(0.25 * float(np.median(sd)), 1e-5)
    dc = float(np.mean(np.abs(mu) / np.maximum(sd, sd_floor)))
    return rms, math.log(scalar_rms + 1e-6), disp, dc


def score_cass_localization(
    targets: list[ModuleTarget],
    orig_fn,
    read_packs: list[dict],
) -> tuple[list[ScoredModule], dict[str, np.ndarray]]:
    """Score modules with Reference-Free CASS contribution, onset activation shift & BF16-invariant weight cues.

    Returns (ranked_scored_modules, input_rms_by_module_name).
    """
    if not targets:
        return [], {}

    n = len(targets)
    log_gain = np.full(n, np.nan, dtype=np.float64)
    disp_innov = np.full(n, np.nan, dtype=np.float64)
    dc_innov = np.full(n, np.nan, dtype=np.float64)
    w_log_rms = np.full(n, np.nan, dtype=np.float64)
    erase_score = np.zeros(n, dtype=np.float64)
    cass_disp = np.full(n, np.nan, dtype=np.float64)

    out_log_devs: list[np.ndarray | None] = [None] * n
    w_row_log_devs: list[np.ndarray | None] = [None] * n
    input_rms_map: dict[str, np.ndarray] = {}

    # 1. Process activation channel_stats across replicated fit halves.
    for i, t in enumerate(targets):
        in_rms_list, out_rms_list = [], []
        in_lrms, out_lrms = [], []
        in_disp, out_disp = [], []
        in_dc, out_dc = [], []
        for pack in read_packs:
            ir, ilr, idisp, idc = _extract_rms_and_dc(pack, t.module_name + ":in")
            or_, olr, odisp, odc = _extract_rms_and_dc(pack, t.module_name + ":out")
            if ir is not None:
                in_rms_list.append(ir)
                in_lrms.append(ilr)
                in_disp.append(idisp)
                in_dc.append(idc)
            if or_ is not None:
                out_rms_list.append(or_)
                out_lrms.append(olr)
                out_disp.append(odisp)
                out_dc.append(odc)

        if in_rms_list:
            # Store pooled input RMS for CASS contribution weighting & leader delta filtering.
            if all(a.shape == in_rms_list[0].shape for a in in_rms_list):
                input_rms_map[t.module_name] = np.mean(in_rms_list, axis=0)

        if in_lrms and out_lrms:
            log_gain[i] = float(np.mean(out_lrms) - np.mean(in_lrms))
        if out_disp:
            o_d = float(np.min(out_disp))
            i_d = float(np.mean(in_disp)) if in_disp else 0.0
            disp_innov[i] = max(0.0, o_d - 0.70 * i_d)
        if out_dc:
            o_dc = float(np.min(out_dc))
            i_dc = float(np.mean(in_dc)) if in_dc else 0.0
            dc_innov[i] = max(0.0, o_dc - 0.70 * i_dc)

        # Replicated per-output-channel log-RMS deviation (only when stat length matches out_dim).
        out_dim = t.shape[t.out_axis]
        if out_rms_list and all(a.shape == (out_dim,) for a in out_rms_list):
            devs = []
            for a in out_rms_list:
                lr = np.log(a + 1e-6)
                devs.append(lr - float(np.median(lr)))
            arr = np.stack(devs, axis=0)
            # Replicated signed deviation: minimum magnitude when signs agree, else 0.
            same = np.all(arr > 0, axis=0) | np.all(arr < 0, axis=0)
            rep = np.where(same, np.sign(arr[0]) * np.min(np.abs(arr), axis=0), 0.0)
            out_log_devs[i] = rep

    # 2. Zero-call BF16-rounding-invariant static weight & CASS input-weight contribution scan.
    total_scanned = 0
    scan_indices = (
        np.unique(np.linspace(0, n - 1, MAX_STATIC_MODULES, dtype=int))
        if n > MAX_STATIC_MODULES
        else np.arange(n)
    )
    for idx in scan_indices:
        i = int(idx)
        t = targets[i]
        numel = int(np.prod(t.shape))
        if numel > MAX_STATIC_TENSOR_NUMEL or total_scanned + numel > MAX_STATIC_TOTAL_NUMEL:
            continue
        w = np.asarray(orig_fn(t.tensor_name), dtype=np.float64)
        if not np.isfinite(w).all():
            continue
        total_scanned += numel
        rms_all = float(np.sqrt(np.mean(w * w) + 1e-12))
        w_log_rms[i] = math.log(rms_all + 1e-6)

        if w.ndim >= 2:
            # Per-output-channel weight RMS deviation (BF16-invariant macroscopic norm).
            w_out = np.moveaxis(w, t.out_axis, 0)
            row_rms = np.sqrt(np.mean(w_out * w_out, axis=tuple(range(1, w_out.ndim))) + 1e-12)
            pos = row_rms > 1e-7
            if pos.sum() >= max(2, len(row_rms) // 2):
                lr = np.log(np.maximum(row_rms, 1e-7))
                med_lr = float(np.median(lr[pos]))
                w_row_log_devs[i] = lr - med_lr

            # CASS input-channel contribution: I_c = RMS(x_c) * ||W_{:,c}||_2 (arXiv:2609.34184 Eq. 3)
            # plus active-input exact-zero column erasure detection.
            if t.in_axis is not None and t.shape[t.in_axis] >= 4:
                w_in = np.moveaxis(w, t.in_axis, 0)
                col_l2 = np.sqrt(np.sum(w_in * w_in, axis=tuple(range(1, w_in.ndim))))
                in_rms = input_rms_map.get(t.module_name)
                if in_rms is not None and in_rms.shape == col_l2.shape:
                    contrib = in_rms * col_l2
                    pos_c = contrib > 1e-7
                    if pos_c.sum() >= max(4, len(contrib) // 2):
                        lc = np.log(np.maximum(contrib, 1e-7))
                        cass_disp[i] = float(np.quantile(lc[pos_c], 0.90) - np.median(lc[pos_c]))
                    active_in = in_rms > max(0.05 * float(np.median(in_rms)), 1e-6)
                    if active_in.sum() >= 4:
                        zero_frac = float(np.mean((col_l2 == 0.0) & active_in))
                    else:
                        zero_frac = float(np.mean(col_l2 == 0.0))
                else:
                    zero_frac = float(np.mean(col_l2 == 0.0))
                if ERASE_FRAC_MIN <= zero_frac <= ERASE_FRAC_MAX:
                    erase_score[i] = zero_frac

    # 3. Peer-role robust Median/MAD z-scoring across architecture roles.
    roles = [t.role_key for t in targets]
    coarse = [t.peer_group for t in targets]

    z_gain = _robust_z_by_group(log_gain, roles, coarse)
    z_disp_out = _signed_robust_z_by_group(disp_innov, roles, coarse)
    z_disp_cass = _signed_robust_z_by_group(cass_disp, roles, coarse)
    z_disp = np.maximum(z_disp_out, 0.85 * z_disp_cass)
    z_dc = _signed_robust_z_by_group(dc_innov, roles, coarse)
    z_w_rms = _robust_z_by_group(w_log_rms, roles, coarse)
    z_erase = _signed_robust_z_by_group(erase_score, roles, coarse)
    # Also boost direct erasure when a single layer has substantial exact-zero columns.
    z_erase = np.where(erase_score >= 0.12, np.maximum(z_erase, 4.0 * erase_score / 0.33), z_erase)

    scored: list[ScoredModule] = []
    for i, t in enumerate(targets):
        total = (
            float(z_gain[i])
            + float(z_disp[i])
            + 0.80 * float(z_dc[i])
            + 0.65 * float(z_w_rms[i])
            + 0.85 * float(z_erase[i])
        )
        # Small first-onset tie-breaker favoring earlier layers in the forward pass.
        total += 0.05 * (1.0 - i / max(1, n))
        scored.append(
            ScoredModule(
                target=t,
                score=total,
                z_gain=float(z_gain[i]),
                z_disp=float(z_disp[i]),
                z_dc=float(z_dc[i]),
                z_w_rms=float(z_w_rms[i]),
                z_erase=float(z_erase[i]),
                log_gain=float(log_gain[i]) if np.isfinite(log_gain[i]) else 0.0,
                out_log_dev=out_log_devs[i],
                w_row_log_dev=w_row_log_devs[i],
                has_erasure=bool(erase_score[i] >= ERASE_FRAC_MIN and z_erase[i] >= ERASE_Z_MIN),
            )
        )
    scored.sort(key=lambda s: (-s.score, s.target.order))
    return scored, input_rms_map


def partition_leader_cass(
    leader: dict[str, tuple[np.ndarray, np.ndarray]],
    orig_fn,
    shapes: dict[str, tuple[int, ...]],
    input_rms_map: dict[str, np.ndarray],
    core_cap: int,
    kinds: dict[str, str] | None = None,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Apply CASS post-hoc structured delta filtering (arXiv:2609.34184 Sec. 4.2) to a budget-heavy leader.

    Vectorized over arbitrary tensor sizes (O(N log N) in < 20ms for 2.4M elements).
    Preserves small 1D norm/bias edits unconditionally in `tau_core`, then ranks touched
    structural columns/rows of large 2D+ edited tensors by CASS delta contribution
    `I_delta(g) = ||tau_g||_2 * s_g^act` and packs highest-contribution groups into `tau_core`
    up to `core_cap`, placing the remainder into `tau_tail`.
    """
    if not leader or _edit_size(leader) <= core_cap:
        return dict(leader), {}

    tau_core: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    tau_tail: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    used_core = 0
    small_thresh = max(64, core_cap // 12)

    large_tensors: list[str] = []
    for tname in sorted(leader):
        idx, vals = leader[tname]
        if len(idx) <= small_thresh and used_core + len(idx) <= core_cap:
            tau_core[tname] = (idx, vals)
            used_core += len(idx)
        else:
            large_tensors.append(tname)

    remaining = max(0, core_cap - used_core)
    if not large_tensors or remaining <= 0:
        for tname in large_tensors:
            tau_tail[tname] = leader[tname]
        return tau_core, tau_tail

    # Allocate remaining core budget proportionally across large tensors.
    large_total = sum(len(leader[t][0]) for t in large_tensors)
    for tname in large_tensors:
        idx, vals = leader[tname]
        n_ed = len(idx)
        quota = min(n_ed, max(1, int(remaining * (n_ed / max(1, large_total)))))
        if quota >= n_ed:
            tau_core[tname] = (idx, vals)
            remaining -= n_ed
            continue

        orig_arr = np.asarray(orig_fn(tname))
        orig_flat = orig_arr.ravel()
        delta = vals.astype(np.float64) - orig_flat[idx].astype(np.float64)
        shape = shapes.get(tname, orig_arr.shape)
        mod_name = tname.rsplit(".", 1)[0] if "." in tname else ""
        in_rms = input_rms_map.get(mod_name)

        keep_mask = np.zeros(n_ed, dtype=bool)
        if len(shape) >= 2:
            # Group touched entries along whichever of (out_rows, in_cols) has fewer touched slices.
            row_stride = int(np.prod(shape[1:]))
            rows = idx // row_stride
            rem_idx = idx % row_stride
            col_stride = int(np.prod(shape[2:])) if len(shape) > 2 else 1
            cols = rem_idx // col_stride

            u_rows, inv_r = np.unique(rows, return_inverse=True)
            u_cols, inv_c = np.unique(cols, return_inverse=True)

            if len(u_cols) <= len(u_rows) and len(u_cols) >= 2:
                group_ids, inv, axis_is_in = u_cols, inv_c, True
            elif len(u_rows) >= 2:
                group_ids, inv, axis_is_in = u_rows, inv_r, False
            else:
                group_ids, inv, axis_is_in = None, None, False

            if group_ids is not None:
                counts = np.bincount(inv)
                sq_sum = np.bincount(inv, weights=delta * delta)
                g_norm = np.sqrt(sq_sum)
                # Weight each structural group by measured input RMS (CASS Eq. 3) when aligned
                # (respecting Conv1D transposed (in, out) layout), else inverse baseline RMS.
                is_conv1d_trans = bool(kinds and kinds.get(mod_name) == "Conv1D" and len(shape) == 2)
                in_axis_matches = (not axis_is_in) if is_conv1d_trans else axis_is_in
                expected_in_dim = shape[0] if is_conv1d_trans else shape[1]
                if in_axis_matches and in_rms is not None and in_rms.shape[0] == expected_in_dim:
                    act_w = in_rms[group_ids]
                else:
                    orig_sq = np.bincount(inv, weights=orig_flat[idx].astype(np.float64) ** 2)
                    base_rms = np.sqrt(orig_sq / np.maximum(counts, 1))
                    med_b = max(float(np.median(base_rms)), 1e-6)
                    act_w = 1.0 / np.maximum(base_rms, 0.10 * med_b)
                scores = g_norm * act_w
                order = np.argsort(-scores, kind="stable")
                acc = 0
                selected_groups = []
                for g in order:
                    c = int(counts[g])
                    if acc + c <= quota:
                        selected_groups.append(int(g))
                        acc += c
                if selected_groups:
                    sel = np.zeros(len(group_ids), dtype=bool)
                    sel[selected_groups] = True
                    keep_mask = sel[inv]

        # Fill any leftover quota (or 1D/single-slice tensors) by highest |delta|.
        need = quota - int(keep_mask.sum())
        if need > 0:
            avail = np.flatnonzero(~keep_mask)
            if len(avail) <= need:
                keep_mask[avail] = True
            else:
                abs_d = np.abs(delta[avail])
                top = np.argpartition(-abs_d, need - 1)[:need]
                keep_mask[avail[top]] = True

        if keep_mask.any():
            tau_core[tname] = (idx[keep_mask], vals[keep_mask])
            remaining -= int(keep_mask.sum())
        if (~keep_mask).any():
            tau_tail[tname] = (idx[~keep_mask], vals[~keep_mask])

    return tau_core, tau_tail


def _flat_indices_for_slices(shape: tuple[int, ...], axis: int, slices: np.ndarray) -> np.ndarray:
    """Return sorted unique int32 flat indices covering `slices` along `axis`."""
    idx_grid = np.arange(int(np.prod(shape)), dtype=np.int32).reshape(shape)
    picked = np.take(idx_grid, slices.astype(np.int64), axis=axis).ravel()
    picked.sort()
    return picked


def allocate_cass_blocks(
    scored: list[ScoredModule],
    budget: int,
    excluded_tensors: set[str],
    max_blocks: int = MAX_LOCALIZED_BLOCKS,
) -> list[BlockSpec]:
    """Allocate up to `max_blocks` strictly disjoint localized blocks within `budget`.

    Concentration-aware: lets a single dominant anomaly keep up to 90% of `budget` without
    fragmenting it, shares budget equitably when >= 2 layers are simultaneously anomalous,
    and splits a module into [outlier channels] + [rest] only when a clear multi-channel subset
    outlier exists.
    """
    if budget < 2 or not scored or max_blocks < 1:
        return []

    eligible = [
        s
        for s in scored
        if s.target.tensor_name not in excluded_tensors
        and (int(np.prod(s.target.shape)) // max(1, s.target.shape[s.target.out_axis])) <= budget
    ]
    if not eligible:
        return []

    strong = [s for s in eligible if s.score >= 2.0]
    if len(strong) >= 2:
        chosen_mods = strong[: min(3, max_blocks)]
        per_mod_caps = [budget // len(chosen_mods)] * len(chosen_mods)
        per_mod_caps[0] += budget - sum(per_mod_caps)
    elif eligible[0].score >= 2.5:
        chosen_mods = eligible[: min(2, max_blocks)]
        if len(chosen_mods) == 1:
            per_mod_caps = [budget]
        else:
            c0 = min(int(np.prod(chosen_mods[0].target.shape)), int(0.90 * budget))
            c0 = max(c0, budget // 2)
            per_mod_caps = [c0, max(0, budget - c0)]
    else:
        chosen_mods = eligible[: min(3, max_blocks)]
        per_mod_caps = [budget // len(chosen_mods)] * len(chosen_mods)
        per_mod_caps[0] += budget - sum(per_mod_caps)

    blocks: list[BlockSpec] = []
    remaining = budget
    splits_used = 0

    for sm, mod_cap in zip(chosen_mods, per_mod_caps):
        if len(blocks) >= max_blocks or remaining < 2:
            break
        cap = min(remaining, mod_cap)
        t = sm.target
        numel = int(np.prod(t.shape))
        out_dim = t.shape[t.out_axis]
        slice_size = numel // max(1, out_dim)
        if cap < slice_size:
            continue

        # Combined per-channel log deviation (activation + weight row RMS).
        ch_dev = None
        if sm.out_log_dev is not None and sm.w_row_log_dev is not None:
            ch_dev = np.where(
                np.abs(sm.out_log_dev) >= np.abs(sm.w_row_log_dev),
                sm.out_log_dev,
                sm.w_row_log_dev,
            )
        elif sm.out_log_dev is not None:
            ch_dev = sm.out_log_dev
        elif sm.w_row_log_dev is not None:
            ch_dev = sm.w_row_log_dev

        # Check for genuine subset outlier channels (do not split erasure layers, where surviving
        # weights as a whole need multiplicative compensation).
        did_split = False
        if (
            not sm.has_erasure
            and ch_dev is not None
            and out_dim >= 6
            and splits_used < MAX_SPLIT_MODULES
            and len(blocks) + 2 <= max_blocks
        ):
            out_mask = np.abs(ch_dev) >= OUTLIER_LOG_DEV_MIN
            n_out = int(out_mask.sum())
            min_sub = max(2, int(0.08 * out_dim))
            max_sub = int(0.65 * out_dim)
            if min_sub <= n_out <= max_sub:
                out_ch = np.flatnonzero(out_mask)
                rest_ch = np.flatnonzero(~out_mask)
                max_ch_total = cap // slice_size
                if len(out_ch) <= max_ch_total:
                    take_out = out_ch
                    take_rest = rest_ch[: max(0, max_ch_total - len(take_out))]
                else:
                    order = np.argsort(-np.abs(ch_dev[out_ch]), kind="stable")
                    take_out = np.sort(out_ch[order[:max_ch_total]])
                    take_rest = np.empty(0, dtype=np.int64)

                if len(take_out) >= 1:
                    f_out = _flat_indices_for_slices(t.shape, t.out_axis, take_out)
                    hint_out = float(np.median(ch_dev[take_out]))
                    blocks.append(
                        BlockSpec(
                            tensor_name=t.tensor_name,
                            flat_indices=f_out,
                            log_dev_hint=hint_out,
                            label=f"cass_outlier:{t.module_name}",
                        )
                    )
                    remaining -= len(f_out)
                    did_split = True
                    splits_used += 1
                    if len(take_rest) >= 1 and remaining >= len(take_rest) * slice_size:
                        f_rest = _flat_indices_for_slices(t.shape, t.out_axis, take_rest)
                        hint_rest = float(np.median(ch_dev[take_rest]))
                        blocks.append(
                            BlockSpec(
                                tensor_name=t.tensor_name,
                                flat_indices=f_rest,
                                log_dev_hint=hint_rest,
                                label=f"cass_rest:{t.module_name}",
                            )
                        )
                        remaining -= len(f_rest)

        if not did_split:
            max_ch = min(out_dim, cap // slice_size)
            if max_ch < 1:
                continue
            if max_ch == out_dim:
                flat = np.arange(numel, dtype=np.int32)
                hint = float(np.median(ch_dev)) if ch_dev is not None else sm.log_gain
            else:
                if ch_dev is not None:
                    pick = np.sort(np.argsort(-np.abs(ch_dev), kind="stable")[:max_ch])
                    hint = float(np.median(ch_dev[pick]))
                else:
                    pick = np.arange(max_ch, dtype=np.int64)
                    hint = sm.log_gain
                flat = _flat_indices_for_slices(t.shape, t.out_axis, pick)
            blocks.append(
                BlockSpec(
                    tensor_name=t.tensor_name,
                    flat_indices=flat,
                    log_dev_hint=hint if np.isfinite(hint) else 0.0,
                    label=f"cass_block:{t.module_name}",
                )
            )
            remaining -= len(flat)

    return blocks


class ElasticCassAdapter:
    """Maps low-dimensional search coordinates x in R^d to budget-safe sparse weight edits.

    Supports three unified modes under identical hard caps (|w| <= 9984, edits <= ep.limit):
      1. `composed`: `(1 + x_ldr) * tau_core` + multiplicative internal localized blocks.
      2. `inplace`:  `(1 + x_core) * tau_core + (1 + x_tail) * tau_tail` (0 extra edits!).
      3. `standalone`: multiplicative internal localized blocks alone (when leader is empty).
    """

    def __init__(
        self,
        orig_fn,
        limit: int,
        blocks: list[BlockSpec],
        tau_core: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
        tau_tail: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
        include_core_coord: bool = False,
        include_tail_coord: bool = False,
    ):
        self.orig_fn = orig_fn
        self.limit = int(limit)
        self.blocks = list(blocks)
        self.tau_core = tau_core or {}
        self.tau_tail = tau_tail or {}
        self.include_core_coord = bool(include_core_coord and self.tau_core)
        self.include_tail_coord = bool(include_tail_coord and self.tau_tail)

        # Build bounds & coordinate indices: [internal_blocks..., (core_coord), (tail_coord)].
        lo = [BOX_MIN] * len(self.blocks)
        hi = [BOX_MAX] * len(self.blocks)
        self.core_idx: int | None = None
        self.tail_idx: int | None = None
        if self.include_core_coord:
            self.core_idx = len(lo)
            lo.append(LEADER_MIN)
            hi.append(LEADER_MAX)
        if self.include_tail_coord:
            self.tail_idx = len(lo)
            lo.append(LEADER_MIN)
            hi.append(LEADER_MAX)

        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)
        self.dim = len(lo)

        # Precompute original slices for fast, exact, dtype-preserving edit assembly.
        self._block_orig: list[tuple[np.ndarray, np.dtype]] = []
        for b in self.blocks:
            o = np.asarray(orig_fn(b.tensor_name))
            self._block_orig.append((o.ravel()[b.flat_indices].astype(np.float64), o.dtype))

        self._core_delta: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.dtype]] = {}
        for tname, (idx, vals) in self.tau_core.items():
            o = np.asarray(orig_fn(tname))
            o_sel = o.ravel()[idx].astype(np.float64)
            self._core_delta[tname] = (idx, o_sel, vals.astype(np.float64) - o_sel, o.dtype)

        self._tail_delta: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.dtype]] = {}
        for tname, (idx, vals) in self.tau_tail.items():
            o = np.asarray(orig_fn(tname))
            o_sel = o.ravel()[idx].astype(np.float64)
            self._tail_delta[tname] = (idx, o_sel, vals.astype(np.float64) - o_sel, o.dtype)

    def clip_x(self, x: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(x, dtype=np.float64), self.lo, self.hi)

    def to_edits(self, x: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape != (self.dim,) or not np.isfinite(arr).all():
            return None
        arr = self.clip_x(arr)
        per_tensor: dict[str, list[tuple[np.ndarray, np.ndarray, np.dtype]]] = {}

        # 1. Leader core contribution.
        core_scale = 1.0 + float(arr[self.core_idx]) if self.core_idx is not None else 1.0
        if self._core_delta and abs(core_scale) > 1e-9:
            for tname, (idx, o_sel, delta, dtype) in self._core_delta.items():
                cand = np.clip(o_sel + core_scale * delta, -SAFE_CLIP_BOUND, SAFE_CLIP_BOUND).astype(dtype)
                orig_cast = o_sel.astype(dtype)
                diff = cand != orig_cast
                if diff.any():
                    per_tensor.setdefault(tname, []).append((idx[diff], cand[diff], dtype))

        # 2. Leader tail contribution (only in in-place mode).
        if self.tail_idx is not None and self._tail_delta:
            tail_scale = 1.0 + float(arr[self.tail_idx])
            if abs(tail_scale) > 1e-9:
                for tname, (idx, o_sel, delta, dtype) in self._tail_delta.items():
                    cand = np.clip(o_sel + tail_scale * delta, -SAFE_CLIP_BOUND, SAFE_CLIP_BOUND).astype(dtype)
                    orig_cast = o_sel.astype(dtype)
                    diff = cand != orig_cast
                    if diff.any():
                        per_tensor.setdefault(tname, []).append((idx[diff], cand[diff], dtype))

        # 3. Localized internal blocks (guaranteed disjoint from tau_core and from each other).
        for j, b in enumerate(self.blocks):
            xj = float(arr[j])
            if abs(xj) <= 1e-9:
                continue
            alpha = 1.0 + xj
            o_sel, dtype = self._block_orig[j]
            cand = np.clip(o_sel * alpha, -SAFE_CLIP_BOUND, SAFE_CLIP_BOUND).astype(dtype)
            orig_cast = o_sel.astype(dtype)
            diff = cand != orig_cast
            if diff.any():
                per_tensor.setdefault(b.tensor_name, []).append((b.flat_indices[diff], cand[diff], dtype))

        edits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        total = 0
        for tname, pieces in per_tensor.items():
            if len(pieces) == 1:
                idx, vals, _ = pieces[0]
            else:
                idx = np.concatenate([p[0] for p in pieces]).astype(np.int32)
                vals = np.concatenate([p[1] for p in pieces])
                order = np.argsort(idx, kind="stable")
                idx, vals = idx[order], vals[order]
                # Deduplicate defensively if ever overlapping.
                if len(idx) > 1 and np.any(idx[1:] == idx[:-1]):
                    _, uniq = np.unique(idx, return_index=True)
                    idx, vals = idx[uniq], vals[uniq]
            if not np.isfinite(vals).all() or (len(vals) and float(np.max(np.abs(vals))) > SAFE_CLIP_BOUND):
                return None
            edits[tname] = (idx, vals)
            total += len(idx)
        if total > self.limit:
            return None
        return edits


class CachedScreenOracle:
    """Budget-enforced scalar paired screening oracle with canonical SHA-256 edit caching."""

    def __init__(self, ep, confirm_reserve: int):
        self.ep = ep
        self.confirm_reserve = int(confirm_reserve)
        self.cache: dict[str, EvalOutcome] = {}
        self.calls_made = 0

    def remaining(self) -> int:
        time_left = float(self.ep.api.usage().get("time_remaining_sec", 1500.0))
        if time_left < TIME_RESERVE_CALL_SEC:
            return 0
        return max(0, self.ep.cap - self.confirm_reserve - self.ep.passes)

    def evaluate(self, edits: dict[str, tuple[np.ndarray, np.ndarray]] | None, label: str) -> EvalOutcome | None:
        if edits is None or _edit_size(edits) > self.ep.limit:
            return None
        if not edits:
            return EvalOutcome(0.0, 0.0, -float("inf"), 0, {}, "received")
        digest = _canonical_edit_digest(edits)
        if digest in self.cache:
            return self.cache[digest]
        if self.remaining() <= 0:
            return None
        self.ep.install(edits)
        summary, _ = self.ep.call(dict(type="evaluate", model="both"), self.ep.screen, reserve=self.confirm_reserve)
        self.calls_made += 1
        paired = summary["paired"]
        gain = paired.get("difference_edited_minus_original")
        se = paired.get("standard_error")
        if gain is None or not math.isfinite(float(gain)):
            return None
        gf = float(gain)
        sf = float(se) if (se is not None and math.isfinite(float(se))) else float("inf")
        nll = summary.get("edited", {}).get("nll")
        nll_neg = -float(nll) if (nll is not None and math.isfinite(float(nll))) else -sf
        out = EvalOutcome(gf, sf, nll_neg, _edit_size(edits), edits, label)
        self.cache[digest] = out
        _safe_log(self.ep, "cass_lmo_screen", proposal=label, gain=gf, se=sf, edited=out.edited_count)
        return out


def adanaged_lmo_step(
    m_grad: np.ndarray,
    smooth_accum: float,
    gamma_init: float = LMO_GAMMA_INIT,
    gamma_min: float = LMO_MIN_RADIUS,
    gamma_max: float = LMO_MAX_RADIUS,
) -> tuple[np.ndarray, float]:
    """Compute one AdaNAGED l_inf-LMO ascent step (Bystrov et al., arXiv:2606.14970v2, Sec. 3-4).

    Under the l_inf norm ball of radius gamma_t, the Linear Minimization Oracle for ascent
    along gradient estimate `m_grad` is `d_t = +gamma_t * sign(m_grad)` on active coordinates,
    with parameter-free step size `gamma_t = clip(gamma_init / sqrt(1 + S_t), gamma_min, gamma_max)`.
    """
    g = np.asarray(m_grad, dtype=np.float64)
    g_inf = float(np.max(np.abs(g))) if g.size else 0.0
    if not math.isfinite(g_inf) or g_inf <= 1e-12:
        return np.zeros_like(g), 0.0
    gamma = float(np.clip(gamma_init / math.sqrt(1.0 + max(0.0, smooth_accum)), gamma_min, gamma_max))
    active = np.abs(g) >= LMO_ACTIVE_FRAC * g_inf
    direction = np.where(active, np.sign(g), 0.0)
    return gamma * direction, gamma


def scalar_adanaged_lmo_search(
    adapter: ElasticCassAdapter,
    oracle: CachedScreenOracle,
    rng: np.random.Generator,
    origin_outcome: EvalOutcome,
    max_calls: int,
    prefix: str,
) -> EvalOutcome:
    """Strictly scalar-only AdaNAGED (l_inf-LMO) ZO optimizer in box-constrained coordinates.

    Driven exclusively by scalar paired screening gains `outcome.gain`. Uses:
      1. Optional 1-call analytical counter-scale warm-start when replicated log-RMS hints exist;
      2. Axis discovery with flat-tie radius expansion + targeted discrete fault landmarks
         (excision x=-1, sign-flip x=-2, 4x boost x=3);
      3. Parameter-free AdaNAGED l_inf-LMO ascent loop updating the trajectory smoothness
         accumulator `S_t = S_{t-1} + L_t` in the exact `(l_inf, l_1)` dual norm pair via
         symmetric Rademacher two-point ZO gradient estimates.
    """
    d = adapter.dim
    if d == 0 or max_calls <= 0 or oracle.remaining() <= 0:
        return origin_outcome

    start_calls = oracle.calls_made
    best_x = np.zeros(d, dtype=np.float64)
    best_out = origin_outcome

    def budget_left() -> int:
        return min(max_calls - (oracle.calls_made - start_calls), oracle.remaining())

    def probe(x_vec: np.ndarray, tag: str) -> EvalOutcome | None:
        nonlocal best_x, best_out
        xc = adapter.clip_x(x_vec)
        if np.allclose(xc, best_x, atol=1e-9):
            return best_out
        edits = adapter.to_edits(xc)
        out = oracle.evaluate(edits, f"{prefix}:{tag}")
        if out is not None and out.gain > best_out.gain + 1e-12:
            best_x = xc.copy()
            best_out = out
        return out

    # Phase A (0-1 call): analytical counter-scale hint on internal localized blocks.
    if adapter.blocks and budget_left() >= 1:
        hint = np.zeros(d, dtype=np.float64)
        has_hint = False
        for j, b in enumerate(adapter.blocks):
            if abs(b.log_dev_hint) >= HINT_LOG_DEV_MIN:
                hint[j] = float(np.clip(math.exp(-b.log_dev_hint) - 1.0, -0.95, 3.0))
                has_hint = True
        if has_hint:
            probe(hint, "hint")

    # Phase B: coordinate discovery + discrete fault landmarks (reserving budget for Phase C joint LMO).
    g_est = np.zeros(d, dtype=np.float64)
    curv_list: list[float] = []
    f_diffs: list[float] = []
    phase_c_reserve = max(3, max_calls // 3) if (d >= 2 and max_calls >= 6) else 0
    max_axes = d if phase_c_reserve == 0 else min(d, max(2, (max_calls - phase_c_reserve) // 2))
    # Prioritize top internal blocks, ensuring leader coupling coord is also probed when composing.
    if adapter.core_idx is not None and max_axes < d and adapter.core_idx >= max_axes:
        scan_order = list(range(max_axes - 1)) + [adapter.core_idx]
    else:
        scan_order = list(range(max_axes))

    for j in scan_order:
        if budget_left() < 2 + phase_c_reserve and j > 0:
            break
        if budget_left() < 2:
            break
        r = LMO_INIT_RADIUS
        f0 = best_out.gain
        x0 = best_x.copy()
        xp, xm = x0.copy(), x0.copy()
        xp[j] = min(adapter.hi[j], x0[j] + r)
        xm[j] = max(adapter.lo[j], x0[j] - r)

        op = probe(xp, f"axis{j}_p")
        om = probe(xm, f"axis{j}_m") if budget_left() >= 1 else None
        fp = op.gain if op is not None else f0
        fm = om.gain if om is not None else f0

        # Flat-tie expansion for discrete metrics (e.g. classification accuracy).
        if abs(fp - f0) <= 1e-12 and abs(fm - f0) <= 1e-12 and budget_left() >= 2:
            r2 = min(LMO_MAX_RADIUS, r * LMO_TIE_EXPAND)
            xp2, xm2 = x0.copy(), x0.copy()
            xp2[j] = min(adapter.hi[j], x0[j] + r2)
            xm2[j] = max(adapter.lo[j], x0[j] - r2)
            op2 = probe(xp2, f"axis{j}_p2")
            om2 = probe(xm2, f"axis{j}_m2") if budget_left() >= 1 else None
            if op2 is not None:
                xp, fp, r = xp2, op2.gain, r2
            if om2 is not None:
                xm, fm = xm2, om2.gain

        span = max(float(xp[j] - xm[j]), 1e-6)
        g_est[j] = (fp - fm) / span
        f_diffs.extend([abs(fp - f0), abs(fm - f0), abs(fp - fm)])
        curv = abs(fp - 2.0 * f0 + fm) / max(r * r, 1e-6)
        if curv > 0.0:
            curv_list.append(curv)

        # Targeted 1-call discrete fault landmarks for internal blocks when a clear directional signal exists.
        if j < len(adapter.blocks) and budget_left() >= 1:
            if fm > f0 + 1e-9 and fm >= fp:
                # Attenuation/sign-flip direction: test exact excision (x=-1 -> alpha=0).
                xe = x0.copy()
                xe[j] = -1.0
                oe = probe(xe, f"excise{j}")
                if oe is not None and oe.gain >= fm - 1e-9 and budget_left() >= 1:
                    # Also test exact sign-flip (x=-2 -> alpha=-1).
                    xs = x0.copy()
                    xs[j] = -2.0
                    probe(xs, f"flip{j}")
            elif fp > f0 + 1e-9 and fp > fm and budget_left() >= 1:
                # Gain-boost direction: test 4x boost (x=3 -> alpha=4).
                xb = x0.copy()
                xb[j] = 3.0
                probe(xb, f"boost4_{j}")

    # Scale-normalize initial gradient and initialize AdaNAGED smoothness accumulator S_t.
    pos_diffs = [v for v in f_diffs if v > 1e-12]
    f_scale = max(float(np.median(pos_diffs)) if pos_diffs else 0.0, abs(best_out.gain) * 0.1, 1e-6)
    m_grad = g_est / f_scale
    smooth_accum = float(np.clip(np.median(curv_list) / f_scale if curv_list else 0.25, 0.05, 4.0))
    tau = LMO_INIT_RADIUS
    prev_x = best_x.copy()
    prev_g = m_grad.copy()

    # Phase C: Parameter-free AdaNAGED (l_inf-LMO) joint ascent iterations.
    step_idx = 0
    while budget_left() >= 1:
        step_idx += 1
        # 1. Take an l_inf-LMO ascent step along the current momentum gradient if non-zero.
        delta_x, gamma = adanaged_lmo_step(m_grad, smooth_accum)
        if float(np.max(np.abs(delta_x))) > 1e-6 and budget_left() >= 1:
            f_before = best_out.gain
            x_before = best_x.copy()
            cand_x = adapter.clip_x(x_before + delta_x)
            o_try = probe(cand_x, f"lmo{step_idx}")
            if o_try is not None and o_try.gain > f_before + 1e-12:
                # Bold continuation if the LMO step delivered strong ascent.
                if budget_left() >= 1 and (o_try.gain - f_before) > 0.15 * f_scale:
                    probe(x_before + 1.6 * delta_x, f"lmo{step_idx}_ext")
            elif o_try is not None and o_try.gain < f_before - 1e-12:
                # Overshoot: update smoothness upward and try damped half-step.
                curv_over = abs(f_before - o_try.gain) / max(gamma * gamma * f_scale, 1e-6)
                smooth_accum += float(np.clip(curv_over, 0.25, 6.0))
                if budget_left() >= 1:
                    probe(x_before + 0.5 * delta_x, f"lmo{step_idx}_half")

        if budget_left() < 2:
            break

        # 2. Symmetric Rademacher two-point ZO gradient & AdaNAGED Eq. 6 (l_inf, l_1) smoothness update.
        e_vec = rng.choice(np.array([-1.0, 1.0]), size=d)
        x_cur = best_x.copy()
        f_cur = best_out.gain
        xp = adapter.clip_x(x_cur + tau * e_vec)
        xm = adapter.clip_x(x_cur - tau * e_vec)
        if np.allclose(xp, xm, atol=1e-8):
            e_vec = -e_vec
            xp = adapter.clip_x(x_cur + tau * e_vec)
            xm = adapter.clip_x(x_cur - tau * e_vec)
        op = probe(xp, f"rad{step_idx}_p")
        om = probe(xm, f"rad{step_idx}_m") if budget_left() >= 1 else None
        fp = op.gain if op is not None else f_cur
        fm = om.gain if om is not None else f_cur

        # Refresh scale estimate dynamically from observed non-zero differences.
        df = abs(fp - fm)
        if df > 1e-12:
            f_scale = max(0.5 * f_scale + 0.5 * df, 1e-6)
            eff_span = max(float(np.max(np.abs(xp - xm))), 1e-6)
            g_cur = ((fp - fm) / (eff_span * f_scale)) * e_vec
            # AdaNAGED Eq. 6 local smoothness in exact (l_inf, l_1) dual norm pair:
            # L_t = ||g_t - g_{t-1}||_1 / ||x_t - x_{t-1}||_inf (or 2nd-order secant when stationary).
            step_inf = float(np.max(np.abs(x_cur - prev_x)))
            if step_inf > 1e-4:
                l_est = float(np.sum(np.abs(g_cur - prev_g))) / step_inf
            else:
                l_est = abs(fp - 2.0 * f_cur + fm) / max(tau * tau * f_scale, 1e-6)
            smooth_accum += float(np.clip(l_est, 0.05, 8.0))
            m_grad = LMO_MOMENTUM * m_grad + (1.0 - LMO_MOMENTUM) * g_cur
            prev_x = x_cur.copy()
            prev_g = g_cur.copy()
            tau = float(np.clip(tau * 0.85, LMO_MIN_RADIUS, LMO_MAX_RADIUS))
        else:
            # Exact discrete tie: expand smoothing radius without inflating smoothness accumulator.
            tau = float(np.clip(tau * LMO_TIE_EXPAND, LMO_MIN_RADIUS, LMO_MAX_RADIUS))
            m_grad *= 0.5

    return best_out


def screening_guard_accepts(
    cand: EvalOutcome,
    parent_gain: float,
    parent_se: float,
    parent_empty: bool,
    composed_with_parent: bool,
) -> bool:
    """Strict scalar paired-SE guard protecting intact controls and strong parent leaders."""
    if not cand.edits or not math.isfinite(cand.gain) or not math.isfinite(cand.se):
        return False
    if cand.gain <= 0.0:
        return False
    if parent_empty:
        return cand.gain > EMPTY_LEADER_Z_MIN * cand.se
    se_ref = max(cand.se, parent_se if math.isfinite(parent_se) else 0.0)
    if composed_with_parent:
        margin = max(COMPOSED_REL_GAIN_MIN * abs(parent_gain), COMPOSED_SE_GAIN_MULT * se_ref)
        return cand.gain > parent_gain + margin and cand.gain > COMPOSED_Z_MIN * cand.se
    margin = max(STANDALONE_REL_GAIN_MIN * abs(parent_gain), STANDALONE_SE_GAIN_MULT * se_ref)
    return cand.gain > parent_gain + margin and cand.gain > STANDALONE_Z_MIN * cand.se


def _lookup_parent_se(ep) -> float:
    """Read the parent leader's recorded screening SE from `killreal_trajectory.jsonl`."""
    if not ep.leader or not ep.trace.exists():
        return 0.0
    last_se = 0.0
    try:
        for line in ep.trace.read_text().splitlines():
            rec = json.loads(line)
            if rec.get("event") == "screen" and rec.get("proposal") == ep.name:
                se = rec.get("se")
                if se is not None and math.isfinite(float(se)):
                    last_se = float(se)
    except Exception:
        return 0.0
    return last_se


def cass_lmo_refine(ep, seed: int, confirm_reserve: int = 1) -> bool:
    """Residual-budget Stage 2: CASS localization & delta filtering + scalar AdaNAGED (l_inf-LMO)."""
    from solve import BudgetStop, spread

    remaining = ep.cap - confirm_reserve - ep.passes
    time_left = float(ep.api.usage().get("time_remaining_sec", 1500.0))
    if remaining < MIN_RESIDUAL_BUDGET or time_left < TIME_RESERVE_STAGE_SEC or len(ep.fit) < 2:
        return False

    targets = discover_module_targets(ep.info)
    if not targets:
        return False

    parent_leader = ep.leader.copy()
    parent_empty = not bool(parent_leader)
    parent_gain = float(ep.best[0]) if not parent_empty else 0.0
    parent_se = _lookup_parent_se(ep)
    parent_size = _edit_size(parent_leader)
    parent_heavy = (not parent_empty) and (parent_size > int(HEAVY_LEADER_FRAC * ep.limit))

    # Select read modules: parameterized targets + modules edited by parent_leader (for CASS delta weights).
    mod_names = [t.module_name for t in targets]
    if len(mod_names) > MAX_READ_MODULES - 16:
        idxs = np.unique(np.linspace(0, len(mod_names) - 1, MAX_READ_MODULES - 16, dtype=int))
        mod_names = [mod_names[int(i)] for i in idxs]
    for tname in parent_leader:
        m = tname.rsplit(".", 1)[0] if "." in tname else ""
        if m and m in ep.kinds and m not in mod_names and len(mod_names) < MAX_READ_MODULES:
            mod_names.append(m)

    # 2 charged fit reads with parent_leader installed (residual state) for CASS localization + delta weighting.
    # Use 1 example per half on variable-length audio tasks to avoid Conv1d channel_stats length mismatch.
    var_len_audio = (
        "lengths" in ep.info.get("dev_fields", {})
        or ep.objective in ("asr", "audio_reconstruction")
    )
    n_diag = 2 if var_len_audio else min(len(ep.fit), 32 if ep.objective == "classification" else 16)
    diag_ids = spread(ep.fit, max(2, n_diag))
    halves = [diag_ids[0::2], diag_ids[1::2]]
    if len(halves[1]) == 0:
        halves = [diag_ids[:1], diag_ids[-1:]]

    read_packs: list[dict] = []
    try:
        ep.install(parent_leader)
        for h_ids in halves:
            if ep.passes >= ep.cap - confirm_reserve:
                break
            pack = ep.read(h_ids, mod_names, inputs=True, reduce=True, outputs=False)
            if pack:
                read_packs.append(pack)
    except BudgetStop:
        return False

    if not read_packs:
        return False

    scored, input_rms_map = score_cass_localization(targets, ep.orig, read_packs)
    oracle = CachedScreenOracle(ep, confirm_reserve=confirm_reserve)
    if oracle.remaining() <= 0:
        return False

    rng = np.random.default_rng(int(seed) * 104729 + 48001)
    best_cand: EvalOutcome | None = None
    best_is_composed = not parent_empty

    def consider(out: EvalOutcome | None, composed: bool) -> None:
        nonlocal best_cand, best_is_composed
        if out is None or not out.edits:
            return
        if best_cand is None or out.gain > best_cand.gain + 1e-12:
            best_cand = out
            best_is_composed = composed

    try:
        if parent_empty:
            blocks = allocate_cass_blocks(scored, ep.limit, excluded_tensors=set(), max_blocks=MAX_LOCALIZED_BLOCKS)
            if not blocks:
                return False
            adapter = ElasticCassAdapter(ep.orig, ep.limit, blocks)
            origin = EvalOutcome(0.0, 0.0, -float("inf"), 0, {}, "received")
            out = scalar_adanaged_lmo_search(adapter, oracle, rng, origin, oracle.remaining(), "cass_standalone")
            consider(out, composed=False)

        elif not parent_heavy:
            # Compact leader (<= 55% of ep.limit): keep 100% of leader intact + add 1 coupling coord
            # + up to 5 localized internal blocks in remaining >= 45% edit cap.
            free_cap = ep.limit - parent_size
            blocks = allocate_cass_blocks(
                scored,
                free_cap,
                excluded_tensors=set(parent_leader.keys()),
                max_blocks=MAX_LOCALIZED_BLOCKS - 1,
            )
            adapter = ElasticCassAdapter(
                ep.orig,
                ep.limit,
                blocks,
                tau_core=parent_leader,
                include_core_coord=True,
            )
            origin = EvalOutcome(parent_gain, parent_se, float(ep.best[1]), parent_size, parent_leader, ep.name)
            out = scalar_adanaged_lmo_search(adapter, oracle, rng, origin, oracle.remaining(), "cass_composed")
            consider(out, composed=True)

        else:
            # Budget-heavy leader (> 55% of ep.limit, e.g., bert 86%, gpt-2 98%, chemberta 100%):
            # Apply CASS structured delta filtering to split into tau_core (<= 55%) and tau_tail (~45%).
            core_cap = int(CORE_CAP_FRAC * ep.limit)
            tau_core, tau_tail = partition_leader_cass(
                parent_leader, ep.orig, ep.shapes, input_rms_map, core_cap, kinds=ep.kinds
            )
            _safe_log(
                ep,
                "cass_leader_partition",
                parent_size=parent_size,
                core_size=_edit_size(tau_core),
                tail_size=_edit_size(tau_tail),
            )

            # Probe 1: CASS-denoised core alone (serves as denoised check + composed origin).
            core_out = oracle.evaluate(tau_core, "cass_core_alone") if tau_core else None
            consider(core_out, composed=True)

            # Probe 2 (if >= 3 calls left): in-place CASS-reweighted leader (1.45*core + 0.55*tail, 0 extra edits).
            inplace_adapter = ElasticCassAdapter(
                ep.orig,
                ep.limit,
                blocks=[],
                tau_core=tau_core,
                tau_tail=tau_tail,
                include_core_coord=True,
                include_tail_coord=bool(tau_tail),
            )
            if oracle.remaining() >= 3 and inplace_adapter.dim >= 1:
                x_rew = np.zeros(inplace_adapter.dim, dtype=np.float64)
                if inplace_adapter.core_idx is not None:
                    x_rew[inplace_adapter.core_idx] = 0.45
                if inplace_adapter.tail_idx is not None:
                    x_rew[inplace_adapter.tail_idx] = -0.45
                rew_out = oracle.evaluate(inplace_adapter.to_edits(x_rew), "cass_inplace_reweight")
                consider(rew_out, composed=True)

            core_preserved = (
                core_out is not None
                and core_out.gain >= CORE_RETENTION_MIN * parent_gain
            )
            free_cap = ep.limit - _edit_size(tau_core)
            blocks = allocate_cass_blocks(
                scored,
                free_cap,
                excluded_tensors=set(tau_core.keys()),
                max_blocks=min(4, MAX_LOCALIZED_BLOCKS - 1),
            )

            if core_preserved and blocks and oracle.remaining() >= 2:
                # Jointly optimize CASS-filtered core scale + localized internal blocks inside freed 45% cap.
                comp_adapter = ElasticCassAdapter(
                    ep.orig,
                    ep.limit,
                    blocks=blocks,
                    tau_core=tau_core,
                    include_core_coord=True,
                )
                out = scalar_adanaged_lmo_search(
                    comp_adapter, oracle, rng, core_out, oracle.remaining(), "cass_elastic_composed"
                )
                consider(out, composed=True)
            elif inplace_adapter.dim >= 1 and oracle.remaining() >= 2:
                # Leader tail carries critical signal: refine leader strata in-place (0 extra edits!)
                # and reserve up to 2 calls for top standalone internal check if budget allows.
                origin = EvalOutcome(parent_gain, parent_se, float(ep.best[1]), parent_size, parent_leader, ep.name)
                inplace_budget = oracle.remaining() - (2 if oracle.remaining() >= 6 else 0)
                out_in = scalar_adanaged_lmo_search(
                    inplace_adapter, oracle, rng, origin, inplace_budget, "cass_inplace_lmo"
                )
                consider(out_in, composed=True)
                if oracle.remaining() >= 2:
                    s_blocks = allocate_cass_blocks(scored, ep.limit, excluded_tensors=set(), max_blocks=2)
                    if s_blocks:
                        s_adapter = ElasticCassAdapter(ep.orig, ep.limit, s_blocks)
                        s_orig = EvalOutcome(0.0, 0.0, -float("inf"), 0, {}, "received")
                        out_s = scalar_adanaged_lmo_search(
                            s_adapter, oracle, rng, s_orig, oracle.remaining(), "cass_standalone_fb"
                        )
                        consider(out_s, composed=False)
    except BudgetStop:
        pass

    if best_cand is not None and screening_guard_accepts(
        best_cand,
        parent_gain=parent_gain,
        parent_se=parent_se,
        parent_empty=parent_empty,
        composed_with_parent=best_is_composed,
    ):
        ep.leader = best_cand.edits
        ep.name = best_cand.label
        ep.best = (best_cand.gain, best_cand.nll_neg, -best_cand.edited_count)
        _safe_log(
            ep,
            "cass_lmo_adopt",
            proposal=best_cand.label,
            gain=best_cand.gain,
            se=best_cand.se,
            parent_gain=parent_gain,
            edited=best_cand.edited_count,
            composed=best_is_composed,
        )
        return True

    # Explicitly preserve parent leader (or empty dict) when guard does not accept.
    ep.leader = parent_leader
    _safe_log(
        ep,
        "cass_lmo_keep_parent",
        parent_gain=parent_gain,
        best_cand_gain=best_cand.gain if best_cand is not None else None,
        calls=oracle.calls_made,
    )
    return False


def run_round_00048(api, seed: int = 1, max_passes: int = 49) -> dict:
    """Run frozen parent Moment + margin verbatim, followed by residual-budget CASS-LMO refinement."""
    from adaptive import (
        Episode,
        branch_gates,
        classifier,
        moments,
        residual_groups,
        size,
        structural_priors,
    )
    from alignment import dual_encoder, metric_readout, symmetries
    from calibrated import dense_repairs, token_repairs
    from experiment import head_layout
    import fewshot
    from joint import scale_outliers
    from moment_repair import moments as moment_extra
    from proposals import embedding_anchor, peer_norms
    from solve import BudgetStop, spread
    from speech import ctc
    from structural import residual_bypass_candidates, structural_candidates

    cap = min(MAX_PASSES_HARD, int(max_passes))
    ep = Episode(api, seed, cap)
    ep.margin_search = True
    _safe_log(
        ep,
        "round_00048_config",
        method="cass_lmo",
        seed=seed,
        cap=ep.cap,
        limit=ep.limit,
        sources=["arXiv:2609.34184", "arXiv:2606.14970"],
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
        priors = moments(ep) + symmetries(ep) + structural_priors(ep)
        additional = moment_extra(ep)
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

        # --- Round 00048 single change: Residual-budget CASS + AdaNAGED (l_inf-LMO) ---
        confirm_reserve = (
            max(1, (len(ep.check) + 383) // 384)
            if getattr(ep, "shot_quality", 0) > max(ep.best[0], 0)
            else 1
        )
        cass_lmo_refine(ep, seed=seed, confirm_reserve=confirm_reserve)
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
