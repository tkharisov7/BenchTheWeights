"""Round 00071 challenger: Reference-Free Activation-Calibrated SVD Weight Recovery (ASVD-Recover).

Primary research source:
  Suhang Yao, Xin Li, Xijun Wang, Yufei Wang, Yeying Jin, and Zhibo Chen,
  "Training-free Acceleration for Blind Compressed Image Restoration via Activation-Calibrated
  Singular Value Decomposition", arXiv:2610.29959v1 (Oct 2026; IEEE JETCAS,
  DOI 10.1109/JETCAS.2026.3745896), Sec. IV-G Eq. 9-12 & Sec. V-D.

Single falsifiable change vs. frozen parent `baselines/zo/moment-zo.pyz`:
  Preserves parent search rule, interface repairs, combination loop, and unmodified single locked
  > 2*SE confirmation on untouched `ep.check`. Adds a reference-free Activation-Calibrated SVD
  weight-recovery proposal generator (2 charged `fit` `channel_stats` reads + up to 4 closed-form
  ASVD candidates placed directly after `priors`, trimming low-yield tail `gates[4:]`/`norms[4:]`
  and non-positive classifier refits so ASVD proposals are screened across every family).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re

import numpy as np


# Fixed policy constants (identical across all tasks; zero task-ID tuning).
MAX_PASSES_HARD = 49
TIME_RESERVE_STAGE_SEC = 25.0
MIN_PRECONFIRM_BUDGET_FOR_ASVD = 6

# SVD scan limits (fast CPU runtime, BF16-rounding invariant per arXiv:2611.23615).
MAX_SCAN_MODULES = 128
MAX_SVD_EVAL_MODULES = 72
MAX_TENSOR_NUMEL = 4_500_000
MAX_MIN_DIM_SVD = 1024
MAX_LARGE_DIM_SVD = 4096
MIN_MATRIX_DIM = 4

# Activation-calibrated scaling floor & conditioning (arXiv:2610.29959 Sec. IV-G & Sec. V-D).
ACT_SCALE_FLOOR_RATIO = 0.05
ACT_SCALE_CLIP_LO = 0.05
ACT_SCALE_CLIP_HI = 20.0
ACT_SCALE_POWER = 0.50

# Reference-free peer anomaly thresholds & proposal limits.
ANOMALY_SCORE_MIN = 1.80
SPIKE_Z_MIN = 2.00
TAIL_Z_MIN = 1.80
SCALE_Z_MIN = 2.00
JOINT_SCORE_MIN = 2.20
MAX_ASVD_PROPOSALS = 4
SAFE_WEIGHT_CLIP = 9999.0


@dataclass(frozen=True)
class LayerSpec:
    module_name: str
    module_type: str
    tensor_name: str
    shape: tuple[int, ...]
    out_dim: int
    in_channels: int
    kernel_numel: int
    transposed: bool
    role_key: str
    order: int


@dataclass
class LayerSpectralProfile:
    spec: LayerSpec
    d_l: np.ndarray
    d_r: np.ndarray
    s: np.ndarray
    tail_frac: float
    eff_rank: float
    r90_frac: float
    spike_ratio: float
    top_med_ratio: float
    log_frob: float
    w_log_rms: float
    log_act_gain: float
    act_disp: float
    has_in_act: bool
    has_out_act: bool


@dataclass
class ScoredLayer:
    profile: LayerSpectralProfile
    total_score: float
    z_tail: float
    z_spike: float
    z_scale: float
    z_disp: float
    z_wrms: float
    peer_med_top_med: float
    peer_med_tail_frac: float
    peer_med_r90_frac: float
    peer_med_eff_rank: float
    peer_med_log_frob: float
    peer_med_w_log_rms: float
    peer_count: int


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


def discover_projection_layers(info: dict) -> list[LayerSpec]:
    """Enumerate Linear, Conv1D, Conv2d, and Conv1d weight tensors eligible for ASVD."""
    shapes = {t["name"]: tuple(t["shape"]) for t in info["tensors"]}
    layers: list[LayerSpec] = []
    for order, mod in enumerate(info["modules"]):
        name = mod["name"]
        kind = mod["type"]
        if "Transpose" in kind:
            continue
        if kind not in ("Linear", "Conv1D", "Conv2d", "Conv1d"):
            continue
        wname = name + ".weight"
        sh = shapes.get(wname)
        if sh is None:
            continue
        numel = int(np.prod(sh))
        if numel <= 0 or numel > MAX_TENSOR_NUMEL:
            continue
        transposed = False
        if kind == "Linear":
            if len(sh) != 2:
                continue
            out_dim, in_ch, k_numel = int(sh[0]), int(sh[1]), 1
        elif kind == "Conv1D":
            if len(sh) != 2:
                continue
            in_ch, out_dim, k_numel = int(sh[0]), int(sh[1]), 1
            transposed = True
        elif kind == "Conv2d":
            if len(sh) != 4:
                continue
            out_dim, in_ch = int(sh[0]), int(sh[1])
            k_numel = int(sh[2] * sh[3])
            if in_ch < 2:
                # Skip depthwise 1-channel convs where cross-channel mixing is absent.
                continue
        else:  # Conv1d
            if len(sh) != 3:
                continue
            out_dim, in_ch, k_numel = int(sh[0]), int(sh[1]), int(sh[2])
            if in_ch < 2:
                continue
        in_eff = in_ch * k_numel
        if min(out_dim, in_eff) < MIN_MATRIX_DIM:
            continue
        if min(out_dim, in_eff) > MAX_MIN_DIM_SVD or max(out_dim, in_eff) > MAX_LARGE_DIM_SVD:
            continue
        role_key = re.sub(r"(?<=\.)\d+(?=\.|$)", "#", name)
        layers.append(
            LayerSpec(
                module_name=name,
                module_type=kind,
                tensor_name=wname,
                shape=sh,
                out_dim=out_dim,
                in_channels=in_ch,
                kernel_numel=k_numel,
                transposed=transposed,
                role_key=role_key,
                order=order,
            )
        )
    if len(layers) > MAX_SCAN_MODULES:
        idx = np.unique(np.linspace(0, len(layers) - 1, MAX_SCAN_MODULES, dtype=int))
        layers = [layers[int(i)] for i in idx]
    return layers


def _to_matrix(weight: np.ndarray, spec: LayerSpec) -> np.ndarray:
    arr = np.asarray(weight, dtype=np.float64)
    if spec.transposed:
        return arr.T
    return arr.reshape(spec.out_dim, spec.in_channels * spec.kernel_numel)


def _from_matrix(mat: np.ndarray, spec: LayerSpec, dtype) -> np.ndarray:
    if spec.transposed:
        out = mat.T.reshape(spec.shape)
    else:
        out = mat.reshape(spec.shape)
    return np.clip(out, -SAFE_WEIGHT_CLIP, SAFE_WEIGHT_CLIP).astype(dtype, copy=False)


def _norm_rms_scale(rms: np.ndarray) -> np.ndarray:
    """Normalized activation scaling vector with scaling floor (arXiv:2610.29959 Sec. V-D)."""
    r = np.asarray(rms, dtype=np.float64)
    pos = r[np.isfinite(r) & (r > 0)]
    if len(pos) == 0:
        return np.ones_like(r, dtype=np.float64)
    med = float(np.median(pos))
    if not math.isfinite(med) or med <= 1e-12:
        return np.ones_like(r, dtype=np.float64)
    floor = ACT_SCALE_FLOOR_RATIO * med + 1e-12
    ratio = np.clip(np.maximum(np.where(np.isfinite(r), r, med), floor) / med, ACT_SCALE_CLIP_LO, ACT_SCALE_CLIP_HI)
    return np.power(ratio, ACT_SCALE_POWER)


def _extract_replicated_rms(packs: list[dict], key_prefix: str, expected_len: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """Read replicated channel RMS = sqrt(mean^2 + var) from two fit-split channel_stats dicts."""
    halves = []
    for pack in packs:
        mk = key_prefix + ":mean"
        vk = key_prefix + ":var"
        if mk not in pack or vk not in pack:
            return np.ones(expected_len, dtype=np.float64), np.zeros((2, expected_len)), False
        m = np.asarray(pack[mk], dtype=np.float64).ravel()
        v = np.asarray(pack[vk], dtype=np.float64).ravel()
        if len(m) != expected_len or len(v) != expected_len:
            return np.ones(expected_len, dtype=np.float64), np.zeros((2, expected_len)), False
        if not (np.isfinite(m).all() and np.isfinite(v).all()):
            return np.ones(expected_len, dtype=np.float64), np.zeros((2, expected_len)), False
        rms = np.sqrt(np.maximum(m * m + np.maximum(v, 0.0), 0.0))
        halves.append(rms)
    stacked = np.stack(halves, axis=0)
    pooled = np.sqrt(np.mean(stacked * stacked, axis=0))
    return pooled, stacked, True


def _replicated_dispersion(stacked_rms: np.ndarray) -> float:
    """Upper-tail channel log-RMS dispersion replicated across both fit halves."""
    if stacked_rms.shape[1] < 4:
        return 0.0
    devs = []
    for row in stacked_rms:
        pos = row[row > 1e-12]
        if len(pos) < 4:
            return 0.0
        med = float(np.median(pos))
        lr = np.log(np.maximum(row, 1e-4 * med + 1e-12))
        devs.append(np.abs(lr - np.median(lr)))
    rep = np.minimum(devs[0], devs[1])
    return float(np.quantile(rep, 0.90))


def _singular_values_fast(mat: np.ndarray) -> np.ndarray:
    """Fast singular values of W_tilde via smaller Gram matrix when rectangular."""
    m, n = mat.shape
    if min(m, n) <= 256:
        return np.linalg.svd(mat, compute_uv=False)
    if m <= n:
        gram = mat @ mat.T
    else:
        gram = mat.T @ mat
    evals = np.linalg.eigvalsh(gram)
    return np.sqrt(np.maximum(evals[::-1], 0.0))


def _gavish_donoho_omega(beta: float) -> float:
    b = float(np.clip(beta, 1e-4, 1.0))
    return 0.56 * (b ** 3) - 0.95 * (b ** 2) + 1.82 * b + 1.43


def _robust_z_scores(values: np.ndarray, floor_scale: float = 0.05) -> tuple[np.ndarray, float]:
    med = float(np.median(values))
    mad = float(1.4826 * np.median(np.abs(values - med)))
    scale = max(mad, floor_scale)
    return (values - med) / scale, med


def profile_layers(ep, layers: list[LayerSpec], packs: list[dict]) -> list[LayerSpectralProfile]:
    """Compute activation-calibrated spectral profiles W_tilde = D_l W D_r (arXiv:2610.29959 Eq. 10)."""
    # If many layers exist, keep uniformly spaced backbone + top activation-gain/dispersion outliers.
    selected = layers
    if len(layers) > MAX_SVD_EVAL_MODULES:
        quick = []
        for idx, spec in enumerate(layers):
            in_r, in_s, ok_in = _extract_replicated_rms(packs, spec.module_name + ":in", spec.in_channels)
            out_r, out_s, ok_out = _extract_replicated_rms(packs, spec.module_name + ":out", spec.out_dim)
            disp = _replicated_dispersion(out_s) if ok_out else 0.0
            gain = abs(math.log((float(np.median(out_r)) + 1e-6) / (float(np.median(in_r)) + 1e-6))) if (ok_in and ok_out) else 0.0
            quick.append((disp + 0.5 * gain, idx))
        top_idx = {idx for _, idx in sorted(quick, reverse=True)[: MAX_SVD_EVAL_MODULES // 2]}
        uni_idx = set(np.linspace(0, len(layers) - 1, MAX_SVD_EVAL_MODULES, dtype=int).tolist())
        chosen = sorted(top_idx | uni_idx)[:MAX_SVD_EVAL_MODULES]
        selected = [layers[i] for i in chosen]

    profiles: list[LayerSpectralProfile] = []
    for spec in selected:
        w_raw = ep.orig(spec.tensor_name)
        if not np.isfinite(w_raw).all():
            continue
        w_mat = _to_matrix(w_raw, spec)
        w_rms = float(np.sqrt(np.mean(w_mat * w_mat)))
        if not math.isfinite(w_rms) or w_rms <= 1e-12:
            continue

        in_r, in_s, ok_in = _extract_replicated_rms(packs, spec.module_name + ":in", spec.in_channels)
        out_r, out_s, ok_out = _extract_replicated_rms(packs, spec.module_name + ":out", spec.out_dim)

        d_l = _norm_rms_scale(out_r) if ok_out else np.ones(spec.out_dim, dtype=np.float64)
        if ok_in:
            d_r_ch = _norm_rms_scale(in_r)
            d_r = np.repeat(d_r_ch, spec.kernel_numel) if spec.kernel_numel > 1 else d_r_ch
        else:
            d_r = np.ones(spec.in_channels * spec.kernel_numel, dtype=np.float64)

        w_tilde = (d_l[:, None] * w_mat) * d_r[None, :]
        try:
            s = _singular_values_fast(w_tilde)
        except np.linalg.LinAlgError:
            continue
        if len(s) < 2 or not np.isfinite(s).all() or s[0] <= 1e-12:
            continue

        m, n = w_tilde.shape
        beta = min(m, n) / max(m, n)
        omega = _gavish_donoho_omega(beta)
        s_med = max(float(np.median(s)), 1e-12)
        tau_gd = omega * s_med
        s2 = s * s
        energy = float(np.sum(s2))
        if energy <= 1e-24:
            continue
        tail_frac = float(np.sum(s2[s < tau_gd]) / energy)
        p = s2 / energy
        cum = np.cumsum(p)
        r90 = int(np.searchsorted(cum, 0.90)) + 1
        r90_frac = float(min(len(s), r90) / len(s))
        eff_rank = float(math.exp(-float(np.sum(p * np.log(np.maximum(p, 1e-15))))) / len(s))
        spike_ratio = float(math.log(max(float(s[0]), 1e-12) / max(float(s[1]), 1e-12)))
        top_med_ratio = float(math.log(max(float(s[0]), 1e-12) / s_med))
        log_frob = float(math.log(math.sqrt(energy / (m * n)) + 1e-12))
        w_log_rms = float(math.log(w_rms + 1e-12))

        if ok_in and ok_out:
            log_act_gain = float(math.log((float(np.median(out_r)) + 1e-6) / (float(np.median(in_r)) + 1e-6)))
            act_disp = max(0.0, _replicated_dispersion(out_s) - 0.65 * _replicated_dispersion(in_s))
        elif ok_out:
            log_act_gain = 0.0
            act_disp = _replicated_dispersion(out_s)
        else:
            log_act_gain = 0.0
            act_disp = 0.0

        profiles.append(
            LayerSpectralProfile(
                spec=spec,
                d_l=d_l,
                d_r=d_r,
                s=s,
                tail_frac=tail_frac,
                eff_rank=eff_rank,
                r90_frac=r90_frac,
                spike_ratio=spike_ratio,
                top_med_ratio=top_med_ratio,
                log_frob=log_frob,
                w_log_rms=w_log_rms,
                log_act_gain=log_act_gain,
                act_disp=act_disp,
                has_in_act=ok_in,
                has_out_act=ok_out,
            )
        )
    return profiles


def score_spectral_anomalies(profiles: list[LayerSpectralProfile]) -> list[ScoredLayer]:
    """Reference-free peer-role Median/MAD robust z-scoring across activation-calibrated spectra."""
    if not profiles:
        return []
    by_role_shape: dict[tuple, list[int]] = {}
    by_type_shape: dict[tuple, list[int]] = {}
    by_type: dict[str, list[int]] = {}
    for idx, prof in enumerate(profiles):
        by_role_shape.setdefault((prof.spec.role_key, prof.spec.shape), []).append(idx)
        by_type_shape.setdefault((prof.spec.module_type, prof.spec.shape), []).append(idx)
        by_type.setdefault(prof.spec.module_type, []).append(idx)

    # Assign each profile to the tightest peer group with >= 3 members (fallback: all profiles).
    groups: dict[tuple, list[int]] = {}
    for idx, prof in enumerate(profiles):
        k1 = ("rs", prof.spec.role_key, prof.spec.shape)
        k2 = ("ts", prof.spec.module_type, prof.spec.shape)
        k3 = ("t", prof.spec.module_type)
        if len(by_role_shape[(prof.spec.role_key, prof.spec.shape)]) >= 3:
            groups.setdefault(k1, []).append(idx)
        elif len(by_type_shape[(prof.spec.module_type, prof.spec.shape)]) >= 3:
            groups.setdefault(k2, []).append(idx)
        elif len(by_type[prof.spec.module_type]) >= 3:
            groups.setdefault(k3, []).append(idx)
        else:
            groups.setdefault(("all",), []).append(idx)

    scored: list[ScoredLayer] = []
    for member_indices in groups.values():
        g = [profiles[i] for i in member_indices]
        n_peers = len(g)
        if n_peers >= 3:
            ztail_f, med_tail = _robust_z_scores(np.array([p.tail_frac for p in g]), 0.03)
            zrank, med_eff_rank = _robust_z_scores(np.array([p.eff_rank for p in g]), 0.03)
            zr90, med_r90 = _robust_z_scores(np.array([p.r90_frac for p in g]), 0.04)
            zsp1, _ = _robust_z_scores(np.array([p.spike_ratio for p in g]), 0.15)
            zsp2, med_top_med = _robust_z_scores(np.array([p.top_med_ratio for p in g]), 0.18)
            zfrob, med_log_frob = _robust_z_scores(np.array([p.log_frob for p in g]), 0.18)
            zwrms, med_w_rms = _robust_z_scores(np.array([p.w_log_rms for p in g]), 0.18)
            zgain, _ = _robust_z_scores(np.array([p.log_act_gain for p in g]), 0.20)
            zdisp_arr, _ = _robust_z_scores(np.array([p.act_disp for p in g]), 0.12)
        else:
            med_tail = float(np.median([p.tail_frac for p in g]))
            med_eff_rank = float(np.median([p.eff_rank for p in g]))
            med_r90 = float(np.median([p.r90_frac for p in g]))
            med_top_med = float(np.median([p.top_med_ratio for p in g]))
            med_log_frob = float(np.median([p.log_frob for p in g]))
            med_w_rms = float(np.median([p.w_log_rms for p in g]))
            ztail_f = np.zeros(n_peers)
            zrank = np.zeros(n_peers)
            zr90 = np.zeros(n_peers)
            zsp1 = np.array([max(0.0, (p.spike_ratio - 1.5) / 0.5) for p in g])
            zsp2 = np.zeros(n_peers)
            zfrob = np.zeros(n_peers)
            zwrms = np.zeros(n_peers)
            zgain = np.zeros(n_peers)
            zdisp_arr = np.array([max(0.0, (p.act_disp - 0.6) / 0.25) for p in g])

        for j, prof in enumerate(g):
            z_tail = float(max(0.0, ztail_f[j]) + 0.7 * max(0.0, zrank[j]) + 0.5 * max(0.0, zr90[j]))
            z_spike = float(max(0.0, zsp1[j]) + 0.7 * max(0.0, zsp2[j]))
            z_wrms = float(abs(zwrms[j]))
            z_scale = float(max(abs(zfrob[j]), z_wrms) + 0.5 * abs(zgain[j]))
            z_disp = float(max(0.0, zdisp_arr[j]))
            peak = max(z_tail, z_spike, z_scale, z_disp)
            total = peak + 0.35 * (z_tail + z_spike + z_scale + z_disp)
            scored.append(
                ScoredLayer(
                    profile=prof,
                    total_score=total,
                    z_tail=z_tail,
                    z_spike=z_spike,
                    z_scale=z_scale,
                    z_disp=z_disp,
                    z_wrms=z_wrms,
                    peer_med_top_med=med_top_med,
                    peer_med_tail_frac=med_tail,
                    peer_med_r90_frac=med_r90,
                    peer_med_eff_rank=med_eff_rank,
                    peer_med_log_frob=med_log_frob,
                    peer_med_w_log_rms=med_w_rms,
                    peer_count=n_peers,
                )
            )
    scored.sort(key=lambda item: (-item.total_score, item.profile.spec.order))
    return scored


def project_asvd_to_limit(
    ep,
    spec: LayerSpec,
    w_orig: np.ndarray,
    w_hat_mat: np.ndarray,
    d_l: np.ndarray,
    d_r: np.ndarray,
    available: int,
    prefer_sparse_entries: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Map repaired matrix W_hat strictly inside available parameter cap using activation weighting."""
    if available < 1:
        return {}
    w_mat = _to_matrix(w_orig, spec)
    if not np.isfinite(w_hat_mat).all():
        return {}
    w_hat_clipped = np.clip(w_hat_mat, -SAFE_WEIGHT_CLIP, SAFE_WEIGHT_CLIP)
    delta_mat = w_hat_clipped - w_mat
    if not np.any(delta_mat != 0):
        return {}

    delta_w = (d_l[:, None] * delta_mat) * d_r[None, :]
    total_energy = float(np.sum(delta_w * delta_w))
    if not math.isfinite(total_energy) or total_energy <= 1e-24:
        return {}

    # Check if activation-weighted delta is highly concentrated on sparse entries (bit-flip/spike).
    flat_abs = np.abs(delta_w).ravel()
    sparse_cap = min(available, max(16, int(0.05 * w_mat.size)))
    use_entries = prefer_sparse_entries or (w_mat.size > available)
    if sparse_cap < w_mat.size:
        top_part = np.argpartition(-flat_abs, sparse_cap - 1)[:sparse_cap]
        conc = float(np.sum(flat_abs[top_part] ** 2) / total_energy)
    else:
        conc = 0.0

    if w_mat.size <= available and not (prefer_sparse_entries and conc >= 0.75):
        candidate = _from_matrix(w_hat_clipped, spec, w_orig.dtype)
        return ep.changes({spec.tensor_name: candidate})

    # Concentrated sparse outlier/spike regime: edit only top activation-weighted entries.
    if conc >= 0.60 or (w_mat.shape[1] > available and w_mat.shape[0] > available):
        k = min(available, sparse_cap if (prefer_sparse_entries and conc >= 0.75) else available)
        if k <= 0:
            return {}
        chosen = np.argpartition(-flat_abs, k - 1)[:k]
        mat_new = w_mat.copy()
        mat_new.ravel()[chosen] = w_hat_clipped.ravel()[chosen]
        candidate = _from_matrix(mat_new, spec, w_orig.dtype)
        return ep.changes({spec.tensor_name: candidate})

    # Structured slice projection: pick axis with higher row/column granularity that fits.
    row_size = w_mat.shape[1]
    col_size = w_mat.shape[0]
    row_cap = available // row_size
    col_cap = available // col_size
    mat_new = w_mat.copy()
    if row_cap >= 1 and (row_cap * row_size >= col_cap * col_size or col_cap < 1):
        row_e = np.sum(delta_w * delta_w, axis=1)
        rows = np.argsort(-row_e, kind="stable")[: min(row_cap, w_mat.shape[0])]
        mat_new[rows, :] = w_hat_clipped[rows, :]
    elif col_cap >= 1:
        col_e = np.sum(delta_w * delta_w, axis=0)
        cols = np.argsort(-col_e, kind="stable")[: min(col_cap, w_mat.shape[1])]
        mat_new[:, cols] = w_hat_clipped[:, cols]
    else:
        chosen = np.argpartition(-flat_abs, available - 1)[:available]
        mat_new.ravel()[chosen] = w_hat_clipped.ravel()[chosen]
    candidate = _from_matrix(mat_new, spec, w_orig.dtype)
    return ep.changes({spec.tensor_name: candidate})


def build_asvd_candidate(ep, item: ScoredLayer, mode: str, available: int) -> tuple[str, dict] | None:
    """Apply closed-form Activation-Calibrated SVD operator (arXiv:2610.29959 Eq. 11-12)."""
    prof = item.profile
    spec = prof.spec
    w_orig = ep.orig(spec.tensor_name)
    w_mat = _to_matrix(w_orig, spec)
    d_l = prof.d_l
    d_r = prof.d_r

    if mode == "scale":
        if item.peer_count < 3:
            return None
        use_w = item.z_wrms >= 1.8
        delta_log = (item.peer_med_w_log_rms - prof.w_log_rms) if use_w else (item.peer_med_log_frob - prof.log_frob)
        factor = float(np.clip(math.exp(delta_log), 0.125, 8.0))
        if abs(factor - 1.0) < 0.08:
            return None
        w_hat_mat = w_mat * factor
        edits = project_asvd_to_limit(ep, spec, w_orig, w_hat_mat, d_l, d_r, available, prefer_sparse_entries=False)
        if not edits:
            return None
        return (f"ASVD scale ({factor:.2f}x) {spec.module_name}", edits)

    # Full SVD on activation-calibrated matrix W_tilde = D_l W D_r (Eq. 10-11).
    w_tilde = (d_l[:, None] * w_mat) * d_r[None, :]
    try:
        u, s, vt = np.linalg.svd(w_tilde, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if len(s) < 2 or not (np.isfinite(u).all() and np.isfinite(s).all() and np.isfinite(vt).all()):
        return None

    inv_dl = 1.0 / d_l
    inv_dr = 1.0 / d_r

    if mode == "spike":
        s_med = max(float(np.median(s)), 1e-12)
        peer_cap = s_med * math.exp(item.peer_med_top_med + 0.35) if item.peer_count >= 3 else float(s[1]) * 1.35
        cap = max(float(s[min(3, len(s) - 1)]), min(peer_cap, float(s[0]) * 0.70))
        if cap >= float(s[0]) * 0.92:
            return None
        excess = np.maximum(s - cap, 0.0)
        # Dampen only anomalous leading modes (top <= 4).
        excess[4:] = 0.0
        active = np.flatnonzero(excess > 0)
        if len(active) == 0:
            return None
        # Eq. 12 residual subtraction: W_hat = W - D_l^{-1} (U_a diag(excess) V_a^T) D_r^{-1}.
        corr_tilde = (u[:, active] * excess[active][None, :]) @ vt[active, :]
        w_hat_mat = w_mat - (inv_dl[:, None] * corr_tilde) * inv_dr[None, :]
        edits = project_asvd_to_limit(ep, spec, w_orig, w_hat_mat, d_l, d_r, available, prefer_sparse_entries=True)
        if not edits:
            return None
        return (f"ASVD spike-damp (k={len(active)}) {spec.module_name}", edits)

    if mode == "denoise":
        m, n = w_tilde.shape
        beta = min(m, n) / max(m, n)
        tau_gd = _gavish_donoho_omega(beta) * max(float(np.median(s)), 1e-12)
        above = int(np.sum(s >= tau_gd))
        r_min = max(2, int(0.12 * len(s)))
        r_max = max(r_min, int(0.75 * len(s)))
        r_peer = int(round(item.peer_med_r90_frac * len(s))) if item.peer_count >= 3 else -1
        if item.peer_count >= 3 and prof.eff_rank > item.peer_med_eff_rank * 1.12 and r_min <= r_peer <= r_max:
            # Peer-calibrated rank truncation in activation-weighted space (Eq. 11-12).
            r_eff = r_peer
            w_tilde_hat = (u[:, :r_eff] * s[:r_eff][None, :]) @ vt[:r_eff, :]
            tag = f"peer-r={r_eff}/{len(s)}"
        elif r_min <= above <= r_max:
            # Gavish-Donoho optimal hard truncation in activation-calibrated space (Eq. 11-12).
            r_eff = above
            w_tilde_hat = (u[:, :r_eff] * s[:r_eff][None, :]) @ vt[:r_eff, :]
            tag = f"gd-r={r_eff}/{len(s)}"
        else:
            # Soft singular-value shrinkage preserving signal modes while stripping bulk noise floor.
            tau_soft = max(float(np.quantile(s, 0.35)), 0.5 * float(np.median(s)))
            s_shrunk = np.sqrt(np.maximum(s * s - tau_soft * tau_soft, 0.0))
            if float(np.max(s_shrunk)) <= 1e-12:
                return None
            if int(np.sum(s_shrunk > 0)) < r_min:
                r_eff = min(len(s) - 1, max(2, int(0.35 * len(s))))
                w_tilde_hat = (u[:, :r_eff] * s[:r_eff][None, :]) @ vt[:r_eff, :]
                tag = f"r={r_eff}/{len(s)}"
            else:
                w_tilde_hat = (u * s_shrunk[None, :]) @ vt
                tag = "soft"
        w_hat_mat = (inv_dl[:, None] * w_tilde_hat) * inv_dr[None, :]
        edits = project_asvd_to_limit(ep, spec, w_orig, w_hat_mat, d_l, d_r, available, prefer_sparse_entries=False)
        if not edits:
            return None
        return (f"ASVD denoise ({tag}) {spec.module_name}", edits)

    return None


def asvd_recover_proposals(ep) -> list[tuple[str, dict]]:
    """Generate <= 4 reference-free Activation-Calibrated SVD proposals using 2 charged fit reads."""
    remaining_preconfirm = ep.cap - 1 - ep.passes
    if remaining_preconfirm < MIN_PRECONFIRM_BUDGET_FOR_ASVD:
        return []
    if ep.api.usage().get("time_remaining_sec", 1500) < TIME_RESERVE_STAGE_SEC:
        return []
    if len(ep.fit) < 2:
        return []

    layers = discover_projection_layers(ep.info)
    if not layers:
        return []

    from solve import spread

    dev_fields = ep.info.get("dev_fields", {})
    is_var_audio = ("lengths" in dev_fields) or (ep.objective in ("asr", "audio_reconstruction"))
    n_diag = 2 if is_var_audio else min(len(ep.fit), 16 if ep.objective != "classification" else 32)
    diag_ids = spread(ep.fit, max(2, n_diag))
    halves = [diag_ids[0::2], diag_ids[1::2]]
    if any(len(h) == 0 for h in halves):
        halves = [ep.fit[:1], ep.fit[1:2]]

    ep.install({})
    module_names = [layer.module_name for layer in layers]
    packs = [ep.read(ids, module_names, True, True, False) for ids in halves]

    profiles = profile_layers(ep, layers, packs)
    if not profiles:
        return []
    scored = score_spectral_anomalies(profiles)
    anomalous = [item for item in scored if item.total_score >= ANOMALY_SCORE_MIN]
    _safe_log(
        ep,
        "asvd_scan",
        eligible=len(layers),
        profiled=len(profiles),
        anomalous=len(anomalous),
        top=[
            dict(
                module=it.profile.spec.module_name,
                score=round(it.total_score, 3),
                z_tail=round(it.z_tail, 3),
                z_spike=round(it.z_spike, 3),
                z_scale=round(it.z_scale, 3),
                z_disp=round(it.z_disp, 3),
            )
            for it in scored[:4]
        ],
    )
    if not anomalous:
        return []

    proposals: list[tuple[str, dict]] = []
    seen_digests: set[str] = set()
    per_layer_best: list[tuple[ScoredLayer, str, dict]] = []

    def _add(cand: tuple[str, dict] | None, item: ScoredLayer | None = None) -> bool:
        if cand is None:
            return False
        label, edits = cand
        if not edits or edits_size(edits) > ep.limit:
            return False
        dig = edits_digest(edits)
        if dig in seen_digests:
            return False
        seen_digests.add(dig)
        proposals.append((label, edits))
        if item is not None and all(x[0].profile.spec.tensor_name != item.profile.spec.tensor_name for x in per_layer_best):
            per_layer_best.append((item, label, edits))
        return True

    # Build targeted closed-form ASVD operators for the top anomalous layers.
    for item in anomalous[:3]:
        if len(proposals) >= MAX_ASVD_PROPOSALS:
            break
        modes_ranked = sorted(
            [
                (item.z_spike if item.z_spike >= SPIKE_Z_MIN else -1.0, "spike"),
                (max(item.z_tail, item.z_disp) if max(item.z_tail, item.z_disp) >= TAIL_Z_MIN else -1.0, "denoise"),
                (item.z_scale if item.z_scale >= SCALE_Z_MIN else -1.0, "scale"),
            ],
            key=lambda x: -x[0],
        )
        added_for_layer = 0
        for strength, mode in modes_ranked:
            if strength < 0 or len(proposals) >= MAX_ASVD_PROPOSALS:
                continue
            cand = build_asvd_candidate(ep, item, mode, ep.limit)
            if _add(cand, item):
                added_for_layer += 1
                if added_for_layer >= (2 if item is anomalous[0] else 1):
                    break
        if added_for_layer == 0 and len(proposals) < MAX_ASVD_PROPOSALS:
            _add(build_asvd_candidate(ep, item, "denoise", ep.limit), item)

    # Joint multi-layer hypothesis when >= 2 strongly anomalous disjoint layers fit jointly.
    strong = [row for row in per_layer_best if row[0].total_score >= JOINT_SCORE_MIN]
    if len(strong) >= 2:
        joint_edits: dict = {}
        names = []
        for _, _, edits in strong[:2]:
            if joint_edits.keys().isdisjoint(edits) and edits_size(joint_edits) + edits_size(edits) <= ep.limit:
                joint_edits.update(edits)
                names.append(next(iter(edits.keys())).removesuffix(".weight"))
        if len(names) >= 2:
            dig = edits_digest(joint_edits)
            if dig not in seen_digests:
                seen_digests.add(dig)
                if len(proposals) >= MAX_ASVD_PROPOSALS:
                    proposals[-1] = ("ASVD joint " + " + ".join(names), joint_edits)
                else:
                    proposals.append(("ASVD joint " + " + ".join(names), joint_edits))

    _safe_log(
        ep,
        "asvd_proposals",
        count=len(proposals),
        labels=[lbl for lbl, _ in proposals],
        sizes=[edits_size(e) for _, e in proposals],
    )
    return proposals[:MAX_ASVD_PROPOSALS]


def run_round_00071(api, seed: int = 1, max_passes: int = 49):
    """Run frozen parent `moment-zo` policy with Reference-Free ASVD-Recover proposals."""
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
    from moment_repair import moments as moment_extra_proposals
    from proposals import embedding_anchor, peer_norms
    from solve import BudgetStop, spread
    from speech import ctc
    from structural import residual_bypass_candidates, structural_candidates

    ep = Episode(api, seed, min(MAX_PASSES_HARD, max_passes))
    ep.margin_search = True
    _safe_log(
        ep,
        "round_00071_config",
        source="arXiv:2610.29959v1",
        method="asvd_recover",
        max_asvd_proposals=MAX_ASVD_PROPOSALS,
        anomaly_min=ANOMALY_SCORE_MIN,
        act_scale_floor=ACT_SCALE_FLOOR_RATIO,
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
        additional = moment_extra_proposals(ep)
        ep.log("moment_proposals", count=len(additional))
        priors = additional[:6] + priors

        # Evaluate pure interface repair before internal edits (verbatim parent logic).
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
        interface_leader = ep.leader.copy()

        # Round 00071 single change: reference-free Activation-Calibrated SVD weight recovery.
        asvd_cands = asvd_recover_proposals(ep)
        asvd_labels = {lbl for lbl, _ in asvd_cands}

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

        # Front-load ASVD proposals directly after priors; trim low-yield tail gates/norms.
        candidates = (
            priors
            + asvd_cands
            + [(c.label, ep.candidate(c)) for c in anchored[:3]]
            + initial
            + gates[:4]
            + [(c.label, ep.candidate(c)) for c in norms[:4]]
        )

        if len(priors) >= 2:
            paired = {}
            for _, parts in priors[:4]:
                if not paired.keys().isdisjoint(parts) or size(paired) + size(parts) > ep.limit:
                    continue
                paired.update(parts)
            if paired and len(paired) > max(len(d) for _, d in priors[:4]):
                candidates.insert(1, ("paired structural hypothesis", paired))

        limit = ep.cap - (10 if layout else 6)
        ranked = []
        asvd_ranked = []
        for name, edits in candidates:
            if ep.passes >= limit:
                break
            value = ep.assess(name, edits)
            if value is not None:
                ranked.append((value, name, edits))
                if name in asvd_labels:
                    asvd_ranked.append((value, name, edits))

        ranked.sort(key=lambda x: x[0], reverse=True)
        combined = {}
        for value, name, edits in ranked[:5]:
            if not combined.keys().isdisjoint(edits) or size(combined) + size(edits) > ep.limit:
                continue
            combined = {**combined, **edits}
            if len(combined) > len(edits):
                score = ep.assess("joint internal repairs including " + name, combined)
                if score is not None and score[0] < value[0]:
                    break

        # Disjoint composition of best positive ASVD internal repair with initial interface leader.
        if interface_leader and asvd_ranked:
            asvd_ranked.sort(key=lambda x: x[0], reverse=True)
            best_val, best_lbl, best_asvd = asvd_ranked[0]
            if (
                best_val[0] > 0
                and interface_leader.keys().isdisjoint(best_asvd)
                and size(interface_leader) + size(best_asvd) <= ep.limit
                and ep.passes < ep.cap - 1
            ):
                ep.assess("interface + " + best_lbl, {**interface_leader, **best_asvd})

        if layout:
            contexts = [
                edits
                for idx, (val, _, edits) in enumerate(ranked[:3])
                if idx == 0 or val[0] > 0
            ]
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
