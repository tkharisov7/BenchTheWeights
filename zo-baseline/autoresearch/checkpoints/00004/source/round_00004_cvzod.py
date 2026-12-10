"""Round 00004 challenger: Activation-Hinted Control-Variate Zeroth-Order Descent (CV-ZOD).

Single coherent change on top of frozen parent `baselines/zo/moment-zo.pyz`:
Preserves the parent's entire interface, BN moment/margin, structural, and head-refit
pipeline verbatim. Whenever >= 5 pre-confirmation forward passes remain inside the strict
49-call ceiling, runs one residual-budget refinement stage combining:

  1. 2-call Reference-Free Activation-Shift Localization & Directional Hint (`fit` split):
     - Two charged `read(..., reduce="channel_stats", module_inputs=True, outputs=False)`
       calls on disjoint replicated `fit` halves (zero extra `evaluate` call, works on all
       objectives including slow-generation ASR and 3D Conv1d audio codecs).
     - Hierarchical peer-role Median/MAD z-scoring of input-to-output log-RMS gain and
       first-onset replicated channel dispersion innovation (suppressing downstream echoes),
       with a precision-invariant (BF16-stable) weight-channel RMS fallback for 3D Conv1d
       modules where `channel_stats` reduces along sequence length rather than channels.
     - Emits up to K <= 6 strictly disjoint localized multiplicative blocks plus a
       precision-invariant counter-scale directional hint vector `h` and (when composing
       on a compact parent leader) 1 zero-extra-edit-cost parent-delta coupling coordinate.
  2. Scalar-Only Control-Variate Zeroth-Order Descent (CV-ZOD; Ryabchenko, Qian & Mou,
     arXiv:2609.08277v2, Nov 2026, Eq. 2, Eq. 4, Alg. 2 & Remark 5.1):
     - Driven strictly by native scalar paired screening scores (`evaluate(model="both")`
       on `ep.screen`, cached by canonical edit SHA-256 digest).
     - Forms in-subspace control variate `m_t = P_{S_t} grad_hat` (Alg. 2) and spherical
       unbiased control-variate gradient estimate
       `G_t = m_t + d * (delta_t - <m_t, u_hat>) * u_hat` (Eq. 2).
     - Adapts step scale `alpha_rel = min(1, 1 / (d * sin^2(theta_t)))` from exponentially
       discounted full vs. orthogonal gradient-norm ratios (Eq. 4 & Remark 5.1), smoothly
       interpolating between O(1/T) hint-aligned speed and safe O(d/T) exploration.
     - Combines tie-expanding / loss-shrinking smoothing radii with immediate discrete
       fault-landmark probes (excision alpha=0, sign-flip alpha=-1, gain boost alpha=4).
  3. Strict scalar paired-SE screening guard protecting intact controls (zero false
     nominations) and strong parent leaders, followed by the parent's unmodified single
     locked > 2*SE confirmation on untouched `ep.check`.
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
TIME_RESERVE_STAGE_SEC = 25.0
TIME_RESERVE_CALL_SEC = 15.0

# Coordinate box: multiplier alpha = 1 + x in [-1.5, 5.0] covers sign-flip (-1.0),
# excision (0.0), and exact 0.25x -> 4.0x gain inversion (+4.0).
BOX_MIN = -2.5
BOX_MAX = 4.0
INIT_RADIUS = 0.65
MIN_RADIUS = 0.08
MAX_RADIUS = 2.0
ZERO_BLOCK_SCALE = 0.1

# Localization & block-allocation constants.
MIN_RESIDUAL_BUDGET = 5
MAX_LOCALIZED_BLOCKS = 6
MAX_SPLIT_MODULES = 2
OUTLIER_LOG_DEV_MIN = 0.85
HINT_LOG_DEV_MIN = 0.65

# CV-ZOD adaptive step-size discounting constant (arXiv:2609.08277v2, Remark 5.1).
CVZOD_GAMMA_DISC = 0.60

# Scalar paired-SE screening guard constants (intact-control safety + parent protection).
EMPTY_LEADER_Z_MIN = 2.00
COMPOSED_Z_MIN = 1.50
COMPOSED_REL_GAIN_MIN = 0.02
COMPOSED_SE_GAIN_MULT = 0.35
STANDALONE_Z_MIN = 2.00
STANDALONE_REL_GAIN_MIN = 0.05
STANDALONE_SE_GAIN_MULT = 0.50


@dataclass(frozen=True)
class ModuleTarget:
    module_name: str
    module_type: str
    peer_group: str  # "conv" | "linear" | "norm"
    role_key: str
    tensor_name: str
    shape: tuple[int, ...]
    out_axis: int
    order: int


@dataclass(frozen=True)
class ScoredModule:
    target: ModuleTarget
    score: float
    z_gain: float
    z_disp: float
    signed_gain_dev: float
    channel_outlier: np.ndarray
    channel_signed_delta: np.ndarray
    channel_aligned: bool


@dataclass(frozen=True)
class IndexBlock:
    tensor_name: str
    shape: tuple[int, ...]
    flat_indices: np.ndarray  # sorted unique int32 flat indices
    label: str
    score: float = 0.0
    prior_hint_x: float = 0.0

    @property
    def numel(self) -> int:
        return int(len(self.flat_indices))


def edits_size(edits: dict[str, tuple[np.ndarray, np.ndarray]]) -> int:
    return sum(len(item[0]) for item in edits.values())


def edits_digest(edits: dict[str, tuple[np.ndarray, np.ndarray]]) -> str:
    h = hashlib.sha256()
    for name in sorted(edits):
        ids, vals = edits[name]
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(np.ascontiguousarray(ids, dtype=np.int32).tobytes())
        h.update(b"\0")
        h.update(np.ascontiguousarray(vals, dtype=np.float32).tobytes())
        h.update(b"\n")
    return h.hexdigest()


def _sanitize_json(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (np.floating, np.integer)):
        v = float(value) if isinstance(value, np.floating) else int(value)
        return v if (not isinstance(v, float) or math.isfinite(v)) else None
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    return value


def _safe_log(ep, event: str, **details) -> None:
    ep.log(event, **_sanitize_json(details))


def role_template(module_name: str) -> str:
    """Replace interior numeric layer indices with '#' while preserving leaf sublayer roles."""
    return re.sub(r"(?<=\.)\d+(?=\.)", "#", module_name)


def channel_flat_indices(shape: tuple[int, ...], axis: int, channels: np.ndarray) -> np.ndarray:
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
    """Identify parameterized Conv/Linear/Norm modules eligible for activation-shift hints."""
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
            tname, out_axis = wn_mag, 0
        else:
            wname = name + ".weight"
            if wname not in shapes:
                continue
            tname = wname
            out_axis = 1 if (mtype == "Conv1D" or "Transpose" in mtype) else 0

        if tname in seen_tensors or tname in excluded:
            continue
        shape = shapes[tname]
        if len(shape) <= out_axis or shape[out_axis] < 2:
            continue
        seen_tensors.add(tname)
        targets.append(
            ModuleTarget(name, mtype, group, role_template(name), tname, shape, out_axis, order)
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
) -> tuple[dict[int, float], dict[int, float]]:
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


def _weight_channel_log_dev(weight: np.ndarray, out_axis: int) -> tuple[np.ndarray, np.ndarray] | None:
    """BF16-rounding-invariant per-channel weight log-RMS fallback for 3D Conv1d modules."""
    w = np.asarray(weight, dtype=np.float64)
    if w.ndim < 1 or out_axis >= w.ndim or not np.isfinite(w).all():
        return None
    moved = np.moveaxis(w, out_axis, 0)
    rms = (
        np.abs(moved) + 1e-6
        if moved.ndim == 1
        else np.sqrt(np.mean(moved * moved, axis=tuple(range(1, moved.ndim)))) + 1e-6
    )
    lr = np.log(rms)
    signed = lr - float(np.median(lr))
    return np.abs(signed), signed


def score_activation_shift(
    targets: list[ModuleTarget],
    stats_a: dict[str, np.ndarray],
    stats_b: dict[str, np.ndarray],
    orig_loader=None,
) -> list[ScoredModule]:
    """Reference-free hierarchical peer-role localization from 2 replicated channel_stats reads."""
    measured = []
    gain_raw: dict[int, float] = {}
    disp_raw: dict[int, float] = {}
    roles: dict[int, tuple[str, str]] = {}
    groups: dict[int, str] = {}

    for i, target in enumerate(targets):
        m = target.module_name
        out_keys = (m + ":out:mean", m + ":out:var")
        if not all(k in stats_a and k in stats_b for k in out_keys):
            continue
        mu_a = np.asarray(stats_a[m + ":out:mean"], dtype=np.float64)
        var_a = np.asarray(stats_a[m + ":out:var"], dtype=np.float64)
        mu_b = np.asarray(stats_b[m + ":out:mean"], dtype=np.float64)
        var_b = np.asarray(stats_b[m + ":out:var"], dtype=np.float64)
        if (
            mu_a.ndim != 1
            or len(mu_a) < 1
            or not (mu_a.shape == mu_b.shape == var_a.shape == var_b.shape)
            or not (
                np.isfinite(mu_a).all()
                and np.isfinite(var_a).all()
                and np.isfinite(mu_b).all()
                and np.isfinite(var_b).all()
            )
        ):
            continue

        c_out = target.shape[target.out_axis]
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

        aligned = len(mu_a) == c_out
        if aligned:
            a_c, signed_a_c = _replicated_channel_log_dev(e_a, e_b)
            # First-onset dispersion innovation suppresses downstream echoes of upstream faults.
            disp_raw[i] = max(0.0, float(np.quantile(a_c, 0.90)) - 0.7 * d_in)
        else:
            a_c = np.zeros(c_out, dtype=np.float64)
            signed_a_c = np.zeros(c_out, dtype=np.float64)
            if orig_loader is not None and int(math.prod(target.shape)) <= 4_000_000:
                try:
                    res = _weight_channel_log_dev(orig_loader(target.tensor_name), target.out_axis)
                    if res is not None and len(res[0]) == c_out:
                        a_c, signed_a_c = res
                        disp_raw[i] = 0.5 * float(np.quantile(a_c, 0.90))
                except Exception:
                    pass
            if i not in disp_raw and i not in gain_raw:
                continue

        roles[i] = (target.role_key, target.peer_group)
        groups[i] = target.peer_group
        measured.append((i, target, a_c, signed_a_c, aligned))

    if not measured:
        return []

    z_gain, gain_dev = _hierarchical_peer_zscores(gain_raw, roles, groups, floor=0.25, two_sided=True)
    z_disp, _ = _hierarchical_peer_zscores(disp_raw, roles, groups, floor=0.25, two_sided=False)

    scored = [
        ScoredModule(
            target=target,
            score=z_gain.get(i, 0.0) + z_disp.get(i, 0.0),
            z_gain=z_gain.get(i, 0.0),
            z_disp=z_disp.get(i, 0.0),
            signed_gain_dev=gain_dev.get(i, 0.0),
            channel_outlier=a_c,
            channel_signed_delta=signed_a_c,
            channel_aligned=aligned,
        )
        for i, target, a_c, signed_a_c, aligned in measured
    ]
    scored.sort(key=lambda item: (-item.score, item.target.order))
    return scored


def _compute_prior_hint(signed_deltas: np.ndarray, signed_gain_dev: float, is_outlier: bool) -> float:
    if is_outlier and len(signed_deltas) > 0:
        med = float(np.median(signed_deltas))
        if abs(med) >= HINT_LOG_DEV_MIN:
            return float(np.clip(math.exp(-med) - 1.0, -0.95, 3.0))
    if abs(signed_gain_dev) >= 0.85:
        return float(np.clip(math.exp(-signed_gain_dev) - 1.0, -0.90, 3.0))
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
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 40041]))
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
        share = 0.70 if (item.score >= 3.0 and item.score >= 1.8 * max(next_sc, 0.5)) else (
            0.55 if item.score >= 2.5 else 0.40
        )
        cap = remaining if slots_left == 1 else min(
            remaining, max(remaining // slots_left, int(remaining * share))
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
            cap2 = rem_after if slots_after == 1 else min(
                rem_after, max(rem_after // slots_after, int(rem_after * 0.35))
            )
            max_ch2 = min(c_out - len(out_ch), cap2 // elems_per_ch)
            out_set = set(map(int, out_ch.tolist()))
            comp_ch = np.array([int(c) for c in order_ch if int(c) not in out_set], dtype=np.int64)[:max_ch2]
            if len(out_ch) >= 1 and len(comp_ch) >= 1 and (len(out_ch) + len(comp_ch)) * elems_per_ch <= remaining:
                blocks.append(
                    IndexBlock(
                        t.tensor_name,
                        t.shape,
                        channel_flat_indices(t.shape, t.out_axis, out_ch),
                        f"{t.module_name}[outliers:{len(out_ch)}/{c_out}]",
                        item.score,
                        _compute_prior_hint(item.channel_signed_delta[out_ch], item.signed_gain_dev, True),
                    )
                )
                blocks.append(
                    IndexBlock(
                        t.tensor_name,
                        t.shape,
                        channel_flat_indices(t.shape, t.out_axis, comp_ch),
                        f"{t.module_name}[rest:{len(comp_ch)}/{c_out}]",
                        item.score * 0.9,
                        _compute_prior_hint(item.channel_signed_delta[comp_ch], item.signed_gain_dev, False),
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
            _compute_prior_hint(item.channel_signed_delta[chosen_ch], item.signed_gain_dev, not is_all),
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
    """Multiplicative adapter on disjoint localized blocks + optional zero-cost parent coupling."""

    def __init__(
        self,
        blocks: list[IndexBlock],
        originals: dict[str, np.ndarray],
        seed: int,
        base_ctx: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    ):
        self.blocks = list(blocks)
        self.base_ctx = base_ctx or {}
        self.has_coupling = bool(self.base_ctx)
        self.coupling_idx = len(self.blocks) if self.has_coupling else None
        self.dim = len(self.blocks) + (1 if self.has_coupling else 0)
        self.originals = originals

        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 40042]))
        self._by_tensor: dict[str, list[tuple[int, IndexBlock, np.ndarray, np.ndarray | None]]] = {}
        for j, block in enumerate(self.blocks):
            orig = originals[block.tensor_name]
            base_slice = orig.ravel()[block.flat_indices].astype(np.float32, copy=True)
            if float(np.linalg.norm(base_slice.astype(np.float64))) > 1e-12:
                fallback = None
            else:
                signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=block.numel)
                fallback = (ZERO_BLOCK_SCALE * signs).astype(np.float32)
            self._by_tensor.setdefault(block.tensor_name, []).append((j, block, base_slice, fallback))

        self._ctx_parts: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.dtype]] = {}
        for name, (ids, vals) in self.base_ctx.items():
            orig = originals[name]
            ids_i32 = np.ascontiguousarray(ids, dtype=np.int32)
            orig_vals = orig.ravel()[ids_i32].astype(np.float64, copy=True)
            self._ctx_parts[name] = (ids_i32, orig_vals, vals.astype(np.float64) - orig_vals, orig.dtype)

    def to_edits(self, x: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
        coords = np.asarray(x, dtype=np.float64)
        if coords.shape != (self.dim,) or not np.isfinite(coords).all():
            return None
        edits: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        if self.has_coupling:
            c_ctx = float(coords[self.coupling_idx])
            scale = 1.0 + c_ctx
            if abs(c_ctx) <= 1e-12:
                edits.update(self.base_ctx)
            elif abs(scale) > 1e-12:
                for name, (ids_i32, orig_vals, delta_vals, dtype) in self._ctx_parts.items():
                    updated = orig_vals + scale * delta_vals
                    if not np.isfinite(updated).all():
                        return None
                    clipped = np.clip(updated, -VALUE_BOUND, VALUE_BOUND).astype(dtype)
                    mask = clipped != orig_vals.astype(dtype)
                    if np.any(mask):
                        edits[name] = (ids_i32[mask], clipped[mask])

        for name, entries in self._by_tensor.items():
            orig = self.originals[name]
            flat_orig = orig.ravel()
            idx_parts, val_parts = [], []
            for j, block, base_slice, fallback in entries:
                c = float(coords[j])
                if abs(c) <= 1e-12:
                    continue
                updated = (
                    (1.0 + c) * base_slice.astype(np.float64)
                    if fallback is None
                    else c * fallback.astype(np.float64)
                )
                if not np.isfinite(updated).all():
                    return None
                clipped = np.clip(updated, -VALUE_BOUND, VALUE_BOUND).astype(orig.dtype)
                mask = clipped != flat_orig[block.flat_indices]
                if np.any(mask):
                    idx_parts.append(block.flat_indices[mask])
                    val_parts.append(clipped[mask])
            if idx_parts:
                edits[name] = (np.concatenate(idx_parts), np.concatenate(val_parts))
        return edits


class CVZODController:
    """Control-Variate Zeroth-Order Descent state (Ryabchenko, Qian & Mou, arXiv:2609.08277v2).

    Maintains a unit directional hint `b_t` spanning rank-1 subspace S_t, computes the
    spherical control-variate gradient estimate (Eq. 2):
        G_t = m_t + d * (delta_t - <m_t, u_hat>) * u_hat
    and exponentially discounted norm estimators A_t, B_t (Remark 5.1) giving the
    adaptive step-size ratio (Eq. 4):
        alpha_rel = min(1, 1 / (d * max(sin^2(theta_t), 1/d))) in [1/d, 1].
    """

    def __init__(self, dim: int, init_hint: np.ndarray | None = None, gamma_disc: float = CVZOD_GAMMA_DISC):
        self.dim = int(dim)
        self.gamma_disc = float(gamma_disc)
        self.hint_dir = self._normalize_or_default(init_hint)
        self.full_norm_ema = 0.0
        self.orth_norm_ema = 0.0
        self.updates = 0

    def _normalize_or_default(self, vec: np.ndarray | None) -> np.ndarray:
        if vec is not None:
            v = np.asarray(vec, dtype=np.float64)
            nrm = float(np.linalg.norm(v))
            if v.shape == (self.dim,) and math.isfinite(nrm) and nrm > 1e-12:
                return v / nrm
        out = np.zeros(self.dim, dtype=np.float64)
        out[0] = 1.0
        return out

    def set_hint(self, vec: np.ndarray, blend: float = 1.0) -> None:
        v = np.asarray(vec, dtype=np.float64)
        nrm = float(np.linalg.norm(v))
        if v.shape != (self.dim,) or not math.isfinite(nrm) or nrm <= 1e-12:
            return
        unit = v / nrm
        if blend >= 1.0:
            self.hint_dir = unit
        else:
            # Align sign so EMA blends constructively when gradient direction reverses.
            if float(np.dot(self.hint_dir, unit)) < 0.0:
                self.hint_dir = -self.hint_dir
            mixed = (1.0 - blend) * self.hint_dir + blend * unit
            mn = float(np.linalg.norm(mixed))
            self.hint_dir = mixed / mn if mn > 1e-12 else unit

    def cv_gradient_and_step(
        self,
        m_vec: np.ndarray,
        u_hat: np.ndarray,
        delta_u: float,
    ) -> tuple[np.ndarray, float, float]:
        """Compute CV-ZOD gradient G_t (Eq. 2) and adaptive step factor alpha_rel (Eq. 4 & Remark 5.1)."""
        m = np.asarray(m_vec, dtype=np.float64)
        u = np.asarray(u_hat, dtype=np.float64)
        un = float(np.linalg.norm(u))
        if un <= 1e-12 or not math.isfinite(delta_u):
            return m.copy(), self.alpha_rel(), self.sin2_est()
        u = u / un

        # Spherical unbiased control-variate estimator: E[d * u u^T] = I_d.
        residual = float(delta_u) - float(np.dot(m, u))
        g_cv = m + (self.dim * residual) * u

        # Exponentially discounted full vs. orthogonal squared-norm estimates (Remark 5.1).
        m_sq = float(np.dot(m, m))
        # Component of u orthogonal to hint_dir estimates ||P_{S^perp} grad||^2 cleanly.
        u_perp = u - float(np.dot(u, self.hint_dir)) * self.hint_dir
        u_perp_sq = float(np.dot(u_perp, u_perp))
        if self.dim > 1 and u_perp_sq > 1e-6:
            orth_sq = ((self.dim - 1) / u_perp_sq) * (residual * residual)
        else:
            orth_sq = 0.0
        full_sq = m_sq + orth_sq

        if self.updates == 0:
            self.full_norm_ema = full_sq
            self.orth_norm_ema = orth_sq
        else:
            self.full_norm_ema = self.gamma_disc * self.full_norm_ema + full_sq
            self.orth_norm_ema = self.gamma_disc * self.orth_norm_ema + orth_sq
        self.updates += 1

        return g_cv, self.alpha_rel(), self.sin2_est()

    def sin2_est(self) -> float:
        if self.dim <= 1 or self.full_norm_ema <= 1e-18:
            return 0.0 if self.dim <= 1 else 1.0
        return float(np.clip(self.orth_norm_ema / self.full_norm_ema, 0.0, 1.0))

    def alpha_rel(self) -> float:
        if self.dim <= 1:
            return 1.0
        sin2 = self.sin2_est()
        return float(min(1.0, 1.0 / max(self.dim * sin2, 1.0)))


def screening_guard_accepts(
    cand_gain: float,
    cand_se: float,
    parent_gain: float,
    parent_se: float,
    composed: bool,
) -> bool:
    """Scalar paired-SE screening guard protecting intact controls and strong parent leaders."""
    if not math.isfinite(cand_gain) or cand_gain <= 0.0:
        return False
    se_c = float(cand_se) if (math.isfinite(cand_se) and cand_se > 0.0) else 0.0
    se_p = float(parent_se) if (math.isfinite(parent_se) and parent_se > 0.0) else 0.0

    if not math.isfinite(parent_gain) or parent_gain <= 0.0:
        return (cand_gain > 1e-7) if se_c <= 0.0 else (cand_gain > EMPTY_LEADER_Z_MIN * se_c)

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


def cvzod_refine(ep, seed: int, confirm_reserve: int = 1) -> dict:
    """Single residual-budget refinement stage: 2-call Activation Hints + Scalar CV-ZOD."""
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

    # --- Stage 1: 2-call Reference-Free Activation-Shift Localization (fit split) ---
    n_diag = (
        8
        if ep.objective in ("asr", "audio_reconstruction")
        else (16 if ep.objective in ("segmentation", "depth", "reconstruction", "denoising") else 32)
    )
    fit_sub = _spread(ep.fit, min(n_diag, len(ep.fit)))
    idx_a, idx_b = fit_sub[::2], fit_sub[1::2]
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

    scored = score_activation_shift(targets, stats_a, stats_b, orig_loader=ep.orig)
    k_max = min(MAX_LOCALIZED_BLOCKS, max(2, (b_zo - 1) // 2))
    blocks = allocate_blocks(scored, tensor_specs, exclude_tensors, edit_budget, seed, max_blocks=k_max)
    if not blocks:
        return {"ran": True, "diag_calls": diag_calls, "zo_evals": 0, "reason": "no_blocks"}

    needed = {b.tensor_name for b in blocks} | set(base_ctx.keys())
    originals = {name: ep.orig(name) for name in needed}
    adapter = CoupledBlockAdapter(blocks, originals, seed, base_ctx=base_ctx if composed else None)
    dim = adapter.dim

    _safe_log(
        ep,
        "round_00004_localization",
        composed=composed,
        has_coupling=adapter.has_coupling,
        base_gain=base_gain,
        diag_calls=diag_calls,
        zo_budget=b_zo,
        hooked_modules=len(targets),
        scored_modules=len(scored),
        top_modules=[
            {
                "module": s.target.module_name,
                "role": s.target.role_key,
                "score": round(s.score, 4),
                "z_gain": round(s.z_gain, 4),
                "z_disp": round(s.z_disp, 4),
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

    # --- Stage 2: Scalar-Only CV-ZOD over Localized + Coupled Subspace ---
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
        if math.isfinite(gain) and (gain > best_zo_gain or (gain == best_zo_gain and nll_val < best_zo_nll)):
            best_zo_gain, best_zo_se, best_zo_nll = gain, se_val, nll_val
            best_zo_edits, best_zo_label = combined, label
        return gain, se_val

    hint_vec = np.zeros(dim, dtype=np.float64)
    for j, blk in enumerate(blocks):
        hint_vec[j] = blk.prior_hint_x

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 40043]))
    cv = CVZODController(dim, init_hint=hint_vec if float(np.linalg.norm(hint_vec)) > 0.2 else None)
    x = np.zeros(dim, dtype=np.float64)
    inc_gain = base_gain
    radii = np.full(dim, INIT_RADIUS, dtype=np.float64)
    grad_est = np.zeros(dim, dtype=np.float64)
    tried_landmarks: list[set[str]] = [set() for _ in range(dim)]

    try:
        from solve import BudgetStop as _BudgetStop
    except ImportError:
        class _BudgetStop(Exception):
            pass

    def try_landmark(j: int, tag: str, target_val: float) -> bool:
        nonlocal x, inc_gain
        if tag in tried_landmarks[j] or not can_spend() or abs(target_val - x[j]) <= 0.08:
            return False
        tried_landmarks[j].add(tag)
        x_try = x.copy()
        x_try[j] = float(np.clip(target_val, BOX_MIN, BOX_MAX))
        g_try, _ = eval_coords(x_try, f"cvzod_b{j}_{tag}")
        if math.isfinite(g_try) and g_try > inc_gain:
            slope = (g_try - inc_gain) / (x_try[j] - x[j])
            grad_est[j] = slope
            x, inc_gain = x_try, g_try
            return True
        return False

    try:
        # Phase 2A: 1-call Activation-Hint counter-scale warm-start when strong shift is detected.
        if float(np.max(np.abs(hint_vec))) >= 0.50 and b_zo >= 4 and can_spend():
            x_hint = np.clip(hint_vec, BOX_MIN, BOX_MAX)
            g_hint, _ = eval_coords(x_hint, "cvzod_hint_warm")
            if math.isfinite(g_hint) and g_hint > inc_gain:
                x, inc_gain = x_hint, g_hint
                cv.set_hint(x_hint, blend=1.0)
            elif adapter.has_coupling and b_zo >= 7 and can_spend():
                x_dec = x_hint.copy()
                x_dec[adapter.coupling_idx] = -1.0
                g_dec, _ = eval_coords(x_dec, "cvzod_hint_decoupled")
                if math.isfinite(g_dec) and g_dec > inc_gain:
                    x, inc_gain = x_dec, g_dec
                    cv.set_hint(x_dec, blend=1.0)

        # Phase 2B: Axis discovery + immediate fault-landmark cascade (excision -> sign-flip / boost4).
        axis_order = list(range(len(blocks)))
        if adapter.has_coupling:
            axis_order.insert(min(2, len(axis_order)), adapter.coupling_idx)

        for j in axis_order:
            if not can_spend():
                break
            x0_j, r = float(x[j]), float(radii[j])
            xp, xm = x.copy(), x.copy()
            xp[j] = float(np.clip(x0_j + r, BOX_MIN, BOX_MAX))
            xm[j] = float(np.clip(x0_j - r, BOX_MIN, BOX_MAX))

            gp, _ = eval_coords(xp, f"cvzod_ax{j}_p") if abs(xp[j] - x0_j) > 1e-6 else (inc_gain, base_se)
            gm, _ = (
                eval_coords(xm, f"cvzod_ax{j}_m")
                if (can_spend() and abs(xm[j] - x0_j) > 1e-6)
                else (-math.inf, math.inf)
            )

            span = float(xp[j] - xm[j])
            if span > 1e-6 and math.isfinite(gp) and math.isfinite(gm):
                if gp == gm:
                    tied_pairs += 1
                grad_est[j] = (gp - gm) / span
            elif math.isfinite(gp) and abs(xp[j] - x0_j) > 1e-6:
                grad_est[j] = (gp - inc_gain) / abs(xp[j] - x0_j)

            if math.isfinite(gp) and gp > inc_gain and (not math.isfinite(gm) or gp >= gm):
                x, inc_gain = xp, gp
                radii[j] = min(MAX_RADIUS, radii[j] * 1.25)
                if j < len(blocks) and x[j] > 0.25:
                    try_landmark(j, "boost4", 3.0)
            elif math.isfinite(gm) and gm > inc_gain:
                x, inc_gain = xm, gm
                radii[j] = min(MAX_RADIUS, radii[j] * 1.25)
                # Cascade: negative move -> test exact excision (-1.0) and sign-flip (-2.0).
                if j < len(blocks) and x[j] < -0.15:
                    exc_ok = try_landmark(j, "excise", -1.0)
                    if exc_ok or (j < 2 and math.isfinite(gp) and gp < inc_gain and (ep.cap - confirm_reserve - ep.passes) >= 5):
                        try_landmark(j, "sign_flip", -2.0)
            elif math.isfinite(gp) and math.isfinite(gm) and gp == gm == inc_gain:
                radii[j] = min(MAX_RADIUS, radii[j] * 1.8)
            elif math.isfinite(gp) and math.isfinite(gm):
                radii[j] = max(MIN_RADIUS, radii[j] * 0.55)

        if float(np.linalg.norm(grad_est)) > 1e-12:
            cv.set_hint(grad_est, blend=0.85)

        # Phase 2C: Iterative Control-Variate Zeroth-Order Descent (arXiv:2609.08277v2, Alg. 1-2 & Remark 5.1).
        for step_idx in range(1, 25):
            if not can_spend():
                break
            evals_before = zo_evals

            # 1. In-subspace reference vector m_t = P_{S_t} grad_hat (CV-ZOD Alg. 2).
            b_dir = cv.hint_dir
            tau_h = float(np.clip(float(np.dot(radii, np.abs(b_dir))) / max(float(np.sum(np.abs(b_dir))), 1e-6), MIN_RADIUS, MAX_RADIUS))
            xh_p = np.clip(x + tau_h * b_dir, BOX_MIN, BOX_MAX)
            xh_m = np.clip(x - tau_h * b_dir, BOX_MIN, BOX_MAX)
            span_h = float(np.linalg.norm(xh_p - xh_m))
            m_vec = np.zeros(dim, dtype=np.float64)
            hint_moved = False

            if span_h > 1e-6:
                gh_p, _ = eval_coords(xh_p, f"cvzod_s{step_idx}_hp")
                gh_m, _ = eval_coords(xh_m, f"cvzod_s{step_idx}_hm") if can_spend() else (-math.inf, math.inf)
                if math.isfinite(gh_p) and math.isfinite(gh_m):
                    if gh_p == gh_m:
                        tied_pairs += 1
                    y_h = (gh_p - gh_m) / span_h
                    m_vec = y_h * b_dir
                elif math.isfinite(gh_p):
                    p_n = float(np.linalg.norm(xh_p - x))
                    if p_n > 1e-6:
                        m_vec = ((gh_p - inc_gain) / p_n) * b_dir
                if math.isfinite(gh_p) and gh_p > inc_gain and (not math.isfinite(gh_m) or gh_p >= gh_m):
                    x, inc_gain, hint_moved = xh_p, gh_p, True
                elif math.isfinite(gh_m) and gh_m > inc_gain:
                    x, inc_gain, hint_moved = xh_m, gh_m, True

            if not can_spend():
                break

            # 2. Fresh exploration probe & Control-Variate gradient G_t (CV-ZOD Eq. 2).
            z = rng.normal(size=dim)
            zn = float(np.linalg.norm(z))
            u_hat = (z / zn) if zn > 1e-12 else np.eye(dim)[step_idx % dim]
            tau_u = float(np.clip(float(np.mean(radii)), MIN_RADIUS, MAX_RADIUS))
            xu_p = np.clip(x + tau_u * u_hat, BOX_MIN, BOX_MAX)
            xu_m = np.clip(x - tau_u * u_hat, BOX_MIN, BOX_MAX)
            span_u = float(np.linalg.norm(xu_p - xu_m))
            explore_moved = False

            if span_u > 1e-6:
                gu_p, _ = eval_coords(xu_p, f"cvzod_s{step_idx}_up")
                gu_m, _ = eval_coords(xu_m, f"cvzod_s{step_idx}_um") if can_spend() else (-math.inf, math.inf)
                if math.isfinite(gu_p) and math.isfinite(gu_m):
                    if gu_p == gu_m:
                        tied_pairs += 1
                    delta_u = (gu_p - gu_m) / span_u
                    u_eff = (xu_p - xu_m) / span_u
                elif math.isfinite(gu_p):
                    p_n = float(np.linalg.norm(xu_p - x))
                    delta_u = (gu_p - inc_gain) / max(p_n, 1e-6)
                    u_eff = (xu_p - x) / max(p_n, 1e-6)
                else:
                    delta_u, u_eff = 0.0, u_hat

                if math.isfinite(gu_p) and gu_p > inc_gain and (not math.isfinite(gu_m) or gu_p >= gu_m):
                    x, inc_gain, explore_moved = xu_p, gu_p, True
                elif math.isfinite(gu_m) and gu_m > inc_gain:
                    x, inc_gain, explore_moved = xu_m, gu_m, True

                g_cv, alpha_rel, _ = cv.cv_gradient_and_step(m_vec, u_eff, delta_u)
                g_norm = float(np.linalg.norm(g_cv))

                # 3. CV-ZOD adaptive ascent step (Eq. 4 & Remark 5.1) + hint subspace update.
                step_moved = False
                if g_norm > 1e-12 and can_spend():
                    step_len = float(np.clip(alpha_rel * 1.25 * float(np.mean(radii)), MIN_RADIUS, 1.8))
                    x_cv = np.clip(x + step_len * (g_cv / g_norm), BOX_MIN, BOX_MAX)
                    if float(np.linalg.norm(x_cv - x)) > 0.04:
                        g_val, _ = eval_coords(x_cv, f"cvzod_s{step_idx}_step")
                        if math.isfinite(g_val) and g_val > inc_gain:
                            x, inc_gain, step_moved = x_cv, g_val, True
                    cv.set_hint(g_cv, blend=0.55)

                # Tie-expanding / loss-shrinking smoothing radius adaptation.
                if hint_moved or explore_moved or step_moved:
                    radii = np.minimum(MAX_RADIUS, radii * 1.20)
                elif math.isfinite(gu_p) and math.isfinite(gu_m) and gu_p == gu_m == inc_gain:
                    radii = np.minimum(MAX_RADIUS, radii * 1.75)
                else:
                    radii = np.maximum(MIN_RADIUS, radii * 0.60)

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
        ep.name = "round00004:" + best_zo_label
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
        "final_alpha_rel": round(cv.alpha_rel(), 4),
        "final_sin2_est": round(cv.sin2_est(), 4),
        "parent_gain": parent_gain,
        "best_zo_gain": best_zo_gain,
        "best_zo_se": best_zo_se,
        "adopted": adopted,
        "leader": ep.name,
    }
    _safe_log(ep, "round_00004_cvzod_done", **summary_out)
    return summary_out


def run_round_00004(api, seed: int = 1, max_passes: int = MAX_PASSES_HARD) -> dict:
    """Frozen parent `moment-zo` policy + residual-budget Activation-Hinted CV-ZOD stage."""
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
        "round_00004_config",
        method="moment_plus_activation_hinted_cvzod",
        track="structure_informed_zo",
        primary_source="https://arxiv.org/abs/2609.08277",
        max_localized_blocks=MAX_LOCALIZED_BLOCKS,
        box=[BOX_MIN, BOX_MAX],
        init_radius=INIT_RADIUS,
        gamma_disc=CVZOD_GAMMA_DISC,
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

        # --- Round 00004 single change: Residual-budget Activation-Hinted CV-ZOD ---
        confirm_reserve = (
            max(1, (len(ep.check) + 383) // 384)
            if getattr(ep, "shot_quality", 0) > max(ep.best[0], 0)
            else 1
        )
        cvzod_refine(ep, seed=seed, confirm_reserve=confirm_reserve)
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
