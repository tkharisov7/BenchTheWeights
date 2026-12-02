"""Structure-informed ZO challenger (Experiment 2A): Dispersion-Contrast MAD Localization.

Holds the Experiment 1 Fixed-step STP update rule, d <= 8 multiplicative coordinate adapter,
3% (or tighter) edit cap, seeded split, locked 2*SE judge, and 49-call total budget strictly
fixed, replacing only shape-and-seed random support selection with a 3-call reference-free
fault localizer synthesizing:
  - RepTran (arXiv:2607.11193): forward-only good-vs-bad activation shift
  - BitFlipScope (arXiv:2512.22174): cross-layer Median/MAD robust z-scoring
  - VLM Weight-Space Repair (arXiv:2611.23615): strict precision invariance (no low-bit cues)

Disclosed signals used (all charged inside the single 49-call ceiling):
  1. fit-split per-example scores (1 evaluate call on fit_sub)
  2. fit-split per-channel activation means & variances across parameterized modules
     (2 read calls with reduce="channel_stats", module_inputs=True, outputs=False)
  3. Damaged checkpoint weights solely for the multiplicative coordinate adapter (1 + x_j) w_j^(0).
Zero BatchNorm running buffers, zero raw labels, zero gradients, zero mantissa-bit inspection.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math

import numpy as np

from scalar_zo import (
    BudgetStop,
    DOMAIN_RADIUS,
    INIT_PROBE_RADIUS,
    MAX_BLOCKS,
    MAX_PASSES_HARD,
    TIME_RESERVE_SEC,
    VALUE_BOUND,
    ZERO_BLOCK_SCALE,
    edits_digest,
    edits_size,
    locked_judge_accepts,
    make_splits,
    project_ball,
    sample_unit_directions,
    select_sparse_blocks,
    spread,
)


N_LOCALIZED_PAIRS = 22  # 3 diag + 1 baseline + 22*2 probes + 1 confirm = 49 max
OUTLIER_LOG_DEV_MIN = 0.85  # >= ~2.3x channel RMS deviation from layer median
MAX_SPLIT_MODULES = 2


@dataclass(frozen=True)
class ModuleTarget:
    """Mapping from a hooked module to its editable weight tensor and output channel axis."""

    module_name: str
    module_type: str
    peer_group: str  # "conv" | "linear" | "norm"
    tensor_name: str
    shape: tuple[int, ...]
    channel_axis: int
    order: int


@dataclass(frozen=True)
class IndexBlock:
    """One disjoint set of flat element indices inside a single parameter tensor."""

    tensor_name: str
    shape: tuple[int, ...]
    flat_indices: np.ndarray  # sorted unique int32 flat indices
    label: str

    @property
    def numel(self) -> int:
        return int(len(self.flat_indices))


def channel_flat_indices(shape: tuple[int, ...], axis: int, channels: np.ndarray) -> np.ndarray:
    """Compute sorted int32 flat indices covering `channels` along `axis` in O(|selected|) memory."""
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


def candidate_modules(info: dict) -> list[ModuleTarget]:
    """Identify parameterized compute/norm modules eligible for activation-dispersion localization."""
    shapes = {t["name"]: tuple(int(s) for s in t["shape"]) for t in info["tensors"]}
    targets: list[ModuleTarget] = []
    seen_tensors: set[str] = set()
    for order, mod in enumerate(info.get("modules", [])):
        name = mod["name"]
        mtype = mod["type"]
        if "Embedding" in mtype:
            continue
        if "Conv" in mtype and mtype != "Conv1D":
            group = "conv"
        elif mtype in ("Linear", "Conv1D"):
            group = "linear"
        elif "Norm" in mtype or "Scale" in mtype:
            group = "norm"
        else:
            continue

        # Weight-norm modules (e.g., EnCodec) store channel gains in original0.
        wn_mag = name + ".parametrizations.weight.original0"
        if wn_mag in shapes:
            tname = wn_mag
            axis = 0
        else:
            wname = name + ".weight"
            if wname not in shapes:
                continue
            tname = wname
            axis = 1 if (mtype == "Conv1D" or "Transpose" in mtype) else 0

        if tname in seen_tensors:
            continue
        shape = shapes[tname]
        if len(shape) <= axis or shape[axis] < 2:
            continue
        seen_tensors.add(tname)
        targets.append(ModuleTarget(name, mtype, group, tname, shape, axis, order))
    return targets


def _mad_scale(values: np.ndarray, floor: float) -> tuple[float, float]:
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    return med, max(1.4826 * mad, floor)


def _peer_zscores(raw: dict[int, float], groups: dict[int, str], floor: float, two_sided: bool) -> dict[int, float]:
    """BitFlipScope-style robust Median/MAD z-score within peer module groups (size >= 3, else global)."""
    if not raw:
        return {}
    by_group: dict[str, list[int]] = {}
    for idx in raw:
        by_group.setdefault(groups[idx], []).append(idx)
    all_vals = np.array(list(raw.values()), dtype=np.float64)
    g_med, g_scale = _mad_scale(all_vals, floor)
    z: dict[int, float] = {}
    for grp, idxs in by_group.items():
        if len(idxs) >= 3:
            vals = np.array([raw[i] for i in idxs], dtype=np.float64)
            med, scale = _mad_scale(vals, floor)
        else:
            med, scale = g_med, g_scale
        for i in idxs:
            diff = raw[i] - med
            z[i] = abs(diff) / scale if two_sided else max(0.0, diff / scale)
    return z


@dataclass(frozen=True)
class ScoredModule:
    target: ModuleTarget
    mod_score: float
    z_gain: float
    z_disp: float
    z_contrast: float
    channel_outlier: np.ndarray  # a_c (replicated dispersion MAD z-score)
    channel_score: np.ndarray    # s_c = a_c + d_c


def score_localized_modules(
    targets: list[ModuleTarget],
    stats_good: dict[str, np.ndarray],
    stats_bad: dict[str, np.ndarray],
    has_contrast: bool,
) -> list[ScoredModule]:
    """Rank modules and output channels via precision-invariant activation dispersion & contrast."""
    measured = []
    gain_raw: dict[int, float] = {}
    disp_raw: dict[int, float] = {}
    contrast_raw: dict[int, float] = {}
    groups: dict[int, str] = {}

    for i, target in enumerate(targets):
        m = target.module_name
        keys = (m + ":out:mean", m + ":out:var")
        if not all(k in stats_good and k in stats_bad for k in keys):
            continue
        mu_g = np.asarray(stats_good[m + ":out:mean"], dtype=np.float64)
        var_g = np.asarray(stats_good[m + ":out:var"], dtype=np.float64)
        mu_b = np.asarray(stats_bad[m + ":out:mean"], dtype=np.float64)
        var_b = np.asarray(stats_bad[m + ":out:var"], dtype=np.float64)
        c_out = target.shape[target.channel_axis]
        if (
            mu_g.ndim != 1
            or mu_g.shape != (c_out,)
            or mu_b.shape != (c_out,)
            or var_g.shape != (c_out,)
            or var_b.shape != (c_out,)
            or not (
                np.isfinite(mu_g).all()
                and np.isfinite(var_g).all()
                and np.isfinite(mu_b).all()
                and np.isfinite(var_b).all()
            )
        ):
            continue

        sd_g = np.sqrt(np.maximum(var_g, 0.0) + 1e-6)
        sd_b = np.sqrt(np.maximum(var_b, 0.0) + 1e-6)
        e_g = np.sqrt(mu_g * mu_g + np.maximum(var_g, 0.0) + 1e-6)
        e_b = np.sqrt(mu_b * mu_b + np.maximum(var_b, 0.0) + 1e-6)

        # Signal 3: Replicated within-layer channel log-RMS deviation from layer median.
        # Kept in natural-log (scale-invariant) units before cross-layer MAD z-scoring so that
        # partial-layer corruptions (10%-35% of channels) cannot self-deflate via layer MAD.
        lg_g, lg_b = np.log(e_g), np.log(e_b)
        med_g = float(np.median(lg_g))
        med_b = float(np.median(lg_b))
        a_c = np.minimum(np.abs(lg_g - med_g), np.abs(lg_b - med_b))

        # Signal 1: RepTran-adapted forward good-vs-bad activation shift.
        if has_contrast:
            vdiff = np.abs(np.log(sd_b / sd_g))
            pooled_sd = np.sqrt(0.5 * (sd_g * sd_g + sd_b * sd_b)) + 1e-5
            mdiff = np.abs(mu_b - mu_g) / pooled_sd
            d_c = np.clip(vdiff + 0.5 * mdiff, 0.0, 10.0)
        else:
            d_c = np.zeros(c_out, dtype=np.float64)

        s_c = a_c + d_c
        disp_raw[i] = float(np.quantile(a_c, 0.90))
        contrast_raw[i] = float(np.quantile(d_c, 0.90))
        groups[i] = target.peer_group

        # Signal 2: Input-to-output log-gain ratio (BitFlipScope-style layer energy jump).
        in_keys = (m + ":in:mean", m + ":in:var")
        if all(k in stats_good and k in stats_bad for k in in_keys):
            imu_g = np.asarray(stats_good[m + ":in:mean"], dtype=np.float64)
            ivar_g = np.asarray(stats_good[m + ":in:var"], dtype=np.float64)
            imu_b = np.asarray(stats_bad[m + ":in:mean"], dtype=np.float64)
            ivar_b = np.asarray(stats_bad[m + ":in:var"], dtype=np.float64)
            if (
                imu_g.ndim == 1
                and len(imu_g) >= 1
                and imu_g.shape == imu_b.shape == ivar_g.shape == ivar_b.shape
                and np.isfinite(imu_g).all()
                and np.isfinite(ivar_g).all()
                and np.isfinite(imu_b).all()
                and np.isfinite(ivar_b).all()
            ):
                ein = 0.5 * (
                    np.sqrt(imu_g * imu_g + np.maximum(ivar_g, 0.0) + 1e-6)
                    + np.sqrt(imu_b * imu_b + np.maximum(ivar_b, 0.0) + 1e-6)
                )
                eout = 0.5 * (e_g + e_b)
                gain_raw[i] = math.log((float(np.median(eout)) + 1e-5) / (float(np.median(ein)) + 1e-5))

        measured.append((i, target, a_c, s_c))

    z_gain = _peer_zscores(gain_raw, groups, floor=0.25, two_sided=True)
    z_disp = _peer_zscores(disp_raw, groups, floor=0.25, two_sided=False)
    z_contrast = _peer_zscores(contrast_raw, groups, floor=0.15, two_sided=False) if has_contrast else {}

    scored: list[ScoredModule] = []
    for i, target, a_c, s_c in measured:
        zg = z_gain.get(i, 0.0)
        zd = z_disp.get(i, 0.0)
        zc = z_contrast.get(i, 0.0)
        scored.append(
            ScoredModule(
                target=target,
                mod_score=zg + zd + zc,
                z_gain=zg,
                z_disp=zd,
                z_contrast=zc,
                channel_outlier=a_c,
                channel_score=s_c,
            )
        )
    scored.sort(key=lambda item: (-item.mod_score, item.target.order))
    return scored


def allocate_localized_blocks(
    scored_modules: list[ScoredModule],
    tensors: list[tuple[str, tuple[int, ...]]],
    limit: int,
    seed: int,
    max_blocks: int = MAX_BLOCKS,
) -> list[IndexBlock]:
    """Allocate up to `max_blocks` strictly disjoint blocks from ranked modules within `limit`."""
    if limit <= 0 or max_blocks <= 0:
        return []
    target_n = min(int(max_blocks), int(limit))

    blocks: list[IndexBlock] = []
    used_tensors: set[str] = set()
    remaining_budget = int(limit)
    split_count = 0

    for item in scored_modules:
        slots_left = target_n - len(blocks)
        if slots_left <= 0 or remaining_budget <= 0:
            break
        t = item.target
        if t.tensor_name in used_tensors:
            continue
        numel = int(math.prod(t.shape))
        c_out = t.shape[t.channel_axis]
        elems_per_ch = numel // c_out
        # Priority share lets top-localized blocks retain detected outlier channels without exceeding limit.
        cap = remaining_budget if slots_left == 1 else min(
            remaining_budget,
            max(remaining_budget // slots_left, int(remaining_budget * 0.45)),
        )
        if elems_per_ch > cap:
            continue
        max_ch = min(c_out, cap // elems_per_ch)
        if max_ch < 1:
            continue

        order_ch = np.argsort(-item.channel_score, kind="stable")
        med_dev = float(np.median(item.channel_outlier))
        out_thresh = max(OUTLIER_LOG_DEV_MIN, 2.0 * med_dev)
        out_mask = item.channel_outlier >= out_thresh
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
            rem_after_out = remaining_budget - out_numel
            slots_after_out = slots_left - 1
            cap2 = rem_after_out if slots_after_out == 1 else min(
                rem_after_out,
                max(rem_after_out // slots_after_out, int(rem_after_out * 0.35)),
            )
            max_ch2 = min(c_out - len(out_ch), cap2 // elems_per_ch)
            out_set = set(map(int, out_ch.tolist()))
            comp_ch = np.array([int(c) for c in order_ch if int(c) not in out_set], dtype=np.int64)[:max_ch2]
            if len(out_ch) >= 1 and len(comp_ch) >= 1 and (len(out_ch) + len(comp_ch)) * elems_per_ch <= remaining_budget:
                b_out = IndexBlock(
                    t.tensor_name,
                    t.shape,
                    channel_flat_indices(t.shape, t.channel_axis, out_ch),
                    f"{t.module_name}[outliers:{len(out_ch)}/{c_out}]",
                )
                b_comp = IndexBlock(
                    t.tensor_name,
                    t.shape,
                    channel_flat_indices(t.shape, t.channel_axis, comp_ch),
                    f"{t.module_name}[rest:{len(comp_ch)}/{c_out}]",
                )
                blocks.extend((b_out, b_comp))
                remaining_budget -= b_out.numel + b_comp.numel
                used_tensors.add(t.tensor_name)
                split_count += 1
                continue

        chosen_ch = order_ch[:max_ch]
        blk = IndexBlock(
            t.tensor_name,
            t.shape,
            channel_flat_indices(t.shape, t.channel_axis, chosen_ch),
            f"{t.module_name}[top:{len(chosen_ch)}/{c_out}]",
        )
        blocks.append(blk)
        remaining_budget -= blk.numel
        used_tensors.add(t.tensor_name)

    # Pad any unfilled slots strictly from unused tensors via shape-and-seed fallback.
    if len(blocks) < target_n and remaining_budget > 0:
        rem_slots = target_n - len(blocks)
        unused_specs = [(n, sh) for n, sh in tensors if n not in used_tensors]
        if rem_slots > 0 and unused_specs:
            pad_blocks = select_sparse_blocks(unused_specs, remaining_budget, seed, max_blocks=rem_slots)
            for pb in pad_blocks:
                flat = np.arange(pb.flat_start, pb.flat_end, dtype=np.int32)
                blocks.append(IndexBlock(pb.tensor_name, pb.shape, flat, f"{pb.tensor_name}[fallback]"))

    return blocks


class IndexedBlockAdapter:
    """Fixed deterministic multiplicative adapter on arbitrary disjoint IndexBlocks."""

    def __init__(self, blocks: list[IndexBlock], originals: dict[str, np.ndarray], seed: int):
        self.blocks = blocks
        self.dim = len(blocks)
        self.originals = originals
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1002]))
        self._by_tensor: dict[str, list[tuple[int, IndexBlock, np.ndarray, np.ndarray | None]]] = {}
        for j, block in enumerate(blocks):
            orig = originals[block.tensor_name]
            base_slice = orig.ravel()[block.flat_indices].astype(np.float32, copy=True)
            norm = float(np.linalg.norm(base_slice.astype(np.float64)))
            if norm > 1e-12:
                fallback = None
            else:
                signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=block.numel)
                fallback = (ZERO_BLOCK_SCALE * signs).astype(np.float32)
            self._by_tensor.setdefault(block.tensor_name, []).append((j, block, base_slice, fallback))

    def to_edits(self, x: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
        coords = np.asarray(x, dtype=np.float64)
        if coords.shape != (self.dim,) or not np.isfinite(coords).all():
            return None
        edits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name, entries in self._by_tensor.items():
            orig = self.originals[name]
            flat_orig = orig.ravel()
            idx_parts = []
            val_parts = []
            for j, block, base_slice, fallback in entries:
                c = float(coords[j])
                if c == 0.0:
                    continue
                if fallback is None:
                    updated = (1.0 + c) * base_slice.astype(np.float64)
                else:
                    updated = c * fallback.astype(np.float64)
                if not np.isfinite(updated).all():
                    return None
                clipped = np.clip(updated, -VALUE_BOUND, VALUE_BOUND).astype(orig.dtype)
                diff_mask = clipped != flat_orig[block.flat_indices]
                if np.any(diff_mask):
                    idx_parts.append(block.flat_indices[diff_mask])
                    val_parts.append(clipped[diff_mask])
            if idx_parts:
                edits[name] = (np.concatenate(idx_parts), np.concatenate(val_parts))
        return edits


def _load_eval_per_example(api, summary: dict, arrays: dict) -> np.ndarray | None:
    """Retrieve original_per_example_score saved by the official evaluate pass."""
    if "original_per_example_score" in arrays:
        return np.asarray(arrays["original_per_example_score"], dtype=np.float64)
    pass_num = summary.get("pass")
    if pass_num is None:
        return None
    if hasattr(api, "load_pass"):
        data = api.load_pass(pass_num)
        if "original_per_example_score" in data:
            return np.asarray(data["original_per_example_score"], dtype=np.float64)
    try:
        import wsp

        data = wsp.load_pass(pass_num)
        if "original_per_example_score" in data:
            return np.asarray(data["original_per_example_score"], dtype=np.float64)
    except Exception:
        return None
    return None


class LocalizedEpisode:
    """Fixed-step STP on Dispersion-Contrast MAD localized blocks within the 49-call ceiling."""

    def __init__(self, api, seed: int, max_passes: int):
        self.api = api
        self.info = api.info
        self.seed = int(seed)
        initial = api.usage()
        if initial["edited_params"] or initial["forward_passes_used"]:
            raise ValueError("Start a fresh episode")
        self.limit = min(int(initial["max_edit_params"]), int(self.info["total_params"] * 0.03))
        self.cap = min(MAX_PASSES_HARD, int(max_passes), int(initial["forward_passes_max"]))
        self.objective = self.info["objective"]
        self.fit, self.screen, self.check = make_splits(self.info["dev_examples"], self.objective, self.seed)
        self.passes = 0
        self.active: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._orig_cache: dict[str, np.ndarray] = {}
        self.trace = api.trace_path()

        self.blocks: list[IndexBlock] = []
        self.adapter: IndexedBlockAdapter | None = None
        self.directions: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self.score_cache: dict[str, float] = {}
        self.distinct_feasible_digests: set[str] = set()
        self.cache_hits = 0
        self.tied_pairs = 0
        self.no_improve_pairs = 0
        self.diag_calls = 0
        self.has_contrast = False
        self.baseline_score: float | None = None
        self.best_score: float = -math.inf
        self.best_edits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.best_source: str = "received"

    def orig(self, name: str) -> np.ndarray:
        if name not in self._orig_cache:
            self._orig_cache[name] = self.api.original(name)
        return self._orig_cache[name]

    def log(self, event: str, **details) -> None:
        def sanitize(v):
            if isinstance(v, float):
                return v if math.isfinite(v) else None
            if isinstance(v, dict):
                return {k: sanitize(val) for k, val in v.items()}
            if isinstance(v, (list, tuple)):
                return [sanitize(item) for item in v]
            return v

        payload = sanitize(dict(event=event, **details))
        with self.trace.open("a") as f:
            f.write(json.dumps(payload, allow_nan=False) + "\n")

    def install(self, edits: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
        if edits_size(edits) > self.limit:
            raise ValueError("Edit budget exceeded")
        changed = [
            n
            for n in self.active.keys() | edits.keys()
            if self.active.get(n) is not edits.get(n)
        ]

        def growth(n: str) -> int:
            return (len(edits[n][0]) if n in edits else 0) - (
                len(self.active[n][0]) if n in self.active else 0
            )

        for n in sorted(changed, key=lambda name: (growth(name), name)):
            if n in edits:
                arr = self.orig(n).copy(order="C")
                ids, vals = edits[n]
                arr.ravel()[ids] = vals
                self.api.save(n, arr)
            else:
                self.api.drop(n)
        self.active = edits.copy()

    def _call(self, req: dict, ids: np.ndarray, reserve: int) -> tuple[dict, dict]:
        if (
            self.passes >= self.cap - reserve
            or self.api.usage().get("time_remaining_sec", 1500.0) < TIME_RESERVE_SEC
        ):
            raise BudgetStop
        summary, arrays = self.api.forward(dict(req, examples=list(map(int, ids))))
        self.passes = int(summary["usage"]["forward_passes_used"])
        self.log("forward", number=self.passes, kind=req["type"], model=req.get("model"), n=len(ids))
        return summary, arrays

    def _localize_support(self) -> list[IndexBlock]:
        """Run up to 3 charged fit-split diagnostic calls to localize anomalous modules/channels."""
        tensor_specs = [(t["name"], tuple(int(s) for s in t["shape"])) for t in self.info["tensors"]]
        targets = candidate_modules(self.info)
        if not targets or len(self.fit) < 4 or self.cap < 7:
            fallback = select_sparse_blocks(tensor_specs, self.limit, self.seed, MAX_BLOCKS)
            return [
                IndexBlock(b.tensor_name, b.shape, np.arange(b.flat_start, b.flat_end, dtype=np.int32), f"{b.tensor_name}[fallback]")
                for b in fallback
            ]

        n_diag = 8 if self.objective in ("asr", "audio_reconstruction") else (
            16 if self.objective in ("segmentation", "depth", "reconstruction", "denoising") else 32
        )
        fit_sub = spread(self.fit, min(n_diag, len(self.fit)))

        # Diagnostic Call 1: evaluate fit_sub to partition high- vs low-scoring examples (RepTran).
        summary, arrays = self._call({"type": "evaluate", "model": "original"}, fit_sub, reserve=4)
        self.diag_calls += 1
        per_ex = _load_eval_per_example(self.api, summary, arrays)

        if (
            per_ex is not None
            and len(per_ex) == len(fit_sub)
            and np.isfinite(per_ex).all()
            and float(np.max(per_ex) - np.min(per_ex)) > 1e-12
        ):
            order = np.argsort(per_ex, kind="stable")
            mid = len(fit_sub) // 2
            idx_bad = fit_sub[order[:mid]]
            idx_good = fit_sub[order[mid:]]
            self.has_contrast = True
        else:
            idx_good = fit_sub[::2]
            idx_bad = fit_sub[1::2]
            self.has_contrast = False

        # Diagnostic Calls 2 & 3: channel_stats activation reads on good vs bad halves.
        mod_names = [t.module_name for t in targets]
        read_req = {
            "type": "read",
            "model": "original",
            "modules": mod_names,
            "module_inputs": True,
            "outputs": False,
            "reduce": "channel_stats",
        }
        _, stats_good = self._call(read_req, idx_good, reserve=3)
        self.diag_calls += 1
        _, stats_bad = self._call(read_req, idx_bad, reserve=2)
        self.diag_calls += 1

        scored = score_localized_modules(targets, stats_good, stats_bad, self.has_contrast)
        blocks = allocate_localized_blocks(scored, tensor_specs, self.limit, self.seed, MAX_BLOCKS)
        self.log(
            "localization",
            diag_calls=self.diag_calls,
            fit_examples=int(len(fit_sub)),
            has_contrast=self.has_contrast,
            hooked_modules=len(targets),
            scored_modules=len(scored),
            top_modules=[
                {
                    "module": s.target.module_name,
                    "tensor": s.target.tensor_name,
                    "group": s.target.peer_group,
                    "score": round(s.mod_score, 4),
                    "z_gain": round(s.z_gain, 4),
                    "z_disp": round(s.z_disp, 4),
                    "z_contrast": round(s.z_contrast, 4),
                }
                for s in scored[:8]
            ],
            blocks=[
                {"label": b.label, "tensor": b.tensor_name, "numel": b.numel}
                for b in blocks
            ],
            total_block_params=sum(b.numel for b in blocks),
        )
        return blocks

    def eval_baseline(self) -> float:
        self.install({})
        summary, _ = self._call({"type": "evaluate", "model": "original"}, self.screen, reserve=1)
        raw = summary["original"].get("score")
        score = float(raw) if raw is not None and math.isfinite(float(raw)) else -math.inf
        self.baseline_score = score
        self.best_score = score
        self.best_edits = {}
        self.best_source = "received"
        self.score_cache[edits_digest({})] = score
        self.log("screen", proposal="baseline", score=score, gain=0.0, edited=0, cached=False)
        return score

    def eval_scalar(self, coords: np.ndarray, label: str, reserve: int = 1) -> tuple[float, bool]:
        assert self.adapter is not None
        edits = self.adapter.to_edits(coords)
        if edits is None or edits_size(edits) > self.limit:
            return -math.inf, False

        digest = edits_digest(edits)
        n_edited = edits_size(edits)
        if n_edited > 0:
            self.distinct_feasible_digests.add(digest)

        if digest in self.score_cache:
            self.cache_hits += 1
            score = self.score_cache[digest]
            cached = True
        else:
            self.install(edits)
            summary, _ = self._call({"type": "evaluate", "model": "edited"}, self.screen, reserve=reserve)
            raw = summary["edited"].get("score")
            score = float(raw) if raw is not None and math.isfinite(float(raw)) else -math.inf
            self.score_cache[digest] = score
            cached = False

        gain = (
            score - self.baseline_score
            if (self.baseline_score is not None and math.isfinite(score) and math.isfinite(self.baseline_score))
            else None
        )
        self.log("screen", proposal=label, score=score, gain=gain, edited=n_edited, cached=cached)
        if (
            self.baseline_score is not None
            and math.isfinite(score)
            and score > self.best_score
            and n_edited > 0
        ):
            self.best_score = score
            self.best_edits = edits
            self.best_source = label
        return score, cached

    def _run_fixed_stp(self) -> None:
        assert self.adapter is not None
        x = np.zeros(self.adapter.dim, dtype=np.float64)
        inc_score = self.baseline_score if self.baseline_score is not None else -math.inf
        radius = INIT_PROBE_RADIUS

        for t in range(len(self.directions)):
            v = self.directions[t]
            x_plus = project_ball(x + radius * v, DOMAIN_RADIUS)
            x_minus = project_ball(x - radius * v, DOMAIN_RADIUS)
            s_plus, _ = self.eval_scalar(x_plus, f"step_{t:02d}_plus", reserve=1)
            s_minus, _ = self.eval_scalar(x_minus, f"step_{t:02d}_minus", reserve=1)

            tied = s_plus == s_minus
            if tied:
                self.tied_pairs += 1

            improved = False
            prev_x = x
            if s_plus > inc_score and s_plus >= s_minus:
                x = x_plus
                inc_score = s_plus
                improved = True
            elif s_minus > inc_score:
                x = x_minus
                inc_score = s_minus
                improved = True
            else:
                self.no_improve_pairs += 1

            self.log(
                "pair",
                step=t,
                radius=radius,
                s_plus=s_plus,
                s_minus=s_minus,
                tied=tied,
                improved=improved,
                incumbent_score=inc_score,
                dist_from_x0=float(np.linalg.norm(x)),
                step_norm=float(np.linalg.norm(x - prev_x)),
            )

    def run(self) -> dict:
        self.log(
            "start",
            mode="localized_disp_mad_fixed_stp",
            track="structure_informed_zo",
            signals=["fit_per_example_scores", "fit_channel_stats_in_out", "damaged_weights_multiplicative"],
            excluded_signals=["bn_running_buffers", "raw_labels", "mantissa_low_bits", "gradients"],
            seed=self.seed,
            objective=self.objective,
            cap=self.cap,
            edit_limit=self.limit,
            n_probe_pairs=N_LOCALIZED_PAIRS,
            domain_radius=DOMAIN_RADIUS,
            init_probe_radius=INIT_PROBE_RADIUS,
            screen_examples=int(len(self.screen)),
            check_examples=int(len(self.check)),
        )

        try:
            if min(len(self.fit), len(self.screen), len(self.check)) < 2 or self.cap < 2:
                raise BudgetStop
            self.blocks = self._localize_support()
            if not self.blocks:
                raise BudgetStop
            originals = {b.tensor_name: self.orig(b.tensor_name) for b in self.blocks}
            self.adapter = IndexedBlockAdapter(self.blocks, originals, self.seed)
            self.directions = sample_unit_directions(N_LOCALIZED_PAIRS, self.adapter.dim, self.seed)
            self.eval_baseline()
            self._run_fixed_stp()
        except BudgetStop:
            pass

        accepted = False
        has_finalist = bool(
            self.best_edits
            and self.baseline_score is not None
            and math.isfinite(self.best_score)
            and self.best_score > self.baseline_score
        )
        self.log(
            "nomination",
            proposal=self.best_source if has_finalist else "abstain",
            screen_score=self.best_score,
            baseline_score=self.baseline_score,
            screen_gain=(
                self.best_score - self.baseline_score
                if (has_finalist and self.baseline_score is not None)
                else 0.0
            ),
            edited_params=edits_size(self.best_edits) if has_finalist else 0,
            diag_calls=self.diag_calls,
            tied_pairs=self.tied_pairs,
            no_improve_pairs=self.no_improve_pairs,
            distinct_feasible_proposals=len(self.distinct_feasible_digests),
            cache_hits=self.cache_hits,
        )

        try:
            if has_finalist:
                self.install(self.best_edits)
                summary, _ = self._call({"type": "evaluate", "model": "both"}, self.check, reserve=0)
                paired = summary["paired"]
                accepted = locked_judge_accepts(paired)
                self.log("locked_confirmation", proposal=self.best_source, accepted=accepted, **paired)
        except BudgetStop:
            accepted = False
        finally:
            if not accepted:
                self.install({})

        usage = self.api.usage()
        outcome = dict(
            mode="localized_disp_mad_fixed_stp",
            accepted=accepted,
            forwards=int(usage["forward_passes_used"]),
            diag_calls=self.diag_calls,
            edited_params=int(usage["edited_params"]),
            tied_pairs=self.tied_pairs,
            distinct_feasible_proposals=len(self.distinct_feasible_digests),
            cache_hits=self.cache_hits,
            baseline_score=self.baseline_score if (self.baseline_score is not None and math.isfinite(self.baseline_score)) else None,
            best_screen_score=self.best_score if math.isfinite(self.best_score) else None,
            finalist_source=self.best_source if has_finalist else "abstain",
        )
        self.log("finish", **outcome)
        return outcome


def run(api, seed: int = 1, max_passes: int = MAX_PASSES_HARD) -> dict:
    return LocalizedEpisode(api, seed=seed, max_passes=max_passes).run()
