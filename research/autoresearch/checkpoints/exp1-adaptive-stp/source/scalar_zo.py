"""Scalar-only zero-order weight repair on shared sparse supports (Experiment 1).

Implements three update rules under an identical 49-call episode contract:
  - fixed_stp: fixed-step stochastic three points (Bergou et al., 2019)
  - adaptive_stp: success-adaptive stochastic three points (2x on gain, 0.5x on tie/loss)
  - poem: parameter-free stochastic zeroth-order optimization (Ren & Luo, ICML 2025, Algorithm 1)

Strict scalar-only boundary:
  - Support selection sees only tensor (name, shape), edit limit, and seed.
  - The fixed adapter maps coordinates to weight edits using only damaged weights, shapes, and seed.
  - The optimizer receives only candidate coordinates and one native scalar score per evaluation.
  - Labels, logits, NLL, per-example scores, activations, and reference scores never enter search.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np


ARMS = ("fixed_stp", "adaptive_stp", "poem")

# Preregistered shared constants (2026-12-01 Experiment 1).
MAX_PASSES_HARD = 49
MAX_BLOCKS = 8
N_PROBE_PAIRS = 23
DOMAIN_RADIUS = 2.0
INIT_PROBE_RADIUS = 0.5
ADAPTIVE_MIN_RADIUS = 0.015625  # 0.5 * 2^-5
ADAPTIVE_MAX_RADIUS = DOMAIN_RADIUS
ZERO_BLOCK_SCALE = 0.1
VALUE_BOUND = 1e4
TIME_RESERVE_SEC = 12.0


class BudgetStop(Exception):
    """Raised when forward-pass or active-time reserves prevent another request."""


def spread(items: np.ndarray, n: int) -> np.ndarray:
    return items if len(items) <= n else items[np.linspace(0, len(items) - 1, n, dtype=int)]


def make_splits(n_dev: int, objective: str, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reuse the exact seeded fit/screen/confirmation split from baselines/zo/adaptive.py."""
    rng = np.random.default_rng(seed)
    fit, screen, check = np.split(rng.permutation(n_dev), [int(0.4 * n_dev), int(0.65 * n_dev)])
    fit, screen, check = (spread(a, 1024) for a in (fit, screen, check))
    if objective != "classification":
        screen = spread(screen, 48 if objective in ("asr", "audio_reconstruction") else 128)
        check = spread(check, 192)
    return fit, screen, check


def project_ball(x: np.ndarray, radius: float = DOMAIN_RADIUS) -> np.ndarray:
    """Euclidean projection onto the compact convex ball {x : ||x||_2 <= radius}."""
    vec = np.asarray(x, dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    if norm <= radius or norm == 0.0:
        return vec.copy()
    return vec * (radius / norm)


@dataclass(frozen=True)
class ParameterBlock:
    """One contiguous flat slice inside a single parameter tensor."""

    tensor_name: str
    shape: tuple[int, ...]
    flat_start: int
    flat_end: int

    @property
    def numel(self) -> int:
        return self.flat_end - self.flat_start


def select_sparse_blocks(
    tensors: list[tuple[str, tuple[int, ...]]],
    limit: int,
    seed: int,
    max_blocks: int = MAX_BLOCKS,
) -> list[ParameterBlock]:
    """Select up to `max_blocks` disjoint parameter blocks strictly from shapes and seed.

    Guarantees:
      - Uses ONLY tensor shapes (and canonical list order), `limit`, and `seed`.
      - All returned blocks are non-empty and pairwise disjoint.
      - Combined element count is strictly <= limit.
    """
    non_empty = []
    for name, raw_shape in tensors:
        shape = tuple(int(s) for s in raw_shape)
        numel = int(math.prod(shape)) if shape else 1
        if numel > 0:
            non_empty.append((name, shape, numel))

    total_available = sum(numel for _, _, numel in non_empty)
    if limit <= 0 or total_available <= 0 or max_blocks <= 0:
        return []

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1001]))
    target = min(int(max_blocks), int(limit), int(total_available))

    if len(non_empty) >= target:
        chosen_idx = rng.choice(len(non_empty), size=target, replace=False)
        blocks: list[ParameterBlock] = []
        base_cap, rem = divmod(int(limit), target)
        for j, idx in enumerate(chosen_idx):
            name, shape, numel = non_empty[int(idx)]
            cap = base_cap + (1 if j < rem else 0)
            if numel <= cap:
                start, end = 0, numel
            else:
                row_size = numel // shape[0] if shape and shape[0] > 0 else numel
                if shape and row_size <= cap:
                    n_rows = cap // row_size
                    r0 = int(rng.integers(0, shape[0] - n_rows + 1))
                    start = r0 * row_size
                    end = (r0 + n_rows) * row_size
                else:
                    start = int(rng.integers(0, numel - cap + 1))
                    end = start + cap
            blocks.append(ParameterBlock(name, shape, int(start), int(end)))
        return blocks

    # Fallback for tiny models with fewer than `target` tensors: partition across tensors
    # into disjoint contiguous slices whose total length is <= limit.
    order = rng.permutation(len(non_empty))
    blocks = []
    remaining_budget = int(limit)
    remaining_blocks = target
    for pos, idx in enumerate(order):
        if remaining_budget <= 0 or remaining_blocks <= 0:
            break
        name, shape, numel = non_empty[int(idx)]
        tensors_left = len(order) - pos - 1
        # Reserve at least 1 block for each remaining tensor when possible.
        max_here = min(numel, remaining_budget, max(1, remaining_blocks - tensors_left))
        # Take up to `max_here` disjoint slices from this tensor.
        usable = min(numel, remaining_budget - tensors_left) if tensors_left < remaining_budget else min(numel, remaining_budget)
        usable = max(1, min(numel, usable))
        k_here = min(max_here, usable)
        span = min(numel, remaining_budget)
        # Choose a contiguous window of size `span` then split into `k_here` disjoint blocks.
        offset = int(rng.integers(0, numel - span + 1)) if numel > span else 0
        edges = np.linspace(offset, offset + span, k_here + 1, dtype=int)
        for a, b in zip(edges[:-1], edges[1:]):
            if b > a and remaining_budget >= (b - a):
                blocks.append(ParameterBlock(name, shape, int(a), int(b)))
                remaining_budget -= int(b - a)
                remaining_blocks -= 1
    return blocks


def sample_unit_directions(n_pairs: int, dim: int, seed: int) -> np.ndarray:
    """Pre-draw `n_pairs` i.i.d. uniform unit-sphere directions U(S^{d-1})."""
    if dim <= 0 or n_pairs <= 0:
        return np.zeros((0, max(0, dim)), dtype=np.float64)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1003]))
    raw = rng.normal(size=(n_pairs, dim))
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    # Resample any zero-norm draw (probability 0 in continuous arithmetic, guarded anyway).
    while np.any(norms <= 1e-12):
        bad = (norms <= 1e-12).ravel()
        raw[bad] = rng.normal(size=(int(bad.sum()), dim))
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
    return raw / norms


def edits_size(edits: dict[str, tuple[np.ndarray, np.ndarray]]) -> int:
    return sum(len(item[0]) for item in edits.values())


def edits_digest(edits: dict[str, tuple[np.ndarray, np.ndarray]]) -> str:
    """Canonical SHA-256 digest of realized sparse weight edits for exact same-weight caching."""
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


class SparseBlockAdapter:
    """Fixed deterministic adapter mapping x in R^d to bounded sparse edits on `blocks`.

    Uses only the damaged checkpoint weights, parameter shapes, and `seed`.
    """

    def __init__(self, blocks: list[ParameterBlock], originals: dict[str, np.ndarray], seed: int):
        self.blocks = blocks
        self.dim = len(blocks)
        self.originals = originals
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1002]))
        self._by_tensor: dict[str, list[tuple[int, ParameterBlock, np.ndarray, np.ndarray | None]]] = {}
        for j, block in enumerate(blocks):
            orig = originals[block.tensor_name]
            base_slice = orig.ravel()[block.flat_start : block.flat_end].astype(np.float32, copy=True)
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
                diff_mask = clipped != flat_orig[block.flat_start : block.flat_end]
                if np.any(diff_mask):
                    local_ids = np.flatnonzero(diff_mask).astype(np.int32) + np.int32(block.flat_start)
                    idx_parts.append(local_ids)
                    val_parts.append(clipped[diff_mask])
            if idx_parts:
                edits[name] = (np.concatenate(idx_parts), np.concatenate(val_parts))
        return edits


def locked_judge_accepts(paired: dict) -> bool:
    """Fixed post-search confirmation rule: native paired gain > 2 * paired SE."""
    diff = paired.get("difference_edited_minus_original")
    se = paired.get("standard_error")
    if diff is None or se is None:
        return False
    diff_f, se_f = float(diff), float(se)
    if not (math.isfinite(diff_f) and math.isfinite(se_f)):
        return False
    return bool(diff_f > 2.0 * se_f)


def compute_poem_average(xs: list[np.ndarray], rbars: list[float]) -> tuple[np.ndarray, int]:
    """POEM Algorithm 1, Line 12: weighted average x_bar_{tau_T}.

    Given xs = [x_0, ..., x_T] and rbars = [r_bar_0, ..., r_bar_T] (length T + 1),
    selects tau_T = argmax_{1 <= t <= T} sum_{k=0}^{t-1} r_bar_k / r_bar_t
    (breaking ties in favor of larger t) and returns sum_{k=0}^{tau_T-1} r_bar_k x_k / sum r_bar_k.
    """
    T = len(xs) - 1
    if T <= 0:
        return xs[0].copy(), 0
    prefix_r = 0.0
    best_ratio = -math.inf
    tau = 1
    for t in range(1, T + 1):
        prefix_r += float(rbars[t - 1])
        denom = float(rbars[t])
        ratio = prefix_r / denom if denom > 0.0 else 0.0
        if ratio >= best_ratio - 1e-15:
            best_ratio = ratio
            tau = t
    weights = np.asarray(rbars[:tau], dtype=np.float64)
    total_w = float(weights.sum())
    if total_w <= 0.0:
        return xs[tau - 1].copy(), tau
    avg = sum(float(w) * x for w, x in zip(weights, xs[:tau])) / total_w
    return avg, tau


class ScalarEpisode:
    """Episode manager enforcing strict scalar-only inputs and the 49-call ceiling."""

    def __init__(self, api, arm: str, seed: int, max_passes: int):
        if arm not in ARMS:
            raise ValueError(f"Unknown scalar ZO arm: {arm!r}")
        self.api = api
        self.info = api.info
        self.arm = arm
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

        # Select sparse blocks strictly from tensor shapes and seed.
        tensor_specs = [(t["name"], tuple(t["shape"])) for t in self.info["tensors"]]
        self.blocks = select_sparse_blocks(tensor_specs, self.limit, self.seed, MAX_BLOCKS)
        originals = {b.tensor_name: self.orig(b.tensor_name) for b in self.blocks}
        self.adapter = SparseBlockAdapter(self.blocks, originals, self.seed)
        self.directions = sample_unit_directions(N_PROBE_PAIRS, self.adapter.dim, self.seed)

        # Exact-weight screen score cache (keyed by edits_digest on fixed self.screen).
        self.score_cache: dict[str, float] = {}
        self.distinct_feasible_digests: set[str] = set()
        self.cache_hits = 0
        self.tied_pairs = 0
        self.no_improve_pairs = 0
        self.baseline_score: float | None = None
        self.best_score: float = -math.inf
        self.best_coords: np.ndarray | None = None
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

    def _call_evaluate(self, model: str, ids: np.ndarray, reserve: int) -> dict:
        if (
            self.passes >= self.cap - reserve
            or self.api.usage().get("time_remaining_sec", 1500.0) < TIME_RESERVE_SEC
        ):
            raise BudgetStop
        req = {"type": "evaluate", "model": model, "examples": list(map(int, ids))}
        summary, _ = self.api.forward(req)
        self.passes = int(summary["usage"]["forward_passes_used"])
        self.log("forward", number=self.passes, kind="evaluate", model=model, n=len(ids))
        return summary

    def eval_baseline(self) -> float:
        """Evaluate the received checkpoint on `self.screen` (1 forward pass)."""
        self.install({})
        summary = self._call_evaluate("original", self.screen, reserve=1)
        raw = summary["original"].get("score")
        score = float(raw) if raw is not None and math.isfinite(float(raw)) else -math.inf
        self.baseline_score = score
        self.best_score = score
        self.best_coords = np.zeros(self.adapter.dim, dtype=np.float64)
        self.best_edits = {}
        self.best_source = "received"
        empty_digest = edits_digest({})
        self.score_cache[empty_digest] = score
        self.log(
            "screen",
            proposal="baseline",
            score=score if math.isfinite(score) else None,
            gain=0.0,
            edited=0,
            cached=False,
        )
        return score

    def eval_scalar(self, coords: np.ndarray, label: str, reserve: int = 1) -> tuple[float, bool]:
        """Evaluate candidate coordinates on `self.screen`, returning ONLY the native scalar score.

        Reuses a cached score strictly when the realized edits are bit-for-bit identical
        on the fixed `self.screen` examples.
        """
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
            summary = self._call_evaluate("edited", self.screen, reserve=reserve)
            # Scalar-only isolation: read ONLY the single native scalar score.
            raw = summary["edited"].get("score")
            score = float(raw) if raw is not None and math.isfinite(float(raw)) else -math.inf
            self.score_cache[digest] = score
            cached = False

        gain = (
            score - self.baseline_score
            if (self.baseline_score is not None and math.isfinite(score) and math.isfinite(self.baseline_score))
            else None
        )
        self.log(
            "screen",
            proposal=label,
            score=score if math.isfinite(score) else None,
            gain=gain,
            edited=n_edited,
            cached=cached,
        )
        if (
            self.baseline_score is not None
            and math.isfinite(score)
            and score > self.best_score
            and n_edited > 0
        ):
            self.best_score = score
            self.best_coords = np.asarray(coords, dtype=np.float64).copy()
            self.best_edits = edits
            self.best_source = label
        return score, cached

    def _run_stp(self, adaptive: bool) -> None:
        x = np.zeros(self.adapter.dim, dtype=np.float64)
        inc_score = self.baseline_score if self.baseline_score is not None else -math.inf
        radius = INIT_PROBE_RADIUS

        for t in range(N_PROBE_PAIRS):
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

            next_radius = radius
            if adaptive:
                if improved:
                    next_radius = min(2.0 * radius, ADAPTIVE_MAX_RADIUS)
                else:
                    next_radius = max(0.5 * radius, ADAPTIVE_MIN_RADIUS)

            self.log(
                "pair",
                step=t,
                radius=radius,
                next_radius=next_radius,
                s_plus=s_plus if math.isfinite(s_plus) else None,
                s_minus=s_minus if math.isfinite(s_minus) else None,
                tied=tied,
                improved=improved,
                incumbent_score=inc_score if math.isfinite(inc_score) else None,
                dist_from_x0=float(np.linalg.norm(x)),
                step_norm=float(np.linalg.norm(x - prev_x)),
            )
            radius = next_radius

    def _run_poem(self) -> None:
        d = self.adapter.dim
        x0 = np.zeros(d, dtype=np.float64)
        x = x0.copy()
        r_eps = INIT_PROBE_RADIUS / math.sqrt(d)  # Ensures mu_0 = r_eps * sqrt(d) == INIT_PROBE_RADIUS
        r_bar_prev = r_eps
        G = 0.0
        xs = [x.copy()]
        rbars: list[float] = []

        for t in range(N_PROBE_PAIRS):
            r_bar = max(r_bar_prev, float(np.linalg.norm(x - x0)))
            rbars.append(r_bar)
            mu = r_bar * math.sqrt(d / (t + 1.0))
            v = self.directions[t]
            x_plus = project_ball(x + mu * v, DOMAIN_RADIUS)
            x_minus = project_ball(x - mu * v, DOMAIN_RADIUS)
            s_plus, _ = self.eval_scalar(x_plus, f"step_{t:02d}_plus", reserve=1)
            s_minus, _ = self.eval_scalar(x_minus, f"step_{t:02d}_minus", reserve=1)

            tied = s_plus == s_minus
            if tied:
                self.tied_pairs += 1

            chord = x_plus - x_minus
            span_sq = float(np.dot(chord, chord))
            if (
                math.isfinite(s_plus)
                and math.isfinite(s_minus)
                and span_sq > 1e-24
                and not tied
            ):
                # Minimize F(x) = -S(x): g_t = d * (F(x+) - F(x-)) / ||x+ - x-||^2 * (x+ - x-)
                # When x +/- mu*v lie inside X, chord = 2*mu*v so g_t = (d/(2*mu)) * (s_minus - s_plus) * v.
                g = (d * (s_minus - s_plus) / span_sq) * chord
            else:
                g = np.zeros(d, dtype=np.float64)

            g_norm_sq = float(np.dot(g, g))
            G += g_norm_sq
            prev_x = x
            if G > 0.0 and g_norm_sq > 0.0:
                eta = r_bar / math.sqrt(G)
                x = project_ball(x - eta * g, DOMAIN_RADIUS)
            else:
                eta = 0.0
                self.no_improve_pairs += 1

            xs.append(x.copy())
            r_bar_prev = r_bar
            self.log(
                "pair",
                step=t,
                r_bar=r_bar,
                mu=mu,
                s_plus=s_plus if math.isfinite(s_plus) else None,
                s_minus=s_minus if math.isfinite(s_minus) else None,
                tied=tied,
                grad_norm=math.sqrt(g_norm_sq),
                G=G,
                eta=eta,
                dist_from_x0=float(np.linalg.norm(x - x0)),
                step_norm=float(np.linalg.norm(x - prev_x)),
            )

        # POEM Algorithm 1 Line 12: weighted average iterate x_bar_{tau_T}.
        r_bar_T = max(r_bar_prev, float(np.linalg.norm(x - x0)))
        rbars.append(r_bar_T)
        x_avg, tau = compute_poem_average(xs, rbars)
        x_avg = project_ball(x_avg, DOMAIN_RADIUS)

        # Optional call #48: screen POEM's paper output (or x_T if x_avg is already cached).
        avg_edits = self.adapter.to_edits(x_avg)
        last_edits = self.adapter.to_edits(x)
        if avg_edits is not None and edits_digest(avg_edits) not in self.score_cache:
            self.eval_scalar(x_avg, f"poem_avg_tau_{tau}", reserve=1)
        elif last_edits is not None and edits_digest(last_edits) not in self.score_cache:
            self.eval_scalar(x, "poem_last", reserve=1)

    def run(self) -> dict:
        self.log(
            "start",
            mode=f"scalar_{self.arm}",
            track="scalar_only_zo",
            arm=self.arm,
            seed=self.seed,
            objective=self.objective,
            cap=self.cap,
            edit_limit=self.limit,
            dim=self.adapter.dim,
            n_probe_pairs=N_PROBE_PAIRS,
            domain_radius=DOMAIN_RADIUS,
            init_probe_radius=INIT_PROBE_RADIUS,
            adaptive_bounds=[ADAPTIVE_MIN_RADIUS, ADAPTIVE_MAX_RADIUS] if self.arm == "adaptive_stp" else None,
            poem_r_eps=(INIT_PROBE_RADIUS / math.sqrt(self.adapter.dim)) if (self.arm == "poem" and self.adapter.dim > 0) else None,
            blocks=[
                {
                    "tensor": b.tensor_name,
                    "shape": list(b.shape),
                    "start": b.flat_start,
                    "end": b.flat_end,
                    "numel": b.numel,
                }
                for b in self.blocks
            ],
            total_block_params=sum(b.numel for b in self.blocks),
            screen_examples=int(len(self.screen)),
            check_examples=int(len(self.check)),
        )

        try:
            if (
                min(len(self.fit), len(self.screen), len(self.check)) < 2
                or self.adapter.dim == 0
                or self.cap < 2
            ):
                raise BudgetStop
            self.eval_baseline()
            if self.arm == "fixed_stp":
                self._run_stp(adaptive=False)
            elif self.arm == "adaptive_stp":
                self._run_stp(adaptive=True)
            else:
                self._run_poem()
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
            arm=self.arm,
            proposal=self.best_source if has_finalist else "abstain",
            screen_score=self.best_score if math.isfinite(self.best_score) else None,
            baseline_score=self.baseline_score if (self.baseline_score is not None and math.isfinite(self.baseline_score)) else None,
            screen_gain=(
                self.best_score - self.baseline_score
                if (has_finalist and self.baseline_score is not None)
                else 0.0
            ),
            edited_params=edits_size(self.best_edits) if has_finalist else 0,
            tied_pairs=self.tied_pairs,
            no_improve_pairs=self.no_improve_pairs,
            distinct_feasible_proposals=len(self.distinct_feasible_digests),
            cache_hits=self.cache_hits,
        )

        try:
            if has_finalist:
                self.install(self.best_edits)
                summary = self._call_evaluate("both", self.check, reserve=0)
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
            arm=self.arm,
            accepted=accepted,
            forwards=int(usage["forward_passes_used"]),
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


def run(api, arm: str, seed: int = 1, max_passes: int = MAX_PASSES_HARD) -> dict:
    return ScalarEpisode(api, arm=arm, seed=seed, max_passes=max_passes).run()
