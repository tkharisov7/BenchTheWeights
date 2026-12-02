"""Adaptive search over a short list of direct weight repairs (NumPy only).

The two scoring callbacks take sorted tuples of zero-based edit indices and return
(paired_gain, paired_standard_error) in the same units, preferably units of the
public performance gap. They own all calls to the network. A callback must install
its patch relative to the unmodified damaged state before measuring it.
"""
from itertools import combinations

import numpy as np


def search(n_edits, feasible, score_dev, score_confirm, seed=1, adaptive=True, interactions=False, early_check=None,
           max_dev_calls=40, max_confirm_calls=4, nominate_first=None):
    """Use at most 40 development calls and 4 independent confirmation calls.

    Up to six additional calls cover diagnosis, including an optional early
    check. If early_check is supplied, reserve one of those six calls for it.
    It returns None without querying, or a bool after testing the first edit
    once on an independent set. feasible uses only static edit information.
    The solver caller must save the returned patch after confirmation.

    With nominate_first, this function only screens. It returns the first
    candidate if that predicate passes on screening data, otherwise the best
    candidate with positive observed gain. The caller confirms it once.
    """
    if not 0 <= n_edits <= 8:
        raise ValueError("Pass at most eight structural edits.")
    if not 0 <= max_dev_calls <= 40 or not 1 <= max_confirm_calls <= 4:
        raise ValueError("Invalid sub-budgets")
    rng = np.random.default_rng(seed)
    pair_ids = list(combinations(range(n_edits), 2)) if interactions else []
    candidates = [s for size in (1, 2, 3)
                  for s in combinations(range(n_edits), size) if feasible(s)]
    n_features = n_edits + len(pair_ids)
    features = {}
    for subset in candidates:
        members = set(subset)
        features[subset] = np.array(
            [i in members for i in range(n_edits)] +
            [i in members and j in members for i, j in pair_ids], dtype=float)
    # Independent Gaussian priors in units of the public performance gap.
    mean = np.zeros(n_features)
    covariance = np.diag([0.4**2] * n_edits + [0.35**2] * len(pair_ids))
    observations = {}
    trace = []

    def observe(subset, stage):
        gain, se = (float(v) for v in score_dev(subset))
        if not np.isfinite([gain, se]).all() or se < 0:
            raise ValueError("Invalid paired gain or standard error.")
        x = features[subset]
        cov_x = covariance @ x
        variance = max(0.08, se)**2 + x @ cov_x
        mean[:] += cov_x * ((gain - x @ mean) / variance)
        covariance[:] -= np.outer(cov_x, cov_x) / variance
        observations[subset] = (gain, se)
        trace.append(dict(stage=stage, edits=subset, gain=gain, se=se))

    def available(size=None):
        return [s for s in candidates if s not in observations
                and (size is None or len(s) == size)]

    early_calls = 0
    for single in available(1)[:max_dev_calls]:
        observe(single, "single")
        if len(trace) == 1 and nominate_first is not None and nominate_first(single):
            return dict(selected=single, dev_calls=1, confirm_calls=0, early_calls=0,
                        trace=trace, confirmation=[], stopped_early=True)
        if len(trace) == 1 and early_check is not None:
            decision = early_check(single, *observations[single])
            early_calls = int(decision is not None)
            if decision:
                return dict(selected=single, dev_calls=1, confirm_calls=0, early_calls=early_calls,
                            trace=trace, confirmation=[], stopped_early=True)
    # Cover all edits in the initial pairs as evenly as feasibility permits.
    counts = np.zeros(n_edits, dtype=int)
    pair_slots = min(12, max(0, (max_dev_calls - len(trace))*3//8))
    for _ in range(pair_slots):
        pairs = available(2)
        if not pairs:
            break
        rng.shuffle(pairs)
        chosen = min(pairs, key=lambda pair: (max(counts[list(pair)]), sum(counts[list(pair)])))
        observe(chosen, "balanced_pair")
        counts[list(chosen)] += 1

    # Eight of twenty slots explicitly test triples if available. Four of those
    # are uniform controls, so a pure triple interaction can be discovered.
    forced_triples = {0, 2, 4, 6, 8, 10, 12, 14}
    uniform_slots = {0, 4, 8, 12}
    for step in range(min(20, max_dev_calls - len(trace))):
        options = available(3) if step in forced_triples else []
        if not options:
            options = available()
        if not options:
            break
        if not adaptive or step in uniform_slots:
            chosen = options[int(rng.integers(len(options)))]
        else:
            covariance_symmetric = (covariance + covariance.T) * 0.5
            factor = np.linalg.cholesky(covariance_symmetric + 1e-10 * np.eye(n_features))
            draw = mean + factor @ rng.standard_normal(n_features)
            chosen = max(options, key=lambda s: features[s] @ draw)
        observe(chosen, "joint")

    # The development slice is reused for search. Confirm up to three finalists
    # on a disjoint slice reserved before any diagnostic or screening calls.
    priority = sorted(observations, key=lambda s: (-observations[s][0], len(s), s))
    if nominate_first is not None:
        finalist = priority[0] if priority and observations[priority[0]][0] > 0 else ()
        return dict(selected=finalist, dev_calls=len(trace), confirm_calls=0, early_calls=0,
                    trace=trace, confirmation=[], stopped_early=False)
    confirmation = []
    for subset in [()] + priority[:max_confirm_calls-1]:
        gain, se = (float(v) for v in score_confirm(subset))
        if not np.isfinite([gain, se]).all() or se < 0:
            raise ValueError("Invalid confirmation measurement.")
        confirmation.append(dict(edits=subset, gain=gain, se=se))
    # Paired gain for the unmodified network is exactly zero.
    winner = max(confirmation, key=lambda r: (r["gain"] - 2.0 * r["se"], -len(r["edits"])))
    return dict(selected=winner["edits"], dev_calls=len(trace), confirm_calls=len(confirmation),
                early_calls=early_calls, trace=trace, confirmation=confirmation, stopped_early=False)
