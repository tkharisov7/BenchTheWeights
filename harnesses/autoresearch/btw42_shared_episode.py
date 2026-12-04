"""The packaged read-only specialist API for the frozen R81 controller."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import struct
import sys

import numpy as np


PARENT_CALLABLE = "round_00081_symps_zo.run_round_00081"


class Probe:
    def __init__(self, episode):
        self._ep = episode
        self._observed = set()

    def info(self):
        return deepcopy(self._ep.info)

    def data(self):
        return deepcopy(self._ep.dev())

    def original(self, name):
        return self._ep.orig(name).copy()

    def usage(self):
        return self._ep.api.usage().copy()

    @property
    def edit_limit(self):
        return self._ep.limit

    @property
    def screen_ids(self):
        return tuple(map(int, self._ep.screen))

    @property
    def fit_ids(self):
        return tuple(map(int, self._ep.fit))

    @property
    def remaining(self):
        return max(0, self._ep.cap - self._ep.passes - 1)

    def read(self, request, ids):
        ep = self._ep
        if (request.get("type") != "read" or request.get("model") != "original"
                or set(request) - {"type", "model", "modules", "module_inputs", "reduce", "outputs"}):
            raise ValueError("Specialist probes must read received development activations")
        ids = np.asarray(tuple(ids))
        if (ids.ndim != 1 or ids.size == 0 or ids.dtype.kind not in "iu" or ids.min() < 0
                or ids.max() >= ep.info["dev_examples"] or len(np.unique(ids)) != len(ids)):
            raise ValueError("Specialist probe has invalid development example IDs")
        check = ep.check[~np.isin(ep.check, ids)]
        if len(check) < 2:
            raise ValueError("Specialist probe would leave fewer than two locked confirmation examples")
        start = ep.passes
        ep.log("btw42_handoff", stage="probe", calls=start, cap=ep.cap, fit=ids.tolist())
        try:
            return ep.call(request, ids)
        finally:
            ep.passes = ep.api.usage()["forward_passes_used"]
            if ep.passes > start:
                self._observed.update(map(int, ids))
                ep.log("btw42_handoff", stage="reserve_fence", calls=ep.passes, cap=ep.cap,
                       before=len(ep.check), after=len(check), excluded=len(ep.check)-len(check))
                ep.check = check


def patch_digest(edits):
    digest = sha256(b"btw42-patch-v1\0")
    for name, (ids, values) in sorted(edits.items()):
        label = name.encode()
        digest.update(struct.pack("<QQ", len(label), len(ids)))
        digest.update(label)
        digest.update(ids.astype("<i8", copy=False))
        digest.update(values.astype("<f4", copy=False))
    return digest.hexdigest()


def shared_episode(fallback, probe):
    from public_api import Rhine
    from solve import BudgetStop
    from _btw_shared_r81_search import run_round_00081

    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="moment")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-passes", type=int, default=49)
    if "--help" in sys.argv[1:] or "-h" in sys.argv[1:]:
        return fallback()
    args, extra = parser.parse_known_args()
    if extra or args.method not in ("moment", "round-00081"):
        return fallback()

    study = dict(runtime_solver="r81-shared-episode", runtime_callable=PARENT_CALLABLE,
                 proposed=False, proposal_scored=False, won=False, route="parent_continuation")
    label = "specialist proposal"
    nominee = None

    def before(ep):
        nonlocal label, nominee
        ctx = Probe(ep)
        try:
            reason, arrays = probe(ctx)
        except BudgetStop:
            reason, arrays = "probe_budget_stop", None
        if ep.active or ep.api.usage()["edited_params"] or ep.api.usage()["forward_passes_used"] != ep.passes:
            raise ValueError("Specialist changed the episode outside the shared probe API")
        if not isinstance(reason, str) or not reason or (arrays is not None and not isinstance(arrays, dict)):
            raise ValueError("Specialist must return (reason, replacement_arrays_or_none)")
        callable_name = f"{probe.__module__}.{probe.__name__}"
        study.update(status=reason, eligibility_reason=reason, eligible=bool(ctx._observed or arrays),
                     probe_callable=callable_name, proposed=bool(arrays))
        if arrays:
            label = f"specialist: {reason}"
            screen = ep.screen[~np.isin(ep.screen, list(ctx._observed))]
            nominee = ep.changes(arrays)
            if nominee and len(screen) >= 2 and sum(len(ids) for ids, _ in nominee.values()) <= ep.limit:
                ep.screen = screen
                study["proposal_sha256"] = patch_digest(nominee)
                ep.log("btw42_intervention", stage="specialist_screen", calls_before=ep.passes,
                       runtime_callable=callable_name)
                try:
                    score = ep.assess(label, nominee)
                    study.update(proposal_scored=True, screening_decision=("selected" if ep.leader is nominee else
                                 "lost" if score is not None else "invalid"))
                except BudgetStop:
                    study["screening_decision"] = "budget_stop"
                finally:
                    ep.install({})
                    ep.passes = ep.api.usage()["forward_passes_used"]
            else:
                study["screening_decision"] = "empty_or_out_of_budget"
        else:
            ep.log("btw42_handoff", stage="no_proposal", calls=ep.passes, cap=ep.cap, reason=reason)
        ep.log("btw42_handoff", stage="parent_continuation", calls=ep.passes, cap=ep.cap,
               remaining=ep.cap-ep.passes, reason=reason, callable=PARENT_CALLABLE)

    def after(ep, outcome):
        won = nominee is not None and ep.leader is nominee and ep.name == label
        saved = patch_digest(ep.active)
        ep.log("btw42_study", **study | dict(won=won, saved_digest=saved,
                confirmed=won and outcome["accepted"] and saved==study.get("proposal_sha256")))
        ep.log("btw42_handoff", stage="parent_final", calls=outcome["forwards"], cap=ep.cap,
               confirmed=outcome["accepted"], edited_params=outcome["edited_params"], callable=PARENT_CALLABLE)

    result = run_round_00081(Rhine(), seed=args.seed, max_passes=args.max_passes,
                            before_search=before, after_search=after)
    print(json.dumps(result))
