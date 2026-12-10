"""Validate a sealed transfer panel before a challenger runs."""

import math
import re


def require(condition, reason):
    if not condition:
        raise ValueError(f"Fresh panel admission: {reason}")


def validate_manifest(panel, history=(), *, min_families=2, extra_faults=()):
    require(isinstance(panel, dict) and panel.get("version") == 1 and panel.get("solver_seed") in (1, 2),
            "unexpected manifest version or solver seed")
    examples, cases = panel.get("examples"), panel.get("cases")
    require(isinstance(examples, dict) and isinstance(cases, dict), "missing examples or cases")
    heldout = {}
    for task, example in examples.items():
        require(bool(re.fullmatch(r"task-\d{2}", task)) and isinstance(example, dict),
                "invalid task split")
        splits = []
        for name in ("development", "test"):
            split = example.get(name)
            require(isinstance(split, dict), "missing required split")
            ids, positions = split.get("ids"), split.get("positions")
            require(isinstance(ids, list) and isinstance(positions, list) and bool(ids) and
                    len(ids) == len(positions) and
                    all(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) for value in ids) and
                    all(type(value) is int and value >= 0 for value in positions) and
                    len(set(ids)) == len(ids) and sorted(set(positions)) == positions,
                    "split has invalid or duplicate examples")
            splits.append(set(ids))
        require(splits[0].isdisjoint(splits[1]), "development and test examples overlap")
        heldout[task] = splits[1]
    seen = set()
    families = {}
    for case, spec in cases.items():
        require(isinstance(spec, dict), "invalid case")
        family, task, fault, seed = (spec.get(k) for k in ("family", "task", "fault", "fault_seed"))
        require(isinstance(family, str) and bool(re.fullmatch(r"[a-z0-9][a-z0-9-]*", family)) and
                isinstance(task, str) and task in examples and
                fault in ("clean", "gain-permute", "mask-noise", "permute-sign", *extra_faults) and
                case == f"{family}-{fault}" and type(seed) is int and 0 <= seed < 2**32,
                "invalid case identity or corruption")
        require((family, seed) not in seen, "duplicate family corruption seed")
        seen.add((family, seed))
        prior_task, faults = families.setdefault(family, (task, set()))
        require(prior_task == task, "damaged case and intact control use different tasks")
        faults.add(fault)
    require(len(families) == len(examples) >= min_families and {task for task, _ in families.values()} == set(examples) and
            all("clean" in faults and len(faults) >= 2 for _, faults in families.values()),
            f"need an intact control and damaged case in each of at least {min_families} families")
    for older in history:
        require(all(not heldout[task].intersection(split["test"]["ids"]) for task, split in
                    older["examples"].items() if task in heldout), "reused prior sealed test examples")
        require(not any((case["family"], case["fault_seed"]) in seen for case in older["cases"].values()),
                "reused prior family corruption seed")
    return cases


def same_anchors(a, b, tolerance):
    return all(math.isclose(a[k], b[k], rel_tol=0.0, abs_tol=tolerance)
               for k in ("clean_score", "corrupted_score"))


def admit_controls(cases, results, tolerance, *, min_families=2):
    require(set(results) == set(cases), "missing trusted control results")
    eligible = set()
    for case, spec in cases.items():
        control = results[case]
        require(all(type(control.get(k)) in (float, int) and math.isfinite(control[k])
                    for k in ("clean_score", "corrupted_score", "repaired_score")),
                "non-finite or missing trusted control score")
        gap = control["clean_score"] - control["corrupted_score"]
        if spec["fault"] == "clean":
            require(abs(gap) <= tolerance and control.get("fault_parameters") == 0 and
                    control.get("recovery") is None, "intact control was corrupted")
        elif gap > tolerance:
            recovery = control.get("recovery")
            require(type(recovery) in (float, int) and math.isfinite(recovery),
                    "damaged control has no valid recovery")
            eligible.add(case)
    require(len({cases[case]["family"] for case in eligible}) >= min_families,
            "Too few families with measurable corruption damage")
    return eligible
