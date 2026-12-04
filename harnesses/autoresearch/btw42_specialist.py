"""Report routed edits from matched outcomes and attested solver telemetry."""

from collections import Counter
from math import isfinite
from statistics import mean


def firing_state(event):
    if not event or not any(k in event for k in ("status", "route", "selected_component", "eligible", "evaluated")):
        return "no_telemetry"
    selected = event.get("selected_component")
    if selected:
        outcome = event.get("final_outcome", event.get("status"))
        if outcome in ("restored", "rejected"):
            return "not_saved"
        signed = event.get("attestation") or {}
        if (event.get("arm") != "trigger_off" and outcome == "saved" and event.get("accepted") is True
                and event.get("edited", 0) > 0 and signed.get("matches") is True
                and isinstance(selected, str) and ":" in selected
                and selected.rsplit(":", 1)[1] == event.get("saved_digest") == signed.get("signed")):
            return "fired"
        return "ambiguous"
    if event.get("status") == "saved":
        return "ambiguous"
    if event.get("status") in ("ineligible", "no_proposal", "budget_blocked") or event.get("arm") == "trigger_off":
        return "deferred"
    if event.get("evaluated") is True or event.get("status") == "screened":
        return "screened"
    return "ambiguous"


def summarize(before, after, events, *, defer=()):
    """Use aligned case/seed lists and mark expected deferrals only from the frozen plan."""
    defer = set(defer)
    if not before or before.keys() != after.keys() or not defer <= before.keys():
        raise ValueError("Expected matched specialist cases and declared controls")
    rows = []
    for case, old in before.items():
        telemetry = events.get(case, [{}] * len(old))
        if not old or len(old) != len(after[case]) or len(old) != len(telemetry):
            raise ValueError(f"Incomplete paired specialist trials for {case}")
        for seed, (a, b, event) in enumerate(zip(old, after[case], telemetry), 1):
            if not all(type(v) in (float, int) and isfinite(v) for v in (a, b)):
                raise ValueError(f"Nonfinite paired specialist score for {case}")
            state = firing_state(event)
            rows.append(dict(case=case, seed=seed, before=a, after=b, delta=b - a, state=state,
                             route=event.get("route"), expected_defer=case in defer))
    counts = Counter(row["state"] for row in rows)
    fired = [r for r in rows if r["state"] == "fired"]
    wrong = [r for r in fired if r["expected_defer"]]
    return dict(
        trials=len(rows),
        states=dict(counts),
        attested_firings=len(fired),
        attested_firing_rate=len(fired) / len(rows),
        unclassified=counts["ambiguous"] + counts["no_telemetry"],
        mean_delta_when_fired=mean(r["delta"] for r in fired) if fired else None,
        mean_recovery_when_fired=mean(r["after"] for r in fired) if fired else None,
        worst_delta_when_fired=min([0.0, *(r["delta"] for r in fired)]),
        firings_on_defer_controls=len(wrong),
        worst_delta_when_fired_on_defer_control=min([0.0, *(r["delta"] for r in wrong)]),
        worst_defer_control_delta=min([0.0, *(r["delta"] for r in rows if r["expected_defer"])]),
        cases=rows,
    )


def transfer_cases(manifest, target_task, *, compatible=()):
    """Pick a fresh damaged/clean pair from an unused manifest, never infer compatibility."""
    cases = manifest["cases"]
    for task in (*sorted(set(compatible) - {target_task}), target_task):
        for name, case in sorted(cases.items()):
            if case["task"] != task or case["fault"] == "clean":
                continue
            control = next((n for n, other in sorted(cases.items())
                            if other["task"] == task and other["family"] == case["family"]
                            and other["fault"] == "clean"), None)
            if control is not None:
                return dict(test_case=name, defer_case=control, task=task,
                            mode="fresh_corruption" if task == target_task else "compatible_architecture")
    return None


if __name__ == "__main__":
    digest = "1" * 64
    accepted = dict(selected_component=f"qk:{digest}", status="saved", saved_digest=digest,
                    edited=1, accepted=True, attestation=dict(matches=True, signed=digest))
    evidence = summarize(
        {"positive": [0.1], "control": [0.2], "shadow": [0.3], "old": [0.4]},
        {"positive": [0.9], "control": [-0.3], "shadow": [0.3], "old": [0.4]},
        {"positive": [accepted], "control": [accepted], "shadow": [dict(status="screened")]},
        defer=("control",),
    )
    assert evidence["attested_firings"] == 2 and evidence["unclassified"] == 1
    assert evidence["attested_firing_rate"] == 0.5 and evidence["firings_on_defer_controls"] == 1
    assert evidence["worst_delta_when_fired_on_defer_control"] == -0.5
    assert firing_state(dict(accepted, attestation={"matches": False, "signed": digest})) == "ambiguous"
    assert firing_state(dict(accepted, selected_component=f"qk:{'2'*64}")) == "ambiguous"
    cases = {"fresh": dict(task="task-10", family="gpt-neo", fault="permute-sign"),
             "clean": dict(task="task-10", family="gpt-neo", fault="clean")}
    assert transfer_cases({"cases": cases}, "task-10")["defer_case"] == "clean"
    assert transfer_cases({"cases": cases}, "task-20") is None
    print("Specialist telemetry and transfer selection checks passed.")
