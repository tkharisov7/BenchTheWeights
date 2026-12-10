"""Development study scheduling and signed comparisons for the BTW42 campaign."""
import random
from statistics import mean


START = 177
ARMS = ("weight-staged", "weight-greedy", "activation-staged", "activation-greedy")
LANES = (
    ("trace", ("task-10",), "Compare weight/activation ranking crossed with staged/greedy on a common R76 kernel."),
    ("trace", ("task-10", "task-05"), "Compare a single repair, a static pair and a staged pair with an edited-interface read. Include a toy neutral-first compound fault and rollback."),
    ("independent", ("task-20", "task-05"), "Test correctly oriented channel evidence for audio Conv1d against matched random support; verify channel shape on two fit slices."),
    ("transfer", ("task-10", "task-12"), "Test a retained structural signature against a wrong anchor or function-preserving relabel control, and request trusted independent transfer."),
    ("ablation", ("task-10", "task-12"), "Compare rankers on the same candidate union, screen slots and fit split; report native read costs separately."),
    ("router", ("task-10", "task-20", "task-05"), "Assemble a complete routed policy and a trigger-off control using prior supported mechanisms and the incumbent fallback."),
)


def assignment(history, first_round, runtime):
    studies = [d["study"] for d in history if d.get("study", {}).get("informative")]
    wave, offset = divmod(len(studies), len(LANES))
    lane, tasks, prompt = LANES[offset]
    retries = sum(d.get("study_plan", {}).get("wave") == wave + 1
                  and d.get("study_plan", {}).get("slot") == offset + 1
                  and not d.get("study", {}).get("informative") for d in history)
    if wave and offset < 2:
        tasks = ("task-12", "task-05") if offset == 0 else ("task-31", "task-21")
        prompt = ("Use a different trace-informed mechanism and anchor than the prior wave. "
                  "Preregister an observable counterexample if revising a threshold.")
    substituted = retries >= 2
    if substituted:
        tasks = tuple(dict.fromkeys((*tasks, "task-06", "task-38")))
        prompt += " Previous attempts did not execute informatively. Change the anchor or intervention and explain the slot substitution."
    retained = [d for d in history if d.get("study", {}).get("retained")]
    transferred = {d.get("study_plan", {}).get("followup") for d in history
                   if d.get("fresh") and d.get("study", {}).get("informative")}
    followup = next((d["round"] for d in retained if d["round"] not in transferred), None)
    if wave == 0 and lane in ("transfer", "ablation"):
        followup = followup or "round-00076"
    return dict(wave=wave + 1, slot=offset + 1, lane=lane, tasks=list(tasks), seeds=[1, 2],
                intervention=prompt, slot_substitution=substituted, runtime=runtime,
                bootstrap=first_round, followup=followup if lane in ("transfer", "ablation", "router") else None)


def paired(before, after):
    if not before or before.keys() != after.keys():
        raise ValueError("Expected complete paired tasks")
    keys = sorted(before)
    changes = {task: mean(after[task]) - mean(before[task]) for task in keys}
    n = len(keys)
    size = (n + 3) // 4
    a = mean(mean(before[t]) for t in keys)
    b = mean(mean(after[t]) for t in keys)
    wins = sum(d > 0 for d in changes.values())
    return dict(before=a, after=b, delta=b-a, wins=wins, groups=n, passes=b>a, task_deltas=changes,
                tail_before=mean(sorted(mean(before[t]) for t in keys)[:size]),
                tail_after=mean(sorted(mean(after[t]) for t in keys)[:size]))


def signed(before, after, passes):
    if len(before) != 42 or len(after) != 42 or any(len(x) != 2 for x in (*before.values(), *after.values())):
        raise ValueError("Signed comparison needs 42 tasks with two seeds each")
    result = paired(before, after)
    keys = sorted(before)
    flags = [(x >= .75, y >= .75) for task in keys for x, y in zip(before[task], after[task], strict=True)]
    result.update(solves_before=sum(a for a, _ in flags), solves_after=sum(b for _, b in flags),
                  solves_gained=sum(b and not a for a, b in flags), solves_lost=sum(a and not b for a, b in flags),
                  largest_regression=min(0.0, min(result["task_deltas"].values())), calls=passes)
    rng = random.Random(42)
    deltas = list(result["task_deltas"].values())
    bootstrap = sorted(mean(rng.choices(deltas, k=42)) for _ in range(2000))
    result["paired_task_bootstrap_95"] = [bootstrap[50], bootstrap[1949]]
    result["uncertain_gain"] = result["passes"] and bootstrap[50] <= 0
    return result
