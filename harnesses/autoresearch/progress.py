"""Read-only progress for the selected BenchTheWeights research conversation."""
from itertools import islice
import json
import os
from pathlib import Path
from statistics import mean
import sys
import tempfile

import overnight as runner


def candidate_trials(folder):
    """Count returned and audit-valid seed-1 pilot results for one frozen archive."""
    checkpoint = folder / "candidate.json"
    if not checkpoint.is_file() or (folder / "signed-only.json").is_file():
        return {}
    digest = runner.read(checkpoint)["candidate_sha256"]
    base = runner.STATE / "scores" / digest / "development"
    results = {}
    for task in runner.QUICK:
        path = base / f"{task}-s1-moment" / "development.json"
        if not path.is_file():
            continue
        try:
            record = runner.read(path)
        except (OSError, ValueError):
            continue
        try:
            runner.development_value(path, digest)
        except (OSError, ValueError, KeyError):
            results[task] = "rejected" if record.get("rejected_requests") else "invalid"
        else:
            results[task] = "valid"
    return results


def recent_step(log):
    # The newest step is near the end. Ignore a partial line as the writer appends.
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 262144))
        lines = stream.read().splitlines()
    for line in reversed(lines):
        try:
            event = json.loads(line)
        except (UnicodeDecodeError, ValueError):
            continue
        step = event.get("step_update", {})
        tool = step.get("tool_name")
        if tool:
            return f"{tool.removeprefix('mcp_btw_research_')} ({step.get('state', 'active').lower()})"
    return ""


def selected_progress():
    selection = runner.selected_conversation()
    if selection is None:
        raise SystemExit("No saved research conversation is selected.")
    conversation = selection["conversation_id"]
    folders = []
    for folder in runner.rounds():
        if folder.name < selection["first_round"]:
            continue
        receipt = folder / "native-invocation.json"
        if (folder / "study-plan.json").is_file() or (folder / "signed-only.json").is_file():
            folders.append(folder)
        elif receipt.is_file():
            invocation = runner.read(receipt)
            if invocation.get("conversation_id") == conversation or invocation.get("engine") == "codex":
                folders.append(folder)
    status = runner.STATE / "status.json"
    state = runner.read(status) if status.is_file() else {}
    digest, incumbent = runner.incumbent()
    directory = runner.incumbent_release(digest, incumbent)
    current, solves = runner.full_values(directory, digest)
    start, _ = runner.full_values(runner.RELEASE, runner.MOMENT_SHA) if digest != runner.MOMENT_SHA else (current, solves)
    return conversation, folders, state, incumbent, start, current, solves


def round_result(folder):
    report = folder / "decision.json"
    return runner.read(report) if report.is_file() else {}


def round_label(folder, state, trials):
    result = round_result(folder)
    phase = state.get("stage", "queued") if state.get("round") == folder.name else "queued"
    if result:
        phase = f"{result['disposition']} at {result['gate']}"
    full = result.get("full")
    checked = sum(value == "valid" for value in trials.values())
    detail = f"Pilot {len(trials)}/{len(runner.QUICK)} returned, {checked} valid"
    plan_file = folder / "study-plan.json"
    if plan_file.is_file() and (plan := runner.read(plan_file)).get("protocol") == "seven-domain-v1":
        detail = f"Wave {plan['wave']} · cohort candidate {plan['slot']}/{plan['slots']} · seven domains"
        base = runner.read(folder / "round.json") if (folder / "round.json").is_file() else {}
        if base.get("replay_of"):
            detail += f" · replay of {base['replay_of']}"
        if (folder / "quick.json").is_file():
            score = runner.read(folder / "quick.json")
            detail += f" · {100 * score['solve_rate_delta']:+.2f} pp solve estimate, {100 * score['delta']:+.2f} pp dev"
        if not result and phase == "wave-all42-development" and (folder / "candidate.json").is_file():
            wave = runner.STATE / "domain-waves" / f"wave-{plan['wave']:05d}"
            if (wave / "frozen.json").is_file():
                runtime = runner.read(wave / "frozen.json")["dev_runtime"]
                digest = runner.read(folder / "candidate.json")["candidate_sha256"]
                count = sum(1 for _ in runner.score_path(digest, "common-development", runtime).glob("*/development.json"))
                detail += f" · finalist development {count}/42"
        if not result and phase == "full-42-task-score" and (folder / "signed-plan.json").is_file():
            signed_plan = runner.read(folder / "signed-plan.json")
            counts = [sum(1 for _ in runner.score_path(signed_plan[k], "release", signed_plan["runtime"]).glob("*/metrics.json"))
                      for k in ("parent", "candidate")]
            detail += f" · signed records {counts[0]}/84 incumbent, {counts[1]}/84 candidate"
    elif plan_file.is_file():
        plan = runner.read(plan_file)
        detail = f"Wave {plan['wave']} · study {plan['slot']}/6 · {plan['lane']}"
        if "study" in result:
            study = result["study"]
            detail += f" · {study['firings']} executions" + (" · retained for investigation" if study["retained"] else "")
        base_path = folder / "round.json"
        record = result or (runner.read(base_path) if base_path.is_file() else {})
        if record.get("replay_of"):
            detail += f" · replay of {record['replay_of']}"
        if not result and phase in ("wave-all42-development", "full-42-task-score"):
            stage, filename = (("development", "development.json") if phase == "wave-all42-development"
                               else ("release", "metrics.json"))
            arms = runner.read(folder / "study-arms.json")
            candidate = arms.get("candidate") or arms["weight-staged"]
            counts = [sum(1 for _ in runner.score_path(d, stage, plan["runtime"]).glob(f"*/{filename}"))
                      for d in (record["parent_sha256"], candidate)]
            total = len(runner.ALL_TASKS) * 2
            detail += f" · {stage} records {counts[0]}/{total} incumbent, {counts[1]}/{total} candidate"
    request = folder / "signed-only.json"
    if request.is_file():
        detail = f"Full signed replay of {runner.read(request)['replay_of']}"
        signed_plan = folder / "signed-plan.json"
        if not result and signed_plan.is_file():
            plan = runner.read(signed_plan)
            counts = [sum(1 for _ in runner.score_path(plan[k], "release", plan["runtime"]).glob("*/metrics.json"))
                      for k in ("parent", "candidate")]
            total = len(runner.ALL_TASKS) * 2
            detail += f" · records {counts[0]}/{total} incumbent, {counts[1]}/{total} candidate"
    quick = folder / "quick.json"
    if quick.is_file():
        detail += f", {100 * runner.read(quick)['delta']:+.2f} pp dev"
    signed = f"{full['after']:.2%}" if full else "—"
    return phase, detail, signed


def monitor():
    conversation, folders, state, incumbent, start, current, solves = selected_progress()
    use_codex = state.get("workflow") == "codex-autoresearch"
    engine = runner.codex.LABEL if use_codex else runner.NEON_LABEL
    skill = "$autoresearch" if use_codex else "/autoresearch"
    design_folder = next((p for p in reversed(folders) if (p / "native-invocation.json").is_file()), None)
    proof = runner.design_receipt(design_folder) if design_folder else {}
    print(f"BenchTheWeights  |  {engine} configured  |  {skill}")
    if use_codex:
        print(f"Codex thread {proof.get('conversation_id') or 'pending'}")
    else:
        print(f"Conversation {conversation}")
    service = "active" if runner.service_active() else "limited pilot" if runner.active() else "stopped"
    print(f"Service {service}  |  "
          f"{state.get('round') or 'Waiting for next round'}  |  {state.get('stage', 'queued')}")
    print(f"Signed incumbent {mean(current.values()):.2%} across 42 tasks  |  "
          f"{100 * (mean(current.values()) - mean(start.values())):+.2f} pp vs Moment + margin  |  {solves}/84 solves")
    print(f"Incumbent source {incumbent}")
    supplement = runner.STATE / "domain-waves/wave-00002/r81-reference"
    if (supplement / "plan.json").is_file():
        plan = runner.read(supplement / "plan.json")
        episodes = plan["episodes"]
        path = runner.score_path(plan["archive"], "common-development", episodes[0]["runtime"])
        count = sum((path/f"{x['task']}-s{x['seed']}-moment"/"development.json").is_file() for x in episodes)
        print(f"Wave 2 R81 reference {count}/{len(episodes)} development trials")
    studies = runner.STATE / "r81-studies"
    if (studies/"archives.json").is_file():
        completed = sum((studies/label/"report.json").is_file() for label in
                        ("r81-refinement-off","r81-qk-head-permutation-off"))
        print(f"R81 fresh ablations {completed}/2 studies complete")
    if state.get("retry_at"):
        print(f"{'Codex' if use_codex else 'Neon'} quota retry at {state['retry_at']}")
    if design_folder is not None:
        folder = design_folder
        receipt = runner.read(folder / "native-invocation.json")
        log = folder / receipt["log"]
        if proof.get("expanded"):
            step = recent_step(log) if proof.get("engine") == "gemini" and state.get("stage") == "designing" else ""
            model = proof.get("model") or "unknown"
            effort = f" {proof['effort']}" if proof.get("effort") else ""
            print(f"Native skill verified  |  Last design {model}{effort}" + (f"  |  Last tool {step}" if step else ""))
    print()
    for folder in reversed(folders[-5:]):
        trials = candidate_trials(folder)
        phase, detail, signed = round_label(folder, state, trials)
        print(f"{folder.name}  {phase}  |  {detail}  |  Signed {signed}")
        skipped = [f"{task} {value}" for task, value in trials.items() if value != "valid"]
        if skipped:
            print("  " + ", ".join(skipped))
    print()
    print("btw-autoresearch plot  ·  Heatmap and signed recovery across 42 tasks")


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    import numpy as np

    conversation, folders, state, incumbent, start, current, solves = selected_progress()
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    figure = plt.figure(figsize=(13.4, 9), layout="constrained")
    grid = figure.add_gridspec(2, 2, height_ratios=(3.5, 1))
    label = runner.codex.LABEL if state.get("workflow") == "codex-autoresearch" else runner.NEON_LABEL
    figure.suptitle(f"BenchTheWeights · {label}\nGemini and Codex research history", x=0.02, ha="left", fontsize=17)
    baseline = mean(start.values())
    value = mean(current.values())
    signed_count = sum(bool(round_result(folder).get("full")) for folder in folders)
    high = max(max(current.values()), max(start.values()), 0.1)
    low = min(min(current.values()), min(start.values()), 0)
    for column in range(2):
        axis = figure.add_subplot(grid[0, column])
        tasks = list(islice(current, column * 21, (column + 1) * 21))
        axis.barh(tasks, [100 * current[task] for task in tasks], color="#236b8e", height=0.65)
        axis.scatter([100 * current[task] for task in tasks], tasks, color="#236b8e", s=9, zorder=3)
        axis.axvline(100 * value, color="#7e4127", linewidth=1, linestyle="--")
        if current != start:
            axis.scatter([100 * start[task] for task in tasks], tasks, label="Moment + margin",
                         color="#282b35", marker="|", s=55, zorder=4)
            if column == 0:
                axis.legend(loc="lower right")
        axis.set_xlim(100 * low - 1, 100 * high + 3)
        axis.grid(axis="x", linewidth=0.5, alpha=0.28)
        axis.set_axisbelow(True)
        axis.invert_yaxis()
        axis.set_xlabel("Signed recovery (%) · mean of two seeds")
        title = (f"Signed incumbent {value:.2%} · {100 * (value - baseline):+.2f} pp vs start"
                 if column == 0 else f"{incumbent} · {solves}/84 solves")
        axis.set_title(title, loc="left")

    axis = figure.add_subplot(grid[1, :])
    axis.set_title(f"Selected conversation · seven-task pilot coverage · {signed_count} signed candidate runs", loc="left")
    legend = {"not in pilot": "#eef0f3", "awaiting result": "#b4c4d5",
              "valid": "#347668", "rejected": "#bf6635"}
    recent = folders[-5:]
    if recent:
        codes = {"valid": 2, "rejected": 3, "invalid": 3}
        heatmap, labels = [], []
        for folder in recent:
            trials = candidate_trials(folder)
            phase, _, signed = round_label(folder, state, trials)
            heatmap.append([codes.get(trials.get(task), int(task in runner.QUICK)) for task in current])
            labels.append(f"{folder.name[6:]} · {phase}" + (f" · {signed} signed" if signed != "—" else ""))
        palette = ListedColormap(list(legend.values()))
        axis.imshow(np.asarray(heatmap), cmap=palette, norm=BoundaryNorm(np.arange(5) - 0.5, palette.N),
                    aspect="auto", interpolation="nearest")
        axis.set_xticks(range(len(current)), [task[5:] for task in current], fontsize=8)
        axis.set_yticks(range(len(recent)), labels)
        axis.tick_params(axis="both", length=0)
        axis.set_xlabel("Task ID · development pilot only")
        axis.legend(handles=[Patch(color=color, label=label if label != "rejected" else "invalid") for label, color in legend.items()],
                    loc="upper right", bbox_to_anchor=(1, -0.4), ncol=4, frameon=False)
    else:
        axis.text(0.5, 0.45, "Waiting for the first native turn", ha="center")
        axis.set_axis_off()
    reports = runner.STATE / "reports"
    reports.mkdir(mode=0o700, exist_ok=True)
    output = reports / "neon-42-task-progress.png"
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=reports, suffix=".png", delete=False) as image:
            tmp = Path(image.name)
            figure.savefig(image, dpi=160)
        os.replace(tmp, output)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    print(output)


if __name__ == "__main__":
    {"monitor": monitor, "plot": plot}[sys.argv[1]]()
