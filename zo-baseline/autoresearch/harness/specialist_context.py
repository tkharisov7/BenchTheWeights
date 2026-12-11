"""Public trace-inspired assignments and an isolated intact development control."""

import math
from pathlib import Path
import time


PAPER = "https://arxiv.org/html/2611.37936v1"
ROTATION = (
    ("consumer-localization", ("task-08", "task-05"), "GPT-6.2 Astra", "#S5.F13", "individual trace",
     "After paired checks did not support the image producer edit, Astra shifted to the consuming stage and refined its repair with an independent signal from the next block.",
     "Localize a consumer of an abnormal intermediate signal before editing the producer. Confirm a distinct local edit on reserved examples."),
    ("staged-joint-repair", ("task-30", "task-17"), "GPT-6.2 Sol", "#S5.SS1", "trace aggregate",
     "The authors report that Sol and Astra kept about half the first edits whose score had not budged. Table 5 records a median of five paired comparisons per Sol trial.",
     "Use an internal structural invariant to keep one provisional repair long enough to test a coupled repair on paired examples. Require joint confirmation."),
    ("budgeted-proposal-diversity", ("task-22", "task-24"), "Gemini 4 Neon", "#S5.SS3", "trace aggregate",
     "In trials where Neon found but did not fix a bug, the trajectory analysis found that it was often still editing implicated tensors in the final two minutes. Figure 7 also shows a Neon image-classifier trial reaching full recovery with a larger budget; it does not identify the edit.",
     "Reserve a small fixed share of the 49 calls for a genuinely different local repair family after the first family stalls. Keep one locked confirmation."),
)


def plan(wave):
    mechanism, cases, agent, anchor, kind, observation, direction = ROTATION[(wave - 1) % len(ROTATION)]
    trace = dict(source=PAPER+anchor, mechanism=mechanism, observed_trace_event=f"{agent} ({kind}): {observation}")
    return dict(cases=list(cases), focus=cases[0], trace=trace, intervention=direction,
                intact=dict(task=cases[0], split_seed=35_000 + 10 * wave, solver_seed=1,
                            budget=49, fault="clean", protocol="btw42-intact-dev-v1"))


def evaluator(n):
    import sys
    sys.path[:0] = [str(n.BENCHMARK.parent), str(n.TRANSFER.parent)]
    import transfer_specialist
    return transfer_specialist


def evaluator_sources(n):
    files = (Path(__file__), *(n.TRANSFER.with_name(name) for name in ("transfer_specialist.py", "fresh_panel_specialist.py")))
    return {file.name: n.sha(file) for file in files}


def freeze(n, root):
    t = evaluator(n)
    from fresh_panel_specialist import sample

    spec = n.read(root/"plan.json")
    source = t.ASSETS/spec["task"]/"dev.pt"
    data = t.torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    visible = sample(data, spec["task"], spec["split_seed"]+1, 160, set())
    reserved = sample(data, spec["task"], spec["split_seed"]+2, 64, set(visible["ids"]))
    if set(visible["ids"]) & set(reserved["ids"]):
        raise ValueError("Intact development partitions overlap")
    n.write(root/"split.json", dict(plan_sha256=n.sha(root/"plan.json"), dev_sha256=n.sha(source),
                                   visible=visible, reserved=reserved))


def episode(n, root, digest, output, gpu):
    import os
    t = evaluator(n)
    from gpu_guard import GpuGuard

    spec, manifest = (n.read(root/name) for name in ("plan.json", "split.json"))
    task = spec["task"]
    source = t.ASSETS/task
    if (manifest["plan_sha256"] != n.sha(root/"plan.json") or n.sha(source/"dev.pt") != manifest["dev_sha256"]
            or spec["revision"] != n.REVISION or spec["evaluator"] != evaluator_sources(n)
            or spec["fault"] != "clean" or spec["budget"] != 49
            or digest not in (spec["candidate"], spec["comparator"]) or gpu != os.environ.get("CUDA_VISIBLE_DEVICES")):
        raise ValueError("Intact development trial differs from its frozen plan")
    split = t.randomized_split

    def dev_only(folder, case, reserved, prepare, selection):
        expected = manifest["reserved" if reserved else "visible"]
        if folder != source or case.task != task or selection != expected:
            raise ValueError("Unregistered intact development split")
        return split(folder, case, False, prepare, selection)

    t.randomized_split = dev_only
    n.wave_gpu_class([gpu])
    os.environ.update(GpuGuard(gpu).wait())
    case = t.Case(task, task, "intact development-only", "clean", spec["split_seed"])
    t.run_case(case, "moment", output, spec["solver_seed"], n.archive_path(digest),
               dict(development=manifest["visible"], test=manifest["reserved"], sha256=n.sha(root/"split.json")))


def intact_control(n, worker, folder, digest, comparator, focus):
    recipe = focus["intact"] if isinstance(focus, dict) else dict(plan(1)["intact"], task=focus)
    if not worker.runtime or recipe["task"] not in n.ALL_TASKS or not worker.gpus:
        raise n.InvalidTrial("Intact control requires the pinned development runtime")
    n.wave_gpu_class(worker.gpus)
    spec = dict(recipe, candidate=digest, comparator=comparator, revision=n.REVISION, runtime=worker.runtime,
                evaluator=evaluator_sources(n))
    root = folder/"specialist-intact"
    root.mkdir(mode=0o700, exist_ok=True)
    frozen = root/"plan.json"
    if frozen.is_file():
        if n.read(frozen) != spec:
            raise n.InvalidTrial("The frozen intact control changed")
    else:
        n.write(frozen, spec)
    worker.status("specialist-intact-development", task=spec["task"], candidate=digest[:12])
    manifest = root/"split.json"
    if not manifest.is_file():
        worker.command([n.PYTHON, __file__, "freeze", root], root/f"split-{time.time_ns()}.log")
    if n.read(manifest)["plan_sha256"] != n.sha(frozen):
        raise n.InvalidTrial("Intact split does not match its frozen plan")

    def observed(archive, index):
        runs = root/archive
        runs.mkdir(exist_ok=True)
        row = None
        for metrics in sorted(runs.glob("*/metrics.json"), reverse=True):
            try:
                row = n.read(metrics)
                break
            except (OSError, ValueError):
                continue
        if row is None:
            output = runs/str(time.time_ns())
            gpu = worker.gpus[index % len(worker.gpus)]
            worker.command([n.PYTHON, __file__, "episode", root, archive, output, gpu], runs/f"{output.name}.log",
                           env=dict(n.eval_env(), CUDA_VISIBLE_DEVICES=gpu, BTW_DEVICE="cuda"), gpu=True, timeout=2100)
            row = n.read(output/"metrics.json")
        n.check_trial(row, archive)
        numerical = (row["clean_score"], row["corrupted_score"], row["repaired_score"])
        if (row["panel_sha256"] != n.sha(manifest) or row["task"] != spec["task"] or row["fault"] != "clean"
                or row["solver_seed"] != spec["solver_seed"] or row["seed"] != spec["split_seed"]
                or row["hidden_examples"] != 64 or row["method"] != "moment" or row["fault_parameters"] != 0
                or row["valid_submission"] != 1 or row["determinism_ok"] is not True
                or not 0 <= row["edit_fraction"] <= .03 or not all(map(math.isfinite, numerical))
                or not math.isclose(row["clean_score"], row["corrupted_score"], abs_tol=1e-7, rel_tol=0.0)):
            raise n.InvalidTrial("Invalid intact development scorer result")
        return dict(received=row["corrupted_score"], repaired=row["repaired_score"],
                    calls=row["forward_passes"], edited_params=row["edited_params"],
                    abstained=row["edited_params"] == 0, objective=row["objective"])

    base, candidate = observed(comparator, 0), observed(digest, 1)
    if base["objective"] != candidate["objective"] or not math.isclose(base["received"], candidate["received"], abs_tol=1e-7, rel_tol=0.0):
        raise n.InvalidTrial("Intact arms have different native objectives or starting scores")
    delta = candidate["repaired"] - base["repaired"]
    damage = candidate["repaired"] - candidate["received"]
    result = dict(plan=spec, split_sha256=n.sha(manifest), comparator=base, candidate=candidate,
                  native_delta=delta, native_delta_from_intact=damage, passes=delta >= -1e-7 and damage >= -1e-7)
    n.write(root/"result.json", result)
    return result


if __name__ == "__main__":
    import sys
    import overnight as n

    mode, root, *args = sys.argv[1:]
    if mode == "freeze" and not args:
        freeze(n, Path(root))
    elif mode == "episode" and len(args) == 3:
        episode(n, Path(root), args[0], Path(args[1]), args[2])
    else:
        raise SystemExit("Expected freeze or episode for a frozen intact control directory")
