"""Opt-in native versus Shinka 0.0.8 controller trial; never promotes a solver."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from zipfile import ZipFile

import btw42_behavior as behavior
from btw42_campaign import evaluator_key, observe, paired_observe
from btw42_edit_evidence import credited_edit, edit_eval, scored_edit_digests
from btw42_screen import paired_screen
from codex_workflow import EFFORT, MODEL
import overnight as n


SCRIPT = Path(__file__).resolve()
ROOT = n.STATE / "controller-pilots"
BASELINE = "1008f949cbdaf25fedbc82f4c7a760a97d1cc4ca0c78ff160bfc35445ad0aa57"
GPUS = ("0", "4")
SHINKA = "0.0.8"
DEPLOYMENT_ENV = ("BTW_RUNNER_DIR", "BTW_PROJECT_DIR", "BTW_WORKSPACE_DIR", "BTW_EVALUATOR_DIR",
                  "BTW_CUDA_ENV", "BTW_CODEX_BIN", "BTW_SANDBOX_BIN")
SHINKA_ENV = ("HOME", "PATH", "LANG", "LC_ALL", "XDG_CONFIG_HOME", "XDG_RUNTIME_DIR", "CODEX_HOME",
              "CODEX_API_KEY", "OPENAI_API_KEY", "SSL_CERT_FILE", "SSL_CERT_DIR", "HTTP_PROXY",
              "HTTPS_PROXY", "NO_PROXY", *DEPLOYMENT_ENV)
FRESH = (("task-30", "permute-sign", 88201), ("task-30", "clean", 88201),
         ("task-08", "gain-permute", 88203), ("task-08", "clean", 88203))
START, END = "# EVOLVE-BLOCK-START", "# EVOLVE-BLOCK-END"
LANES = (
    "Extend or ablate one concrete R81 recovery mechanism. Demonstrate strict feature-off fallback.",
    "Use a specific observed Astra/Sol/Neon trace event. State the source, event and compatible new development case.",
    "Propose an independent mechanism. Explain why it could fire on a compatible development case.",
)


def make_plan(proposals, seconds, smoke=False):
    wave = n.STATE / "domain-waves/wave-00012"
    saved = n.read(wave / "screen-plan.json")
    parent = n.archive_path(BASELINE)
    if saved["comparator"] != BASELINE or n.sha(parent) != BASELINE:
        raise ValueError("The frozen R81 source changed")
    signed_runtime = n.read(wave / "frozen.json")["signed_runtime"]
    runtime = evaluator_key(n, signed_runtime)
    task_meta = n.EVALUATOR / "cache/hf-tasks" / n.REVISION
    tasks = tuple(saved["panel"].values())
    return dict(schema=2, shinka=SHINKA, smoke=smoke, parent=BASELINE, comparator=BASELINE,
                model=MODEL, effort=EFFORT, proposals=proposals, author_seconds=seconds, gpus=list(GPUS),
                panel=saved["panel"], screen_plan_sha256=n.sha(wave / "screen-plan.json"), seed=1, cap=49,
                metadata={t: n.sha(task_meta / t / "task.json") for t in tasks}, revision=n.REVISION,
                fresh=[list(spec) for spec in FRESH],
                runtime=runtime, signed_runtime=signed_runtime, evaluator=runtime,
                fresh_evaluator={name: n.sha(n.TRANSFER.with_name(name)) for name in
                                 ("transfer_specialist.py", "fresh_panel_specialist.py")})


def preflight(plan):
    if plan != make_plan(plan["proposals"], plan["author_seconds"], plan["smoke"]):
        raise ValueError("Pilot identities or evaluator changed after freeze")
    if not plan["smoke"]:
        if (n.STATE / "stop").exists():
            raise n.Paused("Campaign is paused. Resume explicitly before running the live controller comparison.")
        # The CUDA runtime fingerprint includes its Python version; do not use the Shinka venv's Python.
        code = "import overnight as n; print(n.wave_cache_runtime(('0','4')))"
        current = subprocess.check_output([n.PYTHON, "-B", "-c", code], cwd=n.RUNNER,
                                          env=evaluator_env(), text=True, timeout=40).strip()
        if current != plan["signed_runtime"]:
            raise ValueError("The live CUDA evaluator runtime changed after freeze")


def checked_plan(trial):
    plan = n.read(trial / "plan.json")
    preflight(plan)
    return plan


def program(receipt):
    # This is a receipt token, not a script the benchmark imports or executes.
    return f"{START}\nRECEIPT = {receipt!r}\n{END}\n"


def read_program(path):
    code = path.read_text()
    found = re.fullmatch(r"# EVOLVE-BLOCK-START\nRECEIPT = '([0-9a-f]{64}|baseline)'\n# EVOLVE-BLOCK-END\n?", code)
    if not found:
        raise ValueError("Shinka program is not a frozen proposal receipt")
    return found[1]


class PilotWorker(n.Night):
    """Reuse the normal stop marker and count GPU lease occupancy."""

    def __init__(self, plan):
        super().__init__(1, ",".join(plan["gpus"]), None, engine="codex")
        self.runtime = plan["runtime"]
        self.lease_seconds = 0.0
        self.leased_since = None

    def acquire_lock(self, lock):
        super().acquire_lock(lock)
        self.leased_since = time.monotonic()

    def command(self, args, log, **options):
        try:
            return super().command(args, log, **options)
        finally:
            if options.get("gpu") and self.leased_since is not None:
                self.lease_seconds += len(self.gpus) * (time.monotonic() - self.leased_since)
                self.leased_since = None


def make_author(trial, controller, plan, context=""):
    base = trial / controller
    base.mkdir(exist_ok=True)
    index = len(list(base.glob("attempt-*")))
    if index >= plan["proposals"]:
        raise ValueError("Frozen authoring budget exhausted")
    attempt = base / f"attempt-{index + 1}"
    attempt.mkdir(mode=0o700)
    assignment = dict(lane=("ablation", "specialist", "independent")[index],
                      intervention=LANES[index], trial="matched controller pilot",
                      compatible_cases=[], require_trace=index == 1)
    evidence = n.read(trial / "development-evidence.json")
    if context:
        assignment["development_controller_context"] = context[-14000:]
    else:
        prior = [n.read(p) for p in sorted(base.glob("*.result.json"))]
        assignment["development_controller_context"] = str([{
            k: row[k] for k in ("mechanism", "weighted_delta", "scored") if k in row
        } for row in prior])[-14000:]
    chosen = next(iter(re.findall(r"RECEIPT = '([0-9a-f]{64})'", context)), None) if context else (
        max(base.glob("*.result.json"), key=lambda p: n.read(p)["weighted_delta"], default=None))
    if chosen is not None:
        token = chosen.name.split(".")[0] if isinstance(chosen, Path) else chosen
        if (base / f"{token}.proposal.json").is_file():
            precedent = n.read(base / f"{token}.proposal.json")
            if precedent["archive"] is not None:
                with ZipFile(n.archive_path(precedent["archive"])) as z:
                    assignment["selected_development_source_excerpt"] = z.read(precedent["feature"]).decode()[:12000]
    if plan["smoke"]:
        mechanism = f"smoke-test-repair-{index}"
        child = sha256(b"same-smoke-source").hexdigest()
        archive = None
        feature_name = None
    else:
        from author_native import author
        name = f"round-{(98000 if controller == 'shinka' else 99000) + index:05}"
        parent = n.archive_path(plan["parent"])
        artifacts = author(PilotWorker(plan).command, attempt, parent, plan["parent"], name,
                            assignment, evidence, model=plan["model"], effort=plan["effort"],
                            timeout=plan["author_seconds"])
        parent_name, feature_name = behavior.contract(plan["parent"], name)
        behavior.verify_parent(parent, artifacts.archive, parent_name, feature_name)
        archive = n.freeze_control(artifacts.archive)
        with ZipFile(artifacts.archive) as z:
            child = sha256(z.read(feature_name + ".py")).hexdigest()
        receipt = n.read(artifacts.receipt)
        mechanism = receipt["proposal"]["mechanism"]
        if (receipt["archive_sha256"] != archive
                or (receipt["model"], receipt["effort"]) != (plan["model"], plan["effort"])):
            raise ValueError("Native author receipt does not match the frozen pilot")
    # Identity is run-local and deduplicated by verified solver source, not a self-reported name.
    token = sha256(f"{controller}:{index}:{child}".encode()).hexdigest()
    n.write(base / f"{token}.proposal.json",
            dict(archive=archive, feature=feature_name + ".py" if feature_name else None,
                 source=child, mechanism=str(mechanism)[:200], proposal_index=index + 1,
                 author_usage=None if plan["smoke"] else receipt.get("usage")))
    return token


def shinka_child_env(trial):
    return dict({key: os.environ[key] for key in SHINKA_ENV if key in os.environ},
                TMPDIR=str(n.home_scratch()), BTW_PILOT_TRIAL=str(trial))


def evaluator_env():
    return dict(n.eval_env(), **{key: os.environ[key] for key in DEPLOYMENT_ENV if key in os.environ})


def evaluator():
    sys.path[:0] = [str(n.BENCHMARK.parent), str(n.TRANSFER.parent)]
    import transfer_specialist
    return transfer_specialist


def freeze_fresh(trial, plan):
    t = evaluator()
    from fresh_panel_specialist import sample

    panels = {}
    for task, fault, seed in plan["fresh"]:
        source = t.ASSETS / task / "dev.pt"
        data = t.torch.load(source, map_location="cpu", weights_only=True, mmap=True)
        visible = sample(data, task, seed + 1, 160, set())
        holdout = sample(data, task, seed + 2, 64, set(visible["ids"]))
        if set(visible["ids"]) & set(holdout["ids"]):
            raise ValueError("Pilot development partitions overlap")
        panels[f"{task}-{fault}"] = dict(dev_sha256=n.sha(source), development=visible, test=holdout,
                                        task=task, corruption=fault, corruption_seed=seed)
    n.write(trial / "fresh.json", dict(plan_sha256=n.sha(trial / "plan.json"), panels=panels))


def fresh_episode(trial, case_id, digest, out, gpu):
    plan = checked_plan(trial)
    if plan["smoke"] or gpu not in plan["gpus"]:
        raise ValueError("Only the frozen live pilot can run this evaluator")
    t = evaluator()
    from gpu_guard import GpuGuard
    from run_common import signed_patch_digest

    frozen = n.read(trial / "fresh.json")
    if frozen["plan_sha256"] != n.sha(trial / "plan.json"):
        raise ValueError("Pilot transfer panel does not match the frozen plan")
    entry = frozen["panels"][case_id]
    task = entry["task"]
    source = t.ASSETS / task
    if n.sha(source / "dev.pt") != entry["dev_sha256"]:
        raise ValueError("Development data changed")
    split, score = t.randomized_split, t.score_submission
    selections = {key: entry[key] for key in ("development", "test")}

    def dev_only(folder, case, is_hidden, prepare, selection=None):
        expected = selections["test" if is_hidden else "development"]
        if folder != source or case.task != task or selection != expected:
            raise ValueError("Unregistered pilot data selection")
        return split(folder, case, False, prepare, selection)

    def authenticated(episode, export, holdout, case, total):
        row = score(episode, export, holdout, case, total)
        _, delta = t.read_bundle(export, episode["hmac_key"])
        row["authenticated_edit_sha256"] = signed_patch_digest(delta)
        return row

    os.environ.update(GpuGuard(gpu).wait())
    spec = t.Case(task, task, "pilot development-only", entry["corruption"], entry["corruption_seed"])
    # Log the active patch while Backend.handle still holds its lock. This is scoped
    # to this development subprocess and leaves the official evaluator unchanged.
    log = t.Backend.log

    def log_scored_edit(backend, row):
        if edit_eval(row):
            row["active_edit_sha256"] = signed_patch_digest(backend.engine.delta())
        log(backend, row)

    t.randomized_split, t.score_submission, t.Backend.log = dev_only, authenticated, log_scored_edit
    try:
        t.run_case(spec, "moment", out, plan["seed"], n.archive_path(digest),
                   dict(selections, sha256=n.sha(trial / "fresh.json")), attest_study=True)
    finally:
        t.randomized_split, t.score_submission, t.Backend.log = split, score, log


def fresh_observe(worker, trial, plan, digest):
    result = {}
    for index, (task, fault, corruption_seed) in enumerate(plan["fresh"]):
        case_id = f"{task}-{fault}"
        out = trial / "transfer" / digest / case_id
        path = out / "metrics.json"
        if not path.is_file():
            out.parent.mkdir(parents=True, exist_ok=True)
            attempt = f"{case_id}-trial-{time.time_ns()}"
            # transfer_specialist creates its own output directory.
            if out.exists():
                out.rename(out.with_name(attempt))
            gpu = plan["gpus"][index % len(plan["gpus"])]
            with_env = dict(evaluator_env(), CUDA_VISIBLE_DEVICES=gpu, BTW_DEVICE="cuda")
            worker.command([n.PYTHON, SCRIPT, "--transfer", str(trial), case_id, digest, str(out), gpu],
                           out.with_name(attempt + ".log"), env=with_env, gpu=True)
        row = n.read(path)
        n.check_trial(row, digest)
        if (row["panel_sha256"] != n.sha(trial / "fresh.json") or row["task"] != task or row["fault"]!=fault
                or row["method"]!="moment" or row["solver_seed"]!=plan["seed"] or row["seed"]!=corruption_seed
                or row["hidden_examples"]!=64
                or row["valid_submission"]!=1 or not row["determinism_ok"]
                or row["forward_passes"]>plan["cap"] or row["edit_fraction"]>.03
                or not all(math.isfinite(row[k]) for k in ("clean_score", "corrupted_score", "repaired_score"))):
            raise ValueError("Invalid or incomplete fresh development scorer result")
        event = next((e for e in reversed(list(behavior.trace_rows(out / "killreal_trajectory.jsonl")))
                      if e.get("event") == "btw42_study"), {})
        evidence = dict(hypothesis_tested=bool(event.get("proposed") and
                                               event.get("proposal_scored", event.get("screened"))),
                        proposal_sha256=event.get("proposal_sha256"),
                        different_proposal_scored=event.get("different_proposal_scored"),
                        final_edit_sha256=row["authenticated_edit_sha256"])
        result[case_id] = dict(task=task, fault=fault, before=row["corrupted_score"],
                               clean=row["clean_score"], score=row["repaired_score"],
                               credited_edit=credited_edit(evidence, out),
                               final_edit=row["authenticated_edit_sha256"],
                               scored_edits=sorted(scored_edit_digests(out, evidence["final_edit_sha256"])))
    return result


def evaluate(trial, controller, token, plan):
    if token == "baseline":
        return dict(weighted_delta=0.0, scored=False, fresh_wins=[], gpu_hours=0.0)
    base = trial / controller
    target = base / f"{token}.result.json"
    if target.is_file():
        return n.read(target)
    proposed = n.read(base / f"{token}.proposal.json")
    if plan["smoke"]:
        result = dict(proposed, weighted_delta=.05, scored=True, fresh_wins=["stub-case"], gpu_hours=.01,
                      verified_scored_edits=[sha256(b"same-smoke-edit").hexdigest()])
    else:
        worker = PilotWorker(plan)
        control = observe(n, worker, plan["comparator"], tuple(plan["panel"].values()))
        fresh_control = fresh_observe(worker, trial, plan, plan["comparator"])
        worker.lease_seconds = 0.0
        tasks = tuple(plan["panel"].values())
        _, scores, _ = paired_observe(n, worker, proposed["archive"], tasks, control)
        paired = paired_screen(plan["panel"], control[0], scores)
        verified = set()
        for task in tasks:
            episode = f"{task}-s1-moment"
            path = n.score_path(proposed["archive"], "common-development", plan["runtime"]) / episode
            incumbent_path = n.score_path(plan["comparator"], "common-development", plan["runtime"]) / episode
            row = n.read(path / "development.json")
            evidence = behavior.episode(dict(budget=49), row, path / "killreal_trajectory.jsonl",
                                        n.study_event(path, row), control=incumbent_path)
            proposal = credited_edit(evidence, path)
            parent_final = n.read(incumbent_path / "development.json")["development_holdout"]["signed_patch_sha256"]
            if proposal and proposal not in scored_edit_digests(incumbent_path, parent_final) | {parent_final}:
                verified.add(proposal)
        fresh = fresh_observe(worker, trial, plan, proposed["archive"])
        wins = []
        for case_id, arm in fresh.items():
            ref = fresh_control[case_id]
            if (abs(arm["before"]-ref["before"]) > n.TOL or abs(arm["clean"]-ref["clean"]) > n.TOL):
                raise ValueError("Fresh paired starting and clean scores must match")
            proposal = arm["credited_edit"]
            distinct = proposal is not None and proposal != ref["final_edit"] and proposal not in ref["scored_edits"]
            if distinct:
                verified.add(proposal)
            intact = f"{arm['task']}-clean"
            if (arm["fault"]!="clean" and arm["clean"]>arm["before"]+n.TOL and distinct
                    and arm["score"]>ref["score"]+n.TOL
                    and fresh[intact]["score"]>=fresh_control[intact]["score"]-n.TOL):
                wins.append(case_id)
        native = {t:r["score"]-fresh_control[t]["score"] for t,r in fresh.items()}
        result = dict(proposed, weighted_delta=paired["delta"],
                      scored=bool(verified), verified_scored_edits=sorted(verified), fresh_wins=wins,
                      fresh_native_score_delta=native,
                      fresh_recovery_delta={t:native[t]/(r["clean"]-r["before"])
                                            if r["fault"]!="clean" and r["clean"]>r["before"]+n.TOL else None
                                            for t,r in fresh.items()},
                      gpu_hours=worker.lease_seconds / 3600)
    n.write(target, result)
    return result


def summarize(trial, plan):
    arms = {}
    for controller in ("native", "shinka"):
        base = trial / controller
        rows = [n.read(p) for p in sorted(base.glob("*.result.json"))]
        scored = [row for row in rows if row["verified_scored_edits"]]
        sources = len({row["source"] for row in scored})
        wins = {case for row in rows for case in row["fresh_wins"]}
        hours = sum(row["gpu_hours"] for row in rows)
        arms[controller] = dict(author_attempts=len(list(base.glob("attempt-*"))), evaluated=len(rows),
                                mechanisms_scored=sources, distinct_scored_sources=sources,
                                distinct_verified_scored_edits=len({edit for row in scored for edit in row["verified_scored_edits"]}),
                                scored_author_labels=len({row["mechanism"] for row in scored}),
                                paired_fresh_wins=len(wins), gpu_hours=hours,
                                gpu_hours_per_win=hours / len(wins) if wins else None, results=rows)
    return dict(plan_sha256=n.sha(trial / "plan.json"), smoke=plan["smoke"], arms=arms)


def shinka_run(trial, plan):
    if version("shinka-evolve") != SHINKA:
        raise ValueError(f"Use the isolated shinka-evolve=={SHINKA} environment")
    from shinka.core import EvolutionConfig, ShinkaEvolveRunner
    from shinka.database import DatabaseConfig
    from shinka.launch import LocalJobConfig

    initial = trial / "initial.py"
    initial.write_text(program("baseline"))
    os.environ["BTW_PILOT_TRIAL"] = str(trial)
    os.environ["SHINKA_HEADLESS_COMMAND"] = shlex.join([sys.executable, str(SCRIPT), "headless"])
    os.environ["SHINKA_HEADLESS_TIMEOUT"] = str(plan["author_seconds"] + 30)
    evo = EvolutionConfig(init_program_path=str(initial), results_dir=str(trial / "evolution"), language="python",
                          num_generations=plan["proposals"] + 1, patch_types=["full"], patch_type_probs=[1.0],
                          llm_models=[f"headless/codex@{plan['model']}?effort={plan['effort']}"],
                          llm_dynamic_selection="fixed", embedding_model=None, max_patch_attempts=1,
                          max_patch_resamples=1, max_novelty_attempts=1, meta_llm_models=None,
                          enable_wandb_logging=False, use_text_feedback=False)
    job = LocalJobConfig(eval_program_path=str(SCRIPT), extra_cmd_args={"action": "score"},
                         time="00:25:00", python_executable=sys.executable)
    ShinkaEvolveRunner(evo_config=evo, job_config=job, db_config=DatabaseConfig(num_islands=1),
                       max_evaluation_jobs=1, max_proposal_jobs=1, max_db_workers=1).run()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0]=="--freeze":
        trial = Path(argv[1])
        return freeze_fresh(trial, checked_plan(trial))
    if argv and argv[0]=="--transfer":
        root, task, digest, out, gpu = argv[1:]
        return fresh_episode(Path(root), task, digest, Path(out), gpu)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("run", "shinka", "headless"))
    parser.add_argument("--action", choices=("score",))
    parser.add_argument("--name", default="baseline")
    parser.add_argument("--proposals", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--author-seconds", type=int, choices=range(30, 1201), default=600, metavar="SECONDS")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--work-dir")
    parser.add_argument("--allow", choices=("read-only",))
    parser.add_argument("--usage", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--reasoning-effort")
    parser.add_argument("--program_path", type=Path)
    parser.add_argument("--results_dir", type=Path)
    args, extra = parser.parse_known_args(argv)
    if extra not in ([], ["codex"]):
        parser.error("Unexpected pilot arguments")
    if args.command in ("shinka", "headless") or args.action == "score":
        trial = Path(os.environ["BTW_PILOT_TRIAL"]).resolve()
        plan = checked_plan(trial)
        if args.command == "headless":
            if args.check:
                return
            if (args.model, args.reasoning_effort) != (plan["model"], plan["effort"]):
                raise ValueError("Shinka author model or effort differs from the matched plan")
            token = make_author(trial, "shinka", plan, args.prompt_file.read_text())
            print(f"<NAME>\nproposal_{token[:12]}\n</NAME>\n<DESCRIPTION>\nFrozen proposal.\n</DESCRIPTION>\n"
                  + "<CODE>\n```python\n" + program(token) + "```\n</CODE>")
            print('{"usage": {"num_total_queries": 1}}')
        elif args.action == "score":
            value = evaluate(trial, "shinka", read_program(args.program_path), plan)
            n.write(args.results_dir / "metrics.json", dict(combined_score=value["weighted_delta"],
                     public=dict(weighted_delta=value["weighted_delta"], scored=int(value["scored"]))))
            n.write(args.results_dir / "correct.json", dict(correct=True, error=""))
        else:
            shinka_run(trial, plan)
        return
    if args.command != "run" or not re.fullmatch(r"[a-zA-Z0-9_-]+", args.name):
        parser.error("Expected run --name NAME")
    if version("shinka-evolve") != SHINKA:
        raise ValueError(f"Use the isolated shinka-evolve=={SHINKA} environment")
    plan = make_plan(args.proposals, args.author_seconds, args.smoke)
    preflight(plan)
    trial = ROOT / args.name
    trial.mkdir(mode=0o700, parents=True)
    n.write(trial / "plan.json", plan)
    n.write(trial / "development-evidence.json", [
        dict(round="R247",task="ELECTRA",outcome="no proposal after one diagnostic forward",
             repair_effect="untested", delta=-.164155),
        dict(round="R229",task="EnCodec",outcome="a forced inverse was scored and lost screening",
             repair_effect="tested, rejected"),
        dict(round="R197",task="GPT-Neo",outcome="paired development test favored the unforced R81 fallback",
             repair_effect="tested, rejected"),
    ])
    if not plan["smoke"]:
        subprocess.run([n.PYTHON, SCRIPT, "--freeze", str(trial)], capture_output=True,
                       env=evaluator_env(), cwd=n.EVALUATOR, timeout=120, check=True)
    shinka = subprocess.run([sys.executable, str(SCRIPT), "shinka"], env=shinka_child_env(trial),
                            timeout=(plan["author_seconds"] + 1700) * plan["proposals"] + 90, check=False)
    for _ in range(plan["proposals"]):
        token = make_author(trial, "native", plan)
        evaluate(trial, "native", token, plan)
    report = summarize(trial, plan)
    report["shinka_exit"] = shinka.returncode
    n.write(trial / "report.json", report)
    print(trial / "report.json")
    if shinka.returncode or any(arm["evaluated"]!=plan["proposals"] for arm in report["arms"].values()):
        raise SystemExit("Pilot incomplete; do not compare controller performance")


if __name__ == "__main__":
    main()
