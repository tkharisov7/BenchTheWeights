#!/usr/bin/env python3
"""Unattended, resumable zero-order research using the isolated BenchTheWeights evaluator."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import ast
import fcntl
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import re
import shlex
import shutil
import signal
import stat
from statistics import mean
import subprocess
import sys
import tempfile
from threading import Thread
import time
from zipfile import BadZipFile, ZipFile

from home_scratch import configure_home_scratch, home_scratch
from boundary import ACCOUNT, CANDIDATES, EVALUATOR, ORIGINAL, PYTHON, RUNNER, RUNS, WORKSPACE, tool_env
import codex_workflow as codex
import native_workflow as native
import gemini_author
import btw42_wave as btw42

STATE = RUNNER / "overnight"
SESSION = "btw-overnight"
SERVICE = "btw-autoresearch.service"
NEON_LABEL = gemini_author.LABEL
RESEARCH = WORKSPACE / "jobs/zo-autoresearch"
DEV_PANEL = RUNNER / "development-panel.json"
BENCHMARK = EVALUATOR / "baselines/zo/benchmark.py"
TRANSFER = BENCHMARK.parent / "evaluation/transfer.py"
ANCHORS = ORIGINAL / "jobs/zo-adaptive/anchors.json"
RELEASE = ORIGINAL / "jobs/zo-adaptive/moment-valid-release"
MOMENT = BENCHMARK.with_name("moment-zo.pyz")
MOMENT_SHA = "47bb28e5e6175480cc89a7f1aaf809f8fd5b1421613e41d919c4c48d7455bca8"
QUICK = ("task-05", "task-06", "task-10", "task-12", "task-21", "task-35", "task-38")
ALL_TASKS = tuple(f"task-{n:02}" for n in range(1, 43))
SIGNED_COMPATIBILITY_TASKS = ("task-08", "task-20", "task-41")
REVISION = "0cab5c616c421fe482b3d334b66df1b1c8c154f2"
TOL = 1e-9


class Paused(Exception):
    pass


class InvalidTrial(ValueError):
    pass


class BatchFailure(InvalidTrial):
    def __init__(self, stage, exit_code, log, pending):
        super().__init__(f"Evaluator {stage} batch exited {exit_code}, "
                         f"{len(pending)} unverified trial(s). Inspect {log.name}")
        self.details = dict(stage=stage, exit_code=exit_code,
                            unverified=[{"task": task, "seed": seed} for task, seed in pending])
        for item in self.details["unverified"]:
            trial = log.parent / f"{item['task']}-s{item['seed']}-moment"
            solver = self._tail(trial / "solver_output.txt")
            evaluator = self._tail(trial.with_suffix(".log"))
            combined = solver + evaluator
            if (b"[Errno 28] No space left on device" in combined
                    or b"OSError: Not enough free space to write " in combined):
                item["error_class"] = "scratch-out-of-space"
            elif (exit_code == 1 and b"subprocess.CalledProcessError:" in evaluator
                  and evaluator.rstrip().endswith(b"returned non-zero exit status 1.")
                  and re.search(rb'(?m)^ +File "[^"\r\n]*/baseline[.]pyz/_btw_feature_[0-9]+[.]py", line \d+', solver)
                  and solver.rstrip().splitlines()[-1].startswith((
                      b"ValueError: all input arrays must have the same shape",
                      b"ValueError: operands could not be broadcast together with shapes ",
                      b"TypeError: return arrays must be of ArrayType"))):
                item["error_class"] = "candidate-array-error"
        self.retryable = not any(item.get("error_class") == "candidate-array-error"
                                 for item in self.details["unverified"])

    @staticmethod
    def _tail(path):
        try:
            with path.open("rb") as stream:
                stream.seek(max(0, os.fstat(stream.fileno()).st_size - 8192))
                return stream.read(8192)
        except OSError:
            return b""


def failure_details(exc):
    result = {"reason": str(exc)}
    if isinstance(exc, BatchFailure):
        result["batch_failure"] = exc.details
    return result


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def neon_outcome(log):
    result, error = {}, {}
    with log.open(errors="replace") as stream:
        for line in stream:
            if line.startswith("AGY_ERROR: "):
                try:
                    error = json.loads(line.removeprefix("AGY_ERROR: "))
                except ValueError:
                    continue
            elif line.startswith("{"):
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("event") == "result":
                    result = event["result"]
    message = str(error.get("short_error") or result.get("error") or "")
    quota = (error.get("status") == "RESOURCE_EXHAUSTED" or error.get("error_code") == 429
             or "quota reached" in message.lower())
    delay = None
    if quota:
        reset = re.search(r"resets? in\s+((?:\d+(?:\.\d+)?[hms]\s*)+)", message, re.I)
        units = {"h": 3600, "m": 60, "s": 1}
        delay = 900
        if reset:
            parts = re.findall(r"(\d+(?:\.\d+)?)([hms])", reset[1].lower())
            delay = sum(float(amount) * units[unit] for amount, unit in parts)
    reason = error.get("reason") or result.get("finished_reason") or result.get("status")
    return reason, message, delay


def checked_file(path, limit):
    parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, "rb") as stream:
            metadata = os.fstat(fd)
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1 or metadata.st_size > limit:
                raise ValueError(f"Expected a regular file smaller than {limit} B at {path.name}")
            return stream.read(limit + 1)
    finally:
        os.close(parent)


def validate_archive(path):
    banned_imports = {"torch", "tensorflow", "jax", "jaxlib", "autograd", "paddle", "keras"}
    banned_attrs = {"backward", "requires_grad", "requires_grad_", "autograd", "jacrev", "jacfwd"}
    with ZipFile(path) as archive:
        members = archive.infolist()
        names = [item.filename for item in members]
        if "__main__.py" not in names or len(names) != len(set(names)) or sum(f.file_size for f in members) > 8 * 1024**2:
            raise ValueError("Expected a small, self-contained Python zipapp")
        for name in names:
            if not re.fullmatch(r"(?:[A-Za-z_]\w*/)*[A-Za-z_]\w*\.py", name):
                raise ValueError(f"Unexpected archive entry {name!r}")
            for node in ast.walk(ast.parse(archive.read(name), filename=name)):
                if isinstance(node, ast.Import):
                    roots = {item.name.split(".")[0] for item in node.names}
                elif isinstance(node, ast.ImportFrom):
                    roots = {(node.module or "").split(".")[0]}
                else:
                    roots = set()
                if roots & banned_imports or isinstance(node, ast.Attribute) and node.attr in banned_attrs:
                    raise ValueError(f"Gradient framework or API in {name}:{node.lineno}")


def check_trial(record, digest):
    if (record.get("experiment_sha256") != digest or not 0 <= record["forward_passes"] <= 49
            or record.get("rejected_requests", 0)):
        raise InvalidTrial("Archive, query budget, or rejected request check failed")


def study_event(trial, record):
    diag = {}
    trajectory = trial / "killreal_trajectory.jsonl"
    for line in trajectory.read_text().splitlines() if trajectory.is_file() else ():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("event") == "btw42_study":
            diag = {k: row[k] for k in ("status", "operator", "saved_digest", "components", "eligible", "evaluated",
                                       "arm", "route", "selected_component", "final_outcome", "accepted") if k in row}
    return dict(diag, calls=record["forward_passes"], edited=record["edited_params"],
                attestation=record.get("study_patch_attestation"))


def development_value(path, digest):
    record = read(path)
    check_trial(record, digest)
    if record["status"] != "ok":
        raise InvalidTrial(f"Invalid development episode at {path.parent.name}")
    entries = [json.loads(line) for line in path.with_name("tool_log.jsonl").read_text().splitlines()]
    forwards = [(i, row["request"]) for i, row in enumerate(entries)
                if row["command"] == "forward" and row["ok"]]
    if len(forwards) != record["forward_passes"] or any(row["command"] == "oracle-restore" for row in entries):
        raise InvalidTrial(f"Unexpected evaluator trace at {path.parent.name}")
    if entries and entries[-1]["usage"]["edited_fraction"] > 0.03 + TOL:
        raise InvalidTrial("Edit cap exceeded")
    task = record["task_id"].split("/")[-1]
    if task == "task-34":
        score = record.get("development_holdout")
        if (not isinstance(score, dict) or score.get("protocol") != "task34-off-support-v1"
                or score.get("support") != 800 or score.get("heldout") != 200
                or any(type(score.get(k)) not in (float, int) or not 0 <= score[k] <= 1
                       for k in ("before", "after"))):
            raise InvalidTrial("Task-34 development requires the evaluator-scored off-support split")
        if not record["edited_params"] and score["after"] != score["before"]:
            raise InvalidTrial("Unedited task-34 bundle changed holdout accuracy")
        gain = score["after"] - score["before"]
    else:
        gain = paired_development_gain(entries, forwards, record["edited_params"])
    anchor = read(EVALUATOR / "cache/hf-tasks" / REVISION / task / "task.json")
    gap = anchor["test_score_original_network"] - anchor["test_score_given_network"]
    if gap <= 0:
        raise InvalidTrial(f"Invalid public gap for {task}")
    return gain / gap


def paired_development_gain(entries, forwards, edited_params):
    if not edited_params:
        return 0.0
    if not forwards:
        raise InvalidTrial("Installed edit without a confirmation")
    end, final = forwards[-1]
    call = final["request"]
    examples = set(call.get("examples", []))
    if call.get("type") != "evaluate" or call.get("model") != "both" or not examples or final.get("custom_inputs"):
        raise InvalidTrial("The installed edit needs a standard paired confirmation")
    for _, earlier in forwards[:-1]:
        request = earlier["request"]
        if request.get("type") == "evaluate" and (
                "examples" not in request or examples.intersection(request["examples"])):
            raise InvalidTrial("Earlier scoring reused locked confirmation examples")
    if any(row["ok"] and row["command"] in ("save_edit", "drop_edit") for row in entries[end + 1:]):
        raise InvalidTrial("An edit changed after the locked confirmation")
    paired = final["summary"]["paired"]
    gain, se = paired["difference_edited_minus_original"], paired["standard_error"]
    if not math.isfinite(gain) or not math.isfinite(se) or se < 0 or gain <= 2 * se:
        raise InvalidTrial("Installed edit missed the paired confirmation threshold")
    return gain


def full_values(directory, digest):
    results = {}
    solves = 0
    for task in ALL_TASKS:
        scores = []
        for seed in (1, 2):
            record = read(directory / f"{task}-s{seed}-moment/metrics.json")
            check_trial(record, digest)
            if (record["status"] != "ok" or not record["valid_submission"] or not record["determinism_ok"]
                    or record["task_id"] != f"preview/{task}" or record["seed"] != seed
                    or record["hf_revision"] != REVISION or record["edit_fraction"] > 0.03 + TOL
                    or not math.isfinite(record["recovery"])):
                raise InvalidTrial(f"Invalid release result for {task} seed {seed}")
            scores.append(record["recovery"])
            solves += record["recovery"] >= 0.75
        results[task] = mean(scores)
    return results, solves


def compare(before, after):
    if before.keys() != after.keys() or not before:
        raise InvalidTrial("Expected matched, complete comparison groups")
    size = math.ceil(len(before) / 4)
    old_tail, new_tail = [mean(sorted(values.values())[:size]) for values in (before, after)]
    delta = mean(after.values()) - mean(before.values())
    wins = sum(after[group] > before[group] + TOL for group in before)
    return {"before": mean(before.values()), "after": mean(after.values()), "delta": delta,
            "wins": wins, "groups": len(before), "tail_before": old_tail, "tail_after": new_tail,
            "passes": delta > TOL and wins >= 2 and new_tail + TOL >= old_tail}


def family_means(cases, values, families):
    groups = {}
    for task, score in zip(cases, values, strict=True):
        groups.setdefault(families[task], []).append(score)
    return {family: mean(scores) for family, scores in groups.items()}


def eval_env():
    scratch = Path(os.environ.get("BTW_EVAL_TMPDIR", ACCOUNT / ".cache/btw-eval")).expanduser().absolute()
    if not scratch.resolve().is_relative_to(ACCOUNT.resolve()):
        raise InvalidTrial("BTW_EVAL_TMPDIR must be under the evaluator account home")
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = scratch.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise InvalidTrial("BTW_EVAL_TMPDIR must be a private directory owned by the evaluator account")
    if len(os.fsencode(scratch / "btw-research-12345678/oracle.sock")) >= 108:
        raise InvalidTrial("BTW_EVAL_TMPDIR path is too long for the oracle Unix socket")
    env = tool_env(scratch)
    env.update(PYTHONPATH=str(EVALUATOR / "src"), BTW_CACHE=str(EVALUATOR / "cache"),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", BTW_THREADS="2")
    return env


def cache_development(target, digest, tasks, seeds):
    target.mkdir(parents=True, exist_ok=True)
    available = {}
    for saved in RUNS.glob("pilot-*/trials/*/development.json"):
        try:
            record = read(saved)
        except (OSError, ValueError):
            continue
        task = record["task_id"].split("/")[-1]
        if record["status"] == "ok" and record.get("method") == "moment" and record["experiment_sha256"] == digest:
            available[task, record["seed"]] = saved
    for task in tasks:
        for seed in seeds:
            folder = target / f"{task}-s{seed}-moment"
            source = available.get((task, seed))
            if source and not folder.exists():
                folder.mkdir()
                for name in ("development.json", "tool_log.jsonl"):
                    shutil.copyfile(source.with_name(name), folder / name)


def rounds():
    return sorted(STATE.glob("round-*"))


def selected_conversation():
    path = STATE / "selected-conversation.json"
    return read(path) if path.is_file() else None


def queue_hint(guidance):
    if not guidance or not guidance.strip():
        raise ValueError("Supply the research hint as one quoted argument")
    with (STATE / "queue.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        selection = selected_conversation()
        if not selection:
            raise ValueError("Select a saved research conversation before queuing a hint")
        allocated = [int(folder.name[6:]) for folder in rounds()]
        for intake in (STATE / "domain-waves").glob("wave-*/intake.json"):
            allocated.extend(int(member[6:]) for member in read(intake)["members"])
        next_id = max(allocated, default=0) + 1
        target = f"round-{max(next_id, int(selection['first_round'][6:])):05}"
        instructions = selection["instructions"]
        instructions[target] = (instructions.get(target, "") + "\nUser guidance: " + guidance.strip()).strip()
        write(STATE / "selected-conversation.json", selection)
        return target


def select_round(*, ahead=False):
    with (STATE / "queue.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        folders = rounds()
        selection = selected_conversation()
        if ahead and selection:
            return None
        pending = [f for f in folders if not (f / "decision.json").is_file()
                   and (not selection or f.name >= selection["first_round"])]
        if ahead:
            preparing = [f for f in pending if (f / "design-status.json").exists() and not (f / "quick.json").exists()
                         and (not (f / "candidate.json").exists()
                              or read(f / "design-status.json").get("workflow") == "gemini-autoresearch")]
            if preparing:
                first = preparing[0]
                return first if not any((first / f).exists() for f in ("candidate.json", "design-error.json")) else None
            if not pending or any(not (f / "candidate.json").is_file() for f in pending):
                return None
        elif pending:
            return pending[0]
        next_id = int(folders[-1].name.split("-")[-1]) + 1 if folders else 1
        folder = STATE / f"round-{next_id:05}"
        folder.mkdir()
        if ahead:
            write(folder / "round.json", {"round": folder.name, "queued": stamp(), "design_parent_sha256": incumbent()[0]})
            write(folder / "design-status.json", {"round": folder.name, "stage": "queued", "at": stamp(),
                                                  "workflow": "gemini-autoresearch"})
        return folder


def incumbent():
    for folder in reversed(rounds()):
        path = folder / "decision.json"
        if path.is_file():
            decision = read(path)
            if decision["disposition"] == "keep":
                return decision["candidate_sha256"], folder.name
    return MOMENT_SHA, "frozen Moment + margin"


def archive_path(digest):
    return MOMENT if digest == MOMENT_SHA else STATE / "archives" / (digest + ".pyz")


def score_path(digest, stage, runtime=None):
    path = STATE / "scores"
    return (path / "btw42" / runtime if runtime else path) / digest / stage


def longest_first(tasks, timing_root=RELEASE, *, even_short=False):
    def duration(task):
        rows = [read(timing_root / f"{task}-s{seed}-moment" / "metrics.json") for seed in (1, 2)]
        return sum(r.get("agent_active_sec", 0) + r.get("verifier_time_sec", 0) for r in rows)

    if even_short or len(tasks) == len(ALL_TASKS):
        return sorted(tasks, key=duration, reverse=True)
    return sorted(tasks, key=lambda task: task != "task-19")


def signed_wildcard(plan, study, candidate, history):
    if not study["retained"]:
        return False
    return not any(
        d.get("full") and (d.get("candidate_sha256") == candidate
                           or d.get("study_plan", {}).get("wave") == plan["wave"]
                           and d["study_plan"]["slot"] != len(btw42.LANES))
        for d in history
    )


def incumbent_release(digest, source):
    if digest == MOMENT_SHA:
        return RELEASE
    decision = read(STATE / source / "decision.json")
    return score_path(digest, "release", decision["full"].get("runtime"))


def wave_runtime(device):
    from boundary import sandbox
    import btw42_campaign as campaign
    import btw42_activation as activation
    import btw42_edit_evidence as edit_evidence
    from btw42_wave_policy import mean_keep, solves_per_seed

    behavior, specialist = campaign.behavior, campaign.specialist_context

    paths = [BENCHMARK, TRANSFER, TRANSFER.with_name("run.py"), TRANSFER.with_name("fresh_panel.py"),
             TRANSFER.with_name("transfer_specialist.py"), TRANSFER.with_name("fresh_panel_specialist.py"),
             BENCHMARK.with_name("gpu_guard.py"), RUNNER / "fresh_admission.py", RUNNER / "fresh_admission_specialist.py",
             RUNNER / "solver.py", RUNNER / "profile.json", ANCHORS,
             *(Path(module.__file__) for module in (campaign.screen, campaign.specialist, campaign.rotation,
                                                     activation, edit_evidence))]
    assets = EVALUATOR / "cache/hf-tasks" / REVISION
    paths.extend(assets / task / "task.json" for task in ALL_TASKS)
    sources = EVALUATOR / "src/benchtheweights"
    if not (sources / "__init__.py").is_file():
        raise FileNotFoundError(sources / "__init__.py")
    paths.extend(sorted(sources.rglob("*.py")))
    hardware = subprocess.check_output(
        ["nvidia-smi", "-i", device, "--query-gpu=uuid,driver_version", "--format=csv,noheader"],
        text=True, timeout=10).strip()
    dependencies = [p.name for p in sorted((PYTHON.parent.parent / "lib").glob("python*/site-packages/*.dist-info"))]
    if not hardware or not dependencies:
        raise ValueError("Missing GPU identity or evaluator package metadata")
    # Queue, assignment, author and report changes do not alter evaluated scores.
    scoring = [inspect.getsource(fn) for fn in (
        sandbox, tool_env, eval_env, check_trial, study_event, compare, full_values, development_value, paired_development_gain,
        BatchFailure, Night.command, Night.bench, Night.fresh, Night.wave_trial_values, Night.full_evaluation,
        btw42.paired, btw42.signed, mean_keep, solves_per_seed, campaign.wave_policy.pick_signed,
        campaign.observe, campaign.paired_observe, campaign.record_behavior, campaign.ordinary_eligible,
        campaign.select, campaign.prospective_result, campaign.native_research.measured_win,
        campaign.native_research.specialist_check, specialist.evaluator, specialist.freeze,
        specialist.episode, specialist.intact_control, behavior.contract, behavior.trace_rows,
        behavior.charged_requests, behavior.parent_comparison, behavior.confirmed_proposal,
        behavior.evidence_outcome, behavior.episode,
    )]
    return hashlib.sha256(json.dumps([REVISION, ALL_TASKS, SIGNED_COMPATIBILITY_TASKS, TOL, campaign.SEED, sys.version, hardware, dependencies, scoring,
                                      [(p.name, sha(p)) for p in paths]]).encode()).hexdigest()


def valid_gpu_ids(devices):
    return (bool(devices) and len(set(devices)) == len(devices)
            and all(re.fullmatch(r"0|[1-9][0-9]*", device) for device in devices))


def wave_gpu_class(devices):
    if not valid_gpu_ids(devices):
        raise Paused("Choose distinct physical GPU indices")
    pool = sorted(set(devices) | {"4"})
    profiles = subprocess.check_output(
        ["nvidia-smi", "-i", ",".join(pool), "--query-gpu=name,driver_version,compute_cap,memory.total",
         "--format=csv,noheader,nounits"], text=True, timeout=10).splitlines()
    fields = profiles[0].split(",") if profiles else ()
    if (len(profiles) != len(pool) or len(set(profiles)) != 1 or len(fields) != 4
            or any(field.strip() in ("", "N/A", "[N/A]") for field in fields)):
        raise Paused("BTW42 GPU pool must match the reference GPU 4 hardware and driver")
    return profiles[0]


def wave_cache_runtime(devices):
    try:
        gpu_class = wave_gpu_class(devices)
        runtime = wave_runtime("4")
        # Reuse only the recorded equivalence for this exact runtime and GPU class.
        compatibility = STATE / "wave-runtime-compatibility.json"
        try:
            record = read(compatibility)
        except FileNotFoundError:
            return runtime
        previous = record["previous_runtime"]
        if (not re.fullmatch(r"[a-f0-9]{64}", previous)
                or not re.fullmatch(r"[a-f0-9]{64}", record["runtime"])
                or not isinstance(record["gpu_class"], str)):
            raise ValueError("Invalid runtime compatibility record")
        if record["runtime"] == runtime and record["gpu_class"] == gpu_class:
            return previous
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        raise Paused(f"Cannot verify the evaluator runtime: {exc}") from exc
    return runtime


def freeze_control(path):
    data = checked_file(path, 4 * 1024**2)
    digest = hashlib.sha256(data).hexdigest()
    frozen = archive_path(digest)
    if not frozen.is_file():
        with tempfile.NamedTemporaryFile(dir=frozen.parent, suffix=".incoming", delete=False) as stream:
            stream.write(data)
            temp = Path(stream.name)
        try:
            validate_archive(temp)
            temp.replace(frozen)
        finally:
            temp.unlink(missing_ok=True)
    if sha(frozen) != digest:
        raise InvalidTrial("Frozen control archive identity mismatch")
    return digest


def preflight():
    validation = read(RUNNER / "preflight.json")
    if not (validation["fresh_valid"] and validation["full_valid"]
            and validation["transfer_sha256"] == sha(TRANSFER)):
        raise ValueError("The isolated signed evaluator needs its reproduction check")
    if sha(MOMENT) != MOMENT_SHA:
        raise ValueError("Frozen Moment + margin archive failed its identity check")
    return full_values(RELEASE, MOMENT_SHA)


def sync_native():
    scores, solves = preflight()
    native.sync(WORKSPACE, STATE, MOMENT, mean(scores.values()))
    return scores, solves


def last_author_receipt(folders):
    for folder in reversed(folders):
        if (folder / "native-author-selection.json").is_file() or (folder / "native-invocation.json").is_file():
            return dict(design_receipt(folder), round=folder.name)
    return None


def design_receipt(folder):
    selected = folder / "native-author-selection.json"
    if selected.is_file():
        pick = read(selected)
        relative = Path(pick["receipt"])
        if (pick["round"] != folder.name or len(relative.parts) != 3 or
                relative.parts[0] != "native-author" or ".." in relative.parts or relative.name != "receipt.json"):
            raise InvalidTrial("Invalid selected author receipt")
        receipt = folder / relative
        if sha(receipt) != pick["receipt_sha256"]:
            raise InvalidTrial("Selected author receipt changed")
        data = read(receipt)
        if (data["status"] != "authored" or data["round"] != folder.name or
                data["parent_sha256"] != pick["parent"] or data["archive_sha256"] != pick["archive_sha256"]):
            raise InvalidTrial("Author receipt disagrees with selected archive")
        return {"engine": data["engine"], "model": data.get("observed_model") or data["model"],
                "effort": data["effort"], "conversation_id": data["thread_id"],
                "skill_sha256": data["skill_sha256"], "expanded": data.get("expanded"),
                "archive_sha256": data["archive_sha256"]}
    path = folder / "native-invocation.json"
    if not path.is_file():
        return {}
    invocation = read(path)
    log = folder / invocation["log"]
    if invocation.get("engine") == "codex":
        proof = codex.evidence(log)
        return {"engine": "codex", "model": invocation["model"], "effort": invocation["effort"],
                "conversation_id": proof["thread_id"], "expanded": proof["skill_read"]}
    if not log.is_file():
        return {}
    proof, _ = gemini_author.evidence(log, invocation.get("model"), invocation.get("conversation_id"))
    return {"engine": "gemini", "model": proof["observed_model"], "effort": invocation.get("effort"),
            "conversation_id": proof["thread_id"],
            "expanded": proof["expanded"], "model_matches": proof["model_matches"]}


def stage_candidate(folder, parent):
    invocation = folder / "native-invocation.json"
    invoked = invocation.is_file()
    details = read(invocation) if invoked else {}
    selected = (folder / "native-author-selection.json").is_file()
    if selected:
        receipt = design_receipt(folder)
        invoked = receipt["expanded"] is True
        details = receipt
    elif details.get("engine") == "codex":
        if (details.get("skill_sha256") != sha(codex.SKILL) or not design_receipt(folder)["expanded"]
                or not codex.evidence(folder / details["log"])["completed"]):
            raise InvalidTrial("No completed Codex turn with the installed autoresearch skill")
    elif invoked:
        receipt = design_receipt(folder)
        if not receipt.get("model_matches") or not receipt["expanded"]:
            raise InvalidTrial("Antigravity did not attest the requested model, conversation and autoresearch skill")
    package = checked_file(CANDIDATES / f"{folder.name}.pyz", 4 * 1024**2)
    note = checked_file(RESEARCH / f"{folder.name}.md", 32 * 1024).decode()
    if not re.search(r"https://[^\s>)]+", note):
        raise InvalidTrial("The proposal needs a primary research source URL")
    digest = hashlib.sha256(package).hexdigest()
    if selected and digest != receipt["archive_sha256"]:
        raise InvalidTrial("Staged archive differs from the selected author receipt")
    if digest == MOMENT_SHA or any(read(path).get("candidate_sha256") == digest
                                    for path in STATE.glob("round-*/candidate.json")):
        raise InvalidTrial("An identical solver archive is already registered")
    frozen = archive_path(digest)
    if not frozen.exists():
        with tempfile.NamedTemporaryFile(dir=frozen.parent, suffix=".incoming", delete=False) as stream:
            stream.write(package)
            scratch = Path(stream.name)
        try:
            validate_archive(scratch)
            scratch.replace(frozen)
        except (BadZipFile, SyntaxError) as exc:
            raise InvalidTrial(f"Invalid solver archive: {exc}") from exc
        finally:
            scratch.unlink(missing_ok=True)
    return {"digest": digest, "parent": parent, "note": note, "native_skill_expanded": invoked,
            "workflow_revision": details.get("skill_sha256", native.REVISION)}


def checkpoint_candidate(folder, parent):
    with (folder / "checkpoint.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        frozen_meta = folder / "candidate.json"
        if frozen_meta.exists():
            return read(frozen_meta)
        pending = folder / "checkpoint-pending.json"
        if not pending.is_file():
            write(pending, stage_candidate(folder, parent))
        staged = read(pending)
        digest, note = staged["digest"], staged["note"]
        package = archive_path(digest).read_bytes()
        if hashlib.sha256(package).hexdigest() != digest:
            raise InvalidTrial("Frozen solver failed its identity check")
        commit = native.checkpoint(WORKSPACE, STATE, MOMENT, folder, staged["parent"], package, note)
        (folder / "proposal.md").write_text(note)
        meta = {"candidate_sha256": digest, "workspace_archive": f"candidates/{folder.name}.pyz",
                "git_commit": commit, "workflow_revision": staged.get("workflow_revision", native.REVISION),
                "native_skill_expanded": staged["native_skill_expanded"]}
        write(frozen_meta, meta)
        pending.unlink(missing_ok=True)
        return meta


def workflow_receipt(action, target):
    if action not in ("verify", "guard", "checkpoint"):
        raise ValueError("Choose verify, guard or checkpoint")
    if target in ("baseline", "incumbent"):
        if action == "checkpoint":
            raise ValueError("An active design round is required for a checkpoint")
        scores, solves = sync_native()
        digest, source = (MOMENT_SHA, "frozen Moment + margin") if target == "baseline" else incumbent()
        if digest != MOMENT_SHA:
            scores, solves = full_values(incumbent_release(digest, source), digest)
        if action == "guard":
            return {"guard": "pass", "source": source, "solver_sha256": digest, "verified_trials": 84}
        return {"status": "measured", "metric_percent": 100 * mean(scores.values()), "solves": solves,
                "tasks": len(scores), "seeds": [1, 2], "solver_sha256": digest}
    if not re.fullmatch(r"round-\d{5,}", target):
        raise ValueError("Use baseline, incumbent, or a round ID")
    folder = STATE / target
    if not (folder / "round.json").is_file():
        raise ValueError("Unknown research round")
    if action == "checkpoint":
        selection = selected_conversation()
        if selection and target < selection["first_round"]:
            raise ValueError("This round belongs to the parked research queue")
        if (folder / "candidate.json").is_file():
            meta = read(folder / "candidate.json")
            if not meta.get("git_commit"):
                raise ValueError("This candidate was frozen before the native workflow")
            return meta
        statuses = [read(p) for p in (folder / "design-status.json", STATE / "status.json") if p.is_file()]
        if (folder / "decision.json").is_file() or not any(
                s.get("round") == target and s.get("stage") == "designing"
                and s.get("workflow") in ("gemini-autoresearch", "codex-autoresearch") for s in statuses):
            raise ValueError("Only the active native design can be checkpointed")
        record = read(folder / "round.json")
        return checkpoint_candidate(folder, record.get("design_parent_sha256") or record["parent_sha256"])
    decision = folder / "decision.json"
    if not decision.is_file():
        return {"status": "pending", "round": target,
                "checkpointed": (folder / "candidate.json").is_file()}
    row = read(decision)
    status, guard = native.verdict(row)
    if action == "guard":
        return {"guard": guard, "decision": status, "stage": row["gate"], "round": target}
    if "full" in row:
        return {"status": "measured", "metric_percent": 100 * row["full"]["after"], "round": target}
    return {"status": "error" if status == "crash" else "screened_out", "stage": row["gate"], "round": target}


class Night:
    def __init__(self, hours, gpus, max_rounds, engine="gemini"):
        self.end = time.monotonic() + hours * 3600 if hours is not None else None
        self.until = ((datetime.now().astimezone() + timedelta(hours=hours)).isoformat(timespec="seconds")
                      if hours is not None else None)
        self.gpus = gpus.split(",")
        self.engine = engine
        self.max_rounds = max_rounds
        self.round = None
        self.status_path = STATE / "status.json"
        self.runtime = None
        self.families = {k: v["family"] for k, v in read(DEV_PANEL)["cases"].items()}

    def status(self, stage, **detail):
        write(self.status_path, dict(at=stamp(), stage=stage, deadline=self.until,
                                        continuous=self.end is None and self.max_rounds is None,
                                        workflow=f"{self.engine}-autoresearch", round=self.round.name if self.round else None, **detail))

    def ensure_time(self):
        if (STATE / "stop").exists():
            raise Paused("Stop requested")
        if self.end is not None and time.monotonic() >= self.end:
            raise Paused("Requested time limit elapsed")

    def acquire_lock(self, lock):
        while True:
            self.ensure_time()
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                time.sleep(3)

    def command(self, args, log, *, cwd=EVALUATOR, env=None, timeout=None, gpu=False, check=True, stdin=subprocess.DEVNULL):
        self.ensure_time()
        with (RUNS / "pilot.lock").open("ab") as lock:
            if gpu:
                self.acquire_lock(lock)
            self.ensure_time()
            with log.open("xb") as output:
                with subprocess.Popen(
                    list(map(str, args)), cwd=cwd, env=env or eval_env(),
                    start_new_session=True, stdin=stdin,
                    stdout=output, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),) if gpu else (),
                ) as process:
                    start = time.monotonic()
                    completed = False
                    try:
                        while process.poll() is None:
                            self.ensure_time()
                            if timeout and time.monotonic() - start > timeout:
                                raise TimeoutError(f"Timed out: {log.name}")
                            time.sleep(2)
                        completed = True
                    finally:
                        if not completed and process.poll() is None:
                            os.killpg(process.pid, signal.SIGTERM)
                            try:
                                process.wait(timeout=8)
                            except subprocess.TimeoutExpired:
                                os.killpg(process.pid, signal.SIGKILL)
                                process.wait()
                    if check and process.returncode:
                        raise InvalidTrial(f"Exit {process.returncode} in {log.name}")
                    return process.returncode

    def bench(self, digest, tasks, seeds, dev, *, common=False):
        evaluator_baselines = str(BENCHMARK.parent)
        if evaluator_baselines not in sys.path:
            sys.path.insert(0, evaluator_baselines)
        if common:
            from benchmark_common import completed_trial
        else:
            from benchmark import completed_trial

        if common and (not dev or self.runtime is None):
            raise InvalidTrial("Common development requires an isolated development runtime")
        name = "common-development" if common else "development" if dev else "release"
        target = score_path(digest, name, self.runtime)
        if not self.runtime and not dev and digest == MOMENT_SHA:
            return RELEASE
        target.mkdir(parents=True, exist_ok=True)
        if dev and not self.runtime:
            cache_development(target, digest, tasks, seeds)
        required = "development.json" if dev else "metrics.json"

        checks = {"common": True} if common else {}

        def unverified():
            pending = []
            for task in tasks:
                for seed in seeds:
                    path = target / f"{task}-s{seed}-moment" / required
                    try:
                        valid = completed_trial(path, digest, "moment", task, seed, dev, **checks)
                    except (FileNotFoundError, ValueError, TypeError, KeyError):
                        valid = False
                    if not valid:
                        pending.append((task, seed))
            return pending

        if not unverified():
            return target
        flags = ["--development-only"] if dev else ["--anchors", ANCHORS]
        if common:
            flags.append("--common-development")
        ordered = longest_first(tasks, even_short=common)
        launcher = BENCHMARK.with_name("benchmark_common.py") if common else BENCHMARK
        args = [PYTHON, launcher, "--retry-incomplete", "--method", "moment",
                "--solver-archive", archive_path(digest), "--out", target,
                "--gpus", ",".join(self.gpus), "--tasks", *ordered, "--seeds", *seeds, *flags]
        for _ in range(2 if self.runtime else 1):
            log = target / f"batch-{time.time_ns()}.log"
            exit_code = self.command(args, log, gpu=True, check=False)
            pending = unverified()
            if exit_code == 0 and not pending:
                return target
            failure = BatchFailure(name, exit_code, log, pending)
            if not failure.retryable:
                break
        raise failure

    def development(self, digest, tasks, seeds):
        target = self.bench(digest, tasks, seeds, True)
        values = [mean(development_value(target / f"{task}-s{seed}-moment/development.json", digest)
                       for seed in seeds) for task in tasks]
        return family_means(tasks, values, self.families)

    def planner(self, parent, round_id):
        sync_native()
        candidate = CANDIDATES / f"{round_id}.pyz"
        proposal = RESEARCH / f"{round_id}.md"
        filename = f"candidates/{round_id}.pyz"
        parent_copy = f"candidates/parent-{parent[:12]}.pyz"
        if parent == MOMENT_SHA:
            parent_copy = "baselines/zo/moment-zo.pyz"
        elif not (WORKSPACE / parent_copy).exists() or sha(WORKSPACE / parent_copy) != parent:
            scratch = WORKSPACE / parent_copy
            with tempfile.NamedTemporaryFile(dir=CANDIDATES, prefix="parent-", delete=False) as stream:
                stream.write(archive_path(parent).read_bytes())
                temp = Path(stream.name)
            temp.replace(scratch)
        records = []
        for folder in reversed(rounds()):
            decision = folder / "decision.json"
            if not (folder / "quick.json").is_file():
                continue
            result = read(decision) if decision.is_file() else {
                "round": folder.name, "disposition": "under evaluation", "quick": read(folder / "quick.json")}
            record = {k: result[k] for k in ("round", "disposition", "quick", "development") if k in result}
            note_path = folder / "proposal.md"
            if note_path.is_file():
                record["idea"] = note_path.read_text().splitlines()[0][:240]
            records.append(record)
            if len(records) == 6:
                break
        selection = selected_conversation()
        guidance = selection["instructions"].get(round_id, "") if selection else ""
        if self.engine == "codex":
            prompt = f"""[$autoresearch](.agents/skills/autoresearch/SKILL.md)
Design only {round_id} for generalized zero-order weight recovery. Read the project skill before starting, using btw_research workspace_shell to run `cat {codex.SKILL.relative_to(WORKSPACE)}`. Read `.agents/codex/HANDOVER.md` for the campaign context.
Use that same scoped tool for all solver work, and autoresearch_benchmark to Verify and Guard the incumbent. Parent: {parent_copy}, SHA-256 {parent}. Do not change it. Verify metric: signed 42-task mean recovery with two seeds. Recent development-only evidence: {json.dumps(records)}
Put the zipapp at {filename} and the proposal at jobs/zo-autoresearch/{round_id}.md. Include the primary source URL, call budget, matched control, local test and falsifiable prediction. The zipapp must accept --method moment, --seed and --max-passes, and write killreal_trajectory.jsonl. Keep one locked confirmation on reserved development examples with improvement above twice its paired SE.
When the two artifacts and the small local test are ready, return. The supervisor freezes the artifacts, runs the pilot and applies all gates. Do not start an evaluator or change the incumbent. {guidance}"""
            plan = self.round / "study-plan.json"
            if plan.is_file() and (context := read(plan)).get("protocol") == "seven-domain-v1":
                prompt += f"""
Your frozen cohort has a rotating seven-domain screen. Its tasks will be drawn only after all candidate archives are frozen.
Mechanism assignment: {json.dumps(context)}. This is a hypothesis assignment, not knowledge of the evaluation tasks.
The supervisor supplies the common Moment control and a reserved development split. You do not need to package a separate control.
Use observable architecture and episode evidence to route. On an unsupported signature, defer to Moment. Record a final event=btw42_study with route, status, arm, accepted, final_outcome, selected_component and the canonical saved_digest where available.
For a route that saved a patch, give selected_component as route:patch_digest. Record tested counterexamples and one useful transfer hypothesis. This is development research, not proof of leaderboard eligibility."""
            elif plan.is_file():
                context = read(plan)
                latest = []
                for p in reversed(rounds()):
                    decision = p / "decision.json"
                    if decision.is_file() and (prior := read(decision)).get("study"):
                        st = prior["study"]
                        latest.append({"round": p.name, "lane": prior["study_plan"]["lane"],
                                       "retained": st["retained"], "informative": st["informative"],
                                       "target_gains": st.get("target_gains"), "outcome": prior["disposition"]})
                        if len(latest) == 8:
                            break
                prompt += f"""
BTW42 wave mode supersedes the legacy quick-pilot instruction. Read the wave guide at jobs/zo-autoresearch/BTW42_FRAMEWORK.md.
Assigned study: {json.dumps(context)}. Recent study outcomes: {json.dumps(latest)}.
Freeze a matched control at candidates/{round_id}-control.pyz. For a three-arm staging study also put the single-edit comparator at candidates/{round_id}-single.pyz. Give each arm the full budget and identical episode splits. Task IDs in the assignment describe evaluator support, not solver inputs or routing keys.
Emit one final diagnostic record with event=btw42_study and status one of ineligible, no_proposal, same_edit, budget_blocked, screened, staged, rejected, restored, saved. Provide stable component IDs and a canonical saved digest when available. An executed null counts; no eligible executions do not. Document actual firing, counterexamples and matched ablation in the short proposal. Do not claim leaderboard eligibility."""
            return self.codex_design(prompt, parent, candidate, proposal)
        prompt = f"""/autoresearch Goal: Improve generalized zero-order weight recovery for BenchTheWeights. This is iteration {round_id}.
Scope: Round-specific solver sources under baselines/zo, a small local check, {filename}, and jobs/zo-autoresearch/{round_id}.md. Parent {parent_copy} has SHA-256 {parent}.
Metric: Higher signed mean recovery in percent across all 42 tasks and two solver seeds.
Verify: python .agents/bench_score.py verify {round_id} using mcp_btw_research_workspace_shell.
Guard: python .agents/bench_score.py guard {round_id} using the same scoped shell.
Read autoresearch-results.tsv and autoresearch-lessons.md, and inspect git --git-dir=.agents/autoresearch.git log --all --oneline -20 through the scoped shell. Read the parent and relevant prior proposals. Run Verify and Guard with incumbent as the target at setup. Recent development evidence: {json.dumps(records)}
Use the scoped workspace shell to read one fresh primary source on reference-free weight recovery, zeroth-order optimization, adaptive rules or parameter-free generalization. Record its URL, one falsifiable change, inputs and call allocation in the short note before building. Aim for both artifacts in ten minutes. Apply one rule across tasks. The Python zipapp accepts --method moment, --seed and --max-passes, and writes killreal_trajectory.jsonl. Use only zero-order optimization, charging structural diagnostics, up to 49 forwards and the smaller of 3% or the task edit limit. Exclude backpropagation, autograd, training, task-ID tuning, clean or held-out data and runtime LLMs. Confirm the final edit once on reserved examples with paired native gain above twice its standard error.
Commit using mcp_btw_research_autoresearch_benchmark(action="checkpoint", round_id="{round_id}"). This commits the exact source, archive and proposal on the iteration's isolated Git branch. Run Verify after committing. PENDING (exit 75) means the GPU job is queued. End this turn then. The persistent supervisor resumes the native loop, applies the measured keep or Git revert, and writes the TSV and lessons. A screened-out round (exit 3) has no full-suite metric. The protected Guard and scorer own promotion."""
        if guidance:
            prompt += "\n" + guidance
        settings = read(WORKSPACE / "neon-settings.json")
        settings["permissions"]["allow"] = ["mcp(btw_research/workspace_shell)", "mcp(btw_research/autoresearch_benchmark)"]
        settings["permissions"]["deny"].extend(["mcp(btw_research/start_pilot)", "mcp(btw_research/pilot_status)"])
        config = self.round / "neon.json"
        write(config, settings)
        progress = self.round / "design-progress.json"
        attempts = read(progress)["incomplete_turns"] if progress.exists() else 0
        while not (self.round / "candidate.json").is_file() and not (candidate.is_file() and proposal.is_file()):
            if attempts >= 2:
                raise InvalidTrial("Neon left the design incomplete after a focused continuation")
            limit = 8 if attempts or candidate.is_file() else 20
            continuing = bool(attempts or candidate.is_file() or proposal.is_file())
            turn = prompt
            if continuing:
                turn += (f"\nResume this same iteration. Inspect {filename} and its existing note first. "
                         "Complete the missing artifact using the already selected source and run a small local check.")
            self.wait_for_quota()
            self.status("designing", candidate=filename, continuation=continuing)
            log = self.round / f"neon-{time.time_ns()}.jsonl"
            requested_model = gemini_author.model()
            invocation = {"skill": "/autoresearch", "upstream": native.REVISION, "at": stamp(),
                          "log": log.name, "model": requested_model, "effort": gemini_author.EFFORT}
            args = [ACCOUNT / ".local/bin/agy", "--sandbox", "--mode=accept-edits",
                    "--model", requested_model, "--effort", gemini_author.EFFORT, "--settings", config, "--print-timeout", f"{limit}m"]
            if selection:
                invocation["conversation_id"] = selection["conversation_id"]
                args.extend(["--conversation", selection["conversation_id"]])
            write(self.round / "native-invocation.json", invocation)
            args.extend(["--output-format", "stream-json", "--print", turn])
            try:
                code = self.command(args, log, cwd=WORKSPACE, env=dict(os.environ), timeout=60 * (limit + 1), check=False)
            except TimeoutError:
                code = None
            if selection:
                event = native.init_event(log)
                if event and event.get("conversation_id") != selection["conversation_id"]:
                    raise Paused("Antigravity opened a different conversation. The selected round is paused.")
            reason, message, delay = neon_outcome(log)
            if delay is not None:
                retry = datetime.now().astimezone() + timedelta(seconds=delay + 3)
                write(STATE / "quota.json", {"retry_at": retry.isoformat(), "round": round_id})
            elif not (candidate.is_file() and proposal.is_file()):
                if code not in (0, None) and reason != "print_timeout":
                    raise InvalidTrial(message or f"Neon exit {code} in {log.name}")
                attempts += 1
                write(progress, {"incomplete_turns": attempts})
        return checkpoint_candidate(self.round, parent)["candidate_sha256"]

    def codex_design(self, prompt, parent, candidate, proposal):
        path = self.round / "native-invocation.json"
        old = self.round / "gemini-invocation.json"
        if path.is_file() and not old.exists() and read(path).get("engine", "gemini") == "gemini":
            write(old, read(path))
        progress = self.round / "codex-design-progress.json"
        attempts = read(progress)["incomplete_turns"] if progress.is_file() else 0
        while attempts < 2:
            self.wait_for_quota()
            self.status("designing", candidate=candidate.name, continuation=bool(attempts))
            log = self.round / f"codex-{time.time_ns()}.jsonl"
            write(path, {"engine": "codex", "skill": "$autoresearch", "skill_sha256": sha(codex.SKILL),
                         "at": stamp(), "log": log.name, "model": codex.MODEL, "effort": codex.EFFORT})
            with tempfile.TemporaryFile(mode="w+", dir=home_scratch()) as task:
                task.write(prompt + ("\nResume the existing round artifacts where present." if attempts else ""))
                task.seek(0)
                try:
                    code = self.command(codex.command(), log, cwd=codex.DIRECTORY, env=dict(os.environ),
                                        timeout=20 * 60, check=False, stdin=task)
                except TimeoutError:
                    code = None
            proof = codex.evidence(log)
            if code == 0 and proof["thread_id"] and proof["skill_read"] and proof["completed"] and candidate.is_file() and proposal.is_file():
                return checkpoint_candidate(self.round, parent)["candidate_sha256"]
            if proof["quota"] and not proof["completed"]:
                retry = datetime.now().astimezone() + timedelta(minutes=15)
                write(STATE / "codex-quota.json", {"retry_at": retry.isoformat(), "round": self.round.name})
                continue
            attempts += 1
            write(progress, {"incomplete_turns": attempts})
            if code not in (0, None) and not proof["thread_id"]:
                raise InvalidTrial(f"Codex did not start a design thread; inspect {log.name}")
        raise InvalidTrial("Codex did not complete the skill and both design artifacts after two turns")

    def design(self, parent):
        with (self.round / "design.lock").open("ab") as lock:
            self.acquire_lock(lock)
            frozen = self.round / "candidate.json"
            if frozen.is_file():
                return read(frozen)["candidate_sha256"]
            if (self.round / "checkpoint-pending.json").exists():
                return checkpoint_candidate(self.round, parent)["candidate_sha256"]
            failed = self.round / "design-error.json"
            if failed.is_file():
                raise InvalidTrial(read(failed)["reason"])
            try:
                return self.planner(parent, self.round.name)
            except (OSError, ValueError, KeyError) as exc:
                write(failed, {"reason": str(exc), "at": stamp()})
                raise

    def prepare_while_scoring(self):
        try:
            while True:
                self.ensure_time()
                folder = select_round(ahead=True)
                if folder is not None:
                    self.round = folder
                    self.status_path = folder / "design-status.json"
                    try:
                        digest = self.design(read(folder / "round.json")["design_parent_sha256"])
                        self.status("ready-for-evaluation", candidate=digest[:12])
                    except (OSError, ValueError, KeyError) as exc:
                        self.status("design-error", reason=str(exc))
                time.sleep(5)
        except Paused as exc:
            if self.round is not None and not (self.round / "candidate.json").is_file():
                self.status("paused", reason=str(exc))

    def wait_for_quota(self):
        saved = STATE / ("codex-quota.json" if self.engine == "codex" else "quota.json")
        if saved.is_file():
            retry = datetime.fromisoformat(read(saved)["retry_at"])
            if retry.timestamp() > time.time():
                label = "codex" if self.engine == "codex" else "neon"
                self.status(f"waiting-for-{label}-quota", retry_at=retry.isoformat(timespec="seconds"))
            while (remaining := retry.timestamp() - time.time()) > 0:
                self.ensure_time()
                time.sleep(min(5, remaining))

    def fresh(self, parent, candidate, *, focus_task=None):
        if focus_task:
            from fresh_admission_specialist import admit_controls, require, same_anchors, validate_manifest
            transfer = TRANSFER.with_name("transfer_specialist.py")
            builder = TRANSFER.with_name("fresh_panel_specialist.py")
            extra = ["--attest-study"]
            admission = {"min_families": 1}
        else:
            from fresh_admission import admit_controls, require, same_anchors, validate_manifest
            transfer = TRANSFER
            builder = TRANSFER.with_name("fresh_panel.py")
            extra, admission = [], {}

        evaluator_baselines = str(EVALUATOR / "baselines/zo")
        if evaluator_baselines not in sys.path:
            sys.path.insert(0, evaluator_baselines)
        from gpu_guard import GpuGuard

        manifest = self.round / "fresh-panel.json"
        if not manifest.is_file():
            try:
                plan_file = self.round / "study-plan.json"
                plan = read(plan_file) if plan_file.is_file() else {}
                focus = ["--gpt-neo-first"] if plan.get("followup") in ("round-00076", "round-00177") else []
                if focus_task:
                    focus = ["--focus-task", focus_task]
                self.command([PYTHON, builder, manifest, STATE, *focus],
                             self.round / f"manifest-{time.time_ns()}.log")
            except InvalidTrial as exc:
                raise InvalidTrial(f"Fresh panel admission: {exc}") from exc
        config = read(manifest)
        cases = validate_manifest(config, (read(p) for p in STATE.glob("round-*/fresh-panel.json") if p != manifest),
                                  **admission)
        if focus_task and ({v["task"] for v in cases.values()} != {focus_task}
                           or len(cases) != 2 or sum(v["fault"] == "clean" for v in cases.values()) != 1):
            raise InvalidTrial("Expected one frozen target corruption and its intact defer control")
        panel_hash = sha(manifest)
        controls = {"parent": parent}
        if parent != MOMENT_SHA and not focus_task:
            controls["original"] = MOMENT_SHA
        runtime = getattr(self, "runtime", None)
        if focus_task:
            runtime = hashlib.sha256((runtime + sha(builder) + sha(transfer)
                                       + sha(RUNNER / "fresh_admission_specialist.py")).encode()).hexdigest()
        output = self.round / ("transfer" if not runtime else f"transfer-{runtime[:16]}")

        def evaluate(roles):
            todo = Queue()
            for name, digest in roles.items():
                for case in cases:
                    todo.put((name, digest, case))
            with (RUNS / "pilot.lock").open("ab") as lock:
                self.acquire_lock(lock)

                def worker(device):
                    guard = GpuGuard(device)
                    while True:
                        try:
                            role, digest, case = todo.get_nowait()
                        except Empty:
                            return
                        target = output / role / case
                        try:
                            saved = read(target / "metrics.json")
                        except (OSError, ValueError):
                            saved = {}
                        if saved.get("panel_sha256") == panel_hash and saved.get("experiment_sha256") == digest:
                            continue
                        target.parent.mkdir(parents=True, exist_ok=True)
                        while True:
                            env = eval_env()
                            env.update(
                                guard.wait(check=self.ensure_time, notify=lambda gpu, free, needed:
                                           self.status("waiting-for-gpu", gpu=gpu, free_mib=free, required_mib=needed)),
                                BTW_DEVICE="cuda")
                            if target.exists():
                                target.rename(target.with_name(f"{case}-incomplete-{time.time_ns()}"))
                            self.status("fresh-transfer" if role == "candidate" else "fresh-panel-admission",
                                        candidate=candidate[:12])
                            log = target.with_suffix(f".{time.time_ns()}.log")
                            code = self.command([PYTHON, transfer, case, "--manifest", manifest, "--method", "moment",
                                                 "--seed", config["solver_seed"], "--solver-archive", archive_path(digest),
                                                 "--out", target, *extra], log, env=env, check=False)
                            if not code:
                                break
                            if not guard.retry_oom(log):
                                raise InvalidTrial(f"Exit {code} in {log.name}")

                with ThreadPoolExecutor(len(self.gpus)) as pool:
                    for _ in pool.map(worker, self.gpus):
                        pass
            require(sha(manifest) == panel_hash, "frozen manifest changed during evaluation")
            trial_sets = {}
            for role, digest in roles.items():
                trial_sets[role] = {}
                for case, spec in cases.items():
                    row = read(output / role / case / "metrics.json")
                    check_trial(row, digest)
                    if (row["panel_sha256"] != panel_hash or row["case"] != case or not row["valid_submission"]
                            or not row["determinism_ok"] or not 0 <= row["edit_fraction"] <= 0.03 + TOL
                            or row["solver_seed"] != config["solver_seed"] or row["seed"] != spec["fault_seed"]
                            or any(row[key] != spec[key] for key in ("task", "family", "fault"))
                            or row["hidden_examples"] != len(config["examples"][spec["task"]]["test"]["ids"])):
                        raise InvalidTrial(f"Invalid transfer score for {role} {case}")
                    trial_sets[role][case] = row
            return trial_sets

        self.status("fresh-panel-admission", candidate=candidate[:12])
        try:
            refs = evaluate(controls)
        except InvalidTrial as exc:
            raise InvalidTrial(f"Fresh panel admission: {exc}") from exc
        eligible = admit_controls(cases, refs["parent"], TOL, **admission)
        for reference in refs.values():
            require(all(same_anchors(refs["parent"][case], reference[case], TOL) for case in cases),
                    "trusted control anchors diverged")
            require(admit_controls(cases, reference, TOL, **admission) == eligible, "trusted control damage masks differ")
        write(self.round / "fresh-admission.json",
              {"panel_sha256": panel_hash, "eligible_cases": len(eligible),
               "eligible_families": len({cases[case]["family"] for case in eligible})})
        b = evaluate({"candidate": candidate})["candidate"]
        comparisons = {}
        for role, a in refs.items():
            paired = []
            clean_ok = True
            for case_id, spec in cases.items():
                if not same_anchors(a[case_id], b[case_id], TOL):
                    raise InvalidTrial(f"The paired transfer anchors diverged for {case_id}")
                if spec["fault"] == "clean":
                    clean_ok &= not b[case_id]["regressed"]
                elif case_id in eligible:
                    recovery = b[case_id]["recovery"]
                    if type(recovery) not in (float, int) or not math.isfinite(recovery):
                        raise InvalidTrial(f"Missing challenger recovery for {case_id}")
                    paired.append((spec["family"], a[case_id]["recovery"], recovery))
            groups = {row[0] for row in paired}
            outcomes = [{family: mean(row[column] for row in paired if row[0] == family) for family in groups}
                        for column in (1, 2)]
            comparison = compare(*outcomes)
            comparisons[role] = dict(comparison, intact_ok=clean_ok,
                                     passes=(comparison["delta"] > TOL if focus_task else comparison["passes"]) and clean_ok)
            if focus_task:
                from btw42_specialist import summarize
                clean = {c for c in cases if cases[c]["fault"] == "clean"}
                diagnostics = {c: [study_event(output / "candidate" / c, b[c])] for c in cases}
                comparisons[role]["specialist"] = {
                    "damaged_recovery": summarize({c: [a[c]["recovery"]] for c in eligible},
                                                  {c: [b[c]["recovery"]] for c in eligible}, diagnostics),
                    "intact_native_score": summarize({c: [a[c]["repaired_score"]] for c in clean},
                                                     {c: [b[c]["repaired_score"]] for c in clean},
                                                     diagnostics, defer=clean),
                }
        return comparisons

    def wave_trial_values(self, digest, tasks, dev=True):
        target = self.bench(digest, tasks, (1, 2), dev)
        values, calls, events = {}, {}, {}
        if not dev:
            full_values(target, digest)
        for task in tasks:
            values[task], calls[task], events[task] = [], [], []
            for seed in (1, 2):
                trial = target / f"{task}-s{seed}-moment"
                p = trial / ("development.json" if dev else "metrics.json")
                r = read(p)
                values[task].append(development_value(p, digest) if dev else r["recovery"])
                calls[task].append(r["forward_passes"])
                if dev:
                    trajectory = trial / "killreal_trajectory.jsonl"
                    diag = {}
                    for line in trajectory.read_text().splitlines() if trajectory.is_file() else ():
                        try:
                            row = json.loads(line)
                        except ValueError:
                            continue
                        if isinstance(row, dict) and row.get("event") == "btw42_study":
                            diag = {k: v for k, v in row.items()
                                    if k in ("status", "operator", "saved_digest", "components", "eligible", "evaluated")}
                    events[task].append(dict(diag, calls=r["forward_passes"], edited=r["edited_params"],
                                             attestation=r.get("study_patch_attestation")))
        return values, calls, events

    def wave_experiment(self, folder):
        cfg = read(STATE / "btw42.json")
        existing = [read(p) for f in rounds() if int(f.name[6:]) >= btw42.START
                    and (p := f / "decision.json").is_file()]
        plan_path = folder / "study-plan.json"
        runtime = wave_cache_runtime(self.gpus)
        plan = read(plan_path) if plan_path.is_file() else btw42.assignment(
            existing, int(folder.name[6:]) == btw42.START, runtime)
        if plan["runtime"] != runtime:
            raise Paused("Wave evaluator/runtime changed after preregistration")
        self.runtime = runtime
        if not plan_path.is_file():
            write(plan_path, plan)
        base_path = folder / "round.json"
        old = read(base_path) if base_path.is_file() else {}
        parent = old.get("parent_sha256", incumbent()[0])
        lineage = old.get("design_parent_sha256", cfg["r76"] if plan["wave"] == 1 else parent)
        result = dict(old, round=folder.name, started=old.get("started", stamp()),
                      parent_sha256=parent, design_parent_sha256=lineage, study_plan=plan)
        write(base_path, result)
        if plan["bootstrap"]:
            arms = dict(cfg["bootstrap"])
            candidate = checkpoint_candidate(folder, lineage)["candidate_sha256"]
            if candidate != arms["weight-staged"]:
                raise InvalidTrial("Wrong frozen default for R76 factorial")
            comparator = "weight-greedy"
        else:
            candidate = self.design(lineage)
            arm_path = folder / "study-arms.json"
            if arm_path.is_file():
                arms = read(arm_path)
            else:
                arms = {"candidate": candidate,
                        "control": freeze_control(CANDIDATES / f"{folder.name}-control.pyz")}
                if plan["wave"] == 1 and plan["slot"] == 2:
                    arms["single"] = freeze_control(CANDIDATES / f"{folder.name}-single.pyz")
            comparator = "control"
        result["candidate_sha256"] = candidate
        lead = "weight-staged" if plan["bootstrap"] else "candidate"
        if arms[lead] != candidate or any(sha(archive_path(d)) != d for d in arms.values()):
            raise InvalidTrial("Study archive identity mismatch")
        if len(set(arms.values())) != len(arms):
            raise InvalidTrial("Study arms have duplicate archive bytes")
        write(folder / "study-arms.json", arms)
        self.status("wave-development", wave=plan["wave"], slot=plan["slot"], lane=plan["lane"])
        measured = {label: self.wave_trial_values(digest, plan["tasks"]) for label, digest in arms.items()}
        a, b = measured[comparator][0], measured[lead][0]
        outcome = btw42.paired(a, b)
        events = measured[lead][2]
        executed = {"same_edit", "screened", "staged", "rejected", "restored", "saved"}
        fired = [(task, i) for task, pair in events.items() for i, item in enumerate(pair)
                 if item["calls"] > 0 and (item.get("status") in executed or item.get("evaluated") is True)]
        retained = any(all(b[t][i] > a[t][i] for i in (0, 1)) or
                       any(a[t][i] < .75 <= b[t][i] for i in (0, 1)) for t in a) and bool(fired)
        study = dict(informative=bool(fired), retained=retained, firings=len(fired),
                     target_gains={t: [b[t][i]-a[t][i] for i in (0, 1)] for t in a},
                     same_corruption_across_solver_seeds=True, comparator_sha256=arms[comparator])
        saved_states = {t: [(ev.get("attestation") or {}).get("signed") for ev in pair]
                        for t, pair in events.items()}
        if all(all(ids) for ids in saved_states.values()):
            edit_set = hashlib.sha256(json.dumps(saved_states, sort_keys=True).encode()).hexdigest()
            study["saved_edit_set"] = edit_set
            if sum(d.get("study", {}).get("saved_edit_set") == edit_set for d in existing) >= 2:
                study.update(informative=False, retained=False, duplicate_edits=True)
        write(folder / "study-results.json", dict(plan=plan, arms=arms, measurements=measured, study=study))
        write(folder / "development.json", outcome)
        result.update(development=outcome, study=study)
        if not study["informative"]:
            reason = ("Same installed patches already measured twice" if study.get("duplicate_edits") else
                      "No eligible operator execution")
            return dict(result, disposition="discard", gate="development", reason=reason + "; slot left open")
        if plan["lane"] == "transfer":
            self.status("wave-fresh-transfer", wave=plan["wave"], slot=plan["slot"])
            fresh_path = folder / "fresh.json"
            if not fresh_path.is_file():
                write(fresh_path, self.fresh(parent, candidate))
            result["fresh"] = read(fresh_path)
        if plan["slot"] != len(btw42.LANES):
            if candidate != parent and signed_wildcard(plan, study, candidate, existing):
                return self.full_evaluation(folder, result)
            return dict(result, disposition="discard", gate="fresh" if "fresh" in result else "development")
        self.status("wave-all42-development", wave=plan["wave"], slot=plan["slot"])
        dev_before, _, _ = self.wave_trial_values(parent, ALL_TASKS)
        dev_after, _, diagnostics = self.wave_trial_values(candidate, ALL_TASKS)
        dev = btw42.paired(dev_before, dev_after)
        reached = {t for t, recs in diagnostics.items()
                   if any(r.get("status") in executed or r.get("evaluated") is True for r in recs)}
        envelope = {}
        for prior in existing:
            if prior.get("study_plan", {}).get("wave") != plan["wave"]:
                continue
            artifact = STATE / prior["round"] / "study-results.json"
            if artifact.is_file() and read(artifact)["plan"]["runtime"] == runtime:
                values = read(artifact)["measurements"]
                for task in set().union(*(v[0] for v in values.values())):
                    envelope[task] = max([envelope.get(task, float("-inf"))] +
                                         [mean(v[0][task]) for v in values.values() if task in v[0]])
        write(folder / "all42-development.json", dict(dev, proxy=True, eligible_tasks=len(reached),
              task34_protocol="off-support accuracy on 200 reserved classes; 800 available to the solver",
              regressions={t: d for t, d in dev["task_deltas"].items() if t not in reached and d < 0},
              gains_where_reached={t: dev["task_deltas"][t] for t in reached},
              measured_specialist_headroom={t: s - mean(dev_after[t]) for t, s in envelope.items()}))
        return self.full_evaluation(folder, result)

    def full_evaluation(self, folder, result):
        parent, candidate = result["parent_sha256"], result["candidate_sha256"]
        if parent != incumbent()[0]:
            raise Paused("The incumbent changed after preregistration")
        if any(sha(archive_path(digest)) != digest for digest in (parent, candidate)):
            raise Paused("A signed-suite archive differs from its frozen digest")
        plan = result.get("study_plan")
        detail = {"wave": plan["wave"], "slot": plan["slot"]} if plan else {}
        milestone = dict(parent=parent, candidate=candidate, runtime=self.runtime, tasks=list(ALL_TASKS), seeds=[1, 2])
        if plan:
            milestone["wave"] = plan["wave"]
        path = folder / "signed-plan.json"
        if path.is_file():
            if read(path) != milestone:
                raise Paused("The frozen signed-suite comparison changed")
        else:
            write(path, milestone)
        # Exercise the signed solver interface on public development inputs first.
        self.status("signed-development-compatibility", candidate=candidate[:12], **detail)
        try:
            self.bench(candidate, SIGNED_COMPATIBILITY_TASKS, (1,), True)
        except BatchFailure as exc:
            if exc.retryable:
                raise
            failure = failure_details(exc)
            failure["reason"] = f"Signed development compatibility failed. {failure['reason']}"
            return dict(result, disposition="error", gate="development", **failure)
        self.status("full-42-task-score", candidate=candidate[:12], **detail)
        before, old_calls, _ = self.wave_trial_values(parent, ALL_TASKS, False)
        after, new_calls, _ = self.wave_trial_values(candidate, ALL_TASKS, False)
        full = dict(btw42.signed(before, after, {"parent": old_calls, "candidate": new_calls}), runtime=self.runtime)
        from btw42_wave_policy import mean_keep, solves_per_seed
        full.update(solves_before_by_seed=solves_per_seed(before), solves_after_by_seed=solves_per_seed(after))
        full["passes"] = mean_keep(full)
        reviews = STATE / "leaderboard-eligibility.json"
        eligible = read(reviews) if reviews.is_file() else {}
        existing = [read(decision) for f in rounds() if (decision := f / "decision.json").is_file()]
        solve_first = [(d["full"]["solves_after"],d["full"]["after"],d["candidate_sha256"])
                       for d in existing if d.get("full")]
        solve_first.extend(((full["solves_before"],full["before"],parent),
                            (full["solves_after"],full["after"],candidate)))
        full["best_solve_first_archive"] = max(solve_first)[2]
        signed_history = [(d["full"]["solves_after"], d["full"]["after"], d["candidate_sha256"])
                          for d in existing if d.get("full") and eligible.get(d["candidate_sha256"]) is True]
        if eligible.get(candidate) is True:
            signed_history.append((full["solves_after"], full["after"], candidate))
        full["leaderboard_eligible"] = eligible.get(candidate) is True
        full["best_ranked_archive"] = max(signed_history)[2] if signed_history else None
        return dict(result, full=full, disposition="keep" if full["passes"] else "discard", gate="full")

    def signed_replay(self, folder):
        self.runtime = wave_cache_runtime(self.gpus)
        request = read(folder / "signed-only.json")
        candidate = read(folder / "candidate.json")["candidate_sha256"]
        if candidate != request["candidate_sha256"]:
            raise Paused("The queued signed-suite archive changed")
        result = read(folder / "round.json")
        result.setdefault("parent_sha256", incumbent()[0])
        result.setdefault("started", stamp())
        result.update(candidate_sha256=candidate, replay_of=request["replay_of"])
        write(folder / "round.json", result)
        return self.full_evaluation(folder, result)

    def experiment(self, folder):
        self.round = folder
        plan_file = folder / "study-plan.json"
        on_domain_screen = plan_file.is_file() and read(plan_file).get("protocol") == "seven-domain-v1"
        if on_domain_screen or (int(folder.name[6:]) >= btw42.START and (STATE / "btw42.json").is_file()):
            if (folder / "signed-only.json").is_file():
                return self.signed_replay(folder)
            config = STATE / "domain-screen.json"
            if on_domain_screen and not config.is_file():
                raise Paused("The frozen seven-domain wave requires its campaign configuration")
            domain = read(config) if config.is_file() else {}
            if on_domain_screen or (domain and folder.name >= domain["first_round"]):
                if not (STATE / domain["after"] / "decision.json").is_file():
                    raise Paused("Seven-domain intake waits for the existing signed queue")
                from btw42_campaign import experiment
                return experiment(sys.modules[__name__], self, folder, domain)
            return self.wave_experiment(folder)
        self.runtime = None
        record_path = folder / "round.json"
        result = read(record_path) if record_path.is_file() else {"round": folder.name}
        if "parent_sha256" not in result:
            result.update(parent_sha256=incumbent()[0], started=stamp())
            write(record_path, result)
        parent = result["parent_sha256"]
        frozen = folder / "candidate.json"
        candidate = read(frozen)["candidate_sha256"] if frozen.is_file() else self.design(
            result.get("design_parent_sha256", parent))
        if any(sha(archive_path(digest)) != digest for digest in (parent, candidate)):
            raise InvalidTrial("A frozen archive differs from the registered digest")
        result["candidate_sha256"] = candidate
        tests = (("quick", QUICK, (1,)), ("development", tuple(self.families), (1, 2)))
        for phase, tasks, seeds in tests:
            self.status(phase, candidate=candidate[:12])
            score_path = folder / f"{phase}.json"
            if score_path.is_file():
                result[phase] = read(score_path)
            else:
                before = self.development(parent, tasks, seeds)
                after = self.development(candidate, tasks, seeds)
                result[phase] = compare(before, after)
                result[phase]["family_changes_pp"] = {
                    family: round(100 * (after[family] - before[family]), 4)
                    for family in before if abs(after[family] - before[family]) > TOL
                }
                write(score_path, result[phase])
            if not result[phase]["passes"]:
                return dict(result, disposition="discard", gate=phase)
        self.status("fresh-transfer", candidate=candidate[:12])
        fresh_path = folder / "fresh.json"
        if not fresh_path.is_file():
            write(fresh_path, self.fresh(parent, candidate))
        result["fresh"] = read(fresh_path)
        if not all(value["passes"] for value in result["fresh"].values()):
            return dict(result, disposition="discard", gate="fresh")
        self.status("full-42-task-score", candidate=candidate[:12])
        before, old_solves = full_values(self.bench(parent, ALL_TASKS, (1, 2), False), parent)
        after, new_solves = full_values(self.bench(candidate, ALL_TASKS, (1, 2), False), candidate)
        full = compare(before, after)
        full["solves_before"], full["solves_after"] = old_solves, new_solves
        result["full"] = full
        keep = full["passes"] and new_solves >= old_solves
        return dict(result, disposition="keep" if keep else "discard", gate="full")

    def go(self):
        results, solves = sync_native()
        (STATE / "archives").mkdir(exist_ok=True)
        self.status("started", original_mean=mean(results.values()), original_solves=solves)
        failures = 0
        completed = 0
        while self.max_rounds is None or completed < self.max_rounds:
            self.ensure_time()
            folder = select_round()
            try:
                result = self.experiment(folder)
            except (OSError, ValueError, KeyError, TimeoutError) as exc:
                retry_file = folder/"signed-retry.json"
                transient = (exc.retryable if isinstance(exc, BatchFailure)
                             else isinstance(exc, (OSError, TimeoutError)) or str(exc).startswith("Exit "))
                if transient and (folder/"signed-plan.json").is_file():
                    attempts=read(retry_file)["attempts"] if retry_file.is_file() else 0
                    if attempts<2:
                        write(retry_file,dict(attempts=attempts+1, reason=str(exc), at=stamp()))
                        self.status("retrying-signed-checkpoint", reason=str(exc), attempt=attempts+1)
                        for _ in range(6):
                            self.ensure_time()
                            time.sleep(5)
                        continue
                result = read(folder / "round.json") if (folder / "round.json").is_file() else {"round": folder.name}
                result.update(disposition="error", gate="runner", **failure_details(exc))
                for stage in ("quick", "development", "fresh"):
                    saved = folder / f"{stage}.json"
                    if saved.is_file():
                        result[stage] = read(saved)
                candidate = folder / "candidate.json"
                if candidate.is_file():
                    result.update(read(candidate))
            result["finished"] = stamp()
            write(folder / "decision.json", result)
            log = STATE / "results.jsonl"
            with log.open("a") as stream:
                stream.write(json.dumps(result, allow_nan=False) + "\n")
            native.sync(WORKSPACE, STATE, MOMENT, mean(results.values()))
            print(json.dumps(result), flush=True)
            completed += 1
            if result["disposition"] == "error":
                failures += 1
                self.status("retrying-next-round", reason=result["reason"])
                for _ in range(min(6 * failures, 60)):
                    self.ensure_time()
                    time.sleep(5)
            else:
                failures = 0
        self.status("finished", incumbent=incumbent()[1])


def active():
    return subprocess.run(["tmux", "has-session", "-t", f"={SESSION}"], capture_output=True).returncode == 0


def service_active():
    return subprocess.run(["systemctl", "--user", "is-active", "--quiet", SERVICE]).returncode == 0


def reporting_engine(state, running, configured=None):
    workflow = (state or {}).get("workflow")
    if running and workflow in ("codex-autoresearch", "gemini-autoresearch"):
        return workflow.removesuffix("-autoresearch")
    if configured:
        return configured
    config = STATE / "service.json"
    return read(config).get("engine", "gemini") if config.is_file() else "gemini"


def cli():
    configure_home_scratch()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "status", "stop", "check", "run", "hint", "monitor", "plot"),
                        nargs="?", default="start")
    parser.add_argument("guidance", nargs="?", help="Quoted research direction for the next unallocated round")
    parser.add_argument("--hours", type=float, help="Optional time limit in hours")
    parser.add_argument("--gpus")
    parser.add_argument("--engine", choices=("gemini", "codex"))
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--service", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    service_config = STATE / "service.json"
    saved = read(service_config) if service_config.is_file() else {}
    if args.gpus is None:
        args.gpus = saved.get("gpus", "0" if (STATE / "btw42.json").is_file() else "0,2,3,4")
    args.engine = args.engine or saved.get("engine", "gemini")
    if ((args.hours is not None and (not math.isfinite(args.hours) or args.hours <= 0))
            or not isinstance(args.gpus, str) or not valid_gpu_ids(args.gpus.split(","))
            or (args.rounds is not None and args.rounds < 1)):
        parser.error("Use positive hours, distinct numeric GPUs, and a positive round count")
    STATE.mkdir(mode=0o700, exist_ok=True)
    if args.action == "hint":
        try:
            target = queue_hint(args.guidance)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"Queued your hint for {target} in the selected conversation.")
        return
    if args.guidance is not None:
        parser.error("Only the hint action takes a research direction")
    if args.action in ("monitor", "plot"):
        subprocess.run(["/usr/bin/python3", RUNNER / "progress.py", args.action], check=True)
        return
    if args.action == "status":
        digest, source = incumbent()
        status = STATE / "status.json"
        folders = rounds()
        selection = selected_conversation()
        parked = [folder.name for folder in folders if selection and folder.name < selection["first_round"]
                  and not (folder / "decision.json").is_file()]
        decisions = [read(folder / "decision.json") for folder in folders if (folder / "decision.json").is_file()]
        if digest == MOMENT_SHA:
            baseline, solves = full_values(RELEASE, MOMENT_SHA)
            score = mean(baseline.values())
        else:
            best = read(STATE / source / "decision.json")["full"]
            score, solves = best["after"], best["solves_after"]
        service, limited = service_active(), active()
        preparing = [folder for folder in folders if (folder / "design-status.json").is_file()
                     and not (folder / "candidate.json").is_file() and not (folder / "decision.json").is_file()]
        activation = last_author_receipt(folders)
        state = read(status) if status.exists() else None
        engine = reporting_engine(state, service or limited, args.engine)
        if engine == "codex":
            configured_model = codex.MODEL
        elif saved.get("model_label") == gemini_author.LABEL and saved.get("model"):
            configured_model = saved["model"]
        else:
            try:
                configured_model = gemini_author.model()
            except (OSError, ValueError, subprocess.SubprocessError):
                configured_model = None
        print(json.dumps({"workflow": f"{engine}-autoresearch",
                          "skill_revision": sha(codex.SKILL) if engine == "codex" else native.REVISION,
                          "configured_model": configured_model,
                          "configured_effort": codex.EFFORT if engine == "codex" else gemini_author.EFFORT,
                          "gpus": args.gpus,
                          "last_native_invocation": activation,
                          "selected_conversation": selection["conversation_id"] if selection else None,
                          "parked_rounds": parked,
                          "service_active": service, "tmux_active": limited, "continuous": service,
                          "handover_pending": service and limited, "incumbent": source, "sha256": digest,
                          "mean_recovery": score, "solves_of_84": solves,
                          "rounds_completed": len(decisions),
                          "candidates_scored": sum((folder / "quick.json").is_file() for folder in folders),
                          "runner_errors": sum(row["disposition"] == "error" for row in decisions),
                          "promoted": sum(row["disposition"] == "keep" for row in decisions),
                          "last_decision": decisions[-1] if decisions else None,
                          "concurrent_design": read(preparing[-1] / "design-status.json") if preparing and not selection else None,
                          "progress": state}, indent=2))
        return
    if args.action == "stop":
        (STATE / "stop").touch()
        print("Stop requested. The worker preserves the current round for a later launch.")
        return
    if args.action in ("start", "run") and (STATE / "btw42.json").is_file():
        try:
            wave_gpu_class(args.gpus.split(","))
        except (Paused, OSError, subprocess.SubprocessError) as exc:
            parser.error(f"Cannot admit the requested GPU pool: {exc}")
    if args.engine == "gemini":
        gemini_author.skill()
        gemini_author.model()
    if args.engine == "codex" and not codex.SKILL.is_file():
        raise InvalidTrial("The Codex autoresearch skill is missing")
    if args.action == "check":
        scores, solves = preflight()
        revision = sha(codex.SKILL) if args.engine == "codex" else native.REVISION
        model = codex.MODEL if args.engine == "codex" else gemini_author.model()
        print(f"Verified {model}, native skill {revision[:8]}, {len(scores)} tasks and two seeds, "
              f"mean recovery {mean(scores.values()):.2%}, {solves} solves.")
        return
    if args.action == "start":
        continuous = args.hours is None and args.rounds is None
        stopping = (STATE / "stop").exists()
        if (service_active() and not (continuous and stopping)) or (not continuous and active()):
            print("The research worker is active. Use btw-autoresearch status.")
            return
        preflight()
        (STATE / "stop").unlink(missing_ok=True)
        if continuous:
            service_settings = {"gpus": args.gpus, "engine": args.engine}
            if args.engine == "gemini":
                service_settings.update(model=gemini_author.model(), model_label=gemini_author.LABEL)
            write(service_config, service_settings)
            subprocess.run(["systemctl", "--user", "restart" if stopping else "start", SERVICE], check=True)
            print("Started continuous research. Use btw-autoresearch status or btw-autoresearch stop.")
            return
        command = [sys.executable, str(Path(__file__).resolve()), "run", "--gpus", args.gpus, "--engine", args.engine]
        if args.hours is not None:
            command.extend(("--hours", str(args.hours)))
        if args.rounds:
            command.extend(("--rounds", str(args.rounds)))
        launch = shlex.join(command) + " >> " + shlex.quote(str(STATE / "overnight.log")) + " 2>&1"
        subprocess.run(["tmux", "new-session", "-d", "-s", SESSION, "-c", str(RUNNER), launch], check=True)
        print(f"Started limited run in {SESSION}. Use btw-autoresearch status.")
        return
    if args.service and args.engine == "gemini" and not (STATE / "btw42.json").is_file() and not selected_conversation():
        sync_native()
        designer = Night(None, args.gpus, None)
        Thread(target=designer.prepare_while_scoring, name="neon-design", daemon=True).start()
    with (STATE / "worker.lock").open("ab") as lock:
        # A newly started service takes over as soon as an existing limited batch releases its lock.
        fcntl.flock(lock, fcntl.LOCK_EX if args.service else fcntl.LOCK_EX | fcntl.LOCK_NB)
        night = Night(args.hours, args.gpus, args.rounds, args.engine)
        try:
            night.go()
        except (Paused, KeyboardInterrupt) as exc:
            night.status("paused", reason=str(exc))
        except Exception as exc:
            night.status("error", reason=str(exc))
            raise


if __name__ == "__main__":
    cli()
