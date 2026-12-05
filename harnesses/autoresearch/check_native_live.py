"""Run an isolated, opt-in matched development check on the campaign GPU lease."""

import argparse
import fcntl
from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from author_native import author, package
from btw42_activation import run as matched_development
from btw42_shared_build import R81_SHA
from btw42_campaign import evaluator_key
from native_research import assignment, author_evidence, specialist_check
from specialist_context import plan as specialist_plan
import overnight as n


class NextLeaseWorker(n.Night):
    def acquire_lock(self, lock):
        self.ensure_time()
        fcntl.flock(lock,fcntl.LOCK_EX)
        self.ensure_time()


def require_pause():
    if not (n.STATE / "stop").is_file() or n.service_active():
        raise n.InvalidTrial("The bounded control requires an inactive campaign with its pause marker set")


class PausedControlWorker(NextLeaseWorker):
    def ensure_time(self):
        require_pause()


def deployment(while_paused=False):
    settings = n.read(n.STATE/"native-author-policy.json")
    gpus = settings["gpus"]
    if gpus != ["0","4"]:
        raise n.InvalidTrial("The matched check requires GPUs 0 and 4")
    if while_paused:
        require_pause()
    elif (n.STATE/"stop").exists() or not n.service_active():
        raise n.InvalidTrial("Resume the campaign on the agreed GPUs before running the native check")
    signed_runtime = n.wave_cache_runtime(gpus)
    if (signed_runtime != settings["signed_runtime"] or evaluator_key(n,signed_runtime) != settings["evaluator_key"]):
        raise n.InvalidTrial("Scoring runtime changed since migration")
    metadata = n.read(n.STATE/"r81-wave-policy.json")
    runtime = metadata["existing_dev_runtime"] if metadata["evaluator_key"]==settings["evaluator_key"] else settings["evaluator_key"]
    return settings, signed_runtime, runtime


def freeze_plan(folder, plan):
    path = folder / "plan.json"
    if path.is_file():
        if n.read(path) != plan:
            raise n.InvalidTrial("The test's frozen parent or development plan changed")
    else:
        n.write(path, plan)


def live_worker(folder, gpus, runtime, while_paused=False):
    worker_type = PausedControlWorker if while_paused else NextLeaseWorker
    worker = worker_type(None, ",".join(gpus), None, "codex")
    worker.runtime = runtime
    worker.status_path = folder / "status.json"
    return worker


def run(folder):
    settings, signed_runtime, runtime = deployment()
    gpus = settings["gpus"]
    parent, source = n.incumbent()
    prior = dict(recent=[],routing_diagnosis=None,retained_for_composition=[])
    specialist = specialist_plan(settings["first_wave"])
    stage = assignment(2,prior,specialist)
    cases = stage["compatible_cases"]
    plan = dict(parent=parent,source=source,assignment=stage,gpus=gpus,runtime=runtime,seed=1,cap=49,
                signed_runtime=signed_runtime,metadata={t:n.sha(n.EVALUATOR/"cache/hf-tasks"/n.REVISION/t/"task.json")
                                                         for t in cases})
    freeze_plan(folder, plan)
    worker = live_worker(folder, gpus, runtime)
    worker.wait_for_quota()
    result_path = folder/"authored.json"
    if result_path.is_file():
        artifact = n.read(result_path)
        digest = artifact["archive"]
        if n.sha(n.archive_path(digest)) != digest:
            raise n.InvalidTrial("Previously authored archive changed")
    else:
        worker.status("native-live-authoring", parent=parent[:12])
        print("Starting one fresh native GPT-6.2 Sol proposal on the specialist brief",flush=True)
        result = author(worker.command,folder,n.archive_path(parent),parent,"round-99714",stage,
                        author_evidence(prior,specialist),timeout=600)
        details = n.read(result.receipt)
        n.validate_archive(result.archive)
        digest = n.freeze_control(result.archive)
        if digest != details["archive_sha256"]:
            raise n.InvalidTrial("Native receipt does not bind the candidate archive")
        artifact = dict(archive=digest,proposal=details["proposal"],thread_id=details["thread_id"],
                        receipt=str(result.receipt.relative_to(folder)))
        n.write(result_path,artifact)
    print("Candidate frozen. Waiting for a turn on the shared GPU lease",flush=True)
    worker.status("native-live-development", candidate=digest[:12], task=cases[0])
    test = specialist_check(n,worker,folder,digest,parent,specialist)
    transfer = folder/"composition-evidence.json"
    result = dict(native_author_verified=True,artifact=artifact,case=cases[0],policy_delta_pp=100*test["delta"],
                  specialist_status=test["status"],proposal_scored=test["candidate"].get("proposal_scored"),
                  confirmed=test["candidate"].get("confirmed"),calls=test["candidate"]["calls"],
                  trace_reason=test["candidate"].get("eligibility_reason"),
                  followup=n.read(transfer) if transfer.is_file() else None)
    n.write(folder/"report.json",result)
    worker.status("native-live-complete", delta_pp=result["policy_delta_pp"],specialist=result["specialist_status"])
    print(folder/"report.json",flush=True)


def run_linear_head(folder, while_paused=False):
    settings, signed_runtime, runtime = deployment(while_paused)
    parent = n.archive_path(R81_SHA)
    if n.sha(parent) != R81_SHA:
        raise n.InvalidTrial("The pinned R81 parent bytes changed")
    code = (Path(__file__).with_name("controls") / "linear_head_swap.py").read_bytes()
    task = "task-05"
    metadata = n.EVALUATOR / "cache/hf-tasks" / n.REVISION / task / "task.json"
    worker = live_worker(folder, settings["gpus"], runtime, while_paused)
    with TemporaryDirectory(dir=folder) as temp:
        scratch = Path(temp)
        child = scratch / "solver.pyz"
        package(parent, child, R81_SHA, "round-00991", code.decode())
        digest = n.sha(child)
        plan = dict(mode="linear-head-control", parent=R81_SHA, candidate=digest,
                    source_sha256=sha256(code).hexdigest(), task=task, seed=1, cap=49,
                    revision=n.REVISION, metadata_sha256=n.sha(metadata), protocol="btw42-common-dev-v1",
                    gpus=settings["gpus"], runtime=runtime, evaluator=settings["evaluator_key"],
                    signed_runtime=signed_runtime)
        freeze_plan(folder, plan)
        if n.freeze_control(child) != digest:
            raise n.InvalidTrial("The registered control differs from the packaged solver")
        # Rebuild the small summary on each invocation. Night.bench validates and
        # resumes the digest-keyed evaluator trials, including a lone completed arm.
        test = matched_development(n, worker, scratch, digest, R81_SHA, task)
    candidate = test["candidate"]
    result = dict(mode=plan["mode"], task=task, seed=1, parent=R81_SHA, candidate=digest,
                  incumbent_recovery=test["incumbent"]["recovery"], candidate_recovery=candidate["recovery"],
                  policy_delta_pp=100 * test["delta"], status=test["status"], trace_reason=candidate["eligibility_reason"],
                  incumbent_calls=test["incumbent"]["calls"], candidate_calls=candidate["calls"],
                  proposed=candidate["proposed"], proposal_scored=candidate["proposal_scored"],
                  confirmed=candidate["confirmed"], proposal_sha256=candidate["proposal_sha256"],
                  verified_scored_edit_sha256=candidate["verified_scored_edit_sha256"],
                  final_edit_sha256=candidate["final_edit_sha256"], reserved=candidate["identity"]["reserved"])
    out = folder / "report.json"
    if out.is_file() and n.read(out) != result:
        raise n.InvalidTrial("The saved report disagrees with the matched development records")
    n.write(out, result)
    worker.status("linear-head-control-complete", delta_pp=result["policy_delta_pp"], task=task)
    print(out, flush=True)


def dispatch(folder, linear_head_control, while_paused=False):
    if while_paused and not linear_head_control:
        raise n.InvalidTrial("Pause-mode checking requires --linear-head-control")
    path, report = folder / "plan.json", folder / "report.json"
    mode = "linear-head-control" if linear_head_control else "native-author"
    if path.is_file() and n.read(path).get("mode", "native-author") != mode:
        raise n.InvalidTrial("This check name belongs to another mode")
    if report.is_file() and not path.is_file():
        raise n.InvalidTrial("Missing frozen plan for an existing report")
    if linear_head_control:
        run_linear_head(folder, while_paused)
    elif not report.is_file():
        run(folder)
    else:
        print(report, flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--linear-head-control", action="store_true",
                        help="Evaluate frozen R81 and its published CPU-control feature on task-05 development")
    parser.add_argument("--while-paused", action="store_true",
                        help="Run only the bounded linear-head control while continuous research is paused")
    args=parser.parse_args()
    if not re.fullmatch(r"[a-z0-9-]+",args.name):
        parser.error("Use a lowercase test name")
    folder=n.STATE/"native-live-checks"/args.name
    folder.mkdir(mode=0o700,parents=True,exist_ok=True)
    with (folder/"check.lock").open("ab") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dispatch(folder, args.linear_head_control, args.while_paused)
