"""One real native proposal and matched development check, outside the live wave ledger."""

import argparse
import fcntl
import re

from author_native import author
from btw42_campaign import evaluator_key
from native_research import assignment, author_evidence, specialist_check
from specialist_context import plan as specialist_plan
import overnight as n


class NextLeaseWorker(n.Night):
    def acquire_lock(self, lock):
        self.ensure_time()
        fcntl.flock(lock,fcntl.LOCK_EX)
        self.ensure_time()


def run(folder):
    settings = n.read(n.STATE/"native-author-policy.json")
    gpus = settings["gpus"]
    if gpus != ["0","4"] or (n.STATE/"stop").exists() or not n.service_active():
        raise n.InvalidTrial("Resume the campaign on the agreed GPUs before running the native check")
    signed_runtime = n.wave_cache_runtime(gpus)
    if (signed_runtime != settings["signed_runtime"] or evaluator_key(n,signed_runtime) != settings["evaluator_key"]):
        raise n.InvalidTrial("Scoring runtime changed since migration")
    parent, source = n.incumbent()
    metadata = n.read(n.STATE/"r81-wave-policy.json")
    runtime = metadata["existing_dev_runtime"] if metadata["evaluator_key"]==settings["evaluator_key"] else settings["evaluator_key"]
    prior = dict(recent=[],routing_diagnosis=None,retained_for_composition=[])
    specialist = specialist_plan(settings["first_wave"])
    stage = assignment(2,prior,specialist)
    cases = stage["compatible_cases"]
    plan = dict(parent=parent,source=source,assignment=stage,gpus=gpus,runtime=runtime,seed=1,cap=49,
                signed_runtime=signed_runtime,metadata={t:n.sha(n.EVALUATOR/"cache/hf-tasks"/n.REVISION/t/"task.json")
                                                         for t in cases})
    path = folder/"plan.json"
    if path.is_file() and n.read(path)!=plan:
        raise n.InvalidTrial("The test's frozen parent or development plan changed")
    n.write(path,plan)
    worker = NextLeaseWorker(None,",".join(gpus),None,"codex")
    worker.runtime = runtime
    worker.status_path = folder/"status.json"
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


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    args=parser.parse_args()
    if not re.fullmatch(r"[a-z0-9-]+",args.name):
        parser.error("Use a lowercase test name")
    folder=n.STATE/"native-live-checks"/args.name
    folder.mkdir(mode=0o700,parents=True,exist_ok=True)
    with (folder/"check.lock").open("ab") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (folder/"report.json").is_file():
            run(folder)
