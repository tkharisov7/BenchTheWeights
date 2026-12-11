"""Exercise the frozen-cohort contract with no evaluator data or GPU calls."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from home_scratch import configure_home_scratch
from unittest.mock import patch
from zipfile import ZipFile

import btw42_campaign as campaign
import overnight as n


def archive(path, marker):
    with ZipFile(path, "w") as z:
        z.writestr("__main__.py", f"print({marker!r})\n")
    return n.sha(path)


with TemporaryDirectory(dir=configure_home_scratch()) as tmp:
    root = Path(tmp)
    state = root / "state"
    state.mkdir()
    archives = state / "archives"
    archives.mkdir()
    moment = root / "moment.pyz"
    baseline = archive(moment, "moment")
    sources = [f"round-{k:05d}" for k in (182, 183, 184)]
    candidates = {}
    for i, source in enumerate(sources):
        f = state / source
        f.mkdir()
        temp = root / "archive.pyz"
        digest = archive(temp, source)
        temp.rename(archives / f"{digest}.pyz")
        n.write(f / "candidate.json", {"candidate_sha256": digest})
        n.write(f / "decision.json", {"round": source, "candidate_sha256": digest, "disposition": "error"})
        (f / "proposal.md").write_text(f"# {source}\n")
        candidates[f"round-{189+i:05d}"] = digest
    first = state / "round-00189"
    first.mkdir()
    evaluator = root / "evaluator"
    evaluator.mkdir()
    for name in ("benchmark_common.py", "run_common.py"):
        (evaluator / name).write_text("# simulated evaluator fingerprint\n")
    for task in n.ALL_TASKS:
        path = evaluator / "cache/hf-tasks" / n.REVISION / task
        path.mkdir(parents=True)
        n.write(path / "task.json", dict(test_score_original_network=1.0, test_score_given_network=0.0,
                                         limits=dict(max_forward_passes=49)))
    directory = state / "domain-waves/wave-00002"
    signed_runtime = "f" * 64
    evaluations = []
    freezing = []
    validated = []
    real_draw = campaign.screen.draw_panel
    validate_archive = n.validate_archive

    def validate(path):
        validate_archive(path)
        validated.append(n.sha(path))

    def nonce(size):
        assert size == 32 and not evaluations
        assert freezing == list(candidates)
        assert validated == list(candidates.values())
        for name, digest in candidates.items():
            assert n.read(state / name / "candidate.json")["candidate_sha256"] == digest
        return "e" * 64

    def draw(wave, frozen, value):
        assert n.read(directory / "frozen.json")["archives"] == frozen == candidates
        return real_draw(wave, frozen, value)

    class Worker:
        gpus = ["0", "4"]
        wave_trial_values = n.Night.wave_trial_values
        full_evaluation = n.Night.full_evaluation

        def ensure_time(self):
            pass

        def status(self, stage, **kwargs):
            pass

        def design(self, parent):
            assert not evaluations and parent == baseline
            freezing.append(self.round.name)
            return n.read(self.round / "candidate.json")["candidate_sha256"]

        def bench(self, digest, tasks, seeds, dev, common=False):
            frozen = n.read(directory / "frozen.json")
            panel = n.read(directory / "screen-plan.json")["panel"]
            assert frozen["archives"] == candidates and self.gpus == ["0", "4"]
            item = (digest, tuple(tasks), tuple(seeds), dev, common)
            evaluations.append(item)
            if dev and common:
                assert tuple(seeds) == (1,)
                assert self.runtime == frozen["dev_runtime"]
                if len(tasks) == 7:
                    assert list(tasks) == list(panel.values())
                    assert not (directory / "shortlist.json").exists()
                else:
                    assert list(tasks) == list(n.ALL_TASKS)
                    assert n.read(directory / "shortlist.json")["finalist"] == "round-00190"
                    assert digest in (baseline, candidates["round-00190"])
            elif dev:
                assert tuple(seeds) == (1,) and self.runtime == signed_runtime
                assert tuple(tasks) == n.SIGNED_COMPATIBILITY_TASKS
                assert n.read(self.round / "signed-plan.json")["seeds"] == [1, 2]
            else:
                assert tuple(seeds) == (1, 2) and not common and self.runtime == signed_runtime
                assert list(tasks) == list(n.ALL_TASKS)
                assert n.read(self.round / "signed-plan.json")["seeds"] == [1, 2]
            result = root / self.runtime / digest
            for task in tasks:
                for seed in seeds:
                    episode = result / f"{task}-s{seed}-moment"
                    episode.mkdir(parents=True, exist_ok=True)
                    row = dict(experiment_sha256=digest, forward_passes=40, rejected_requests=0, status="ok",
                               task_id=f"preview/{task}", seed=seed, method="moment", edited_params=1)
                    if dev:
                        deltas = {
                            (candidates["round-00189"], panel["image classification"]): .85,
                            (candidates["round-00190"], panel["language"]): .80,
                            (candidates["round-00191"], panel["science"]): .25,
                        }
                        gain = deltas.get((digest, task), 0)
                        row["development_holdout"] = dict(
                            before=.10, after=.10+gain, split_sha256=sha256(task.encode()).hexdigest(),
                            signed_patch_sha256=sha256(digest.encode()).hexdigest(),
                            protocol="btw42-common-dev-v1",support=160,heldout=64)
                        row["test_event"] = {"status": "screened"}
                        n.write(episode / "development.json", row)
                    else:
                        row.update(task_id=f"preview/{task}", seed=seed, hf_revision=n.REVISION,
                                   valid_submission=True, determinism_ok=True, edit_fraction=.01,
                                   recovery=.01 if digest == baseline else .02)
                        n.write(episode / "metrics.json", row)
            return result

        def fresh(self, parent, candidate, *, focus_task):
            chosen = n.read(directory / "shortlist.json")
            assert chosen["specialist"] == self.round.name == "round-00191"
            assert chosen["specialist_domain"] == "science"
            assert parent == baseline and candidate == candidates[self.round.name]
            assert n.read(self.round / "specialist-plan.json")["focus_task"] == focus_task
            return {"paired_followup": True}

    with (patch.multiple(n, STATE=state, EVALUATOR=evaluator, MOMENT=moment, MOMENT_SHA=baseline,
                         BENCHMARK=evaluator / "benchmark.py", TRANSFER=evaluator / "transfer.py"),
          patch.object(n, "wave_cache_runtime", return_value=signed_runtime),
          patch.object(n, "wave_runtime", return_value="d" * 64),
          patch.object(n, "validate_archive", side_effect=validate),
          patch.object(n, "study_event", create=True, side_effect=lambda target, row: row["test_event"]),
          patch.object(campaign.secrets, "token_hex", side_effect=nonce) as generated,
          patch.object(campaign.screen, "draw_panel", side_effect=draw)):
        config = {"first_wave": 2, "recovery": sources}
        worker = Worker()
        first_result = campaign.experiment(n, worker, first, config)
        assert first_result["disposition"] == "discard" and first_result["gate"] == "quick"
        assert [item[0] for item in evaluations] == [baseline, *candidates.values()]
        assert all(len(tasks) == 7 and seeds == (1,) and dev and common
                   for _, tasks, seeds, dev, common in evaluations)
        shortlisted = n.read(directory / "shortlist.json")
        assert shortlisted["finalist"] == shortlisted["signed_checkpoint"] == "round-00190"
        assert shortlisted["specialist"] == "round-00191"
        selected = state / shortlisted["finalist"]
        signed = campaign.experiment(n, worker, selected, config)
        assert signed["disposition"] == "keep" and signed["gate"] == "full"
        assert signed["full"]["groups"] == 42 and signed["full"]["runtime"] == signed_runtime
        assert n.read(selected / "all42-development.json")["selected_at"] == shortlisted["at"]
        candidate = candidates[selected.name]
        assert evaluations[4:] == [
            (baseline, n.ALL_TASKS, (1,), True, True),
            (candidate, n.ALL_TASKS, (1,), True, True),
            (candidate, n.SIGNED_COMPATIBILITY_TASKS, (1,), True, False),
            (baseline, n.ALL_TASKS, (1, 2), False, False),
            (candidate, n.ALL_TASKS, (1, 2), False, False),
        ]
        failure = n.BatchFailure("development", 1, root / "fixture.log", [("task-08", 1)])
        failure.retryable = False
        with patch.object(worker, "bench", side_effect=failure) as bench:
            attempt = n.read(selected / "round.json") | {"candidate_sha256": candidate}
            error = worker.full_evaluation(selected, attempt)
            bench.assert_called_once_with(candidate, n.SIGNED_COMPATIBILITY_TASKS, (1,), True)
            assert error["disposition"] == "error" and error["gate"] == "development"
            assert error["batch_failure"] == failure.details
            assert error["reason"].startswith("Signed development compatibility failed.")
        followup = campaign.experiment(n, worker, state / shortlisted["specialist"], config)
        assert followup["gate"] == "fresh" and followup["fresh"]["paired_followup"]
        assert len(evaluations) == 9 and generated.call_count == 1
        task = "task-05"
        cached = root/"wrong"
        output = cached/f"{task}-s1-moment"
        output.mkdir(parents=True)
        base = dict(experiment_sha256=baseline, status="ok", task_id="preview/task-05", seed=1,
                    method="moment", edited_params=1, forward_passes=4, rejected_requests=0,
                    development_holdout=dict(protocol="btw42-common-dev-v1",support=4,heldout=4,
                        before=0,after=.5,split_sha256="a"*64,signed_patch_sha256="b"*64))
        for field,wrong in (("task_id","preview/task-42"),("status","error"),("seed",2),("method","joint"),
                            ("development_holdout",dict(base["development_holdout"],protocol="bogus"))):
            n.write(output/"development.json",dict(base,**{field:wrong}))
            with patch.object(worker,"bench",return_value=cached),patch.object(n,"study_event") as event:
                try:
                    campaign.observe(n,worker,baseline,(task,))
                except n.InvalidTrial:
                    pass
                else:
                    raise AssertionError(f"Accepted wrong common-development {field}")
                event.assert_not_called()
        # A deployed runtime change is an operator pause, even through the normal worker loop.
        night = n.Night(None, "0,4", 1, "codex")
        def resume(folder):
            night.round = folder
            return campaign.experiment(n, night, folder, config)
        with (patch.object(n, "sync_native", return_value=({"fixture": 0.0}, 0)),
              patch.object(n, "select_round", return_value=first),
              patch.object(night, "experiment", side_effect=resume),
              patch.object(n, "wave_cache_runtime", return_value="changed")):
            for _ in range(2):
                try:
                    night.go()
                except n.Paused:
                    pass
                else:
                    raise AssertionError("Frozen runtime mismatch finalized a round")
                assert not (first / "decision.json").exists() and not (state / "results.jsonl").exists()
        assert campaign.experiment(n, worker, first, config) == first_result
        frozen_path = directory / "frozen.json"
        saved = n.read(frozen_path)
        intake_path = directory / "intake.json"
        plan = n.read(intake_path)

        def must_pause():
            try:
                campaign.experiment(n, worker, first, config)
            except n.Paused:
                return
            raise AssertionError("Invalid or unavailable checkpoint was reused")

        # Frozen records from before intake hashes remain valid.
        n.write(frozen_path, {k:v for k,v in saved.items() if k != "intake_sha256"})
        assert campaign.experiment(n, worker, first, config) == first_result
        n.write(frozen_path, saved)
        n.write(intake_path, dict(plan, solver_seed=99))
        must_pause()
        n.write(intake_path, plan)
        frozen_path.write_text("invalid")
        must_pause()
        frozen_path.unlink()
        must_pause()
        n.write(frozen_path, dict(saved, archives={}))
        must_pause()
        n.write(frozen_path, saved)
        manifest = directory / "screen-plan.json"
        original_manifest = manifest.read_bytes()
        manifest.unlink()
        must_pause()
        manifest.write_bytes(original_manifest)
        original_moment = moment.read_bytes()
        moment.write_bytes(b"changed control")
        must_pause()
        moment.write_bytes(original_moment)
        assert not (first / "decision.json").exists()
        assert campaign.experiment(n, worker, first, config) == first_result
        archive_path = n.archive_path(candidates[first.name])
        archive_path.write_bytes(archive_path.read_bytes() + b"tampered")
        try:
            campaign.verify_bundle(n, n.read(directory / "frozen.json")["archives"].values())
        except n.Paused:
            pass
        else:
            raise AssertionError("Accepted an archive altered after the panel draw")
print("Frozen archives precede the draw, seven matched screens use one seed, and only the broad finalist is signed on both seeds.")
