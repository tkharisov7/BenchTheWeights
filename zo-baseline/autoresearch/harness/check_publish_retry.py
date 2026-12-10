"""Exercise publisher retries against a local Git remote with a synthetic decision."""
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from home_scratch import configure_home_scratch
from unittest.mock import patch
import json

import publish as p


def check(root):
    repo, remote, state = (root / name for name in ("checkout", "origin.git", "state"))
    repo.mkdir()
    p.git("init", "--bare", "-b", p.BRANCH, remote, cwd=root)
    p.git("init", "-b", p.BRANCH, cwd=repo)
    p.git("remote", "add", "origin", remote, cwd=repo)
    fields, rows = p.table(Path(__file__).resolve().parents[1] / "results.tsv")
    baseline = rows[0]
    out = repo / p.PUBLIC
    p.tsv(out / "results.tsv", fields, [baseline])
    human_readme = out.parent / "README.md"
    human_readme.write_text("My account of the campaign.\n")
    harness_readme = out / "harness" / "README.md"
    harness_readme.parent.mkdir()
    harness_readme.write_text("Campaign instructions.\n")
    p.git("add", ".", cwd=repo)
    p.git("commit", "-m", "Baseline", cwd=repo)
    p.git("push", "origin", "HEAD", cwd=repo)

    failed = dict(disposition="error", batch_failure=dict(stage="common-development", exit_code=1,
                  unverified=[dict(task="task-14", seed=1, error_class="scratch-out-of-space")]))
    assert "insufficient scratch space" in p.failure_summary(failed)
    failed["batch_failure"]["stage"] = "release"
    assert "scratch" not in p.failure_summary(failed)

    folder = state / "round-00001"
    folder.mkdir(parents=True)
    (folder / "decision.json").write_text(json.dumps(dict(round=folder.name, disposition="discard", gate="quick")))
    manifest = folder / "candidate.json"
    manifest.write_text(json.dumps(dict(candidate_sha256="a" * 64, git_commit="1" * 40)))
    recovery = float(baseline["signed_recovery_pct"]) / 100
    scores = {"task-01": recovery}
    for seed in (1, 2):
        trial = root / f"task-01-s{seed}-moment"
        trial.mkdir()
        (trial / "metrics.json").write_text(json.dumps({"recovery": recovery}))

    with (patch.multiple(p, REPO=repo, ORIGIN=str(remote), STATUS=state / "sync.json", git=partial(p.git, cwd=repo)),
          patch.multiple(p.runner, STATE=state, RELEASE=root, preflight=lambda: (scores, 0),
                         full_values=lambda path, digest: (scores, 0)), patch.object(p, "progress")):
        page = out / "rounds/00001.md"
        p.main()
        original = page.read_bytes()
        page.unlink()
        p.main()
        assert page.read_bytes() == original
        p.git("rm", "--", page, cwd=repo)
        p.git("commit", "-m", "Simulate missing published page", cwd=repo)
        p.git("push", "origin", "HEAD", cwd=repo)
        p.main()
        assert page.read_bytes() == original
        manifest.write_text(json.dumps(dict(candidate_sha256="b" * 64, git_commit="2" * 40)))
        p.main()
        _, rows = p.table(out / "results.tsv")
        assert rows[-1]["candidate_archive_sha256"] == "b" * 64
        assert rows[-1]["local_capsule_commit"] == "2" * 40
        assert "b" * 64 in page.read_text() and "a" * 64 not in page.read_text()
        tasks = [f"task-{i:02}" for i in range(1, 8)]
        screen = dict(panel=dict(zip("abcdefg", tasks)), seed=1, finalists={}, interventions={"unknown": 7})
        decision = json.loads((folder/"decision.json").read_text())
        (folder/"decision.json").write_text(json.dumps(dict(decision, domain_screen=screen)))
        p.main()
        assert p.mechanism_line({"unknown": 7}) in page.read_text()
        episodes = {task: dict(identity=dict(archive="b"*64, task=task, seed=1), mechanism_outcome="unknown",
                               proposed=False, screened=False, hypothesis_tested=False, matches_parent_result=True,
                               matches_parent_requests=True, first_intervention=None) for task in tasks}
        episodes[tasks[-1]]["matches_parent_requests"] = None
        (folder/"behavior.json").write_text(json.dumps(episodes))
        p.main()
        assert p.mechanism_line({"unknown": 7}) in page.read_text()
        next_round = state / "round-00002"
        next_round.mkdir()
        (next_round/"decision.json").write_text(json.dumps(dict(round=next_round.name, disposition="discard", gate="quick")))
        p.main()
        assert p.mechanism_line({"untested": 6, "unknown": 1}) in page.read_text()
        assert json.loads((folder/"decision.json").read_text())["domain_screen"] == screen
        head = p.git("rev-parse", "HEAD", cwd=repo)
        p.main()
        assert head == p.git("rev-parse", "HEAD", cwd=repo)
        assert head == p.git("rev-parse", p.BRANCH, cwd=remote)
        assert human_readme.read_text() == "My account of the campaign.\n"
        assert harness_readme.read_text() == "Campaign instructions.\n"


if __name__ == "__main__":
    with TemporaryDirectory(dir=configure_home_scratch()) as tmp:
        check(Path(tmp))
    print("Published and retried missing reports and manifest-only corrections.")
