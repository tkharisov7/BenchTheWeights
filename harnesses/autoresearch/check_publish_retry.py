"""Exercise publisher retries against a local Git remote with a synthetic decision."""
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json

import publish as p


def check(root):
    repo, remote, state = (root / name for name in ("checkout", "origin.git", "state"))
    repo.mkdir()
    p.git("init", "--bare", "-b", p.BRANCH, remote, cwd=root)
    p.git("init", "-b", p.BRANCH, cwd=repo)
    p.git("remote", "add", "origin", remote, cwd=repo)
    fields, rows = p.table(Path(__file__).resolve().parents[2] / p.PUBLIC / "results.tsv")
    baseline = rows[0]
    out = repo / p.PUBLIC
    p.tsv(out / "results.tsv", fields, [baseline])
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
        head = p.git("rev-parse", "HEAD", cwd=repo)
        p.main()
        assert head == p.git("rev-parse", "HEAD", cwd=repo)
        assert head == p.git("rev-parse", p.BRANCH, cwd=remote)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        check(Path(tmp))
    print("Published and retried missing reports and manifest-only corrections.")
