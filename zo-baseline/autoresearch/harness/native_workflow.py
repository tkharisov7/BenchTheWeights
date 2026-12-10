"""Git checkpoints and public results for the native Antigravity autoresearch skill."""
from contextlib import contextmanager
import fcntl
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from zipfile import ZipFile

from home_scratch import home_scratch

REVISION = "958ae6ffcf18db2dd84ad03d8e7b619a1fe217cb"
SKILL = Path(".agents/skills/autoresearch/SKILL.md")
HISTORY = Path(".agents/autoresearch.git")
SKILL_SHA256 = "2488c65803bebece77ad8bc2a2922111c9b521197d72f6789e64a45823bc5fa5"


def init_event(log):
    with log.open(errors="replace") as stream:
        for line in stream:
            if not line.startswith("{"):
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("event") == "init":
                return event
    return {}


def expanded(log, conversation_id=None):
    event = init_event(log)
    return (conversation_id is None or event.get("conversation_id") == conversation_id) and any(
        item.get("name") == "autoresearch" and item.get("type") == "skill"
        for item in event.get("init", {}).get("expanded_commands", []))


def replace_text(path, text):
    if path.is_file() and not path.is_symlink() and path.read_text() == text:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as temp:
        temp.write(text)
    os.replace(temp.name, path)


@contextmanager
def history_lock(state):
    with (state / "native-history.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def git(repo, *args, data=None, work=None, optional=False):
    env = dict(PATH="/usr/bin:/bin", LANG="C", TMPDIR=str(home_scratch()), GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null",
               GIT_AUTHOR_NAME="BenchTheWeights autoresearch", GIT_AUTHOR_EMAIL="autoresearch@localhost",
               GIT_COMMITTER_NAME="BenchTheWeights autoresearch", GIT_COMMITTER_EMAIL="autoresearch@localhost")
    if work is not None:
        env.update(GIT_WORK_TREE=str(work), GIT_INDEX_FILE=str(work / "index"))
    cmd = ["git", "--git-dir", str(repo), "-c", "core.hooksPath=/dev/null", *args]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, input=data, env=env, cwd=work)
    if optional and result.returncode == 1:
        return ""
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip() or "Git checkpoint failed")
    return result.stdout.decode().strip()


def ref(repo, name):
    return git(repo, "rev-parse", "--verify", "--quiet", name, optional=True)


def capsule_commit(repo, state, package, note, message, parent=None):
    with tempfile.TemporaryDirectory(dir=state, prefix="git-checkpoint-") as tmp:
        work = Path(tmp)
        (work / "solver.pyz").write_bytes(package)
        (work / "proposal.md").write_text(note)
        with ZipFile(BytesIO(package)) as archive:
            for name in archive.namelist():
                if not re.fullmatch(r"(?:[A-Za-z_]\w*/)*[A-Za-z_]\w*\.py", name):
                    raise ValueError("Expected Python modules in the solver checkpoint")
                path = work / "source" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.read(name))
        git(repo, "add", "--force", "--", "solver.pyz", "proposal.md", "source", work=work)
        tree = git(repo, "write-tree", work=work)
        args = ["-p", parent] if parent else []
        return git(repo, "commit-tree", tree, *args, "-m", message)


def baseline_repo(workspace, state, baseline):
    repo = workspace / HISTORY
    if not (repo / "HEAD").exists():
        repo.parent.mkdir(parents=True, exist_ok=True)
        git(repo, "init", "--bare", "--initial-branch=incumbent", "--template=", str(repo))
    initial = ref(repo, "refs/tags/baseline")
    if not initial:
        package = baseline.read_bytes()
        digest = hashlib.sha256(package).hexdigest()
        initial = capsule_commit(repo, state, package, "Frozen Moment + margin benchmark release.\n",
                                 "autoresearch baseline: frozen Moment + margin")
        git(repo, "update-ref", "--stdin", data=(
            f"update refs/tags/baseline {initial}\nupdate refs/tags/archive-{digest} {initial}\n"
            f"update refs/heads/incumbent {initial}\n").encode())
    return repo


def checkpoint(workspace, state, baseline, folder, parent_digest, package, note):
    digest = hashlib.sha256(package).hexdigest()
    with history_lock(state):
        repo = baseline_repo(workspace, state, baseline)
        tag = f"refs/tags/{folder.name}"
        commit = ref(repo, tag)
        if commit:
            if ref(repo, f"refs/tags/archive-{digest}") != commit:
                raise ValueError("The registered round already has a different Git checkpoint")
            return commit
        if ref(repo, f"refs/tags/archive-{digest}"):
            raise ValueError("An identical solver already has a Git checkpoint")
        parent = git(repo, "rev-parse", "--verify", f"refs/tags/archive-{parent_digest}")
        title = next((line.strip("# ").strip() for line in note.splitlines() if line.strip()), folder.name)
        commit = capsule_commit(repo, state, package, note, f"autoresearch iter {int(folder.name[6:])}: {title[:180]}", parent)
        updates = [tag, f"refs/tags/archive-{digest}", f"refs/heads/{folder.name}"]
        git(repo, "update-ref", "--stdin", data="".join(f"update {name} {commit}\n" for name in updates).encode())
        return commit


def verdict(row):
    gate = row["gate"]
    if row["disposition"] == "keep":
        return "keep", "pass"
    if row["disposition"] == "error":
        return "crash", "skip"
    measured = row.get(gate, {})
    if gate == "fresh" or (measured.get("delta", 0) > 1e-9 and row["disposition"] == "discard"):
        return "guard-fail", "fail"
    return "discard", "skip"


def sync(workspace, state, baseline, baseline_score):
    """Rebuild derived views after restart, including decisions made by a draining legacy worker."""
    with history_lock(state):
        repo = baseline_repo(workspace, state, baseline)
        best_commit = ref(repo, "refs/tags/baseline")
        best_score = baseline_score * 100
        rows = ["iteration\tcommit\tmetric\tdelta\tstatus\tguard\tdescription",
                f"0\t{best_commit[:12]}\t{best_score:.9f}\t0\tbaseline\tpass\tFrozen Moment + margin, 42 tasks and two seeds"]
        lessons = ["# BenchTheWeights autoresearch lessons", "",
                   "The metric is signed mean recovery in percent over 42 tasks and two solver seeds. "
                   "An empty metric means the candidate did not receive a full-suite score.", "",
                   "Use measured development trials to judge hypotheses. Quota-only rows track service availability. "
                   "Git tags named imported-round identify checkpoints reconstructed from earlier frozen archives.", "",
                   "The fixed-step, adaptive three-point and POEM-style scalar arms all trailed Moment + margin "
                   "on the matched seven-task pilot. Compare a new proposal or search rule with its matched control.", ""]
        keeps = []
        for path in sorted(state.glob("round-*/decision.json")):
            row = json.loads(path.read_text())
            folder = path.parent
            number = int(folder.name[6:])
            status, guard = verdict(row)
            frozen = folder / "candidate.json"
            meta = json.loads(frozen.read_text()) if frozen.is_file() else {}
            commit = meta.get("git_commit", "")
            finalized = folder / "native-final.json"
            if commit and status != "keep" and not finalized.exists():
                branch = f"refs/heads/{folder.name}"
                if ref(repo, branch) == commit:
                    tree = git(repo, "rev-parse", f"{commit}^1^{{tree}}")
                    reverted = git(repo, "commit-tree", tree, "-p", commit, "-m", f"Revert {folder.name} after {row['gate']}")
                    git(repo, "update-ref", branch, reverted, commit)
                replace_text(finalized, json.dumps({"action": "revert", "commit": ref(repo, branch)}) + "\n")
            full = row.get("full")
            metric = f"{100 * full['after']:.9f}" if full else ""
            delta = f"{100 * (full['after'] - full['before']):+.9f}" if full else ""
            note = folder / "proposal.md"
            title = (note.read_text().splitlines() or [""])[0].strip("# ") if note.is_file() else ""
            desc = " ".join((title or row.get("reason") or folder.name).split())[:220]
            digest = meta.get("candidate_sha256") or row.get("candidate_sha256")
            if digest and not commit:
                imported = folder / "native-import.json"
                if imported.is_file():
                    commit = json.loads(imported.read_text())["commit"]
                else:
                    commit = ref(repo, f"refs/tags/archive-{digest}")
                    if not commit:
                        package = (state / "archives" / (digest + ".pyz")).read_bytes()
                        if hashlib.sha256(package).hexdigest() != digest:
                            raise ValueError("Historic solver differs from its registered archive digest")
                        parent = row.get("design_parent_sha256") or row.get("parent_sha256")
                        parent_commit = ref(repo, f"refs/tags/archive-{parent}") if parent else None
                        commit = capsule_commit(repo, state, package, note.read_text() if note.is_file() else desc,
                                                f"Import {folder.name} after evaluation: {desc}", parent_commit)
                    git(repo, "update-ref", "--stdin", data=(
                        f"update refs/tags/imported-{folder.name} {commit}\nupdate refs/tags/archive-{digest} {commit}\n").encode())
                    replace_text(imported, json.dumps({"commit": commit, "imported_after_evaluation": True}) + "\n")
                desc = "Imported after evaluation | " + desc
            rows.append("\t".join([str(number), commit[:12] or "-", metric, delta, status, guard, f"{row['gate']} | {desc}"]))
            if status == "keep":
                if not full or not commit:
                    raise ValueError("A keep requires a full-suite score and a registered solver")
                best_commit = commit
                keeps.append((number, desc, 100 * full["after"] - best_score))
                best_score = 100 * full["after"]
                if len(keeps) % 5 == 0:
                    group = keeps[-5:]
                    lessons.extend([f"## Five verified keeps, iterations {group[0][0]}–{group[-1][0]}", "",
                                    *(f"- Iteration {n} gained {gain:+.4f} percentage points. {idea}" for n, idea, gain in group), ""])
            elif row["gate"] == "fresh" and row.get("development", {}).get("passes"):
                dev = row["development"]
                lessons.extend([f"Iteration {number} gained {100 * dev['delta']:.2f} points across the development panel "
                                f"and fell short on fresh transfer. {desc}", ""])
        if ref(repo, "refs/heads/incumbent") != best_commit:
            git(repo, "update-ref", "refs/heads/incumbent", best_commit)
        replace_text(workspace / "autoresearch-results.tsv", "\n".join(rows) + "\n")
        replace_text(workspace / "autoresearch-lessons.md", "\n".join(lessons) + "\n")
