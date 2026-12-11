"""Publish completed public benchmark outcomes from outside the research sandbox."""
import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import html
import io
import json
import math
import os
from pathlib import Path
import re
from statistics import mean
import subprocess

import overnight as runner
import publish_signed as signed_reports
from btw42_behavior import screen_counts

BRANCH = os.environ.get("BTW_PUBLISH_BRANCH", "autoresearch")
ORIGIN = os.environ.get("BTW_PUBLISH_REMOTE", "")
REPO = runner.RUNNER / "github-publish"
PUBLIC = Path("zo-baseline/autoresearch")
STATUS = runner.STATE / "github-sync.json"
STAGES = ("quick", "development", "fresh", "full")
PRIVATE = re.compile(
    r"/users/|/home/[^/\s]+/|/tmp/|sandbox:|file://|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|(?:gh[pousr]_|hf_|sk-)[A-Za-z0-9_-]{18,}|"
    r"AIza[A-Za-z0-9_-]{35}|https?://[^/\s]+:[^/\s]+@|"
    r"\b[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}\b", re.I)
OUTPUT = re.compile(re.escape(PUBLIC.as_posix()) + r"/(?:README\.md|results\.tsv|pending\.tsv|progress\.svg|rounds/\d{5,}\.md)")


def git(*args, cwd=REPO):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_SSH_COMMAND="ssh -o BatchMode=yes -o ConnectTimeout=12")
    return subprocess.check_output(
        ["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=BenchTheWeights autoresearch",
         "-c", "user.email=autoresearch@localhost", *map(str, args)],
        cwd=cwd, env=env, text=True, timeout=90).strip()


def completed():
    final = []
    digest = hashlib.sha256(b"signed-replay-lineage-v1-specialist-development-v1")
    for path in sorted(runner.STATE.glob("round-*/decision.json")):
        if not re.fullmatch(r"round-\d{5,}", path.parent.name):
            continue
        data = path.read_bytes()
        entry = json.loads(data)
        if entry.get("round") != path.parent.name:
            raise ValueError("Decision ID does not match its directory")
        scores = {}
        for stage in STAGES:
            metric = path.with_name(stage + ".json")
            score = entry.get(stage) or (runner.read(metric) if metric.is_file() else {})
            scores[stage] = score.get("parent", {}) if stage == "fresh" else score
        digest.update(path.parent.name.encode())
        digest.update(data)
        screen = entry.get("domain_screen", {})
        if counts := screen.get("interventions"):
            screen["interventions"] = screen_counts(path.parent, screen["panel"].values(), counts)
        manifest = path.with_name("candidate.json")
        if manifest.is_file():
            digest.update(manifest.read_bytes())
        digest.update(json.dumps(scores, sort_keys=True, allow_nan=False).encode())
        final.append((path.parent, entry, scores))
    for path in signed_reports.supplemental(runner):
        digest.update(path.read_bytes())
    return final, digest.hexdigest()


def scalar(value):
    return f"{100 * value:.6f}" if type(value) in (int, float) and math.isfinite(value) else ""


def table(path):
    with path.open(newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        return reader.fieldnames, list(reader)


def put(path, body):
    if PRIVATE.search(body):
        raise ValueError(f"Private-looking text in generated {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def tsv(path, fields, rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fields, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    put(path, buf.getvalue())


def hypothesis(folder):
    note = folder / "proposal.md"
    if not note.is_file():
        return "No frozen proposal", []
    text = note.read_text(encoding="utf-8")
    title = next((line.lstrip("# ").strip() for line in text.splitlines() if line.strip()), "")
    title = re.sub(r"^(?:Autoresearch )?Round \d+\s*[—–-]\s*", "", title, flags=re.I)
    title = re.sub(r"[<>\[\]\x60|]", "", title)[:180].strip()
    if not title or PRIVATE.search(title):
        title = "See the recorded evaluation"
    refs = re.findall(r"https://(?:arxiv\.org/(?:abs|html)/[\w./-]+|proceedings\.mlr\.press/[\w./-]+)", text)
    return title, list(dict.fromkeys(url.rstrip(".") for url in refs if not PRIVATE.search(url)))[:3]


def identifier(value, length):
    return value if isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{length}}}", value) else ""


def specialist_development(entry):
    result = entry.get("specialist_development", {})
    if result.get("plan", {}).get("protocol") != "btw42-common-dev-v1":
        return None
    delta = scalar(result.get("delta"))
    if not delta:
        return None
    scored = result.get("candidate", {}).get("proposal_scored")
    effect = "tested (proposal scored)" if scored is True else "untested (no proposal scored)" if scored is False else "unknown"
    return f"{float(delta):+.2f} pp", effect


def failure_summary(entry):
    if entry.get("disposition") != "error":
        return ""
    # Report a known validation stage without copying the submitted value or private log.
    if entry.get("reason") in (
        "Native author did not deliver a proposal: primary_source needs one explicit HTTPS URL, arXiv ID or DOI",
        "Native author did not deliver a proposal: Invalid proposal field primary_source",
        "Native author did not deliver a proposal: The proposal needs a primary research source URL",
    ):
        return "The native author's primary source failed validation before the solver was frozen."
    failure = entry.get("batch_failure")
    if not isinstance(failure, dict):
        return ""
    stage, code, trials = (failure.get(k) for k in ("stage", "exit_code", "unverified"))
    if (stage not in ("development", "common-development", "release") or type(code) is not int
            or not isinstance(trials, list) or len(trials) > 2 * len(runner.ALL_TASKS)):
        return ""
    labels = []
    for trial in trials:
        if (not isinstance(trial, dict) or trial.get("task") not in runner.ALL_TASKS
                or type(trial.get("seed")) is not int or trial["seed"] not in (1, 2)):
            return ""
        labels.append(f"{trial['task']} seed {trial['seed']}")
    noun = "trial" if len(labels) == 1 else "trials"
    summary = f"The **{stage}** evaluator exited with code {code} and left {len(labels)} unverified {noun}."
    if stage != "release" and labels:
        summary += " Affected development cases include " + ", ".join(labels) + "."
        if any(trial.get("error_class") == "scratch-out-of-space" for trial in trials):
            summary += " A development trial reported insufficient scratch space."
    if any(trial.get("error_class") == "candidate-array-error" for trial in trials):
        summary += " A candidate crashed while operating on NumPy arrays."
    return summary


def mechanism_line(counts):
    if not counts:
        return ""
    labels = ("untested", "tested_lost", "tested", "behavior_changed", "unknown")
    return "Mechanism evidence on the seven tasks. " + ", ".join(
        f"{int(counts[key])} {key.replace('_', ' ')}" for key in labels if counts.get(key)) + "."


def export_row(out, folder, entry, scores, previous):
    number = folder.name[6:]
    if entry["disposition"] not in ("keep", "discard", "error") or entry["gate"] not in (*STAGES, "runner", "quota"):
        raise ValueError(f"Unknown result disposition in round {number}")
    title, refs = hypothesis(folder)
    manifest = folder / "candidate.json"
    meta = runner.read(manifest) if manifest.is_file() else {}
    digest = identifier(meta.get("candidate_sha256") or entry.get("candidate_sha256"), 64)
    archive = out / "checkpoints" / number / "solver.pyz"
    row = {
        "round": number, "status": entry["disposition"], "last_stage": entry["gate"],
        "finished_at": entry.get("finished", ""), "hypothesis": previous.get("hypothesis", title),
        "parent_archive_sha256": identifier(entry.get("parent_sha256"), 64),
        "candidate_archive_sha256": digest,
        "local_capsule_commit": identifier(meta.get("git_commit"), 40) or (
            previous.get("local_capsule_commit", "") if digest == previous.get("candidate_archive_sha256") else ""),
        "signed_recovery_pct": scalar(scores["full"].get("after")),
        "signed_delta_pp": scalar(scores["full"].get("delta")),
        "record": f"rounds/{number}.md",
        "checkpoint": str(archive.relative_to(out)) if archive.is_file() else "",
    }
    for stage in STAGES[:-1]:
        m = scores[stage]
        row[f"{stage}_delta_pp"] = scalar(m.get("delta"))
        row[f"{stage}_family_wins"] = f"{int(m['wins'])}/{int(m['groups'])}" if "wins" in m else ""
    specialist = specialist_development(entry)
    specialist_line = (f"Separate specialist development check. Policy recovery delta **{specialist[0]}**. "
                       f"Repair effect **{specialist[1]}**. It does not affect the representative score.") if specialist else ""
    failure_line = failure_summary(entry)
    intervention_line = mechanism_line(entry.get("domain_screen", {}).get("interventions", {}))
    if previous:
        keys = ["status", "last_stage", "finished_at", "candidate_archive_sha256", "local_capsule_commit",
                *[k for k in row if k.endswith(("_pp", "_pct", "_wins"))]]
        if all(row[k] == previous.get(k) for k in keys):
            path = out / row["record"]
            required_lines = [line for line in (specialist_line, failure_line, intervention_line) if line]
            existing = path.read_text() if required_lines and path.is_file() else ""
            if path.is_file() and all(line in existing for line in required_lines):
                return previous, ""
            row = previous
    body = [f"# Round {number} — {html.escape(title)}", "",
            f"**Decision** {row['status']} at {row['last_stage']}.", f"**Finalized** {row['finished_at'] or 'unrecorded'}.", "",
            "| Stage | Parent | Candidate | Δ (pp) | Family wins | Gate |",
            "| --- | ---: | ---: | ---: | ---: | --- |"]
    for stage, m in scores.items():
        if m and "before" in m and "after" in m and "delta" in m:
            wins = row.get(f"{stage}_family_wins") or "—"
            status = "passed" if m.get("passes") else "did not pass"
            body.append(f"| {stage} | {100 * m['before']:.2f}% | {100 * m['after']:.2f}% | "
                        f"{100 * m['delta']:+.2f} | {wins} | {status} |")
    if len(body) == 7:
        body[5:] = ["No validated stage score was recorded."]
    if not row["signed_recovery_pct"]:
        body.extend(("", "No signed 42-task score for this candidate."))
    if failure_line:
        body.extend(("", failure_line))
    if row["status"] == "error" and "measurable corruption damage" in entry.get("reason", ""):
        body.extend(("", "The transfer panel had too few families with measurable corruption damage."))
    if entry.get("rechecked_after_manifest_error"):
        body.extend(("", "The frozen candidate was re-evaluated after a transfer-panel assembly error."))
    if re.fullmatch(r"round-\d{5,}", entry.get("replay_of", "")):
        body.extend(("", f"Replay of the unchanged solver from [round {entry['replay_of'][6:]}]"
                         f"({entry['replay_of'][6:]}.md)."))
    if (screen := entry.get("domain_screen")) and re.fullmatch(r"task-\d{2}", next(iter(screen["panel"].values()), "")):
        body.extend(("", f"Seven-domain development proxy, solver seed {int(screen['seed'])}. "
                         "All arms share reserved examples and the predeclared control.",
                     "Benchmark-weighted screen tasks " + ", ".join(screen["panel"].values()) + "."))
        if "solve_rate_delta" in scores["quick"]:
            body.append(f"Weighted change in estimated solve rate {100 * scores['quick']['solve_rate_delta']:+.2f} pp.")
        finalists = screen["finalists"]
        if finalists.get("finalist"):
            body.append(f"Frozen broad finalist {finalists['finalist']}. "
                        f"Specialist {finalists.get('specialist') or 'none selected'}.")
        elif screen.get("shortlist_reason"):
            body.append("No ordinary broad finalist. The representative scores are retained.")
        if intervention_line:
            body.append(intervention_line)
        if "checkpoint_kind" in screen:
            body.append(f"Signed checkpoint selection {screen['checkpoint_kind']}.")
    if specialist_line:
        body.extend(("", specialist_line))
    elif entry.get("specialist_development", {}).get("status") == "coverage-unavailable":
        body.extend(("", "Separate specialist development check had no compatible coverage."))
    if (dev := scores["development"]) and "solves_gained" in dev:
        body.extend(("", f"On 42-task development, {int(dev['solves_gained'])} solves gained and "
                         f"{int(dev['solves_lost'])} lost at 75% recovery."))
        if re.fullmatch(r"task-\d{2}", dev.get("largest_win_task") or ""):
            body.append(f"Largest winning task {dev['largest_win_task']} contributed "
                        f"{100 * dev['largest_win_contribution']:+.2f} pp to the 42-task mean.")
    if (study := entry.get("study")) and (plan := entry.get("study_plan")):
        body.extend(("", f"Wave {int(plan['wave'])}, study {int(plan['slot'])}/6.",
                     "Development is a matched-study proxy. Both solver seeds use the same original corruption.",
                     f"Informative executions {int(study['firings'])}. Retained for investigation {bool(study['retained'])}."))
    if digest:
        body.extend(("", f"Frozen solver SHA-256 {digest}."))
    if row["checkpoint"]:
        body.extend(("", f"[Published checkpoint](../{row['checkpoint']})"))
    if refs:
        body.extend(("", "Primary sources " + " · ".join(f"[{i}]({url})" for i, url in enumerate(refs, 1))))
    return row, "\n".join(body) + "\n"


def show(value, suffix=""):
    return f"{float(value):+.2f}{suffix}" if value else "—"


def progress(out, rows, preview):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    plt.rcParams.update({"svg.hashsalt": "btw-autoresearch", "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    x = [int(row["round"]) for row in rows]
    baseline = float(rows[0]["signed_recovery_pct"])
    scores = [baseline]
    for row in rows[1:]:
        scores.append(float(row["signed_recovery_pct"]) if row["status"] == "keep" else scores[-1])
    fig, (signed, screens) = plt.subplots(2, 1, figsize=(10.6, 5.4), sharex=True, layout="constrained",
                                        gridspec_kw={"height_ratios": [1, 1.5]})
    fig.suptitle("BenchTheWeights  /  Zero-order autoresearch", x=0.06, ha="left", fontsize=16, fontweight="bold")
    signed.step(x, scores, where="post", color="#194c77", linewidth=2.2, label="Signed incumbent")
    signed.scatter([x[-1]], [scores[-1]], color="#194c77", zorder=3)
    signed.set_ylim(max(0, min(scores) - 2), max(scores) + 2)
    signed.set_ylabel("Signed recovery (%)")
    signed.set_title(f"{scores[-1]:.2f}% across 42 tasks  ·  {scores[-1] - baseline:+.2f} pp vs baseline", loc="left", fontsize=11)
    screens.axhline(0, color="#c7ced4", linewidth=1)
    for key, label, color, marker in (("quick", "Pilot", "#247e79", "o"),
                                       ("development", "Development", "#8666a8", "D"),
                                       ("fresh", "Fresh transfer", "#d26435", "s")):
        pts = [(int(row["round"]), float(row[f"{key}_delta_pp"])) for row in rows if row[f"{key}_delta_pp"]]
        if pts:
            xx, yy = zip(*pts)
            screens.scatter(xx, yy, label=label, marker=marker, color=color, s=20, alpha=.8)
    screens.set_title("Candidate screens  ·  point = measured, blank = not run", loc="left", fontsize=11)
    screens.set_ylabel("Recovery change (pp)")
    screens.set_xlabel("Autoresearch round")
    screens.legend(loc="upper right", ncol=3, frameon=False)
    step = 20 if x[-1] >= 80 else 5
    screens.xaxis.set_major_locator(MultipleLocator(step))
    signed.set_xlim(-1, max(5, x[-1] + 1))
    for ax in (signed, screens):
        ax.grid(axis="y", color="#dfe5ea", linewidth=.65)
        ax.set_axisbelow(True)
    chart = out / "progress.svg"
    fig.savefig(chart, metadata={"Date": None})
    put(chart, "\n".join(line.rstrip() for line in chart.read_text().splitlines()) + "\n")
    if preview:
        preview.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview, dpi=125)
    plt.close(fig)


def dashboard(out, rows, preview=None, specialist_results=()):
    baseline = float(rows[0]["signed_recovery_pct"])
    incumbent = [row for row in rows if row["status"] in ("baseline", "keep")][-1]
    score = float(incumbent["signed_recovery_pct"])
    counts = Counter(row["status"] for row in rows[1:])
    lines = ["# BenchTheWeights zeroth-order autoresearch", "",
             f"**Signed incumbent {score:.2f}%** across 42 tasks and two seeds "
             f"({score - baseline:+.2f} pp versus frozen Moment + margin).",
             f"**{len(rows) - 1} finalized rounds** through round {rows[-1]['round']}. "
             f"{counts['keep']} kept, {counts['discard']} discarded, {counts['error']} runner errors.", "",
             "![Signed incumbent and per-round screening results](progress.svg)", "",
             "[Research waves](waves/README.md) · [TSV ledger](results.tsv) · [Round reports](rounds) · "
             "[Frozen baseline](checkpoints/baseline) · [Lessons](lessons.md) · [Parked checkpoints](pending.tsv)", "",
             "The solver uses zero-order information and at most 49 charged forward calls. Pilot, development and fresh-transfer "
             "columns are deltas from the applicable control in percentage points. Only the signed column contains signed scores from all 42 tasks. "
             "A dash means the stage was not run. Pending designs and private evaluator data are not published.", ""]
    measured = [r for r in rows if r.get("signed_solves_total")]
    if measured:
        best = max(measured,key=lambda r:(int(r["signed_solves_total"]),float(r["signed_recovery_pct"])))
        lines.extend(("## Signed comparisons", "",
                      f"Mean-first incumbent [{incumbent['round']}]({incumbent['record']}). "
                      f"Solve-first signed champion [{best['round']}]({best['record']}). "
                      "This is the local signed ranking, not an official eligibility ruling.", "",
                      "| Source | Verified in | Design parent | Evaluation incumbent | Seed 1 | Seed 2 | Solves | Recovery | Δ vs Moment | Δ vs incumbent |",
                      "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"))
        for r in measured:
            comp = r["evaluation_comparator_round"]
            lines.append(f"| {r['source_round']} | [{r['round']}]({r['record']}) | "
                         f"{r['design_parent_round'] or '—'} | {comp or '—'} | "
                         f"{r['signed_solves_seed1']}/42 | {r['signed_solves_seed2']}/42 | {r['signed_solves_total']}/84 | "
                         f"{float(r['signed_recovery_pct']):.2f}% | {show(r['signed_vs_moment_pp'])} | {show(r['signed_delta_pp'])} |")
        lines.append("")
    lines.extend(signed_reports.experimental_notes(runner))
    if specialist_results:
        lines.extend(("## Specialist development checks", "",
                      "The policy delta compares the routed solver with its incumbent on one matched development case. "
                      "Repair effect concerns whether a proposal was actually scored, not whether the policy improved.", "",
                      "| Round | Policy recovery delta | Repair effect |", "| --- | ---: | --- |"))
        for number, (delta, effect) in specialist_results:
            lines.append(f"| [{number}](rounds/{number}.md) | {delta} | {effect} |")
        lines.append("")
    lines.extend(("## All experiments", "",
             "| Round | Hypothesis | Pilot Δ | Dev Δ | Fresh Δ | Signed recovery | Decision |",
             "| --- | --- | ---: | ---: | ---: | ---: | --- |"))
    for row in reversed(rows):
        number = row["round"]
        title = html.escape(row["hypothesis"]).replace("|", "&#124;")
        signed = f"{float(row['signed_recovery_pct']):.2f}%" if row["signed_recovery_pct"] else "—"
        decision = row["status"] if row["status"] == "baseline" else f"{row['status']} at {row['last_stage']}"
        lines.append(f"| [{number}]({row['record']}) | {title} | {show(row['quick_delta_pp'])} | "
                     f"{show(row['development_delta_pp'])} | {show(row['fresh_delta_pp'])} | {signed} | {decision} |")
    lines.extend(("", "Source and executable snapshots from earlier waves remain under [checkpoints](checkpoints). "
                  "Verify a published executable with sha256sum -c SHA256SUMS in its checkpoint directory.", ""))
    put(out / "README.md", "\n".join(lines))
    progress(out, rows, preview)


def stage_commit(message):
    git("add", "--", PUBLIC)
    paths = git("diff", "--cached", "--name-only").splitlines()
    if not paths:
        return
    if any(not OUTPUT.fullmatch(path) for path in paths):
        raise ValueError("Refusing to stage anything outside the generated research reports")
    git("diff", "--cached", "--check", "--", PUBLIC,
        f":(exclude){PUBLIC}/results.tsv", f":(exclude){PUBLIC}/pending.tsv")
    git("commit", "-m", message)


def reports(repo, final, baseline, preview=None):
    out = repo / PUBLIC
    ledger = out / "results.tsv"
    fields, prior = table(ledger)
    rows = {row["round"]: row for row in prior}
    if not math.isclose(float(rows["00000"]["signed_recovery_pct"]), baseline, abs_tol=1e-5):
        raise ValueError("Published baseline disagrees with the trusted signed evaluator")
    notes = {}
    specialist_results = []
    for folder, entry, scores in final:
        row, note = export_row(out, folder, entry, scores, rows.get(folder.name[6:], {}))
        rows[row["round"]] = row
        if note:
            notes[row["round"]] = note
        if specialist := specialist_development(entry):
            specialist_results.append((row["round"], specialist))
    signed_reports.enrich(runner,rows,final,baseline)
    for number,row in rows.items():
        overlay = signed_reports.lineage(row,rows)
        path = out / row["record"]
        if overlay or number in notes:
            body = notes[number] if number in notes else path.read_text()
            prior_body = body.split(signed_reports.MARKER,1)[0].rstrip()
            put(path, prior_body+"\n"+overlay)
    fields = list(dict.fromkeys([*fields,*signed_reports.FIELDS]))
    tsv(ledger,fields,[rows[name] for name in sorted(rows)])
    pending = out / "pending.tsv"
    if pending.is_file():
        pending_fields, parked = table(pending)
        tsv(pending, pending_fields, [row for row in parked if row["round"] not in rows])
    dashboard(out, [rows[name] for name in sorted(rows)], preview, specialist_results)
    stage_commit(f"Publish autoresearch through round {max(rows)}")
    return len(rows) - 1, max(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not ORIGIN:
        parser.error("Set BTW_PUBLISH_REMOTE to the publication repository")
    os.umask(0o077)
    with (runner.STATE / "github-sync.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        final, revision = completed()
        if not REPO.exists():
            git("clone", "--single-branch", "--no-tags", "--branch", BRANCH, ORIGIN, REPO, cwd=runner.RUNNER)
        if git("remote", "get-url", "origin") != ORIGIN or git("branch", "--show-current") != BRANCH:
            raise ValueError("Expected the dedicated research publication checkout")
        pages = [str(PUBLIC / "rounds" / (folder.name[6:] + ".md")) for folder, _, _ in final]
        missing = git("ls-files", "--deleted", "--", PUBLIC / "rounds").splitlines()
        if missing and set(missing) <= set(pages):
            git("restore", "--worktree", "--", *missing)
        if git("status", "--porcelain"):
            raise ValueError("Expected the dedicated, clean research publication checkout")
        git("fetch", "--no-tags", "origin", f"refs/heads/{BRANCH}")
        git("merge", "--ff-only", "FETCH_HEAD")
        status = runner.read(STATUS) if STATUS.is_file() else {}
        if (not args.prepare_only and status.get("revision") == revision
                and status.get("commit") == git("rev-parse", "HEAD")
                and all((REPO / page).is_file() for page in pages)):
            print("GitHub already has the current finalized results.")
            return
        baseline, _ = runner.preflight()
        preview = runner.STATE / "reports/github-progress-preview.png" if args.prepare_only else None
        try:
            count, last = reports(REPO, final, 100 * mean(baseline.values()), preview)
        except Exception:
            git("restore", "--staged", "--worktree", "--", PUBLIC)
            for path in git("ls-files", "--others", "--exclude-standard", "--", PUBLIC).splitlines():
                if OUTPUT.fullmatch(path):
                    (REPO / path).unlink()
            raise
        head = git("rev-parse", "HEAD")
        print(f"{count} finalized rounds through {last}, commit {head[:12]}")
        if not args.prepare_only:
            git("push", "origin", f"HEAD:refs/heads/{BRANCH}")
            runner.write(STATUS, {"revision": revision, "commit": head, "round": last, "count": count, "at": runner.stamp()})
            print(f"Published to {BRANCH}.")


if __name__ == "__main__":
    main()
