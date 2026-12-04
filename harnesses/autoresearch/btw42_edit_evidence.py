"""Bind development evidence to an edit that the trusted evaluator actually scored."""
import json
import math
import re
from pathlib import Path


def digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def edit_eval(row):
    if not isinstance(row, dict) or row.get("command") != "forward" or row.get("ok") is not True:
        return False
    payload, usage = row.get("request"), row.get("usage")
    if not isinstance(payload, dict) or not isinstance(usage, dict):
        return False
    request, summary = payload.get("request"), payload.get("summary")
    if not isinstance(request, dict) or not isinstance(summary, dict):
        return False
    edited = usage.get("edited_params")
    if request.get("type") != "evaluate" or type(edited) is not int or edited <= 0:
        return False
    model = request.get("model", "edited")
    if model == "both":
        scores, key = summary.get("paired"), "difference_edited_minus_original"
    elif model == "edited":
        scores, key = summary.get("edited"), "score"
    else:
        return False
    value = scores.get(key) if isinstance(scores, dict) else None
    return type(value) is int or (type(value) is float and math.isfinite(value))


def scored_edit_digests(trial: Path, authenticated_final: str | None = None) -> frozenset[str]:
    """Read evaluator-written logs, never a digest from candidate-authored trace metadata."""
    try:
        rows = [json.loads(line) for line in (trial / "tool_log.jsonl").read_text().splitlines() if line.strip()]
    except (OSError, UnicodeError, ValueError):
        return frozenset()
    if any(not isinstance(row, dict) or not isinstance(row.get("command"), str) for row in rows):
        return frozenset()
    terminal = authenticated_final if digest(authenticated_final) else None
    scored = set()
    for row in reversed(rows):
        if row["command"] not in {"forward", "usage", "edited", "info", "tensor", "data", "agent_active"}:
            terminal = None
        if edit_eval(row):
            active = row.get("active_edit_sha256")
            if digest(active):
                scored.add(active)
                if active != terminal:
                    terminal = None
            elif active is None and terminal:
                # Old evaluators did not hash each pass. Only the uninterrupted terminal
                # edit state is provable from an independently authenticated final patch.
                scored.add(terminal)
    return frozenset(scored)


def credited_edit(evidence: dict, trial: Path) -> str | None:
    claim = evidence.get("proposal_sha256")
    if evidence.get("hypothesis_tested") is not True or evidence.get("different_proposal_scored") is False:
        return None
    if digest(claim) and claim in scored_edit_digests(trial, evidence.get("final_edit_sha256")):
        return claim
    return None
