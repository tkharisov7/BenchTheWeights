"""Gemini authoring through Antigravity's model catalog, native skill and event stream."""

from functools import lru_cache
from hashlib import sha256
import json
import os
import shutil
import subprocess

from boundary import ACCOUNT, WORKSPACE
from home_scratch import home_scratch
import native_workflow as native


AGY = ACCOUNT / ".local/bin/agy"
LABEL = "Gemini 4 Neon (XHigh)"
EFFORT = "xhigh"


@lru_cache(maxsize=1)
def model():
    scratch = str(home_scratch())
    env = dict(os.environ, TMPDIR=scratch, TMP=scratch, TEMP=scratch)
    output = subprocess.check_output([str(AGY), "models"], text=True, timeout=30, env=env)
    matches = [key for line in output.splitlines()
               for key, sep, label in [line.strip().partition("\t")] if sep and label.strip() == LABEL]
    if len(matches) != 1:
        raise ValueError(f"Expected one {LABEL} entry in agy models")
    return matches[0]


def skill():
    path = WORKSPACE / native.SKILL
    if sha256(path.read_bytes()).hexdigest() != native.SKILL_SHA256:
        raise ValueError("Antigravity autoresearch skill differs from the pinned revision")
    return path


def events(log):
    init, result = {}, {}
    models, tools = set(), set()
    quota = False
    for line in log.open(errors="replace"):
        try:
            row = json.loads(line.removeprefix("AGY_ERROR: "))
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        if row.get("event") == "init":
            init = row
            if name := row.get("init", {}).get("model"):
                models.add(name)
        if row.get("event") == "result":
            result = row.get("result", {})
        step = row.get("step_update", {})
        for key in ("model", "modelName", "model_name"):
            if name := step.get(key):
                models.add(name)
        if step.get("step_type") == "tool":
            tools.add(step.get("tool_name") or step.get("tool_info", {}).get("name") or "tool")
        quota |= row.get("status") == "RESOURCE_EXHAUSTED" or row.get("error_code") == 429
    quota |= "quota" in str(result.get("error", "")).lower()
    return init, result, models, sorted(tools), quota


def evidence(log, requested, conversation=None):
    init, result, models, tools, quota = events(log)
    observed = init.get("init", {}).get("model")
    thread = init.get("conversation_id")
    expanded = any(item.get("name") == "autoresearch" and item.get("type") == "skill"
                   for item in init.get("init", {}).get("expanded_commands", []))
    matched = bool(thread and (not conversation or conversation == thread)
                   and observed and models == {requested or observed})
    proof = dict(thread_id=thread, observed_model=observed, models_seen=sorted(models), expanded=expanded,
                 model_matches=matched, completed=result.get("status") == "SUCCESS" and
                 result.get("conversation_id", thread) == thread, tools=tools, quota=quota)
    return proof, result


def run(launch, work, schema, final, prompt, log, env, requested, timeout):
    dest = work / native.SKILL
    dest.parent.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(skill().parent, dest.parent)
    settings = {"model": requested, "allowNonWorkspaceAccess": False, "enableTerminalSandbox": True,
                "permissions": {"allow": [], "deny": ["command(*)", "read_file(*)", "write_file(*)",
                              "mcp(*)", "read_url(*)", "execute_url(*)", "invoke_subagent(*)", "browser_subagent(*)"]}}
    if env.get("GEMINI_API_KEY"):
        settings["modelProvider"] = "gemini"
    args = [str(AGY), "--sandbox", "--mode", "plan", "--model", requested, "--effort", EFFORT,
            "--settings", json.dumps(settings), "--json-schema", str(schema), "--output-format", "stream-json"]
    # With no prompt flag, agy expands the leading /autoresearch command from plain stdin.
    with prompt.open() as stdin:
        code = launch(args, log, cwd=work, env=env, timeout=timeout, check=False, stdin=stdin)
    proof, result = evidence(log, requested)
    if code == 0 and proof["model_matches"] and proof["expanded"] and proof["completed"] and not proof["tools"]:
        value = result.get("structured_output", result.get("response"))
        if isinstance(value, dict):
            value = json.dumps(value)
        if isinstance(value, str):
            final.write_text(value)
    return code, proof
