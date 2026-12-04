"""Codex CLI design turns for the existing isolated benchmark supervisor."""
import json
from pathlib import Path
import re

from boundary import CODEX, RUNNER, WORKSPACE

MODEL = "gpt-6.2-sol"
EFFORT = "xhigh"
LABEL = "GPT-6.2 Sol XHigh"
DIRECTORY = WORKSPACE / ".agents/codex"
SKILL = DIRECTORY / ".agents/skills/autoresearch/SKILL.md"
MARKER = "# BenchTheWeights autoresearch for Codex"


def command() -> list[str]:
    cmd = [str(CODEX), "exec", "--skip-git-repo-check", "--ignore-user-config", "--strict-config",
           "--json", "--cd", str(DIRECTORY), "--model", MODEL]
    settings = {
        "model_reasoning_effort": EFFORT,
        "approval_policy": "never",
        "sandbox_mode": "read-only",
        "shell_environment_policy.inherit": "none",
        "features.use_legacy_landlock": True,
        "features.shell_tool": False,
        "features.apps": False,
        "features.plugins": False,
        "features.memories": False,
        "features.request_permissions_tool": False,
        "agents.enabled": False,
        "skills.include_instructions": True,
        "web_search": "live",
        "mcp_servers.btw_research.command": str(RUNNER / "mcp-venv/bin/python"),
        "mcp_servers.btw_research.args": ["-I", str(RUNNER / "server.py")],
        "mcp_servers.btw_research.enabled_tools": ["workspace_shell", "autoresearch_benchmark"],
        "mcp_servers.btw_research.tools.workspace_shell.approval_mode": "approve",
        "mcp_servers.btw_research.tools.autoresearch_benchmark.approval_mode": "approve",
        "mcp_servers.btw_research.required": True,
        "mcp_servers.btw_research.tool_timeout_sec": 165,
    }
    for key, value in settings.items():
        cmd.extend(("-c", f"{key}={json.dumps(value)}"))
    return [*cmd, "-"]


def evidence(log: Path) -> dict:
    found = {"thread_id": None, "skill_read": False, "completed": False, "quota": False}
    if not log.is_file():
        return found
    with log.open(errors="replace") as stream:
        for line in stream:
            if not line.startswith("{"):
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            kind = event.get("type")
            if kind == "thread.started":
                found["thread_id"] = event.get("thread_id")
            elif kind == "turn.completed":
                found["completed"] = True
            elif kind == "item.completed":
                item = event.get("item", {})
                if (item.get("type") == "mcp_tool_call" and item.get("server") == "btw_research"
                        and item.get("tool") == "workspace_shell" and MARKER in json.dumps(item.get("result"))):
                    found["skill_read"] = True
                elif (item.get("type") == "command_execution" and item.get("exit_code") == 0
                      and MARKER in item.get("aggregated_output", "") and "SKILL.md" in item.get("command", "")):
                    found["skill_read"] = True
            elif kind in ("error", "turn.failed"):
                found["quota"] |= bool(re.search(r"usage[_ ]limit|rate[_ ]limit|quota|resource_exhausted|\b429\b",
                                                  line, re.I))
    return found
