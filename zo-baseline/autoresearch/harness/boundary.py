"""Locations and process boundaries for an operator-provisioned harness."""

import os
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
ACCOUNT = Path.home()


def location(key, default):
    return Path(os.environ.get(key, default)).expanduser().resolve()


RUNNER = location("BTW_RUNNER_DIR", SOURCE)
ORIGINAL = location("BTW_PROJECT_DIR", SOURCE.parents[2])
WORKSPACE = location("BTW_WORKSPACE_DIR", RUNNER / "workspace")
EVALUATOR = location("BTW_EVALUATOR_DIR", RUNNER / "evaluator")
CUDA = location("BTW_CUDA_ENV", ORIGINAL / "cache/venv-cuda")
PYTHON = CUDA / "bin/python"
CODEX = location("BTW_CODEX_BIN", ACCOUNT / ".local/bin/codex")
CANDIDATES = WORKSPACE / "candidates"
RUNS = RUNNER / "runs"


def tool_env(tmp):
    if not Path(tmp).resolve().is_relative_to(ACCOUNT.resolve()):
        raise ValueError("Tool scratch must be under the account home")
    return {
        "PATH": "/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "HOME": str(ACCOUNT),
        "TMPDIR": str(tmp),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def sandbox():
    return [
        str(location("BTW_SANDBOX_BIN", RUNNER / "nono")), "--silent", "run",
        "--profile", str(RUNNER / "profile.json"), "--no-rollback", "--allow-file", "/dev/null",
        "--read", str(ORIGINAL / ".venv"), "--read", str(CUDA),
    ]
