"""Isolate the packaged solver from the evaluator and expose its oracle socket."""
import os
from pathlib import Path
import sys

from boundary import EVALUATOR, sandbox, tool_env

work = Path.cwd()
endpoint = Path(os.environ["BTW_ORACLE_SOCKET"])
env = tool_env(work)
env.update({
    key: os.environ[key]
    for key in ("PATH", "PYTHONPATH", "WSP_WORK", "WSP_BACKEND", "BTW_ORACLE_SOCKET",
                "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
})
command = sandbox() + [
    "--block-net", "--allow", str(work), "--read", str(EVALUATOR / "src/benchtheweights/client"),
    "--allow-unix-socket", str(endpoint), "--",
    "/usr/bin/env", f"PYTHONPATH={env['PYTHONPATH']}", *sys.argv[1:],
]
os.execve(command[0], command, env)
