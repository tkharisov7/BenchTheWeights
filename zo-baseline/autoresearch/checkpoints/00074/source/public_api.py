"""Solver-side Rhine client. All network executions go through the official forward command."""
import json
import os
from pathlib import Path
import subprocess
import wsp


class Rhine:
    def __init__(self):
        self.info = wsp.INFO

    def original(self, name):
        return wsp.load_original(name)

    def save(self, name, array):
        return wsp.save_edit(name, array)

    def drop(self, name):
        return wsp.drop_edit(name)

    def usage(self):
        return wsp.usage()

    def development(self):
        return wsp.load_dev()

    def forward(self, request):
        process = subprocess.run(["forward", "-"], input=json.dumps(request), text=True,
                                 capture_output=True, check=False)
        try:
            result = json.loads(process.stdout)
        except ValueError as exc:
            raise RuntimeError("Forward command failed: " + process.stderr[-500:]) from exc
        if process.returncode or not result.get("ok"):
            raise RuntimeError(str(result.get("error", "Forward command failed")))
        arrays = wsp.load_pass(result["pass"]) if request["type"] == "read" else {}
        return result, arrays

    def trace_path(self):
        return Path(os.environ.get("WSP_WORK", "/work")) / "killreal_trajectory.jsonl"
