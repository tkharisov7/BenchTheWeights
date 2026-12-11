"""Set scratch before pytest initializes file-descriptor capture or loads conftests."""
import os
from pathlib import Path
from runpy import run_path

from pytest import UsageError

policy = Path(__file__).resolve().parents[1] / "zo-baseline/autoresearch/harness/home_scratch.py"
os.environ["PYTEST_DEBUG_TEMPROOT"] = str(run_path(str(policy))["configure_home_scratch"]())


def pytest_configure(config):
    basetemp = config.option.basetemp
    if basetemp and not Path(basetemp).resolve().is_relative_to(Path.home().resolve()):
        raise UsageError("--basetemp must be under the account home")
