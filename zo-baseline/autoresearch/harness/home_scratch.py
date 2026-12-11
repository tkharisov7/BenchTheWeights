"""Private temporary storage for host-side campaign tools."""
import os
from pathlib import Path
import subprocess
import tempfile


def home_scratch():
    home = Path.home().resolve()
    if home.is_relative_to("/tmp") or home.is_relative_to("/var/tmp"):
        raise ValueError("Expected an account home outside system temporary storage")
    path = home / ".btw-tmp"
    path.mkdir(mode=0o700, exist_ok=True)
    if (path.is_symlink() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077
            or not os.access(path, os.W_OK | os.X_OK)):
        raise ValueError(f"Expected a private scratch directory owned by this account: {path}")
    return path


def configure_home_scratch():
    path = str(home_scratch())
    os.environ.update(TMPDIR=path, TMP=path, TEMP=path, TMUX_TMPDIR=path)
    tempfile.tempdir = path
    return path


def image_uses_home_scratch(name):
    """Check the scratch policy of an already-built benchmark image."""
    label = '{{index .Config.Labels "org.benchtheweights.home-scratch"}}'
    result = subprocess.run(["docker", "image", "inspect", "--format", label, name], capture_output=True, text=True)
    return result.returncode == 0 and result.stdout.strip() == "1"
