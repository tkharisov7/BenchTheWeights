"""Private temporary storage for host-side campaign tools."""
import os
from pathlib import Path
import tempfile


def home_scratch():
    path = Path.home().resolve() / ".btw-tmp"
    path.mkdir(mode=0o700, exist_ok=True)
    if path.is_symlink() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
        raise ValueError(f"Expected a private scratch directory owned by this account: {path}")
    return path


def configure_home_scratch():
    path = str(home_scratch())
    os.environ.update(TMPDIR=path, TMP=path, TEMP=path, TMUX_TMPDIR=path)
    tempfile.tempdir = path
    return path
