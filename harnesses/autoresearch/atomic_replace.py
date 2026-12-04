"""Atomically replace an artifact in its destination directory."""

from pathlib import Path
from tempfile import NamedTemporaryFile


def replace(path, data, mode):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            temporary.chmod(mode)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
