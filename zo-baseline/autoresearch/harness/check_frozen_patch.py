"""Use a published patch to exercise a round's exact frozen candidate on CPU."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from home_scratch import configure_home_scratch


def check_archive(member, digest, patch, check):
    parser = argparse.ArgumentParser(description=f"Check {patch.stem} against the frozen solver archive")
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, help="Write a new diagnostic archive under the account home")
    args = parser.parse_args()
    home = Path.home().resolve()
    original_path = args.archive.expanduser().resolve()
    output_path = args.output.expanduser().resolve() if args.output else None
    if not original_path.is_relative_to(home) or (output_path and not output_path.is_relative_to(home)):
        parser.error("Archive and output paths must be under the account home")
    if output_path and output_path.exists():
        parser.error("Output already exists")
    data = original_path.read_bytes()
    if sha256(data).hexdigest() != digest:
        parser.error("Input archive does not match the frozen solver SHA-256")

    with ZipFile(BytesIO(data)) as source:
        original = source.read(member)
        with TemporaryDirectory(dir=configure_home_scratch()) as scratch:
            feature = Path(scratch) / member
            feature.write_bytes(original)
            subprocess.run(["git", "apply", "--unidiff-zero", str(patch)], cwd=scratch, check=True)
            fixed = feature.read_bytes()
        check(original.decode(), fixed.decode())
        if output_path:
            with output_path.open("xb") as handle, ZipFile(handle, "w") as output:
                for info in source.infolist():
                    output.writestr(info, fixed if info.filename == member else source.read(info.filename))
            print(f"Diagnostic archive SHA-256 {sha256(output_path.read_bytes()).hexdigest()}")
