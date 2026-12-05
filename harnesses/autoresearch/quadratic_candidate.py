"""Build the frozen two-coordinate Stage 2 diagnostic for development replays."""

import argparse
from pathlib import Path
import re
from zipfile import ZipFile

from author_native import digest, package
from btw42_shared_build import PARENT, R81_SHA


NAME = "round-8100000"


def build(parent_path, out_path, round_name=NAME):
    parent, out = Path(parent_path), Path(out_path)
    if digest(parent) != R81_SHA or not re.fullmatch(r"round-\d{5,}", round_name):
        raise ValueError("Expected the frozen R81 parent and a numeric round identity")
    if parent.resolve() == out.resolve():
        raise ValueError("Candidate and parent must have distinct paths")
    with ZipFile(parent) as archive:
        search = archive.read(PARENT).decode().split("def _low_dof_eb_nws_search(", 1)[1]
    # Reuse R81's exact score, cache, time/call guard, and incumbent update.
    chunks = [search[search.index(start):search.index(end)] for start, end in (
        ("    d = adapter.dim", "    g_est ="),
        ("    stats = {", "    def update_v("),
        ("    def eval_point(", "    # ------------------------------------------------------------------"),
    )]
    template = Path(__file__).with_name("controls").joinpath("quadratic_stage2.py").read_text()
    marker = "    # FROZEN_R81_SCREEN -- injected by the archive builder"
    if template.count(marker) != 1:
        raise ValueError("Missing the unique R81 score injection point")
    package(parent, out, R81_SHA, round_name, template.replace(marker, "".join(chunks).rstrip()))
    return digest(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--round-name", default=NAME)
    args = cli.parse_args()
    print(build(args.parent, args.output, args.round_name))
