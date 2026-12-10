"""Add the supervised continuation entry without changing any frozen R81 member."""

from pathlib import Path


R81_SHA = "1008f949cbdaf25fedbc82f4c7a760a97d1cc4ca0c78ff160bfc35445ad0aa57"
PARENT = "round_00081_symps_zo.py"
SEARCH = "_btw_shared_r81_search.py"
RUNTIME = "_btw_shared_episode.py"


def members(read):
    head, marker, body = read(PARENT).partition(b"def run_round_00081(")
    changes = (
        (b"max_passes: int = MAX_PASSES_HARD) -> dict:",
         b"max_passes: int = MAX_PASSES_HARD, *, before_search=None, after_search=None) -> dict:"),
        (b"    ep.margin_search = True\n", b"    ep.margin_search = True\n"
         b"    if before_search is not None:\n        before_search(ep)\n"),
        (b'    ep.log("finish", **outcome)\n', b'    ep.log("finish", **outcome)\n'
         b"    if after_search is not None:\n        after_search(ep, outcome)\n"),
    )
    if not marker or any(body.count(old) != 1 for old, _ in changes):
        raise ValueError("R81 shared-episode anchors do not match")
    for old, new in changes:
        body = body.replace(old, new)
    return {SEARCH: head + marker + body,
            RUNTIME: Path(__file__).with_name("btw42_shared_episode.py").read_bytes()}
