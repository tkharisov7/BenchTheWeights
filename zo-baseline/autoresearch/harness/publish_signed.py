"""Verified per-seed scores and replay lineage for the public research reports."""

import math
import re
from statistics import mean


FIELDS = (
    "source_round", "design_parent_round", "design_parent_archive_sha256",
    "evaluation_comparator_round", "signed_solves_seed1", "signed_solves_seed2",
    "signed_solves_total", "signed_vs_moment_pp", "later_signed_replays",
)
MARKER = "<!-- signed-replay-lineage -->"


def round_number(value):
    return value[6:] if isinstance(value, str) and re.fullmatch(r"round-\d{5,}",value) else ""


def enrich(runner, rows, final, baseline):
    entries = {folder.name[6:]:entry for folder,entry,_ in final}
    source = {runner.MOMENT_SHA:"00000"}
    verified = {runner.MOMENT_SHA:"00000"}
    replays = {}
    for key in sorted(rows):
        row, entry = rows[key], entries.get(key,{})
        for col in FIELDS:
            row[col] = ""
        candidate = row["candidate_archive_sha256"]
        if candidate:
            source.setdefault(candidate,key)
        explicit = round_number(entry.get("replay_of"))
        origin = explicit if explicit in rows and rows[explicit]["candidate_archive_sha256"]==candidate else source.get(candidate,key)
        row["source_round"] = origin or key
        of = entries.get(origin,entry)
        design = of.get("design_parent_sha256") or of.get("parent_sha256") or rows.get(origin,{}).get("parent_archive_sha256","")
        if re.fullmatch(r"[a-f0-9]{64}",design or ""):
            row["design_parent_archive_sha256"] = design
            row["design_parent_round"] = source.get(design,"")
        parent = row["parent_archive_sha256"]
        row["evaluation_comparator_round"] = verified.get(parent,source.get(parent,""))
        if not row["signed_recovery_pct"]:
            continue
        if key=="00000":
            candidate, path = runner.MOMENT_SHA, runner.RELEASE
        elif entry.get("full"):
            path = runner.score_path(candidate,"release",entry["full"].get("runtime"))
        else:
            continue
        result,count = runner.full_values(path,candidate)
        if not math.isclose(100*mean(result.values()),float(row["signed_recovery_pct"]),rel_tol=0,abs_tol=1e-5):
            raise ValueError("Signed lineage score disagrees with the verified task results")
        counts = [sum(runner.read(path/f"{task}-s{seed}-moment"/"metrics.json")["recovery"]>=.75
                      for task in result) for seed in (1,2)]
        if sum(counts)!=count:
            raise ValueError("Per-seed solve counts disagree with the signed total")
        row.update(signed_solves_seed1=str(counts[0]),signed_solves_seed2=str(counts[1]),
                   signed_solves_total=str(count),signed_vs_moment_pp=f"{100*mean(result.values())-baseline:.6f}")
        verified[candidate]=key
        if origin and origin!=key:
            replays.setdefault(origin,[]).append(key)
    for k, ids in replays.items():
        rows[k]["later_signed_replays"] = ",".join(ids)


def lineage(row, rows):
    key, origin = row["round"], row["source_round"]
    signed = row["signed_solves_total"]
    later = row["later_signed_replays"]
    if key=="00000" or (not signed and not later):
        return ""
    body = ["", MARKER, "", "## Signed verification and lineage", ""]
    def link(number):
        if number not in rows:
            return "—"
        if number=="00000":
            return "Moment + margin"
        return f"[{number}]({number}.md)"
    if signed:
        body.extend((
            f"Source round {link(origin)}. Design parent {link(row['design_parent_round'])}. "
            f"Incumbent at evaluation {link(row['evaluation_comparator_round'])}.",
            f"Seed 1 **{row['signed_solves_seed1']}/42**, seed 2 **{row['signed_solves_seed2']}/42**, "
            f"total **{signed}/84**. Recovery change **{float(row['signed_vs_moment_pp']):+.2f} pp** versus Moment "
            f"and **{float(row['signed_delta_pp']):+.2f} pp** versus the evaluation incumbent.",
        ))
    if later:
        body.append("Later signed verification of the unchanged archive " +
                    ", ".join(link(k) for k in later.split(",")) + ". The historical decision above remains unchanged.")
    return "\n".join(body)+"\n"


def supplemental(runner):
    root = runner.STATE/"r81-studies"
    files = [runner.STATE/"domain-waves/wave-00002/r81-reference/report.json",
             root/"r81-refinement-off/report.json",root/"r81-qk-head-permutation-off/report.json"]
    return [p for p in files if p.is_file()]


def experimental_notes(runner):
    lines = []
    for p in supplemental(runner):
        payload = runner.read(p)
        if "challenger" in payload:
            lines += ["## Wave 2 matched R81 reference", "",
                      "Seven matched development episodes. Moment still determines the original shortlist.", "",
                      "| Router replay | Recovery vs R81 | Solves gained / lost | Calls vs R81 | Fired / deferred / unknown |",
                      "| --- | ---: | ---: | ---: | ---: |"]
            for name, row in payload["challenger"].items():
                number = round_number(name)
                if row.get("incomplete"):
                    lines.append(f"| {number} | incomplete | — | — | — |")
                else:
                    states = "/".join(str(row["decisions"][k]["episodes"]) for k in ("fired","deferred","unknown"))
                    lines.append(f"| {number} | {100*row['weighted_recovery_delta']:+.2f} pp | "
                                 f"{row['solves_gained']}/{row['solves_lost']} | {row['calls']} vs {row['ref_calls']} | {states} |")
            lines += ["", "| Router replay | Decision | Episodes | Weighted recovery contribution | Calls vs R81 | Solves gained / lost |",
                      "| --- | --- | ---: | ---: | ---: | ---: |"]
            for name, row in payload["challenger"].items():
                for decision, group in row.get("decisions",{}).items():
                    lines.append(f"| {round_number(name)} | {decision} | {group['episodes']} | "
                                 f"{100*group['weighted_contribution']:+.2f} pp | {group['calls']} vs {group['ref_calls']} | "
                                 f"{group['solves_gained']}/{group['solves_lost']} |")
            lines.append("")
        elif "paired" in payload:
            heading = {"r81-refinement-off":"Refinement-off", "r81-qk-head-permutation-off":"Q/K permutation-off"}[p.parent.name]
            lines += [f"## Fresh ablation · {heading}", "",
                      "Ablated minus frozen R81. Intact cases use a native score delta, not normalized recovery.", "",
                      "| Case | Quantity | Change | Edited parameters (R81 / ablated) | Calls (R81 / ablated) |",
                      "| --- | --- | ---: | ---: | ---: |"]
            for case,row in payload["paired"].items():
                lines.append(f"| {case} | {row['quantity']} | {row['ablated_minus_r81']:+.4f} | "
                             f"{row['r81_edited']}/{row['ablated_edited']} | {row['r81_calls']}/{row['ablated_calls']} |")
            lines.append("")
    return lines
