"""Matched one-seed development screen for the pinned BTW42 task suite."""
from hashlib import sha256
import json
from math import fsum, isfinite
import random
import re


# Leaderboard v1 problem_domains, Rhine-AI-Lab/btw-leaderboard@8686649c0bd2.
DOMAIN_TASKS = {
    domain: tuple(f"task-{n:02}" for n in indices)
    for domain, indices in (
        ("language", (1, 4, 7, 10, 11, 12, 16, 17, 18, 23, 28, 29, 30, 38, 40, 41, 42)),
        ("image classification", (5, 6, 8, 9, 22, 24, 25, 27, 32, 33, 34, 37, 39)),
        ("speech and audio", (19, 20, 26)),
        ("dense prediction", (14, 31, 36)),
        ("image generation", (3, 15)),
        ("vision and language", (2, 21)),
        ("science", (13, 35)),
    )
}
TOTAL_TASKS = sum(map(len, DOMAIN_TASKS.values()))
SOLVE = .75


def draw_panel(wave, frozen, nonce):
    if (type(wave) is not int or wave < 1 or not frozen
            or any(not re.fullmatch(r"[0-9a-f]{64}", digest) for digest in frozen.values())
            or not re.fullmatch(r"[0-9a-f]{64}", nonce)):
        raise ValueError("Expected a wave, frozen archive hashes, and a recorded 32-byte nonce")
    material = json.dumps(["btw42-seven-domain-v1", wave, sorted(frozen.items()), nonce]).encode()
    rng = random.Random(int.from_bytes(sha256(material).digest(), "big"))
    return {domain: rng.choice(tasks) for domain, tasks in DOMAIN_TASKS.items()}


def paired_screen(panel, before, after):
    if panel.keys() != DOMAIN_TASKS.keys() or any(task not in DOMAIN_TASKS[d] for d, task in panel.items()):
        raise ValueError("Expected one task from each domain")
    tasks = set(panel.values())
    if before.keys() != tasks or after.keys() != tasks:
        raise ValueError("Expected both results for every sampled task")
    if any(type(v) not in (int, float) or not isfinite(v) for v in (*before.values(), *after.values())):
        raise ValueError("Expected finite unrounded scores")
    domains = {}
    for d, task in panel.items():
        a, b = before[task], after[task]
        domains[d] = dict(task=task, weight=len(DOMAIN_TASKS[d]) / TOTAL_TASKS, before=a, after=b,
                          delta=b-a, solve_delta=int(b >= SOLVE) - int(a >= SOLVE))
    recovery_before = fsum(x["weight"] * x["before"] for x in domains.values())
    recovery_after = fsum(x["weight"] * x["after"] for x in domains.values())
    delta = fsum(x["weight"] * x["delta"] for x in domains.values())
    solves_before = sum(len(DOMAIN_TASKS[d]) for d, x in domains.items() if x["before"] >= SOLVE)
    solves_after = sum(len(DOMAIN_TASKS[d]) for d, x in domains.items() if x["after"] >= SOLVE)
    solve_rate_delta = (solves_after - solves_before) / TOTAL_TASKS
    return dict(before=recovery_before, after=recovery_after, delta=delta,
                solve_rate_before=solves_before / TOTAL_TASKS, solve_rate_after=solves_after / TOTAL_TASKS,
                solve_rate_delta=solve_rate_delta, domains=domains,
                task_deltas={x["task"]: x["delta"] for x in domains.values()},
                wins=sum(x["delta"] > 0 for x in domains.values()), groups=len(domains),
                passes=(solve_rate_delta, delta) > (0, 0))


def shortlist(scores, mechanisms=None, *, mean_first=False):
    mechanisms = mechanisms or {}
    first, second = ("delta","solve_rate_delta") if mean_first else ("solve_rate_delta","delta")
    ranking = sorted(scores, key=lambda c: (-scores[c][first], -scores[c][second], c))
    finalist = ranking[0] if ranking else None
    family = mechanisms.get(finalist)
    options = [
        (c, d, row)
        for c in ranking[1:]
        if family and mechanisms.get(c) and mechanisms[c] != family
        for d, row in scores[c]["domains"].items()
        if row["delta"] > 0
    ]
    options.sort(key=lambda s: (-s[2]["solve_delta"], -s[2]["delta"], s[0], s[1]))
    specialist, domain, _ = options[0] if options else (None, None, None)
    return dict(finalist=finalist, specialist=specialist, specialist_domain=domain)
