"""Prospective wave schedule and ordering for new frozen cohorts."""

from hashlib import sha256
import random


def schedule(wave, start):
    number = wave - start + 1
    if number < 1:
        return None
    checkpoint = number % 2 == 0
    return dict(checkpoint=checkpoint, rejection_audit=checkpoint and (number // 2) % 4 == 0,
                cadence=2, audit_every=4, ordinal=number)


def pick_signed(policy, choice, valid, archives, already, nonce):
    if not policy["checkpoint"]:
        return None, "off-cadence"
    pool = sorted(c for c in valid if archives[c] not in already)
    if policy["rejection_audit"]:
        rejects = [c for c in pool if c not in (choice["finalist"], choice["specialist"])]
        if rejects:
            audit_seed = int.from_bytes(sha256(("valid-rejection-v1:"+nonce).encode()).digest(), "big")
            return random.Random(audit_seed).choice(rejects), "uniform valid rejection"
    if choice["finalist"] in pool:
        return choice["finalist"], "broad finalist"
    return None, "no unmeasured eligible archive"


def solves_per_seed(values):
    return {str(seed + 1):sum(scores[seed] >= .75 for scores in values.values()) for seed in (0, 1)}


def mean_keep(full):
    return (full["after"],full["solves_after"]) > (full["before"],full["solves_before"])
