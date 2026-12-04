"""Private, resumable task queues for the seven-domain development draw."""

from hashlib import sha256
import json
import random
import re

from btw42_screen import DOMAIN_TASKS


def draw_panel(wave, archives, nonce, *, previous=None, history=()):
    """Draw after freeze and return the remaining queues for private persistence."""
    def digest(value):
        return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)

    if (type(wave) is not int or wave < 1 or not isinstance(archives, dict) or not archives
            or not all(digest(value) for value in archives.values()) or not digest(nonce)):
        raise ValueError("Expected a wave, frozen archive hashes, and a recorded 32-byte nonce")
    if previous is None:
        seen = {domain: set() for domain in DOMAIN_TASKS}
        for panel in history:
            if not panel:
                continue
            if (panel.keys() != DOMAIN_TASKS.keys()
                    or any(task not in DOMAIN_TASKS[d] for d, task in panel.items())):
                raise ValueError("Invalid earlier seven-domain panel")
            for domain, task in panel.items():
                seen[domain].add(task)
    elif previous.keys() != DOMAIN_TASKS.keys():
        raise ValueError("The rotation must have one queue per domain")

    material = json.dumps(["btw42-seven-domain-rotation-v1", wave, sorted(archives.items()), nonce]).encode()
    panel, remaining = {}, {}
    for domain, tasks in DOMAIN_TASKS.items():
        if previous is None:
            queue = [task for task in tasks if task not in seen[domain]]
        else:
            queue = previous[domain]
            if (not isinstance(queue, (list, tuple)) or any(task not in tasks for task in queue)
                    or len(queue) != len(set(queue))):
                raise ValueError(f"Invalid rotation queue for {domain}")
        if previous is None or not queue:
            queue = list(queue or tasks)
            rng = random.Random(int.from_bytes(sha256(material + b"\0" + domain.encode()).digest(), "big"))
            rng.shuffle(queue)
        panel[domain], remaining[domain] = queue[0], list(queue[1:])
    return panel, remaining
