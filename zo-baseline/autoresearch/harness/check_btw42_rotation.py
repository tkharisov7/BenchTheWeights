"""Check rotation coverage, sealed inputs, and restart stability."""

import json

from btw42_rotation import draw_panel
from btw42_screen import DOMAIN_TASKS


archives = {"round-00100": "a" * 64, "round-00101": "b" * 64}
nonce = "c" * 64
legacy = [{domain: tasks[i] for domain, tasks in DOMAIN_TASKS.items()} for i in (0, 1)]
picks, rest = draw_panel(8, archives, nonce, history=legacy)
for domain, tasks in DOMAIN_TASKS.items():
    if len(tasks) > len(legacy):
        assert set((picks[domain], *rest[domain])) == set(tasks[2:])
    else:
        assert set((picks[domain], *rest[domain])) == set(tasks)

choices = {domain: [] for domain in DOMAIN_TASKS}
previous = None
for wave in range(9, 43):
    picks, rest = draw_panel(wave, archives, nonce, previous=previous)
    saved = json.loads(json.dumps(previous))
    assert draw_panel(wave, dict(reversed(archives.items())), nonce, previous=saved) == (picks, rest)
    for domain, tasks in DOMAIN_TASKS.items():
        if previous and previous[domain]:
            assert picks[domain] == previous[domain][0]
        choices[domain].append(picks[domain])
    previous = rest
for domain, tasks in DOMAIN_TASKS.items():
    for i in range(0, len(choices[domain]), len(tasks)):
        cycle = choices[domain][i:i+len(tasks)]
        assert len(cycle) == len(set(cycle))
        if len(cycle) == len(tasks):
            assert set(cycle) == set(tasks)

for params in (dict(archives={}), dict(nonce=None),
               dict(previous={**rest, "language": ["task-05"]}),
               dict(previous={**rest, "language": ["task-01"] * 2}),
               dict(history=[{**legacy[0], "language": "task-05"}])):
    try:
        draw_panel(**({"wave": 45, "archives": archives, "nonce": nonce} | params))
    except ValueError:
        continue
    raise AssertionError("Accepted invalid rotation inputs")
