from math import isclose

from btw42_screen import DOMAIN_TASKS, draw_panel, paired_screen, shortlist


assert [len(v) for v in DOMAIN_TASKS.values()] == [17, 13, 3, 3, 2, 2, 2]
assert sorted(t for group in DOMAIN_TASKS.values() for t in group) == [f"task-{n:02}" for n in range(1, 43)]
frozen = {"a": "a" * 64, "b": "b" * 64}
panel = draw_panel(1, frozen, "0" * 64)
assert panel == draw_panel(1, dict(reversed(frozen.items())), "0" * 64)
assert panel != draw_panel(2, frozen, "1" * 64)
assert all(panel[d] in tasks for d, tasks in DOMAIN_TASKS.items())

base = dict.fromkeys(panel.values(), 0.0)
audio = panel["speech and audio"]
language = panel["language"]
science = panel["science"]
one_solve = paired_screen(panel, base, base | {audio: .75})
larger_mean = paired_screen(panel, base, base | {language: .50, science: -.50})
unclipped = paired_screen(panel, base, base | {audio: 1.5, science: -3})
assert isclose(one_solve["delta"], .75 * 3 / 42) and one_solve["solve_rate_delta"] == 3 / 42
assert isclose(larger_mean["delta"], (.50 * 17 - .50 * 2) / 42)
assert larger_mean["delta"] > one_solve["delta"] and not larger_mean["solve_rate_delta"]
assert isclose(unclipped["delta"], (1.5 * 3 - 3 * 2) / 42)
assert unclipped["domains"]["science"]["delta"] == -3
assert shortlist({"b": larger_mean, "a": one_solve}, {"a": "audio", "b": "language"}) == {
    "finalist": "a", "specialist": "b", "specialist_domain": "language"
}
assert shortlist({"a": one_solve, "b": larger_mean}, {"a": "shared", "b": "shared"})["specialist"] is None
for incomplete, full in (({audio: .75}, base), (base, base | {audio: float("nan")})):
    try:
        paired_screen(panel, incomplete, full)
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted incomplete or non-finite screen")
print("Seven exact domains, deterministic draw, weighted signed deltas, solve-first rank and specialist separation passed.")
