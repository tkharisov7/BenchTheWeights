from btw42_wave import assignment, paired, signed

history = []
for i in range(6):
    plan = assignment(history, i == 0, "test-runtime")
    assert plan["wave"] == 1 and plan["slot"] == i + 1
    history.append({"round": f"round-{177+i:05}", "study_plan": plan,
                    "study": {"retained": i == 0, "informative": True}})
assert assignment(history, False, "test-runtime")["wave"] == 2
assert history[3]["study_plan"]["followup"] == "round-00177"
bad = {"study_plan": assignment([], True, "test-runtime"), "disposition": "error"}
same = assignment([bad, bad], False, "test-runtime")
assert same["slot"] == 1 and same["slot_substitution"]

before = {f"task-{i:02}": [0.0, 0.0] for i in range(1, 43)}
before["task-02"] = [.75, .75]
after = {**before, "task-01": [.70, .70], "task-02": [.10, .10]}
result = signed(before, after, {})
assert result["passes"] and result["wins"] == 1 and result["solves_lost"] == 2
assert result["uncertain_gain"]
assert not signed(before, before, {})["passes"]
assert paired({"task-10": [.01, .02]}, {"task-10": [.1, .2]})["passes"]
try:
    signed(before, dict(list(after.items())[:-1]), {})
except ValueError:
    pass
else:
    raise AssertionError("An incomplete signed comparison was accepted")
print("BTW42 lane allocation, retry slot, narrow evidence, complete paired signed promotion and bootstrap verified.")
