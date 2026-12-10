"""Frozen cohorts, matched seven-domain screens, and full-suite finalists."""

from collections import Counter
import hashlib
import json
import re
import secrets
import shutil
import subprocess

import btw42_screen as screen
import btw42_specialist as specialist
import btw42_wave_policy as wave_policy
import btw42_behavior as behavior
import btw42_rotation as rotation
from btw42_activation import checked_development
import native_research
import specialist_context


SEED = 1
RECOVERY_TAGS = {
    "round-00182": "qk-router",
    "round-00183": "qk-router",
    "round-00184": "native-affine-first-router",
}
FAILURES = (OSError, ValueError, KeyError, TimeoutError)


def intake(n, folder, config):
    root = n.STATE / "domain-waves"
    root.mkdir(exist_ok=True)
    with (n.STATE / "queue.lock").open("ab") as lock:
        n.fcntl.flock(lock, n.fcntl.LOCK_EX)
        saved = sorted(root.glob("wave-*/intake.json"))
        for path in saved:
            plan = n.read(path)
            if folder.name in plan["members"]:
                return path.parent, plan
        wave = n.read(saved[-1])["wave"] + 1 if saved else config["first_wave"]
        directory = root / f"wave-{wave:05d}"
        directory.mkdir(exist_ok=True)
        sources = config["recovery"] if not saved else []
        count = len(sources) if sources else len(n.btw42.LANES)
        native_policy = n.STATE / "native-author-policy.json"
        native_author = native_policy.is_file() and wave >= n.read(native_policy)["first_wave"]
        if native_author:
            count = len(native_research.LANES)
        last = max(int(f.name[6:]) for f in n.rounds())
        ids = [folder.name] + [f"round-{last+i:05d}" for i in range(1, count)]
        plan = dict(wave=wave, members=ids, sources=dict(zip(ids, sources)), solver_seed=SEED,
                    incumbent=n.incumbent()[0], comparator=n.MOMENT_SHA)
        policy_path = n.STATE / "r81-wave-policy.json"
        if policy_path.is_file() and (policy := wave_policy.schedule(wave, n.read(policy_path)["first_wave"])):
            plan["comparator"] = plan["incumbent"]
            plan["historical_reference"] = n.MOMENT_SHA
            plan["policy"] = policy
            focus = ("task-20", "task-30", "task-10")[(policy["ordinal"]-1)%3]
            if not native_author:
                plan["specialist"] = dict(round=ids[3], focus=focus, defer="intact",
                                          rule="test the declared mechanism outside the representative draw")
        upgrade = n.STATE / "behavior-policy.json"
        if upgrade.is_file() and wave >= n.read(upgrade)["first_wave"]:
            plan["behavior_policy"] = True
            plan["specialist"] = dict(round=ids[1], focus="task-20", defer="intact")
        shortlist_policy = n.STATE / "shortlist-policy.json"
        if shortlist_policy.is_file() and wave >= (first:=n.read(shortlist_policy)["first_wave"]):
            plan["intervention_policy"] = True
            focus = ("task-10", "task-30", "task-05")[(wave-first) % 3]
            plan["specialist"] = dict(round=ids[1], focus=focus, mode="compatible-development")
        if native_author:
            plan["native_author"] = True
            plan["independent_focus"] = native_research.independent_focus(wave,n.read(n.DEV_PANEL)["cases"])
            plan["specialist"] = dict(specialist_context.plan(wave),round=ids[1],mode="compatible-development")
        n.write(directory / "intake.json", plan)
        return directory, plan


def freeze(n, worker, directory, plan, signed_runtime, dev_runtime):
    path = directory / "frozen.json"
    intake_sha = hashlib.sha256(json.dumps(plan, sort_keys=True, allow_nan=False).encode()).hexdigest()
    try:
        frozen = n.read(path)
    except FileNotFoundError:
        if (directory / "screen-plan.json").exists() or (directory / "shortlist.json").exists():
            raise n.Paused(f"Restore the frozen roster before resuming {directory.name}")
    except (OSError, ValueError) as exc:
        raise n.Paused(f"Cannot read the frozen roster for {directory.name}: {exc}") from exc
    else:
        try:
            if frozen["signed_runtime"] != signed_runtime or frozen["dev_runtime"] != dev_runtime:
                raise n.Paused(f"Restore the frozen evaluator runtime before resuming {directory.name}")
            archives, errors = frozen["archives"], frozen["errors"]
            if (frozen.get("intake_sha256", intake_sha) != intake_sha or
                    not isinstance(archives, dict) or not isinstance(errors, dict) or
                    not isinstance(frozen["mechanisms"], dict) or not frozen["at"] or
                    not re.fullmatch(r"[a-f0-9]{64}", frozen["nonce"]) or
                    set(archives) & set(errors) or set(archives) | set(errors) != set(plan["members"]) or
                    not all(re.fullmatch(r"[a-f0-9]{64}", digest) for digest in archives.values())):
                raise ValueError("Intake or frozen cohort is inconsistent")
        except (ValueError, KeyError, TypeError) as exc:
            raise n.Paused(f"Cannot verify the frozen roster for {directory.name}: {exc}") from exc
        return frozen
    archives, errors, mechanisms = {}, {}, {}
    prior = (native_research.briefing(n,directory,include_screen_feedback="independent_focus" in plan)
             if plan.get("native_author") else None)
    for slot, name in enumerate(plan["members"], 1):
        worker.ensure_time()
        f = n.STATE / name
        f.mkdir(mode=0o700, exist_ok=True)
        source = plan["sources"].get(name)
        lane, tasks, intervention = n.btw42.LANES[slot-1]
        stage = dict(wave=plan["wave"], slot=slot, slots=len(plan["members"]), lane=lane,
                     targets=list(tasks), intervention=intervention, protocol="seven-domain-v1")
        if source:
            stage.update(lane="router-recovery", intervention=f"Re-evaluate frozen {source}")
        if plan.get("specialist", {}).get("round") == name:
            stage.update(intervention="Design one observable trigger with an incumbent fallback. "
                         "Preregister a new structural fault, an intact defer control, and what must hold "
                         "for the patch to be safe. Make the single 49-call budget explicit.",
                         target_signature_example=plan["specialist"]["focus"])
        parent_module, feature_module = behavior.contract(plan["incumbent"], name)
        if plan.get("behavior_policy"):
            if slot == 1:
                stage["intervention"] = (
                    "Try a new producer-to-consumer repair, not a ranking tweak. Astra's Fig. 13 used "
                    "an intact producer and a downstream consistency check. On compatible dense "
                    "models, test a signed channel swap supported by both halves and a second "
                    "boundary. The reference abstains on task-31. "
                    "https://arxiv.org/html/2611.37936v1#S5.F13")
            elif slot == 2:
                stage["intervention"] = (
                    "EnCodec refinement variant. Learn from the measured gain-permute result and intact edits. "
                    "Preregister a trigger and a perturbation where it should do nothing. Retain R81's other stages.")
                if plan.get("intervention_policy"):
                    focus = plan["specialist"]["focus"]
                    stage.update(targets=[focus], intervention=(
                        f"Preregister one repair compatible with the public architecture metadata of {focus}. "
                        "Design a mechanism that can naturally propose and score a repair on that compatible "
                        "development case. Describe its observable trigger and exact no-op fallback. "
                        "Do not key the solver on a task name or use the sealed verifier to design it."))
            elif slot == 3:
                forced = n.STATE/"r81-forced"/"report.json"
                missed = forced.is_file() and n.read(forced).get("missed_gain") is True
                stage["intervention"] = (
                    "Improve the trigger that missed the verified forced-specialist gain." if missed else
                    "Propose a different repair family. Do not spend this slot on another Q/K ranking "
                    "rule without an observed episode where it would change the tested edit.")
            if not plan.get("native_author"):
                scaffold = n.WORKSPACE/"scratch"/name/"expected_entry.py"
                scaffold.parent.mkdir(parents=True,exist_ok=True)
                scaffold.write_bytes(behavior.entry(parent_module,feature_module))
            stage["parent_contract"] = (
                f"For this cohort the fallback and comparator are the frozen parent, not the generic Moment "
                f"fallback described below. Package every incumbent .py member byte-for-byte except __main__.py. Copy original "
                f"__main__.py to {parent_module}.py and use scratch/{name}/expected_entry.py unchanged "
                f"as new __main__.py. Add {feature_module}.py defining main(fallback). "
                "Do not reimplement or change the fallback. On abstention before searching, call fallback "
                "without spending its calls. Name the observable trigger, intended edit and falsifier. "
                "Emit one btw42_study row with runtime_solver, eligible, proposed, screened, won, confirmed, "
                "proposal_sha256 and saved_digest. Unknown data must be null.")
            if plan.get("intervention_policy"):
                stage["parent_contract"] += (
                    " Add runtime_callable, eligibility_reason, proposal_scored, screening_decision, "
                    "ranking_changed and different_proposal_scored to that row. Emit a btw42_intervention "
                    "event at the first actual search change with stage, calls_before, and runtime_callable. "
                    "Ranking changes and a different proposal actually being scored are separate events.")
        if plan.get("native_author"):
            stage.update(native_research.assignment(slot,prior,plan["specialist"],plan.get("independent_focus")))
            stage["parent_contract"] = (
                "Return a feature module exposing main(fallback). The supervisor packages the exact parent; "
                "spend no calls before an ordinary fallback. A charged probe must share the parent's episode "
                "and fixed cap, with no probed examples in the final confirmation. Emit intervention, proposal "
                "and final-confirmation telemetry; unknown values stay null.")
            stage = native_research.freeze_assignment(n, f, stage)
        elif not (f / "study-plan.json").is_file():
            n.write(f / "study-plan.json", stage)
        record = f / "round.json"
        if not record.is_file():
            base = dict(round=name, started=n.stamp(), parent_sha256=plan["incumbent"],
                        design_parent_sha256=plan["incumbent"], study_plan=stage)
            if source:
                base["replay_of"] = source
            n.write(record, base)
        worker.round = f
        try:
            if source:
                original = n.STATE / source
                for filename in ("candidate.json", "proposal.md"):
                    if not (f / filename).exists():
                        shutil.copy2(original / filename, f / filename)
                expected = n.read(original / "decision.json")["candidate_sha256"]
                if expected != n.read(f / "candidate.json")["candidate_sha256"]:
                    raise n.InvalidTrial("The recovery archive changed")
                mechanisms[name] = RECOVERY_TAGS[source]
            digest = (native_research.design(n,worker,f,plan["incumbent"],stage,prior)
                      if plan.get("native_author") else worker.design(plan["incumbent"]))
            archive = n.archive_path(digest)
            if n.sha(archive) != digest:
                raise n.InvalidTrial("Frozen seven-domain archive changed")
            n.validate_archive(archive)
            if plan.get("behavior_policy"):
                behavior.verify_parent(n.archive_path(plan["incumbent"]),archive,parent_module,feature_module)
            if digest in archives.values() or digest == plan["comparator"]:
                errors[name] = dict(reason="Duplicate frozen archive", disposition="discard")
            else:
                archives[name] = digest
        except OSError as exc:
            raise n.Paused(f"Cannot read or freeze {name}: {exc}") from exc
        except FAILURES as exc:
            errors[name] = dict(reason=str(exc), disposition="error")
    frozen = dict(archives=archives, errors=errors, mechanisms=mechanisms, nonce=secrets.token_hex(32),
                  signed_runtime=signed_runtime, dev_runtime=dev_runtime, intake_sha256=intake_sha, at=n.stamp())
    n.write(path, frozen)
    return frozen


def verify_bundle(n, digests):
    for digest in set(digests):
        try:
            matches = n.sha(n.archive_path(digest)) == digest
        except OSError as exc:
            raise n.Paused(f"Cannot read frozen archive {digest}: {exc}") from exc
        if not matches:
            raise n.Paused("The frozen screen roster changed")


def observe(n, worker, digest, tasks):
    path = worker.bench(digest, tasks, (SEED,), True, common=True)
    scores, splits, events = {}, {}, {}
    for task in tasks:
        target = path / f"{task}-s{SEED}-moment"
        record = n.read(target / "development.json")
        anchor = n.read(n.EVALUATOR / "cache/hf-tasks" / n.REVISION / task / "task.json")
        held = checked_development(n,record,digest,task,SEED,min(49,anchor["limits"]["max_forward_passes"]))
        gap = anchor["test_score_original_network"] - anchor["test_score_given_network"]
        if not gap > 0:
            raise n.InvalidTrial("Invalid pinned public recovery denominator")
        scores[task] = (held["after"] - held["before"]) / gap
        splits[task] = (held["split_sha256"], held["before"])
        events[task] = n.study_event(target, record)
    return scores, splits, events


def paired_observe(n, worker, digest, tasks, control):
    scores, splits, events = observe(n, worker, digest, tasks)
    before, common, _ = control
    if common != splits:
        raise n.InvalidTrial("Mismatched reserved examples or received-model scores")
    return before, scores, events


def record_behavior(n, worker, folder, digest, before, after, events, *, comparator=None):
    episodes={}
    for task in before:
        trial = n.score_path(digest,"common-development",worker.runtime)/f"{task}-s{SEED}-moment"
        measured=n.read(trial/"development.json")
        task_file=n.EVALUATOR/"cache/hf-tasks"/n.REVISION/task/"task.json"
        budget=min(49,n.read(task_file)["limits"]["max_forward_passes"])
        held=checked_development(n,measured,digest,task,SEED,budget)
        identity=dict(archive=digest,task=task,revision=n.REVISION,corruption=n.sha(task_file),
                      runtime=worker.runtime,reserved=held["split_sha256"],seed=SEED,budget=budget)
        control = (n.score_path(comparator,"common-development",worker.runtime)/trial.name
                   if comparator else None)
        capsules = {"control":control} if control else {}
        if comparator:
            identity["entry_callable"] = f"{behavior.contract(comparator,folder.name)[1]}.main"
        episodes[task]=dict(behavior.episode(identity,measured,trial/"killreal_trajectory.jsonl",events[task],**capsules),
                            recovery=after[task], comparator_recovery=before[task])
    n.write(folder/"behavior.json",episodes)
    return episodes


def ordinary_eligible(score, consequential):
    return score["passes"] or score["delta"] >= 0 and consequential is True


def select(n, worker, directory, plan, frozen, panel):
    path = directory / "shortlist.json"
    if path.is_file():
        return n.read(path)
    valid, errors, mechanisms = {}, dict(frozen["errors"]), dict(frozen["mechanisms"])
    interventions = {}
    consequential = {}
    if frozen["archives"]:
        if plan.get("native_author"):
            specialist_name = plan["specialist"]["round"]
            if (digest := frozen["archives"].get(specialist_name)):
                worker.round = n.STATE/specialist_name
                try:
                    native_research.specialist_check(n,worker,worker.round,digest,plan["comparator"],plan["specialist"])
                except FAILURES as exc:
                    n.write(worker.round/"specialist-development-error.json",dict(reason=str(exc)))
        tasks = tuple(panel.values())
        worker.status("seven-domain-control", wave=plan["wave"])
        control = observe(n, worker, plan["comparator"], tasks)
        for name, digest in frozen["archives"].items():
            worker.ensure_time()
            worker.round = f = n.STATE / name
            if (f / "decision.json").is_file():
                errors[name] = dict(reason="Round already finalized before selection", disposition="error")
                continue
            worker.status("seven-domain-screen", wave=plan["wave"], candidate=digest[:12])
            try:
                before, after, events = paired_observe(n, worker, digest, tasks, control)
                score = screen.paired_screen(panel, before, after)
                if plan.get("policy"):
                    score["passes"] = (score["delta"], score["solve_rate_delta"]) > (0, 0)
                report = specialist.summarize({t: [v] for t, v in before.items()},
                                               {t: [v] for t, v in after.items()},
                                               {t: [v] for t, v in events.items()})
                routes = {str(e.get("route", "")).lower() for t, e in events.items()
                          if after[t] > before[t] and specialist.firing_state(e) == "fired" and e.get("route")}
                if len(routes) == 1:
                    mechanisms.setdefault(name, routes.pop())
                n.write(f / "quick.json", score)
                n.write(f / "specialist-screen.json", report)
                if plan.get("behavior_policy"):
                    episodes = record_behavior(n,worker,f,digest,before,after,events,
                                               comparator=plan["comparator"] if plan.get("intervention_policy") else None)
                    if plan.get("intervention_policy"):
                        interventions[name]=dict(Counter(row["mechanism_outcome"] for row in episodes.values()))
                        consequential[name]=any(row["consequential_intervention"] for row in episodes.values())
                valid[name] = score
            except FAILURES as exc:
                errors[name] = dict(disposition="error", **n.failure_details(exc))
    ordinary = ({name: score for name,score in valid.items() if ordinary_eligible(score,consequential[name])}
                if plan.get("intervention_policy") else valid)
    chosen = screen.shortlist(ordinary, mechanisms, mean_first=bool(plan.get("policy")))
    if not chosen["finalist"]:
        chosen["reason"] = ("No broad finalist with a score gain or a consequential intervention"
                            if valid else "No valid nonduplicate archive finished the common seven-domain screen")
    if plan.get("intervention_policy"):
        chosen["interventions"] = interventions
        chosen["consequential_interventions"] = consequential
    chosen.update(eligible=list(valid), errors=errors, at=n.stamp(),
                  ranking="weighted solve-rate change, then unclipped recovery, then round ID",
                  signed_checkpoint=chosen["finalist"], specialist_mechanisms=mechanisms)
    if plan.get("policy"):
        reserved = plan["specialist"]["round"]
        chosen.update(ranking="weighted unclipped recovery, then solve-rate change, then round ID",
                      specialist=reserved if reserved in valid else None, specialist_domain=None)
        already = {d["candidate_sha256"] for f in n.rounds() if (p := f/"decision.json").is_file()
                   and (d := n.read(p)).get("full")}
        winner, kind = wave_policy.pick_signed(plan["policy"], chosen, valid, frozen["archives"], already, frozen["nonce"])
        chosen.update(signed_checkpoint=winner, checkpoint_kind=kind)
    n.write(path, chosen)
    return chosen


def evaluator_key(n, signed_runtime):
    files = (n.BENCHMARK.with_name("benchmark_common.py"), n.TRANSFER.with_name("run_common.py"))
    key = hashlib.sha256(("common-development-v1:" + signed_runtime + "".join(n.sha(p) for p in files)).encode()).hexdigest()
    try:
        record = n.read(n.STATE / "wave-runtime-compatibility.json")
    except FileNotFoundError:
        return key
    if record.get("common_development_key") == key and record.get("previous_runtime") == signed_runtime:
        previous = record["previous_common_development_key"]
        if not isinstance(previous, str) or not re.fullmatch(r"[a-f0-9]{64}", previous):
            raise n.Paused("Invalid recorded common-development cache identity")
        return previous
    return key


def prospective_result(n, worker, folder, result, plan, shortlist, signed_runtime):
    name, digest = folder.name, result["candidate_sha256"]
    selected = name == shortlist["finalist"]
    signed = name == shortlist["signed_checkpoint"]
    specialist_selected = name == shortlist["specialist"]
    if specialist_selected:
        focus = plan["specialist"]["focus"]
        marker = folder/"specialist-plan.json"
        if not marker.is_file():
            n.write(marker,dict(archive=digest, comparator=plan["comparator"], focus_task=focus,
                                mode=plan["specialist"].get("mode","sealed-transfer"), fixed_at_intake=True))
        try:
            if plan.get("intervention_policy"):
                if plan.get("native_author"):
                    if (failure:=folder/"specialist-development-error.json").is_file():
                        result["specialist_error"] = n.read(failure)["reason"]
                    if (early:=folder/"specialist-development.json").is_file():
                        result["specialist_development"] = n.read(early)
                else:
                    import btw42_activation as activation
                    result["specialist_development"] = activation.run(n,worker,folder,digest,plan["comparator"],focus)
            else:
                path = folder/"fresh.json"
                if not path.is_file():
                    n.write(path, worker.fresh(plan["comparator"],digest,focus_task=focus))
                result["fresh"] = n.read(path)
        except FAILURES as exc:
            result["specialist_error"] = str(exc)
    if selected:
        worker.status("wave-all42-development", candidate=digest[:12], wave=plan["wave"],
                      protocol="btw42-common-dev-v1", seed=SEED)
        path = folder/"all42-development.json"
        if not path.is_file():
            control = observe(n, worker, plan["comparator"], n.ALL_TASKS)
            before, after, events = paired_observe(n,worker,digest,n.ALL_TASKS,control)
            out = n.btw42.paired({t:[v] for t,v in before.items()}, {t:[v] for t,v in after.items()})
            if plan.get("behavior_policy"):
                record_behavior(n,worker,folder,digest,before,after,events,
                                comparator=plan["comparator"] if plan.get("intervention_policy") else None)
                largest=max(out["task_deltas"],key=out["task_deltas"].get)
                contribution=max(0.0,out["task_deltas"][largest])/len(before)
                out.update(solves_gained=sum(before[t]<.75<=after[t] for t in before),
                           solves_lost=sum(after[t]<.75<=before[t] for t in before),
                           largest_win_task=largest if contribution else None, largest_win_contribution=contribution)
            n.write(path,dict(out,proxy=True,seed=SEED,selected_at=shortlist["at"]))
        result["development"] = n.read(path)
        n.write(folder/"development.json",result["development"])
    if signed:
        if plan.get("behavior_policy") and selected and result["development"]["delta"] <= 0:
            result["domain_screen"]["checkpoint_kind"]="broad finalist did not improve on 42-task development"
            return dict(result,disposition="discard",gate="development",reason="No broad mean gain on 42-task development")
        worker.runtime = signed_runtime
        return worker.full_evaluation(folder,result)
    if result.get("specialist_error") and not selected:
        return dict(result,gate="runner",disposition="error",reason=result["specialist_error"])
    if not selected and (counts := result["domain_screen"].get("interventions")) and counts.get("untested")==7:
        return dict(result,gate="quick",disposition="discard",reason="Mechanism untested on this panel")
    return dict(result,disposition="discard",
                gate="fresh" if result.get("fresh") else "development" if selected else "quick",
                reason="Not allocated this predeclared signed checkpoint")


def experiment(n, worker, folder, config):
    try:
        directory, plan = intake(n, folder, config)
        signed_runtime = n.wave_cache_runtime(worker.gpus)
        if plan.get("policy"):
            key = evaluator_key(n, signed_runtime)
            dev_runtime = key
            metadata = n.read(n.STATE/"r81-wave-policy.json")
            if metadata["evaluator_key"] == key:
                dev_runtime = metadata["existing_dev_runtime"]
                if not isinstance(dev_runtime, str) or not re.fullmatch(r"[a-f0-9]{64}", dev_runtime):
                    raise ValueError("Invalid common-development compatibility record")
        else:
            fingerprints = (n.RUNNER / "btw42_screen.py", n.RUNNER / "btw42_campaign.py",
                            n.BENCHMARK.with_name("benchmark_common.py"), n.TRANSFER.with_name("run_common.py"))
            dev_runtime = hashlib.sha256((n.wave_runtime("4") + "".join(n.sha(p) for p in fingerprints)).encode()).hexdigest()
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        raise n.Paused(f"Cannot verify the wave inputs for {folder.name}: {exc}") from exc
    worker.runtime = dev_runtime
    try:
        verify_bundle(n, (plan["incumbent"], plan["comparator"]))
        frozen = freeze(n, worker, directory, plan, signed_runtime, dev_runtime)
        verify_bundle(n, frozen["archives"].values())
        panel = screen.draw_panel(plan["wave"], frozen["archives"], frozen["nonce"]) if frozen["archives"] else {}
        remaining = None
        if panel and plan.get("behavior_policy"):
            preceding = [n.read(p) for p in sorted(directory.parent.glob("wave-*/screen-plan.json"))
                         if p.parent < directory]
            previous = next((p["rotation_remaining"] for p in reversed(preceding) if "rotation_remaining" in p),None)
            panel,remaining = rotation.draw_panel(plan["wave"],frozen["archives"],frozen["nonce"],previous=previous,
                                                   history=[p["panel"] for p in preceding if p["panel"]])
        path = directory / "screen-plan.json"
        design = dict(panel=panel, solver_seed=SEED, comparator=plan["comparator"],
                      archive_hashes=frozen["archives"], drawn_after=frozen["at"], protocol="btw42-common-dev-v1")
        if remaining is not None:
            design["rotation_remaining"] = remaining
        try:
            saved = n.read(path)
        except FileNotFoundError:
            if (directory / "shortlist.json").exists():
                raise n.Paused(f"Restore the frozen screen plan before resuming {directory.name}")
            n.write(path, design)
        except (OSError, ValueError) as exc:
            raise n.Paused(f"Cannot read the frozen screen plan for {directory.name}: {exc}") from exc
        else:
            if saved != design:
                raise n.Paused("Frozen domain panel changed")
        shortlist = select(n, worker, directory, plan, frozen, panel)
    except (OSError, json.JSONDecodeError, KeyError) as exc:
        raise n.Paused(f"Cannot verify screen inputs for {directory.name}: {exc}") from exc
    finally:
        worker.round = folder
    result = n.read(folder / "round.json")
    meta = dict(wave=plan["wave"], panel=panel, seed=SEED, comparator=plan["comparator"],
                finalists={k: shortlist[k] for k in ("finalist", "specialist", "specialist_domain")})
    if plan.get("policy"):
        meta["signed_checkpoint"] = shortlist["signed_checkpoint"]
        meta["checkpoint_kind"] = shortlist["checkpoint_kind"]
    if plan.get("intervention_policy"):
        meta["interventions"] = shortlist["interventions"].get(folder.name,{})
        meta["shortlist_reason"] = shortlist.get("reason")
    result["domain_screen"] = meta
    name = folder.name
    if name in shortlist["errors"]:
        return dict(result, gate="runner" if shortlist["errors"][name]["disposition"] == "error" else "quick",
                    **shortlist["errors"][name])
    digest = frozen["archives"][name]
    result.update(candidate_sha256=digest, quick=n.read(folder / "quick.json"))
    if plan.get("policy"):
        return prospective_result(n,worker,folder,result,plan,shortlist,signed_runtime)
    if name == shortlist["specialist"]:
        task = panel[shortlist["specialist_domain"]]
        n.write(folder / "specialist-plan.json",
                dict(archive=digest, comparator=plan["comparator"], focus_task=task, expected_defer="clean",
                     picked_before_extra_scores=shortlist["at"]))
        try:
            path = folder / "fresh.json"
            if not path.is_file():
                n.write(path, worker.fresh(plan["comparator"], digest, focus_task=task))
            return dict(result, disposition="discard", gate="fresh", fresh=n.read(path),
                        reason="Specialist transfer is diagnostic, separate from signed promotion")
        except FAILURES as exc:
            return dict(result, disposition="error", gate="runner",
                        reason=f"Specialist transfer not measured: {exc}")
    if name != shortlist["finalist"]:
        return dict(result, disposition="discard", gate="quick", reason="Not selected by the frozen domain screen")
    worker.status("wave-all42-development", candidate=digest[:12], wave=plan["wave"],
                  protocol="btw42-common-dev-v1", seed=SEED)
    full = folder / "all42-development.json"
    if not full.is_file():
        control = observe(n, worker, plan["comparator"], n.ALL_TASKS)
        before, after, _ = paired_observe(n, worker, digest, n.ALL_TASKS, control)
        score = n.btw42.paired({t: [v] for t, v in before.items()}, {t: [v] for t, v in after.items()})
        n.write(full, dict(score, proxy=True, seed=SEED, selected_at=shortlist["at"]))
    result["development"] = n.read(full)
    n.write(folder / "development.json", result["development"])
    worker.runtime = signed_runtime
    return worker.full_evaluation(folder, result)
