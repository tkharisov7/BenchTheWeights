"""Exercise the official agy invocation, model evidence and modern frozen-wave dispatch offline."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from zipfile import ZipFile

import author_native as author
import btw42_campaign as campaign
import gemini_author as gemini
from home_scratch import home_scratch
import native_research as research
import native_workflow as native
import overnight as runner


def check_development_key(root):
    benchmark = root / "benchmark_common.py"
    run = root / "run_common.py"
    benchmark.write_text("benchmark")
    run.write_text("original evaluator")
    with (patch.object(runner, "STATE", root), patch.object(runner, "BENCHMARK", benchmark),
          patch.object(runner, "TRANSFER", run)):
        signed = "7" * 64
        original = campaign.evaluator_key(runner, signed)
        run.write_text("same evaluator with home-local scratch")
        updated = campaign.evaluator_key(runner, signed)
        assert original != updated
        record = root / "wave-runtime-compatibility.json"
        runner.write(record, dict(previous_runtime=signed, common_development_key=updated,
                                  previous_common_development_key=original))
        assert campaign.evaluator_key(runner, signed) == original
        assert campaign.evaluator_key(runner, "8" * 64) != original
        run.write_text("subsequent evaluator change")
        assert campaign.evaluator_key(runner, signed) not in (original, updated)


def check(root):
    folder = root / "round-00360"
    archive = root / "parent.pyz"
    with ZipFile(archive, "w") as z:
        z.writestr("__main__.py", "from _btw_feature_00359 import main\n")
        z.writestr("_btw_feature_00359.py", "#"+"p"*114000+"\ndef main(fallback):\n    return fallback()\n")
        z.writestr("round_00081_symps_zo.py", "#"+"q"*21800+"\n# last excerpt marker")
    parent = runner.sha(archive)
    repo = root / "capsules.git"
    native.git(repo, "init", "--bare", "--template=", str(repo))
    commit = native.capsule_commit(repo, root, archive.read_bytes(), "fixture", "parent")
    native.git(repo, "update-ref", f"refs/tags/archive-{parent}", commit)
    skill = root / native.SKILL
    skill.parent.mkdir(parents=True)
    skill.write_text("fixture skill")
    assignment = {"lane":"independent-mechanism", "compatible_cases":["task-01"]}
    answer = {key: "a fixture" for key in author.SCHEMA_TEXT}
    answer.update(compatible_cases=["task-01"], max_calls=0, primary_source="https://arxiv.org/abs/1512.00809",
                  feature_source="def main(fallback):\n    return fallback()\n")
    runner.write(root / "service.json", {"engine":"gemini"})
    previous_run = {"workflow":"codex-autoresearch"}
    with patch.object(runner, "STATE", root):
        assert runner.reporting_engine(previous_run, running=False) == "gemini"
        assert runner.reporting_engine(previous_run, running=True) == "codex"

    model_id = "official-xhigh-id"
    high_id = "official-high-id"
    expected = model_id
    expanded = True
    sources = []
    prompts = []

    def respond(args, log, *, cwd, env, **kwargs):
        assert args[args.index("--model")+1] == model_id
        assert "--prompt" not in args and "--print" not in args
        prompt = kwargs["stdin"].read()
        prompts.append(prompt)
        payload = dict(answer, feature_source=sources.pop(0)) if sources else answer
        assert prompt.startswith("/autoresearch ") and len(prompt.encode()) > 131072
        assert "# last excerpt marker" in prompt
        assert (cwd / native.SKILL).read_bytes() == skill.read_bytes()
        assert "--disable-slash-commands" not in args and args[args.index("--effort")+1] == "xhigh"
        assert "OPENAI_API_KEY" not in env
        commands = [{"type":"skill","name":"autoresearch"}] if expanded else []
        events = [{"event":"init","conversation_id":"selected","init":{"model":expected,"expanded_commands":commands}},
                  {"event":"result","result":{"conversation_id":"selected","status":"SUCCESS","response":json.dumps(payload)}}]
        log.write_text("\n".join(map(json.dumps,events)))
        return 0

    gemini.model.cache_clear()
    high_only = f"{high_id}\tGemini 4 Neon (High)\n"
    with patch.object(gemini.subprocess, "check_output", return_value=high_only):
        try:
            gemini.model()
        except ValueError as exc:
            assert "Gemini 4 Neon (XHigh)" in str(exc)
        else:
            raise AssertionError("Accepted High while XHigh was unavailable")
    catalog = high_only + f"{model_id}\tGemini 4 Neon (XHigh)\n"
    with patch.object(gemini.subprocess, "check_output", return_value=catalog):
        assert gemini.model() == model_id
    with (patch.object(author, "SOURCE_REPO", repo), patch.object(gemini, "WORKSPACE", root),
          patch.object(native, "SKILL_SHA256", runner.sha(skill))):
        result = author.author(respond,folder,archive,parent,folder.name,assignment,[],engine="gemini")
        data = runner.read(result.receipt)
        assert (data["model"], data["effort"]) == (model_id, "xhigh")
        assert data["observed_model"] == model_id and data["expanded"] and data["skill_sha256"] == runner.sha(skill)
        oversized = "#" + "a" * (author.MAX_SOURCE - 2) + "é"
        size = len(oversized.encode())
        worker = Mock(engine="gemini", command=respond)
        prior = {"recent": [], "routing_diagnosis": None}
        with patch.object(runner, "archive_path", return_value=archive):
            corrected = root / "round-00901"
            sources.append(oversized)
            # Simulate a worker restart after persisting the first rejection.
            try:
                author.author(respond,corrected,archive,parent,corrected.name,assignment,[],engine="gemini")
            except author.OversizedFeature as exc:
                assert exc.size == size
            else:
                raise AssertionError("Accepted oversized UTF-8 source")
            accepted = research.author_receipt(runner,worker,corrected,parent,assignment,prior)
            receipt = runner.read(accepted)
            assert receipt["previous_source_bytes"] == size and f"was {size} UTF-8 bytes" in prompts[-1]
            assert receipt["status"] == "authored" and receipt["model_matches"] and receipt["expanded"]
            assert receipt["event_log_sha256"] == runner.sha(accepted.with_name("events.jsonl"))
            assert len(list(corrected.glob("native-author/*/receipt.json"))) == 2
            assert research.author_receipt(runner,worker,corrected,parent,assignment,prior) == accepted

            failed = root / "round-00902"
            sources.extend((oversized, oversized))
            for _ in range(2):
                try:
                    research.author_receipt(runner,worker,failed,parent,assignment,prior)
                except runner.InvalidTrial as exc:
                    assert str(size) in str(exc)
                else:
                    raise AssertionError("An oversized correction acquired a candidate")
            failures = [runner.read(p) for p in sorted(failed.glob("native-author/*/receipt.json"))]
            assert len(failures) == 2 and all(v["status"] == "author_error" for v in failures)
            assert failures[0]["oversized_feature_bytes"] == failures[1]["previous_source_bytes"] == size
            assert not list(failed.glob("native-author/*/solver.pyz"))
        selected = folder / "native-author-selection.json"
        research.selected_artifacts(runner,folder,parent,selected,None,result.receipt)
        candidates, notes = root/"candidates", root/"research"
        for directory in (candidates, notes, root/"archives"):
            directory.mkdir()
        (candidates/f"{folder.name}.pyz").write_bytes(result.archive.read_bytes())
        (notes/f"{folder.name}.md").write_bytes(result.proposal.read_bytes())
        with patch.multiple(runner, STATE=root, CANDIDATES=candidates, RESEARCH=notes):
            staged = runner.stage_candidate(folder,parent)
            assert staged["native_skill_expanded"] and staged["workflow_revision"] == runner.sha(skill)
            assert staged["digest"] == data["archive_sha256"]
        proof = runner.last_author_receipt([folder])
        assert (proof["round"],proof["engine"],proof["model"],proof["conversation_id"]) == (folder.name,"agy",model_id,"selected")
        for expected, expanded in ((high_id,True),(model_id,False)):
            try:
                author.author(respond,folder,archive,parent,folder.name,assignment,[],engine="gemini")
            except author.AuthorFailure as exc:
                assert "attest" in str(exc)
            else:
                raise AssertionError("Accepted the wrong response model or missing skill")
        assert runner.last_author_receipt([folder]) == proof
        runner.write(folder / "candidate.json", {"candidate_sha256":data["archive_sha256"]})
        with patch.object(research, "author_receipt", side_effect=AssertionError("re-authored frozen candidate")):
            for engine in ("gemini", "codex"):
                worker = runner.Night(None, "0,4", 1, engine)
                assert research.design(runner, worker, folder, parent, assignment, {}) == data["archive_sha256"]
        assert runner.last_author_receipt([folder]) == proof
        old = root / "round-00089"
        old.mkdir()
        (old / "neon-first.jsonl").write_bytes(result.receipt.with_name("events.jsonl").read_bytes())
        runner.write(old / "neon-current.jsonl", {"event":"init","conversation_id":"selected",
                     "init":{"model":high_id,"expanded_commands":[{"type":"skill","name":"autoresearch"}]}})
        runner.write(old / "native-invocation.json", {"model":model_id,"conversation_id":"selected","log":"neon-current.jsonl"})
        try:
            runner.stage_candidate(old, parent)
        except runner.InvalidTrial as exc:
            assert "requested model" in str(exc)
        else:
            raise AssertionError("An earlier attempt authorized a wrong-model checkpoint")
    gemini.model.cache_clear()

    runner.write(root / "domain-screen.json", {"first_round":folder.name,"after":"round-00188"})
    (root/"round-00188").mkdir()
    runner.write(root / "round-00188/decision.json", {})
    runner.write(folder/"study-plan.json", {"protocol":"seven-domain-v1"})
    with patch.object(runner, "STATE",root), patch.object(campaign, "experiment", return_value="modern") as screen:
        for engine in ("gemini","codex"):
            worker = runner.Night(None,"0,4",1,engine)
            assert worker.experiment(folder) == "modern"
        assert screen.call_count == 2


if __name__ == "__main__":
    with TemporaryDirectory(dir=home_scratch()) as temp:
        check(Path(temp))
        check_development_key(Path(temp))
    print("Verified agy skill, catalog model, selected author, and shared wave dispatch.")
