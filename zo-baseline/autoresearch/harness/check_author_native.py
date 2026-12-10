"""Exercise the native worker with a disposable capsule and a fake CLI."""

from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory

from home_scratch import configure_home_scratch
from unittest.mock import patch
from zipfile import ZipFile
import json

import author_native as author
from native_workflow import capsule_commit, git


def check_source_citations():
    url = "https://arxiv.org/abs/1512.00809v2"
    for citation in (url, f" <{url}> ", f"[paper]({url})", f"Paper title ({url})",
                     f"Paper title, {url}", f"Paper title, {url}. The candidate adapts this result.", "arXiv:1512.00809v2"):
        assert author.primary_source_url(citation) == url
    assert author.primary_source_url("doi:10.1000/example(1)") == "https://doi.org/10.1000/example(1)"
    for citation in ("local notebook", "relative/paper", "http://example.com/paper",
                     f"{url} https://example.com/paper", f"{url} — alternative https://example.com/paper",
                     f"{url} — or http://example.com/paper", f"{url} trailing unmarked text",
                     "https://user:pass@example.com/paper",
                     "https://["):
        try:
            author.primary_source_url(citation)
        except author.AuthorFailure:
            pass
        else:
            raise AssertionError(f"Accepted ambiguous or invalid primary source {citation!r}")


def check():
    check_source_citations()
    with TemporaryDirectory(dir=configure_home_scratch()) as directory:
        root=Path(directory)
        original, repo = root/"parent.pyz",root/"capsules.git"
        with ZipFile(original,"w") as z:
            z.writestr("__main__.py",'print("reference")\n')
            z.writestr("public_api.py",'# public API\n')
        digest=author.digest(original)
        git(repo,"init","--bare","--template=",str(repo))
        commit=capsule_commit(repo,root,original.read_bytes(),"Sealed score must not reach author.\n","fixture")
        git(repo,"update-ref",f"refs/tags/archive-{digest}",commit)
        answer = {"mechanism":"fixture mechanism","primary_source":"https://arxiv.org/abs/2510.00001",
                  "observed_trace_event":"one public event","predicted_trigger":"observed structure",
                  "intact_control":"return unchanged","call_allocation":"none in this fixture","falsifier":"output mismatch",
                  "local_test":"Verify the unchanged fallback.\n" * 240,"feature_source":"def main(fallback):\n    fallback()\n",
                  "compatible_cases":["task-30"],"max_calls":0}
        excessive = root / "oversized-prose.json"
        excessive.write_text(json.dumps(dict(answer, local_test="é" * (author.MAX_PROPOSAL_TEXT // 2))))
        try:
            author.validate_proposal(excessive, {})
        except author.AuthorFailure as exc:
            assert "proposal prose" in str(exc)
        else:
            raise AssertionError("Accepted oversized UTF-8 proposal prose")
        calls=[]
        guidance="Preregister a quadratic refinement comparison."

        def fake(args, log, *, cwd, env, timeout, check, stdin):
            assert cwd not in calls
            calls.append(cwd)
            assert not (cwd/"proposal.md").exists()
            assert (cwd/".agents/skills/btw-native-author/SKILL.md").is_file()
            assert "--output-schema" in args and "--ignore-user-config" in args and "--json" in args
            assert not any("mcp_servers" in arg for arg in args)
            body=stdin.read()
            assert "public trace present" in body and "HIDDEN_METRIC" not in body and "Sealed score must" not in body
            assert json.dumps({"operator_guidance":guidance})[1:-1] in body
            Path(args[args.index("--output-last-message")+1]).write_text(json.dumps(answer))
            events=[{"type":"thread.started","thread_id":"test-thread"},{"type":"turn.completed","usage":{}}]
            log.write_text("\n".join(map(json.dumps,events)))
            return 0

        def run(launch):
            return author.author(launch,root/"round-00301",original,digest,"round-00301",
                                 {"lane":"specialist","compatible_cases":["task-30"],"operator_guidance":guidance},
                                 [{"observed_trace_event":"public trace present","signed":"HIDDEN_METRIC"}])

        with patch.object(author,"SOURCE_REPO",repo):
            first = run(fake)
            primary = answer["primary_source"]
            answer["primary_source"] = f"[original paper]({primary})"
            second = run(fake)
            assert first.archive.read_bytes()==second.archive.read_bytes()
            assert first.proposal.read_bytes()==second.proposal.read_bytes()
            assert json.loads(second.receipt.read_text())["proposal"]["primary_source"]==primary
            assert json.loads(first.receipt.read_text())["proposal"]["local_test"] == answer["local_test"]
            assert json.loads(first.receipt.read_text())["parent_commit"]==commit
            assert json.loads(first.receipt.read_text())["operator_guidance_sha256"]==sha256(guidance.encode()).hexdigest()
            import subprocess,sys
            output=subprocess.check_output([sys.executable,first.archive],text=True)
            assert output=="reference\n"
            answer["compatible_cases"]=["different"]
            try:
                run(fake)
            except author.AuthorFailure as exc:
                assert "preregistered" in str(exc)
            else:
                raise AssertionError("Author could change input cases")
            answer["compatible_cases"]=["task-30"]

            def forbidden(*args,**kwargs):
                fake(*args,**kwargs)
                with args[1].open("a") as out:
                    out.write('\n{"type":"item.completed","item":{"type":"command_execution"}}\n')
                return 0

            try:
                run(forbidden)
            except author.AuthorFailure:
                pass
            else:
                raise AssertionError("Tool-using author was admitted")
            assert len(list(root.glob("round-00301/native-author/*/solver.pyz")))==2
            assert all(not path.exists() for path in calls)

            original_feature = """import numpy as np
def sample(a, n):
    return a if len(a) <= n else a[np.linspace(0, len(a)-1, n, dtype=int)]
def main(fallback):
    targets = [str(i) for i in range(17)]
    sample(targets, 16)
    return fallback()
"""
            answer["feature_source"] = original_feature
            before = len(calls)
            fixed = run(fake)
            assert len(calls) == before + 1
            receipt = json.loads(fixed.receipt.read_text())
            correction = receipt["feature_correction"]
            assert correction["original_source_sha256"] == author.sha256(original_feature.encode()).hexdigest()
            assert receipt["proposal"]["mechanism"] == answer["mechanism"]
            assert receipt["proposal"]["compatible_cases"] == ["task-30"]
            with ZipFile(fixed.archive) as z:
                source = z.read("_btw_feature_00301.py")
                assert correction["corrected_source_sha256"] == author.sha256(source).hexdigest()
                assert source.partition(b"def main(")[2] == original_feature.encode().partition(b"def main(")[2]
            assert len(list(root.glob("round-00301/native-author/*/solver.pyz"))) == 3
    print("Fresh pinned capsules, structured proposals, exact fallback, and invalid-output/tool failures passed.")


if __name__=="__main__":
    check()
