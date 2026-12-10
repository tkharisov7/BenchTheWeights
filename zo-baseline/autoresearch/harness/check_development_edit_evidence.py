"""CPU regression for the development-only evaluator's scored-patch attestation."""
from importlib.util import spec_from_file_location, module_from_spec
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from home_scratch import configure_home_scratch
from types import SimpleNamespace

import numpy as np
import torch

from btw42_edit_evidence import credited_edit, scored_edit_digests
from btw42_shared_episode import patch_digest


source = Path(sys.argv[1])
spec = spec_from_file_location("run_common_attested", source)
evaluator = module_from_spec(spec)
spec.loader.exec_module(evaluator)

indices = np.array([4, 6], dtype=np.int32)
values = np.array([-1.25, 3], dtype=np.float16)
claim = patch_digest({"layer.weight": (indices, values)})
final = evaluator.signed_patch_digest({})
delta = {"layer.weight::idx": torch.from_numpy(indices.astype(np.int64)),
         "layer.weight::val": torch.from_numpy(values)}
calls = []


def active_patch():
    calls.append(None)
    return delta


def row(kind="evaluate", model="both", changed=2, ok=True):
    request = {"type": kind}
    if model is not None:
        request["model"] = model
    return dict(command="forward", ok=ok, usage=dict(edited_params=changed),
                request=dict(request=request,
                             summary=dict(paired={"difference_edited_minus_original": 0.0}, edited={"score": .5})))


with TemporaryDirectory(dir=configure_home_scratch()) as name:
    trial = Path(name)
    logger = object.__new__(evaluator.DevelopmentBackend)
    logger.log_path = trial / "tool_log.jsonl"
    logger.engine = SimpleNamespace(delta=active_patch)
    for record in (row(model="original"), row(kind="read"), row(ok=False), row(changed=0),
                   row(), row(model="edited"), row(model=None), {"command": "drop_edit", "ok": True}):
        logger.log(record)
    rows = [json.loads(text) for text in logger.log_path.read_text().splitlines()]
    assert len(calls) == 3
    assert [x.get("active_edit_sha256") for x in rows] == [None, None, None, None, claim, claim, claim, None]
    assert scored_edit_digests(trial, final) == {claim}
    assert credited_edit(dict(hypothesis_tested=True, proposal_sha256=claim, final_edit_sha256=final), trial) == claim
    for record in rows:
        record.pop("active_edit_sha256", None)
    logger.log_path.write_text("".join(json.dumps(record) + "\n" for record in rows))
    assert not scored_edit_digests(trial, final), "Legacy logs cannot prove the identity of a reverted proposal"

print("Matched trusted patch digest at charged edited-only and paired evaluations, including a reverted edit.")
