"""Exercise the real forward, edit and accounting paths with a cheap deterministic predictor."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchtheweights import engine, models


def test_whisper_original_eval(monkeypatch):
    whisper = "extended-task-19"
    control = "uncached-control"
    for model_id in (whisper, control):
        monkeypatch.setitem(engine.MODELS, model_id, SimpleNamespace(
            dataset_id="fixture", objective="asr", loader="fixture"))
    monkeypatch.setitem(engine.SCORE_INFO, "asr", ("score", "score"))
    monkeypatch.setitem(engine.INPUT_FIELDS, "fixture", ["x"])
    monkeypatch.setattr(models, "build_model", lambda _: torch.nn.Linear(1, 1).eval())
    monkeypatch.setattr(engine, "load_file", lambda _: {"weight": torch.tensor([[2.]]), "bias": torch.zeros(1)})
    monkeypatch.setattr(models, "load_split", lambda *_: {"x": torch.arange(1., 4.), "labels": torch.zeros(3)})
    monkeypatch.setattr(engine.WeightSpaceEngine, "_per_example_score", lambda self, out, data: out)
    monkeypatch.setattr(engine.WeightSpaceEngine, "_eval_summary", lambda self, out, data, s: {"score": s.mean().item()})
    calls = []

    def predict(model, model_id, data):
        calls.append(model_id)
        return model(data["x"][:, None]).flatten()

    monkeypatch.setattr(models, "predict", predict)

    def replay(model_id):
        e = engine.WeightSpaceEngine(dict(model_id=model_id, start_weights="fixture",
                                    limits=dict(max_forward_passes=8, max_edit_fraction=1)))
        replies = []
        call_counts = []

        def evaluate(which, indices):
            summary, arrays = e.forward({"type": "evaluate", "model": which, "examples": indices})
            usage = summary.pop("usage")
            replies.append((summary, usage["forward_passes_used"], usage["edited_params"],
                            {name: value.tobytes() for name, value in arrays.items()}))
            call_counts.append(calls.count(model_id))
            return arrays

        first = evaluate("original", [0, 1])
        first["original_outputs"][:] = -100  # Arrays returned to the caller are mutable.
        e.save_edit("weight", np.array([[4.]], dtype=np.float32))
        both = evaluate("both", {"start": 0, "stop": 2})
        np.testing.assert_array_equal(both["original_outputs"], [2, 4])
        np.testing.assert_array_equal(both["edited_outputs"], [4, 8])
        both["original_outputs"][:] = -200
        evaluate("edited", [0, 1])
        with pytest.raises(engine.ToolError, match="indices"):
            evaluate("original", [0, 3])
        evaluate("original", [1, 0, 1])
        evaluate("original", [0, 1])
        e.set_start({"weight": torch.tensor([[3.]]), "bias": torch.zeros(1)})
        np.testing.assert_array_equal(evaluate("both", [0, 1])["original_outputs"], [3, 6])
        evaluate("original", [0, 1])
        with pytest.raises(ValueError, match="bias: shape"):
            e.set_start({"weight": torch.tensor([[5.]]), "bias": torch.zeros(2)})
        np.testing.assert_array_equal(evaluate("original", [0, 1])["original_outputs"], [5, 10])
        with pytest.raises(engine.ToolError, match="budget exhausted"):
            evaluate("original", [0, 1])
        assert e.forward_passes == len(replies) == 8
        return replies, call_counts

    baseline, baseline_calls = replay(control)
    cached, cached_calls = replay(whisper)
    assert cached == baseline
    assert baseline_calls == [1, 3, 4, 5, 6, 8, 9, 10]
    assert cached_calls == [1, 2, 3, 4, 5, 7, 7, 8]
