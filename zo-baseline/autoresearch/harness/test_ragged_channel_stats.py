from contextlib import nullcontext

import numpy as np
import pytest
import torch

from benchtheweights import models
from benchtheweights.engine import WeightSpaceEngine


class SpeechBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv1d(1, 2, 1)
        self.linear = torch.nn.Linear(2, 3)

    def forward(self, x):
        return self.linear(self.conv(x).transpose(1, 2))


@pytest.mark.parametrize("lengths", [(10047, 18879, 10047), (7, 3, 1), (1, 5), (5, 5)])
def test_channel_stats_unequal_utterances(monkeypatch, lengths):
    torch.manual_seed(376)
    model = SpeechBlock().eval()
    waves = [torch.randn(1, 1, length) for length in lengths]
    engine = object.__new__(WeightSpaceEngine)
    engine.model_id = "test-speech"
    engine.objective = "asr"
    engine.model = model
    engine._modules = dict(model.named_modules())
    engine._weights = lambda _: nullcontext()
    engine.dev = waves
    engine._examples = lambda request: torch.tensor(request["examples"])
    engine._subset = lambda data, idx: [data[i] for i in idx]
    monkeypatch.setitem(models.BATCH_SIZE, engine.objective, 1)
    monkeypatch.setattr(models, "num_examples", len)
    monkeypatch.setattr(models, "model_inputs", lambda _, data, idx: data[idx][0])
    monkeypatch.setattr(models, "forward", lambda _, model, wave: model(wave))
    req = {"modules": ["conv", "linear"], "outputs": False, "module_inputs": True}
    with torch.no_grad():
        _, stats = engine._read({**req, "examples": list(range(len(waves))), "reduce": "channel_stats"}, None)
        raw = [engine._read({**req, "examples": [i]}, None)[1] for i in range(len(waves))]
    for key in ("conv:in", "conv:out", "linear:in", "linear:out"):
        parts = [row[key].reshape(-1, row[key].shape[-1]).astype("float64") for row in raw]
        width = max(part.shape[-1] for part in parts)
        padded = np.concatenate([np.pad(part, ((0, 0), (0, width-part.shape[-1])), constant_values=np.nan)
                                 for part in parts])
        np.testing.assert_allclose(stats[key + ":mean"], np.nanmean(padded, axis=0), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(stats[key + ":var"], np.nanvar(padded, axis=0), rtol=1e-5, atol=1e-6)
