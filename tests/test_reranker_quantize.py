"""_maybe_quantize must quantize in place and keep the model's own structure,
for both CrossEncoder layouts: an nn.Module itself (sentence-transformers 5.x)
or a plain object holding the HF model in .model (3.x)."""
import dataclasses

import torch

from app import reranker


class _ModuleCrossEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.device = "cpu"
        self.wrapper = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 1))


class _PlainCrossEncoder:
    def __init__(self):
        self.device = "cpu"
        self.model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 1))


def _quantized_linears(module):
    return sum(isinstance(m, torch.ao.nn.quantized.dynamic.Linear) for m in module.modules())


def _enable(monkeypatch):
    monkeypatch.setattr(reranker, "settings", dataclasses.replace(reranker.settings, rerank_quantize=True))


def test_module_layout_quantized_in_place(monkeypatch):
    _enable(monkeypatch)
    model = _ModuleCrossEncoder()
    wrapper = model.wrapper
    assert reranker._maybe_quantize(model) is model
    assert model.wrapper is wrapper  # structure untouched, only Linear layers swapped
    assert _quantized_linears(model) == 2


def test_plain_layout_quantized_in_place(monkeypatch):
    _enable(monkeypatch)
    model = _PlainCrossEncoder()
    inner = model.model
    assert reranker._maybe_quantize(model) is model
    assert model.model is inner
    assert _quantized_linears(model.model) == 2
