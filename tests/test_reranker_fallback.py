"""A quantized reranker that loads but crashes on predict() must fall back."""
import dataclasses

from app import reranker


class _Model:
    instances = []

    def __init__(self, model_id):
        self.broken = False
        self.device = "cpu"
        _Model.instances.append(self)

    def predict(self, pairs):
        if self.broken:
            raise TypeError("list indices must be integers or slices, not tuple")
        return [0.0 for _ in pairs]


def _setup(monkeypatch, quantize=True):
    _Model.instances = []
    monkeypatch.setattr(reranker, "CrossEncoder", _Model)
    monkeypatch.setattr(reranker, "settings", dataclasses.replace(reranker.settings, rerank_quantize=quantize))


def test_broken_quantized_model_is_replaced_by_unquantized(monkeypatch):
    _setup(monkeypatch)

    def fake_quantize(model):
        model.broken = True
        return model

    monkeypatch.setattr(reranker, "_maybe_quantize", fake_quantize)
    model = reranker._load_working_model("m")
    assert len(_Model.instances) == 2
    assert model is _Model.instances[1] and not model.broken
    assert model.predict([("q", "p")]) == [0.0]


def test_working_quantized_model_is_kept(monkeypatch):
    _setup(monkeypatch)
    monkeypatch.setattr(reranker, "_maybe_quantize", lambda m: m)
    model = reranker._load_working_model("m")
    assert len(_Model.instances) == 1 and model is _Model.instances[0]


def test_quantization_off_skips_check(monkeypatch):
    _setup(monkeypatch, quantize=False)
    monkeypatch.setattr(reranker, "_maybe_quantize", lambda m: m)
    reranker._load_working_model("m")
    assert len(_Model.instances) == 1
