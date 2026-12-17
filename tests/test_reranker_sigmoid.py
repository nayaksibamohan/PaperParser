import dataclasses
import math
from types import SimpleNamespace

import torch

from app import reranker
from app.reranker import _maybe_quantize, _sigmoid, rerank_with_model
from app.retrieval import RetrievedChunk


def test_sigmoid_of_zero_is_half():
    assert _sigmoid(0.0) == 0.5


def test_sigmoid_is_bounded_between_zero_and_one():
    for x in [-1000.0, -10.0, -1.0, 0.0, 1.0, 10.0, 1000.0]:
        value = _sigmoid(x)
        assert 0.0 <= value <= 1.0


def test_sigmoid_monotonically_increasing():
    xs = [-5.0, -1.0, 0.0, 1.0, 5.0]
    values = [_sigmoid(x) for x in xs]
    assert values == sorted(values)


def test_sigmoid_does_not_overflow_on_extreme_values():
    # math.exp(-x) for very large x would raise OverflowError with a naive
    # implementation; the stable form must not.
    assert _sigmoid(1000.0) == 1.0
    assert _sigmoid(-1000.0) == 0.0


def test_sigmoid_matches_reference_formula_for_moderate_values():
    for x in [-3.0, -0.5, 0.5, 3.0]:
        expected = 1.0 / (1.0 + math.exp(-x))
        assert abs(_sigmoid(x) - expected) < 1e-9


# --- Reranker quantization (int8, CPU inference) -----------------------------


class _TinyContainer(torch.nn.Module):
    """"torch.quantization.quantize_dynamic replaces nn.Linear *children*
    found while traversing a container module - a bare standalone nn.Linear
    with no parent has nothing to swap it within. This mirrors the real
    shape (CrossEncoder.model is a transformer with nested Linear layers)
    closely enough to actually exercise quantization, unlike a bare Linear."""

    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(4, 4)

    def forward(self, x):
        return self.fc(x)


def _fake_cross_encoder(device="cpu"):
    return SimpleNamespace(model=_TinyContainer(), device=device)


def test_quantize_disabled_returns_model_unchanged(monkeypatch):
    disabled = dataclasses.replace(reranker.settings, rerank_quantize=False)
    monkeypatch.setattr(reranker, "settings", disabled)

    fake_model = _fake_cross_encoder()
    original_linear = fake_model.model
    result = _maybe_quantize(fake_model)

    assert result is fake_model
    assert result.model is original_linear


def test_quantize_enabled_replaces_linear_layers_on_cpu(monkeypatch):
    enabled = dataclasses.replace(reranker.settings, rerank_quantize=True)
    monkeypatch.setattr(reranker, "settings", enabled)

    fake_model = _fake_cross_encoder(device="cpu")
    original_linear = fake_model.model
    result = _maybe_quantize(fake_model)

    assert result is fake_model
    # Quantized in place: replacing model.model is what broke predict() on
    # sentence-transformers 5.x (see app.reranker._maybe_quantize).
    assert result.model is original_linear
    # torch's quantized Linear class path has been migrating (torch.nn.quantized
    # -> torch.ao.nn.quantized) across releases, so assert on the observable
    # effect - the fc child is no longer a plain nn.Linear - rather than
    # pinning to one specific quantized class path.
    assert type(result.model.fc) is not torch.nn.Linear


def test_quantize_skips_non_cpu_device(monkeypatch):
    enabled = dataclasses.replace(reranker.settings, rerank_quantize=True)
    monkeypatch.setattr(reranker, "settings", enabled)

    fake_model = _fake_cross_encoder(device="cuda:0")
    original_linear = fake_model.model
    result = _maybe_quantize(fake_model)

    assert result.model is original_linear


def test_quantize_failure_falls_back_to_unquantized_model(monkeypatch):
    enabled = dataclasses.replace(reranker.settings, rerank_quantize=True)
    monkeypatch.setattr(reranker, "settings", enabled)

    class ExplodingModel:
        device = "cpu"

        @property
        def model(self):
            raise RuntimeError("boom")

    fake_model = ExplodingModel()
    result = _maybe_quantize(fake_model)
    assert result is fake_model


# --- rerank_with_model (comparative evaluation: two models side by side) -------


def _make_chunk(text: str, child_id: str) -> RetrievedChunk:
    return RetrievedChunk(
        child_id=child_id,
        parent_id="p1",
        text=text,
        parent_text=text,
        paper_title="T",
        filename="paper.pdf",
        page_number=1,
        tools=[],
        technologies=[],
        strategies=[],
        score=0.0,
    )


class _FakeScoringModel:
    """Stands in for a CrossEncoder: predict() returns a fixed score per
    input pair index, so tests can control ranking order deterministically
    without loading a real model."""

    def __init__(self, scores):
        self._scores = scores

    def predict(self, pairs):
        return list(self._scores[: len(pairs)])


def test_rerank_with_model_orders_by_descending_score():
    model = _FakeScoringModel([0.1, 5.0, 2.0])
    candidates = [_make_chunk("low", "a"), _make_chunk("high", "b"), _make_chunk("mid", "c")]

    result = rerank_with_model(model, "query", candidates)

    assert [c.child_id for c in result] == ["b", "c", "a"]


def test_rerank_with_model_applies_sigmoid_to_scores():
    model = _FakeScoringModel([0.0])
    result = rerank_with_model(model, "query", [_make_chunk("x", "a")])
    assert result[0].score == 0.5


def test_rerank_with_model_respects_top_k():
    model = _FakeScoringModel([1.0, 2.0, 3.0])
    candidates = [_make_chunk("a", "a"), _make_chunk("b", "b"), _make_chunk("c", "c")]
    result = rerank_with_model(model, "query", candidates, top_k=2)
    assert len(result) == 2
    assert [c.child_id for c in result] == ["c", "b"]


def test_rerank_with_model_returns_empty_for_no_candidates():
    assert rerank_with_model(_FakeScoringModel([]), "query", []) == []


def test_rerank_delegates_to_rerank_with_model_using_the_singleton(monkeypatch):
    fake_model = _FakeScoringModel([1.0, 2.0])
    monkeypatch.setattr(reranker, "get_reranker", lambda: fake_model)

    candidates = [_make_chunk("a", "a"), _make_chunk("b", "b")]
    result = reranker.rerank("query", candidates)

    assert [c.child_id for c in result] == ["b", "a"]
