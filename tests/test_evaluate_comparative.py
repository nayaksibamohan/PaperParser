"""Tests eval/evaluate_comparative.py's pure comparison logic
(comparative/pairwise evaluation with an order-swap position-bias check),
loaded via importlib the same way the other eval/*.py tests do since eval/
is a script directory, not a package.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"


def _load_module(name: str):
    spec = importlib.util.spec_from_file_location(name, EVAL_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def comparative(monkeypatch):
    module = _load_module("evaluate_comparative")
    # These aren't exercised by the pure-logic tests below (only main()'s
    # CLI path would touch a live Qdrant/OpenAI), but stub them defensively
    # so importing/using the module never accidentally reaches out.
    return module


def test_compare_query_agrees_on_a_wins(monkeypatch, comparative):
    monkeypatch.setattr(comparative, "_answer_with_model", lambda client, model, entry, top_k: f"answer-from-{model}")
    monkeypatch.setattr(
        comparative,
        "judge_comparative",
        lambda question, answer_a, answer_b: (
            {"winner": "a"} if answer_a.endswith("model_a") else {"winner": "b"}
        ),
    )

    result = comparative.compare_query(
        client=object(), model_a="model_a", model_b="model_b", entry={"query": "q", "filename": "f.pdf"}, top_k=5
    )

    assert result["winner"] == "a"
    assert result["position_bias_detected"] is False


def test_compare_query_detects_position_bias_and_reports_tie(monkeypatch, comparative):
    # Both order-swapped calls pick whichever answer was listed FIRST,
    # regardless of content - i.e. pure position bias, not a genuine
    # preference - so the two calls disagree on which model actually won.
    monkeypatch.setattr(comparative, "_answer_with_model", lambda client, model, entry, top_k: f"answer-from-{model}")
    monkeypatch.setattr(comparative, "judge_comparative", lambda question, answer_a, answer_b: {"winner": "a"})

    result = comparative.compare_query(
        client=object(), model_a="model_a", model_b="model_b", entry={"query": "q", "filename": "f.pdf"}, top_k=5
    )

    assert result["position_bias_detected"] is True
    assert result["winner"] == "tie"


def test_compare_query_agrees_on_tie(monkeypatch, comparative):
    monkeypatch.setattr(comparative, "_answer_with_model", lambda client, model, entry, top_k: "same answer")
    monkeypatch.setattr(comparative, "judge_comparative", lambda question, answer_a, answer_b: {"winner": "tie"})

    result = comparative.compare_query(
        client=object(), model_a="model_a", model_b="model_b", entry={"query": "q", "filename": "f.pdf"}, top_k=5
    )

    assert result["winner"] == "tie"
    assert result["position_bias_detected"] is False


def test_compare_query_agrees_on_b_wins(monkeypatch, comparative):
    monkeypatch.setattr(comparative, "_answer_with_model", lambda client, model, entry, top_k: f"answer-from-{model}")

    def fake_judge(question, answer_a, answer_b):
        # Forward call: (a=model_a's answer, b=model_b's answer) -> b wins.
        # Backward call: (a=model_b's answer, b=model_a's answer) -> a wins.
        # Both consistently pick "model_b's answer", so this agrees on B.
        return {"winner": "b"} if answer_a.endswith("model_a") else {"winner": "a"}

    monkeypatch.setattr(comparative, "judge_comparative", fake_judge)

    result = comparative.compare_query(
        client=object(), model_a="model_a", model_b="model_b", entry={"query": "q", "filename": "f.pdf"}, top_k=5
    )

    assert result["winner"] == "b"
    assert result["position_bias_detected"] is False


def test_compare_query_treats_unexpected_winner_label_as_tie(monkeypatch, comparative):
    monkeypatch.setattr(comparative, "_answer_with_model", lambda client, model, entry, top_k: "answer")
    monkeypatch.setattr(comparative, "judge_comparative", lambda question, answer_a, answer_b: {"winner": "banana"})

    result = comparative.compare_query(
        client=object(), model_a="model_a", model_b="model_b", entry={"query": "q", "filename": "f.pdf"}, top_k=5
    )

    assert result["winner"] == "tie"
