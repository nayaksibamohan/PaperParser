"""Failures in answer generation must be visible, not swallowed."""
import json
from types import SimpleNamespace

import pytest

from app import openai_client as oc


def _resp(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def test_service_error_is_logged_and_flagged(monkeypatch, caplog):
    def boom(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(oc, "chat_completion_with_fallback", boom)
    with caplog.at_level("ERROR"):
        out = oc.generate_grounded_answer("q", ["ctx"])
    assert out["error"] == "RuntimeError"
    assert out["answer"] == oc.GENERATION_SERVICE_ERROR_MESSAGE
    assert any("generation_call_failed" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("bad", ["not json", None, json.dumps({"nope": 1})])
def test_schema_invalid_twice_is_flagged(monkeypatch, bad):
    calls = []
    monkeypatch.setattr(
        oc, "chat_completion_with_fallback", lambda *a, **k: calls.append(1) or _resp(bad)
    )
    out = oc.generate_grounded_answer("q", ["ctx"])
    assert len(calls) == 2
    assert out["error"] == "schema_invalid"
    assert out["answer"] == oc.GENERATION_SCHEMA_FAILED_MESSAGE


def test_good_answer_has_no_error(monkeypatch):
    monkeypatch.setattr(
        oc,
        "chat_completion_with_fallback",
        lambda *a, **k: _resp(json.dumps({"answer": "hi", "used_blocks": [1]})),
    )
    out = oc.generate_grounded_answer("q", ["ctx"])
    assert "error" not in out and out["answer"] == "hi"


def test_answer_question_skips_citations_and_judge_on_error(monkeypatch):
    from app import generation

    monkeypatch.setattr(
        generation,
        "generate_grounded_answer",
        lambda q, b: {"answer": oc.GENERATION_SERVICE_ERROR_MESSAGE, "used_blocks": [1], "error": "X"},
    )
    monkeypatch.setattr(
        generation, "judge_faithfulness", lambda *a, **k: pytest.fail("judge must not run")
    )
    from tests.test_generation_relevance_gate import make_chunk

    chunk = make_chunk("t", 0.99)
    answer, cites, _tc, faith, _r = generation.answer_question("q", [chunk], None)
    assert answer == oc.GENERATION_SERVICE_ERROR_MESSAGE
    assert cites == [] and faith is None
