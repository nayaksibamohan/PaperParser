import dataclasses

import pytest

from app import generation
from app.retrieval import RetrievedChunk
from app.tables import TableAnswer


def make_chunk(text: str, score: float, child_id: str = "child_1") -> RetrievedChunk:
    return RetrievedChunk(
        child_id=child_id,
        parent_id="parent_1",
        text=text,
        parent_text=text,
        paper_title="Some Paper",
        filename="paper.pdf",
        page_number=3,
        tools=[],
        technologies=[],
        strategies=[],
        score=score,
    )


@pytest.fixture(autouse=True)
def disable_faithfulness_judge_by_default(monkeypatch):
    """Most of these tests exercise the relevance-threshold gate, not the
    faithfulness judge; disabling it here keeps them from making a real
    network call. Tests that specifically test judging re-enable it and
    monkeypatch judge_faithfulness directly."""
    disabled = dataclasses.replace(generation.settings, enable_faithfulness_judge=False)
    monkeypatch.setattr(generation, "settings", disabled)


def test_all_chunks_below_threshold_returns_not_found(monkeypatch):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("generate_grounded_answer should not be called when nothing clears the threshold")

    monkeypatch.setattr(generation, "generate_grounded_answer", fail_if_called)

    chunks = [make_chunk("irrelevant text", 0.2), make_chunk("also irrelevant", 0.5)]
    answer, citations, table_citation, faithfulness, reasoning = generation.answer_question(
        "What is X?", chunks, None, relevance_threshold=0.75
    )

    assert answer == generation.NOT_FOUND_MESSAGE
    assert citations == []
    assert table_citation is None
    assert faithfulness is None
    assert reasoning == ""


def test_chunks_above_threshold_are_kept_and_answered(monkeypatch):
    captured = {}

    def fake_generate(question, context_blocks):
        captured["context_blocks"] = context_blocks
        return {"reasoning": "block 1 directly describes X.", "answer": "X is a database.", "used_blocks": [1]}

    monkeypatch.setattr(generation, "generate_grounded_answer", fake_generate)

    relevant = make_chunk("X is a distributed database.", 0.9, child_id="relevant")
    irrelevant = make_chunk("Unrelated content about weather.", 0.3, child_id="irrelevant")
    answer, citations, table_citation, faithfulness, reasoning = generation.answer_question(
        "What is X?", [relevant, irrelevant], None, relevance_threshold=0.75
    )

    assert answer == "X is a database."
    assert len(citations) == 1
    assert citations[0].chunk_id == "relevant"
    assert captured["context_blocks"] == ["X is a distributed database."]
    assert faithfulness is None
    assert reasoning == "block 1 directly describes X."


def test_reasoning_defaults_to_empty_string_when_model_omits_it(monkeypatch):
    # generate_grounded_answer's own schema defaults "reasoning" to "" (see
    # app.openai_client.GroundedAnswer), but answer_question shouldn't crash
    # or KeyError even if a caller/test stub omits the field entirely.
    monkeypatch.setattr(generation, "generate_grounded_answer", lambda q, c: {"answer": "ok", "used_blocks": [1]})
    chunk = make_chunk("some context", 0.9)
    answer, citations, _table_citation, _faithfulness, reasoning = generation.answer_question(
        "q", [chunk], None, relevance_threshold=0.75
    )
    assert reasoning == ""


def test_exact_threshold_score_is_kept_not_dropped(monkeypatch):
    monkeypatch.setattr(generation, "generate_grounded_answer", lambda q, c: {"answer": "ok", "used_blocks": [1]})
    chunk = make_chunk("borderline", 0.75)
    answer, citations, _, _, _ = generation.answer_question("q", [chunk], None, relevance_threshold=0.75)
    assert answer == "ok"
    assert len(citations) == 1


def test_table_answer_alone_still_produces_answer_when_chunks_filtered_out(monkeypatch):
    monkeypatch.setattr(
        generation, "generate_grounded_answer", lambda q, c: {"answer": "42 rows.", "used_blocks": [1]}
    )
    table_answer = TableAnswer(sql="SELECT 1", columns=["n"], rows=[(42,)], source_tables=["table_abc"])
    low_score_chunk = make_chunk("irrelevant", 0.1)

    answer, citations, table_citation, _, _ = generation.answer_question(
        "how many rows?", [low_score_chunk], table_answer, relevance_threshold=0.75
    )

    assert answer == "42 rows."
    assert table_citation is not None
    assert table_citation.sql == "SELECT 1"


def test_no_chunks_and_no_table_returns_not_found():
    answer, citations, table_citation, faithfulness, reasoning = generation.answer_question(
        "q", [], None, relevance_threshold=0.75
    )
    assert answer == generation.NOT_FOUND_MESSAGE
    assert citations == []
    assert table_citation is None
    assert faithfulness is None
    assert reasoning == ""


def test_default_threshold_comes_from_settings(monkeypatch):
    # Settings is a frozen dataclass, so patch via dataclasses.replace.
    patched = dataclasses.replace(generation.settings, relevance_score_threshold=0.9, enable_faithfulness_judge=False)
    monkeypatch.setattr(generation, "settings", patched)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("should not answer: 0.8 < patched threshold of 0.9")

    monkeypatch.setattr(generation, "generate_grounded_answer", fail_if_called)

    chunk = make_chunk("borderline relevance", 0.8)
    answer, citations, _, _, _ = generation.answer_question("q", [chunk], None)
    assert answer == generation.NOT_FOUND_MESSAGE


# --- Faithfulness judge gating ---


def test_faithful_answer_is_returned_unchanged(monkeypatch):
    enabled = dataclasses.replace(generation.settings, enable_faithfulness_judge=True)
    monkeypatch.setattr(generation, "settings", enabled)
    monkeypatch.setattr(generation, "generate_grounded_answer", lambda q, c: {"answer": "X is a database.", "used_blocks": [1]})
    monkeypatch.setattr(generation, "judge_faithfulness", lambda answer, blocks: {"faithful": "yes", "explanation": "ok"})

    chunk = make_chunk("X is a distributed database.", 0.9)
    answer, citations, _, faithfulness, _ = generation.answer_question("What is X?", [chunk], None, relevance_threshold=0.75)

    assert answer == "X is a database."
    assert faithfulness == "yes"


def test_unfaithful_answer_is_withheld(monkeypatch):
    enabled = dataclasses.replace(generation.settings, enable_faithfulness_judge=True)
    monkeypatch.setattr(generation, "settings", enabled)
    monkeypatch.setattr(generation, "generate_grounded_answer", lambda q, c: {"answer": "X invented a time machine.", "used_blocks": [1]})
    monkeypatch.setattr(generation, "judge_faithfulness", lambda answer, blocks: {"faithful": "no", "explanation": "not in context"})

    chunk = make_chunk("X is a distributed database.", 0.9)
    answer, citations, _, faithfulness, _ = generation.answer_question("What is X?", [chunk], None, relevance_threshold=0.75)

    assert answer == generation.FAITHFULNESS_CHECK_FAILED_MESSAGE
    assert faithfulness == "no"
    # Citations are still returned so the user can verify the source directly.
    assert len(citations) == 1


def test_partially_faithful_answer_is_kept_but_flagged(monkeypatch):
    enabled = dataclasses.replace(generation.settings, enable_faithfulness_judge=True)
    monkeypatch.setattr(generation, "settings", enabled)
    monkeypatch.setattr(generation, "generate_grounded_answer", lambda q, c: {"answer": "X is a database from 2018.", "used_blocks": [1]})
    monkeypatch.setattr(generation, "judge_faithfulness", lambda answer, blocks: {"faithful": "partially", "explanation": "date not in context"})

    chunk = make_chunk("X is a distributed database.", 0.9)
    answer, citations, _, faithfulness, _ = generation.answer_question("What is X?", [chunk], None, relevance_threshold=0.75)

    assert answer == "X is a database from 2018."
    assert faithfulness == "partially"


def test_judge_failure_does_not_crash_answer_question(monkeypatch):
    enabled = dataclasses.replace(generation.settings, enable_faithfulness_judge=True)
    monkeypatch.setattr(generation, "settings", enabled)
    monkeypatch.setattr(generation, "generate_grounded_answer", lambda q, c: {"answer": "X is a database.", "used_blocks": [1]})

    def raise_error(answer, blocks):
        raise RuntimeError("judge unavailable")

    monkeypatch.setattr(generation, "judge_faithfulness", raise_error)

    chunk = make_chunk("X is a distributed database.", 0.9)
    answer, citations, _, faithfulness, _ = generation.answer_question("What is X?", [chunk], None, relevance_threshold=0.75)

    assert answer == "X is a database."
    assert faithfulness is None
