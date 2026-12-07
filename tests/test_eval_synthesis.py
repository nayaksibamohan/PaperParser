"""Tests for the eval/ tooling's pure/mockable logic, plus app.eval_synthesis
(the reusable QA-synthesis core it and worker.py both call).

eval/ is a script directory, not a package (no __init__.py), so each module
under test there is loaded directly from its file path via importlib rather
than imported normally. app.eval_synthesis and app.tables ARE normal
package modules and are imported directly.
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import eval_synthesis
from app import openai_client
from app.tables import TableAnswer

EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"


def _load_module(name: str):
    spec = importlib.util.spec_from_file_location(name, EVAL_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class FakeCompletions:
    def __init__(self, content: str):
        self._content = content
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content=self._content)
        choice = SimpleNamespace(message=message)
        return SimpleNamespace(choices=[choice], model="gpt-4o-mini-2024-07-18")


class FakeOpenAIClient:
    def __init__(self, content: str):
        self.completions = FakeCompletions(content)
        self.chat = SimpleNamespace(completions=self.completions)


@pytest.fixture
def synth():
    return _load_module("synthesize_eval_set")


@pytest.fixture
def tables_eval():
    return _load_module("evaluate_tables")


@pytest.fixture
def generation_eval():
    return _load_module("evaluate_generation")


def _install_fake_openai(monkeypatch, content: str) -> FakeOpenAIClient:
    fake_client = FakeOpenAIClient(content)
    monkeypatch.setattr(openai_client, "get_openai_client", lambda: fake_client)
    return fake_client


# --- app.eval_synthesis.generate_qa_pairs ----------------------------------


def test_generate_qa_pairs_returns_eval_dataset_shaped_dicts(monkeypatch):
    fake_content = json.dumps(
        {
            "qa_pairs": [
                {"query": "What is X?", "expected_answer_summary": "X is a thing."},
                {"query": "What is Y?", "expected_answer_summary": "Y is another thing."},
            ]
        }
    )
    _install_fake_openai(monkeypatch, fake_content)

    pairs = eval_synthesis.generate_qa_pairs("chunk text here", "Some Paper Title", 4)

    assert len(pairs) == 2
    for pair in pairs:
        assert set(pair.keys()) == {"query", "expected_answer_summary", "filename", "relevant_pages"}
        assert isinstance(pair["query"], str) and pair["query"]
        assert isinstance(pair["expected_answer_summary"], str) and pair["expected_answer_summary"]
        assert pair["relevant_pages"] == [4]
        assert pair["filename"] == "Some Paper Title"


def test_generate_qa_pairs_skips_malformed_items(monkeypatch):
    fake_content = json.dumps(
        {
            "qa_pairs": [
                {"query": "Missing summary"},
                {"expected_answer_summary": "Missing query"},
                {"query": "Q2", "expected_answer_summary": "A2"},
            ]
        }
    )
    _install_fake_openai(monkeypatch, fake_content)

    pairs = eval_synthesis.generate_qa_pairs("chunk text", "Title", 1)

    assert len(pairs) == 1
    assert pairs[0]["query"] == "Q2"


def test_generate_qa_pairs_returns_empty_list_when_no_pairs(monkeypatch):
    _install_fake_openai(monkeypatch, json.dumps({"qa_pairs": []}))
    assert eval_synthesis.generate_qa_pairs("chunk text", "Title", 2) == []


def test_generate_qa_pairs_returns_empty_list_on_call_failure(monkeypatch):
    def explode(prompt):
        raise RuntimeError("boom")

    monkeypatch.setattr(eval_synthesis, "call_qa_synthesis", explode)
    assert eval_synthesis.generate_qa_pairs("chunk text", "Title", 2) == []


# --- app.eval_synthesis.synthesize_for_texts / append_to_eval_dataset ------


def test_synthesize_for_texts_overwrites_filename(monkeypatch):
    monkeypatch.setattr(
        eval_synthesis,
        "generate_qa_pairs",
        lambda text, title, page: [{"query": "q", "expected_answer_summary": "a", "filename": title, "relevant_pages": [page]}],
    )
    items = [("chunk 1", "Paper Title", 1), ("chunk 2", "Paper Title", 2)]
    entries = eval_synthesis.synthesize_for_texts(items, filename="real_file.pdf")

    assert len(entries) == 2
    assert all(e["filename"] == "real_file.pdf" for e in entries)


def test_append_to_eval_dataset_creates_and_appends(tmp_path):
    dataset_path = tmp_path / "eval_dataset.json"
    added = eval_synthesis.append_to_eval_dataset([{"query": "q1"}], dataset_path=str(dataset_path))
    assert added == 1
    assert json.loads(dataset_path.read_text()) == [{"query": "q1"}]

    added_again = eval_synthesis.append_to_eval_dataset([{"query": "q2"}], dataset_path=str(dataset_path))
    assert added_again == 1
    assert json.loads(dataset_path.read_text()) == [{"query": "q1"}, {"query": "q2"}]


def test_append_to_eval_dataset_noop_on_empty(tmp_path):
    dataset_path = tmp_path / "eval_dataset.json"
    added = eval_synthesis.append_to_eval_dataset([], dataset_path=str(dataset_path))
    assert added == 0
    assert not dataset_path.exists()


def test_synthesize_and_append_for_paper_samples_and_appends(tmp_path, monkeypatch):
    dataset_path = tmp_path / "eval_dataset.json"
    monkeypatch.setattr(eval_synthesis, "DEFAULT_EVAL_DATASET_PATH", str(dataset_path))
    import dataclasses

    patched = dataclasses.replace(eval_synthesis.settings, eval_synthesis_samples_per_paper=2)
    monkeypatch.setattr(eval_synthesis, "settings", patched)
    monkeypatch.setattr(
        eval_synthesis,
        "synthesize_for_texts",
        lambda items, filename=None: [{"query": f"q{i}", "filename": filename} for i in range(len(items))],
    )
    monkeypatch.setattr(
        eval_synthesis, "append_to_eval_dataset", lambda entries, dataset_path=None: len(entries)
    )

    chunks = [{"child_text": f"text {i}", "page_number": i} for i in range(5)]
    added = eval_synthesis.synthesize_and_append_for_paper("paper.pdf", "Paper Title", chunks)

    assert added == 2  # capped by eval_synthesis_samples_per_paper


def test_synthesize_and_append_for_paper_noop_on_no_chunks():
    assert eval_synthesis.synthesize_and_append_for_paper("paper.pdf", "Paper Title", []) == 0


# --- synthesize_eval_set scroll/group helpers -----------------------------


def test_scroll_all_points_paginated_until_offset_none(synth):
    class FakeClient:
        def __init__(self):
            self.calls = 0

        def scroll(self, collection_name, with_payload, limit, offset):
            self.calls += 1
            if offset is None:
                return [SimpleNamespace(payload={"filename": "a.pdf"})], "cursor-1"
            return [SimpleNamespace(payload={"filename": "b.pdf"})], None

    client = FakeClient()
    points = synth._scroll_all_points(client, "collection", batch_size=10)

    assert points == [{"filename": "a.pdf"}, {"filename": "b.pdf"}]
    assert client.calls == 2


def test_scroll_all_points_skips_empty_payloads(synth):
    class FakeClient:
        def scroll(self, collection_name, with_payload, limit, offset):
            return [SimpleNamespace(payload=None), SimpleNamespace(payload={"filename": "a.pdf"})], None

    points = synth._scroll_all_points(FakeClient(), "collection", batch_size=10)
    assert points == [{"filename": "a.pdf"}]


def test_group_by_filename(synth):
    payloads = [
        {"filename": "a.pdf", "x": 1},
        {"filename": "b.pdf", "x": 2},
        {"filename": "a.pdf", "x": 3},
    ]
    grouped = synth._group_by_filename(payloads)

    assert set(grouped.keys()) == {"a.pdf", "b.pdf"}
    assert len(grouped["a.pdf"]) == 2
    assert len(grouped["b.pdf"]) == 1


def test_synthesize_for_collection_uses_shared_synthesis_core(synth, monkeypatch):
    class FakeClient:
        def scroll(self, collection_name, with_payload, limit, offset):
            if offset is None:
                return [SimpleNamespace(payload={"filename": "a.pdf", "child_text": "t1", "paper_title": "A", "page_number": 1})], None
            return [], None

    monkeypatch.setattr(
        synth,
        "synthesize_for_texts",
        lambda items, filename=None: [{"query": "q", "filename": filename}],
    )

    entries = synth.synthesize_for_collection(FakeClient(), "collection", samples_per_paper=5, batch_size=10, seed=1)
    assert entries == [{"query": "q", "filename": "a.pdf"}]


# --- evaluate_tables.evaluate_case (now via diagnose_table_query) ---------


def test_evaluate_case_passes_when_rows_returned(tables_eval, monkeypatch):
    fake_answer = TableAnswer(sql="SELECT 1", columns=["n"], rows=[(1,), (2,)], source_tables=["table_x"])
    monkeypatch.setattr(
        tables_eval, "diagnose_table_query", lambda q, filenames=None: {"status": "ok", "table_answer": fake_answer, "sql": fake_answer.sql}
    )

    result = tables_eval.evaluate_case({"question": "q", "filenames": ["sample.pdf"], "expect_non_empty": True})

    assert result["status"] == "ok"
    assert result["sql_generated"] is True
    assert result["executed_ok"] is True
    assert result["row_count"] == 2
    assert result["passed"] is True


def test_evaluate_case_fails_when_no_schemas(tables_eval, monkeypatch):
    monkeypatch.setattr(
        tables_eval, "diagnose_table_query", lambda q, filenames=None: {"status": "no_schemas", "table_answer": None, "sql": None}
    )

    result = tables_eval.evaluate_case({"question": "q", "filenames": ["sample.pdf"], "expect_non_empty": True})

    assert result["status"] == "no_schemas"
    assert result["sql_generated"] is False
    assert result["executed_ok"] is False
    assert result["passed"] is False


def test_evaluate_case_distinguishes_invalid_sql_from_no_schemas(tables_eval, monkeypatch):
    monkeypatch.setattr(
        tables_eval,
        "diagnose_table_query",
        lambda q, filenames=None: {"status": "invalid_sql", "table_answer": None, "sql": "DROP TABLE x"},
    )

    result = tables_eval.evaluate_case({"question": "q", "filenames": ["sample.pdf"], "expect_non_empty": True})

    # sql_generated is True here (a query WAS generated, twice - the second
    # # rejected too), unlike no_schemas - this is exactly the distinction the
    # # old tautological executed_ok == sql_generated implementation couldn't make.
    assert result["status"] == "invalid_sql"
    assert result["sql_generated"] is True
    assert result["executed_ok"] is False
    assert result["passed"] is False


def test_evaluate_case_fails_when_expected_non_empty_but_zero_rows(tables_eval, monkeypatch):
    fake_answer = TableAnswer(sql="SELECT 1 WHERE FALSE", columns=["n"], rows=[], source_tables=[])
    monkeypatch.setattr(
        tables_eval, "diagnose_table_query", lambda q, filenames=None: {"status": "ok", "table_answer": fake_answer, "sql": fake_answer.sql}
    )

    result = tables_eval.evaluate_case({"question": "q", "filenames": ["sample.pdf"], "expect_non_empty": True})

    assert result["passed"] is False


# --- evaluate_generation.evaluate_query (now delegates to answer_question) -


def test_evaluate_query_always_reranks_and_reports_faithfulness(generation_eval, monkeypatch):
    chunks = [SimpleNamespace(child_id=f"c{i}", text=f"text {i}") for i in range(3)]
    monkeypatch.setattr(generation_eval, "hybrid_search", lambda *a, **k: chunks)

    rerank_calls = {}

    def fake_rerank(query, candidates, top_k=None):
        rerank_calls["called"] = True
        rerank_calls["top_k"] = top_k
        return candidates[:top_k]

    monkeypatch.setattr(generation_eval, "rerank_fn", fake_rerank)
    monkeypatch.setattr(generation_eval, "answer_from_tables", lambda *a, **k: None)

    citation = SimpleNamespace(page_number=4)
    monkeypatch.setattr(
        generation_eval, "answer_question", lambda *a, **k: ("X is a database.", [citation], None, "yes", "block 1 says so")
    )

    result = generation_eval.evaluate_query(
        client=object(), entry={"query": "q", "filename": "sample.pdf", "relevant_pages": [4]}, top_k=2
    )

    assert rerank_calls["called"] is True
    assert rerank_calls["top_k"] == 2
    assert result["faithful"] == "yes"
    assert result["citation_count"] == 1
    assert result["citation_accuracy"] == 1.0


def test_evaluate_query_citation_accuracy_none_without_relevant_pages(generation_eval, monkeypatch):
    monkeypatch.setattr(generation_eval, "hybrid_search", lambda *a, **k: [])
    monkeypatch.setattr(generation_eval, "rerank_fn", lambda query, candidates, top_k=None: candidates)
    monkeypatch.setattr(generation_eval, "answer_from_tables", lambda *a, **k: None)
    monkeypatch.setattr(generation_eval, "answer_question", lambda *a, **k: ("not found", [], None, None, ""))

    result = generation_eval.evaluate_query(client=object(), entry={"query": "q", "filename": "sample.pdf"}, top_k=5)

    assert result["faithful"] is None
    assert result["citation_accuracy"] is None


def test_evaluate_query_citation_accuracy_partial_when_some_citations_off_page(generation_eval, monkeypatch):
    monkeypatch.setattr(generation_eval, "hybrid_search", lambda *a, **k: [])
    monkeypatch.setattr(generation_eval, "rerank_fn", lambda query, candidates, top_k=None: candidates)
    monkeypatch.setattr(generation_eval, "answer_from_tables", lambda *a, **k: None)

    citations = [SimpleNamespace(page_number=7), SimpleNamespace(page_number=99)]
    monkeypatch.setattr(generation_eval, "answer_question", lambda *a, **k: ("answer", citations, None, "yes", ""))

    result = generation_eval.evaluate_query(
        client=object(), entry={"query": "q", "filename": "sample.pdf", "relevant_pages": [7, 8]}, top_k=5
    )

    assert result["citation_accuracy"] == 0.5
