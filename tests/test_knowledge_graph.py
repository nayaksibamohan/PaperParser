import dataclasses
from types import SimpleNamespace

from app import knowledge_graph
from app.knowledge_graph import (
    delete_graph_for_paper,
    extract_relations_for_paper,
    query_graph,
    register_relations_for_paper,
)


def _use_tmp_duckdb(tmp_path, monkeypatch):
    db_path = str(tmp_path / "tables.duckdb")
    patched = dataclasses.replace(knowledge_graph.settings, duckdb_path=db_path)
    monkeypatch.setattr(knowledge_graph, "settings", patched)


def _sample_relations():
    return [
        {"relation": "uses", "target_entity": "bert", "target_entity_type": "model", "page_number": 2},
        {"relation": "evaluates_on", "target_entity": "squad", "target_entity_type": "dataset", "page_number": 4},
    ]


def test_register_and_query_graph_round_trip(tmp_path, monkeypatch):
    _use_tmp_duckdb(tmp_path, monkeypatch)
    register_relations_for_paper("paper.pdf", "A Paper", _sample_relations())

    monkeypatch.setattr(
        knowledge_graph, "parse_graph_query", lambda question: {"target_entity": "bert", "relation": "uses"}
    )
    answer = query_graph("which papers use BERT?")

    assert answer is not None
    assert answer.target_entity == "bert"
    assert answer.relation == "uses"
    assert [m.filename for m in answer.matches] == ["paper.pdf"]
    assert answer.matches[0].paper_title == "A Paper"
    assert answer.matches[0].page_number == 2


def test_query_graph_matches_substring_case_insensitively(tmp_path, monkeypatch):
    _use_tmp_duckdb(tmp_path, monkeypatch)
    register_relations_for_paper("paper.pdf", "A Paper", _sample_relations())

    monkeypatch.setattr(
        knowledge_graph, "parse_graph_query", lambda question: {"target_entity": "BERT", "relation": None}
    )
    answer = query_graph("does anything use bert-large?")

    assert answer is not None
    assert len(answer.matches) == 1


def test_query_graph_returns_none_when_no_entity_recognized(tmp_path, monkeypatch):
    _use_tmp_duckdb(tmp_path, monkeypatch)
    register_relations_for_paper("paper.pdf", "A Paper", _sample_relations())

    monkeypatch.setattr(knowledge_graph, "parse_graph_query", lambda question: {"target_entity": "", "relation": None})
    assert query_graph("what's the weather?") is None


def test_query_graph_returns_none_when_nothing_ingested_yet(tmp_path, monkeypatch):
    db_path = str(tmp_path / "does_not_exist.duckdb")
    patched = dataclasses.replace(knowledge_graph.settings, duckdb_path=db_path)
    monkeypatch.setattr(knowledge_graph, "settings", patched)
    monkeypatch.setattr(
        knowledge_graph, "parse_graph_query", lambda question: {"target_entity": "bert", "relation": None}
    )

    assert query_graph("which papers use BERT?") is None


def test_query_graph_returns_none_when_no_match(tmp_path, monkeypatch):
    _use_tmp_duckdb(tmp_path, monkeypatch)
    register_relations_for_paper("paper.pdf", "A Paper", _sample_relations())

    monkeypatch.setattr(
        knowledge_graph, "parse_graph_query", lambda question: {"target_entity": "gpt-4", "relation": None}
    )
    assert query_graph("which papers use GPT-4?") is None


def test_query_graph_filters_by_filenames(tmp_path, monkeypatch):
    _use_tmp_duckdb(tmp_path, monkeypatch)
    register_relations_for_paper("paper_a.pdf", "Paper A", _sample_relations())
    register_relations_for_paper("paper_b.pdf", "Paper B", _sample_relations())

    monkeypatch.setattr(
        knowledge_graph, "parse_graph_query", lambda question: {"target_entity": "bert", "relation": None}
    )
    answer = query_graph("which papers use BERT?", filenames=["paper_a.pdf"])

    assert answer is not None
    assert [m.filename for m in answer.matches] == ["paper_a.pdf"]


def test_register_relations_for_paper_replaces_stale_relations(tmp_path, monkeypatch):
    _use_tmp_duckdb(tmp_path, monkeypatch)
    register_relations_for_paper("paper.pdf", "A Paper", _sample_relations())
    register_relations_for_paper(
        "paper.pdf", "A Paper", [{"relation": "cites", "target_entity": "resnet", "target_entity_type": "model", "page_number": 1}]
    )

    monkeypatch.setattr(
        knowledge_graph, "parse_graph_query", lambda question: {"target_entity": "bert", "relation": None}
    )
    assert query_graph("which papers use BERT?") is None

    monkeypatch.setattr(
        knowledge_graph, "parse_graph_query", lambda question: {"target_entity": "resnet", "relation": None}
    )
    assert query_graph("which papers cite ResNet?") is not None


def test_delete_graph_for_paper_removes_its_relations(tmp_path, monkeypatch):
    _use_tmp_duckdb(tmp_path, monkeypatch)
    register_relations_for_paper("paper.pdf", "A Paper", _sample_relations())

    delete_graph_for_paper("paper.pdf")

    monkeypatch.setattr(
        knowledge_graph, "parse_graph_query", lambda question: {"target_entity": "bert", "relation": None}
    )
    assert query_graph("which papers use BERT?") is None


def test_delete_graph_for_paper_is_a_noop_when_nothing_ingested(tmp_path, monkeypatch):
    db_path = str(tmp_path / "does_not_exist.duckdb")
    patched = dataclasses.replace(knowledge_graph.settings, duckdb_path=db_path)
    monkeypatch.setattr(knowledge_graph, "settings", patched)
    delete_graph_for_paper("paper.pdf") # must not raise


def test_extract_relations_for_paper_stamps_page_number_from_each_parent(monkeypatch):
    parents = [SimpleNamespace(text="parent one text", page_number=1), SimpleNamespace(text="parent two text", page_number=5)]

    def fake_extract(text):
        return [{"relation": "uses", "target_entity": "x", "target_entity_type": "tool"}]

    monkeypatch.setattr(knowledge_graph, "extract_relations_from_chunk", fake_extract)

    relations = extract_relations_for_paper(parents)

    assert [r["page_number"] for r in relations] == [1, 5]
    assert all(r["target_entity"] == "x" for r in relations)


def test_extract_relations_for_paper_returns_empty_when_disabled(monkeypatch):
    patched = dataclasses.replace(knowledge_graph.settings, knowledge_graph_enabled=False)
    monkeypatch.setattr(knowledge_graph, "settings", patched)

    def fail_if_called(text):
        raise AssertionError("extract_relations_from_chunk should not be called when disabled")

    monkeypatch.setattr(knowledge_graph, "extract_relations_from_chunk", fail_if_called)

    assert extract_relations_for_paper([SimpleNamespace(text="x", page_number=1)]) == []
