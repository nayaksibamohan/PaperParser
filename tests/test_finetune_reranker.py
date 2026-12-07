"""Tests eval/finetune_reranker.py's pure training-data-building logic and
its min-examples safety gate (refuse to train on too little
data rather than silently producing an undertrained checkpoint). Does not
exercise the actual model.fit() call - that needs a real base model and is
out of scope for a fast unit test; build_training_pairs and the gate are the
parts with real logic to get wrong.
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"


def _load_module(name: str):
    spec = importlib.util.spec_from_file_location(name, EVAL_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def finetune_reranker():
    return _load_module("finetune_reranker")


def _chunk(text: str, page_number: int) -> SimpleNamespace:
    return SimpleNamespace(text=text, page_number=page_number)


def test_build_training_pairs_labels_relevant_pages_positive(tmp_path, finetune_reranker, monkeypatch):
    dataset = [{"query": "q1", "filename": "paper.pdf", "relevant_pages": [3, 4]}]
    dataset_path = tmp_path / "eval_dataset.json"
    dataset_path.write_text(json.dumps(dataset), encoding="utf-8")

    chunks = [_chunk("on page 3", 3), _chunk("on page 5", 5)]
    monkeypatch.setattr(finetune_reranker, "hybrid_search", lambda client, collection, query, filenames=None: chunks)

    pairs = finetune_reranker.build_training_pairs(dataset_path, client=object())

    assert pairs == [("q1", "on page 3", 1.0), ("q1", "on page 5", 0.0)]


def test_build_training_pairs_skips_queries_with_no_relevant_pages(tmp_path, finetune_reranker, monkeypatch):
    dataset = [{"query": "q1", "filename": "paper.pdf", "relevant_pages": []}]
    dataset_path = tmp_path / "eval_dataset.json"
    dataset_path.write_text(json.dumps(dataset), encoding="utf-8")

    def fail_if_called(*a, **k):
        raise AssertionError("hybrid_search should not be called for a query with no ground truth")

    monkeypatch.setattr(finetune_reranker, "hybrid_search", fail_if_called)

    pairs = finetune_reranker.build_training_pairs(dataset_path, client=object())
    assert pairs == []


def test_build_training_pairs_aggregates_across_multiple_queries(tmp_path, finetune_reranker, monkeypatch):
    dataset = [
        {"query": "q1", "filename": "a.pdf", "relevant_pages": [1]},
        {"query": "q2", "filename": "b.pdf", "relevant_pages": [2]},
    ]
    dataset_path = tmp_path / "eval_dataset.json"
    dataset_path.write_text(json.dumps(dataset), encoding="utf-8")

    monkeypatch.setattr(
        finetune_reranker, "hybrid_search", lambda client, collection, query, filenames=None: [_chunk(f"chunk for {query}", 1)]
    )

    pairs = finetune_reranker.build_training_pairs(dataset_path, client=object())
    assert len(pairs) == 2
    assert pairs[0][0] == "q1"
    assert pairs[1][0] == "q2"


def test_main_refuses_to_train_below_min_examples(tmp_path, finetune_reranker, monkeypatch, capsys):
    dataset = [{"query": "q1", "filename": "paper.pdf", "relevant_pages": [1]}]
    dataset_path = tmp_path / "eval_dataset.json"
    dataset_path.write_text(json.dumps(dataset), encoding="utf-8")

    monkeypatch.setattr(finetune_reranker, "get_qdrant_client", lambda: object())
    monkeypatch.setattr(
        finetune_reranker, "build_training_pairs", lambda path, client: [("q", "c", 1.0)]  # only 1 pair
    )
    monkeypatch.setattr(sys, "argv", ["test_finetune_reranker.py", "--dataset", str(dataset_path), "--min-examples", "100"])

    with pytest.raises(SystemExit) as exc_info:
        finetune_reranker.main()

    assert exc_info.value.code == 1
    assert "Only 1 training pairs" in capsys.readouterr().err
