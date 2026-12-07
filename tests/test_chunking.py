import dataclasses

import pytest
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import chunking

SEPARATOR = "-" * 48


class _CharacterSplitterStub:
    """Stands in for RecursiveCharacterTextSplitter.from_tiktoken_encoder so
    these tests exercise chunking.py's own logic (page tracking, contextual
    blurb prepending, entity wiring) without requiring a network call to
    download tiktoken's vocab file."""

    def __init__(self, chunk_size: int, chunk_overlap: int):
        self._inner = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    @classmethod
    def from_tiktoken_encoder(cls, chunk_size: int, chunk_overlap: int):
        return cls(chunk_size, chunk_overlap)

    def create_documents(self, texts):
        return self._inner.create_documents(texts)


@pytest.fixture(autouse=True)
def no_network_splitter(monkeypatch):
    monkeypatch.setattr(chunking, "RecursiveCharacterTextSplitter", _CharacterSplitterStub)


def marker(page_id: int) -> str:
    return f"\n\n{{{page_id}}}{SEPARATOR}\n\n"


def make_paginated_document() -> str:
    page1 = "Introduction. " * 60
    page2 = "Methodology. " * 60
    page3 = "Results and discussion. " * 60
    return f"{marker(0)}{page1}{marker(1)}{page2}{marker(2)}{page3}"


def test_create_hierarchical_chunks_assigns_monotonic_pages(monkeypatch):
    monkeypatch.setattr(chunking, "extract_technical_entities", lambda text: {"tools": ["kafka"], "technologies": [], "strategies": []})
    monkeypatch.setattr(chunking, "generate_contextual_blurb", lambda doc, chunk: "This chunk discusses the methodology section.")

    parents = chunking.create_hierarchical_chunks(make_paginated_document(), {"paper_filename": "paper.pdf"})

    assert len(parents) > 0
    parent_pages = [p.page_number for p in parents]
    assert parent_pages == sorted(parent_pages)
    assert min(parent_pages) >= 1
    assert max(parent_pages) <= 3

    for parent in parents:
        assert "{" not in parent.text
        for child in parent.children:
            assert "{" not in child.text
            assert child.page_number >= parent.page_number - 1  # allow boundary slack
            assert child.entities["tools"] == ["kafka"]
            assert "methodology section" in child.text


def test_create_hierarchical_chunks_skips_blurb_when_disabled(monkeypatch):
    # Settings is a frozen dataclass, so swap in a modified copy rather than
    # mutating a field in place.
    disabled_settings = dataclasses.replace(chunking.settings, contextual_retrieval_enabled=False)
    monkeypatch.setattr(chunking, "settings", disabled_settings)
    monkeypatch.setattr(chunking, "extract_technical_entities", lambda text: {"tools": [], "technologies": [], "strategies": []})
    called = {"count": 0}

    def fail_if_called(*args, **kwargs):
        called["count"] += 1
        raise AssertionError("generate_contextual_blurb should not be called when disabled")

    monkeypatch.setattr(chunking, "generate_contextual_blurb", fail_if_called)

    parents = chunking.create_hierarchical_chunks(make_paginated_document(), {"paper_filename": "paper.pdf"})
    assert called["count"] == 0
    assert len(parents) > 0
