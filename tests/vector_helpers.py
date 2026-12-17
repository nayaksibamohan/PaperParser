"""Shared fixtures/helpers for the vector-index tests: an in-memory Qdrant,
the real Postgres-backed registry, deterministic fake embeddings (so no
network / no model downloads), and the real worker write path (with the
heavy `marker` PDF package stubbed when it isn't installed)."""

import dataclasses
import hashlib
import sys
import types
from dataclasses import dataclass, field

import numpy as np
import pytest
from qdrant_client import QdrantClient

ALIAS = "t_papers"
DENSE_DIMS = {"fake-small": 4, "fake-large": 6}


def import_worker():
    """worker.py imports app.pdf_pipeline -> marker-pdf (huge, optional here).
    When marker isn't installed, stub just the names pdf_pipeline imports so
    the REAL worker code (store_chunks_in_vector_db, delete_paper, ...) can be
    exercised; nothing in these tests parses a PDF."""
    try:
        import marker  # noqa: F401
    except ImportError:
        pkg = types.ModuleType("marker")
        converters = types.ModuleType("marker.converters")
        pdf = types.ModuleType("marker.converters.pdf")
        pdf.PdfConverter = object
        output = types.ModuleType("marker.output")
        output.text_from_rendered = lambda *a, **k: ("", {}, {})
        models = types.ModuleType("marker.models")
        models.create_model_dict = lambda: {}
        sys.modules.update(
            {
                "marker": pkg,
                "marker.converters": converters,
                "marker.converters.pdf": pdf,
                "marker.output": output,
                "marker.models": models,
            }
        )
    import worker

    return worker


def fake_dense_vector(text: str, model: str, dim: int) -> list[float]:
    digest = hashlib.sha256(f"{model}:{text}".encode()).digest()
    return [(digest[i] - 127.5) / 127.5 for i in range(dim)]


def fake_sparse(text: str):
    indices = sorted({int.from_bytes(hashlib.md5(w.encode()).digest()[:2], "big") for w in text.lower().split()}) or [0]
    return types.SimpleNamespace(
        indices=np.array(indices, dtype=np.int64), values=np.ones(len(indices), dtype=np.float32)
    )


class FakeSparseProvider:
    def __init__(self, model_name):
        self.model_name = model_name

    def embed(self, texts, batch_size=None):
        return [fake_sparse(t) for t in texts]


@dataclass
class VectorEnv:
    client: QdrantClient
    alias: str = ALIAS
    embed_calls: list = field(default_factory=list)  # (model, dim, number_of_texts)
    worker: object = None

    def embedded_texts(self) -> int:
        return sum(n for _, _, n in self.embed_calls)


@pytest.fixture
def vector_env(monkeypatch):
    from app import cache, index_registry, index_writer, openai_client, qdrant_store, reindex, retrieval
    from tests.conftest import reset_app_db

    reset_app_db()
    client = QdrantClient(":memory:")
    env = VectorEnv(client=client)

    patched = dataclasses.replace(
        qdrant_store.settings,
        qdrant_collection=ALIAS,
        qdrant_staging_collection="",
        index_resolution_ttl_s=0.0,  # every call re-resolves: tests control time themselves
        reindex_batch_size=3,
        openai_embedding_model="fake-small",
        openai_embedding_dim=4,
        qdrant_sparse_model="fake-sparse",
    )
    worker = import_worker()
    for module in (index_registry, qdrant_store, retrieval, reindex, worker):
        monkeypatch.setattr(module, "settings", patched)
    env.worker = worker

    def fake_batch_embed(texts, model=None, dimensions=None):
        model = model or "fake-small"
        dim = dimensions or DENSE_DIMS[model]
        env.embed_calls.append((model, dim, len(texts)))
        return [fake_dense_vector(t, model, dim) for t in texts]

    monkeypatch.setattr(openai_client, "batch_embed_texts", fake_batch_embed)
    monkeypatch.setattr(retrieval, "batch_embed_texts", fake_batch_embed)
    monkeypatch.setattr(retrieval, "get_sparse_provider", lambda model_name=None: FakeSparseProvider(model_name))
    monkeypatch.setattr(index_registry, "get_qdrant_client", lambda: client)
    monkeypatch.setattr(worker, "get_qdrant_client", lambda: client)
    monkeypatch.setattr(index_registry, "_cached", None)
    monkeypatch.setattr(index_registry, "_cached_until", 0.0)
    cache._response_cache.clear()
    return env


def make_group(name: str):
    from app.document_groups import create_document_group

    return create_document_group(name, None, None, created_by="user-1")


def make_document(object_key: str, group_id: str):
    from app.doc_status import create_document

    return create_document(object_key, object_key, "user-1", document_group_id=group_id)


def ingest(env: VectorEnv, filename: str, group_id: str | None, texts: list[str], create_row: bool = True):
    """Runs the REAL worker.store_chunks_in_vector_db for a paper whose chunks
    have the given texts."""
    from app.chunking import ChildChunk, ParentChunk

    if create_row and group_id is not None:
        make_document(filename, group_id)
    parents = []
    for index, text in enumerate(texts):
        parent_id = f"{filename}-p{index}"
        parents.append(
            ParentChunk(
                parent_id=parent_id,
                text=f"PARENT {text}",
                page_number=index + 1,
                chunk_index=index,
                children=[
                    ChildChunk(child_id=f"{filename}-c{index}", parent_id=parent_id, text=text, page_number=index + 1)
                ],
            )
        )
    return env.worker.store_chunks_in_vector_db(
        parents, env.client, env.alias, filename, filename.replace(".pdf", ""), "en"
    )


def points_by_file(client, collection: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    offset = None
    while True:
        points, offset = client.scroll(collection, limit=50, offset=offset, with_payload=["filename"])
        for p in points:
            counts[p.payload["filename"]] = counts.get(p.payload["filename"], 0) + 1
        if offset is None:
            return counts
