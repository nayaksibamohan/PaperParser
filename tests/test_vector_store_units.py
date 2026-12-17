"""Worker and helper behaviour that Phase 3 added around the vector store."""

import pytest

from app import index_registry as registry, openai_client
from app.cache import clear_response_cache, get_cached, set_cached
from app.db import get_session
from app.models import Document
from app.qdrant_store import TENANT_FIELD
from tests.vector_helpers import ALIAS, ingest, make_group, points_by_file


def _labels(env, collection=None):
    pts = env.client.scroll(collection or ALIAS, limit=100, with_payload=True)[0]
    return {p.payload[TENANT_FIELD] for p in pts}


def _move_document(object_key, group_id):
    with get_session() as session:
        doc = session.query(Document).filter(Document.object_key == object_key).one()
        doc.document_group_id = group_id


def test_chunks_are_stamped_with_the_documents_group(vector_env):
    registry.bootstrap_serving_index(vector_env.client)
    g = make_group("alpha")
    payloads = ingest(vector_env, "p.pdf", g.id, ["one"])
    assert payloads[0][TENANT_FIELD] == g.id and _labels(vector_env) == {g.id}


def test_worker_relabels_when_the_document_was_claimed_into_another_group_mid_indexing(vector_env):
    registry.bootstrap_serving_index(vector_env.client)
    first, real = make_group("first"), make_group("real")
    payloads = ingest(vector_env, "p.pdf", first.id, ["one", "two"])
    _move_document("p.pdf", real.id)  # the API claimed the row while the worker was embedding

    vector_env.worker._relabel_if_group_changed(vector_env.client, "p.pdf", payloads)

    assert _labels(vector_env) == {real.id}


def test_worker_leaves_labels_alone_when_the_group_did_not_change(vector_env, monkeypatch):
    registry.bootstrap_serving_index(vector_env.client)
    g = make_group("alpha")
    payloads = ingest(vector_env, "p.pdf", g.id, ["one"])
    calls = []
    monkeypatch.setattr(vector_env.worker, "set_document_group_everywhere", lambda *a, **k: calls.append(a))

    vector_env.worker._relabel_if_group_changed(vector_env.client, "p.pdf", payloads)
    vector_env.worker._relabel_if_group_changed(vector_env.client, "p.pdf", [])

    assert calls == []


def test_delete_paper_removes_the_papers_points_from_every_index(vector_env, monkeypatch):
    from app import reindex

    registry.bootstrap_serving_index(vector_env.client)
    g = make_group("alpha")
    ingest(vector_env, "p.pdf", g.id, ["one"])
    ingest(vector_env, "keep.pdf", g.id, ["two"])
    info, _ = reindex.build_candidate(vector_env.client, settle_seconds=0, progress=lambda *_: None)
    for name in ("delete_tables_for_paper", "delete_graph_for_paper", "delete_signature", "update_status_if_exists"):
        monkeypatch.setattr(vector_env.worker, name, lambda *a, **k: None)

    vector_env.worker.delete_paper("p.pdf", vector_env.client)

    assert points_by_file(vector_env.client, f"{ALIAS}__v1") == {"keep.pdf": 1}
    assert points_by_file(vector_env.client, info.collection_name) == {"keep.pdf": 1}


def test_api_side_relabel_never_fails_the_upload(monkeypatch):
    from app.routers import documents

    def boom(*a, **k):
        raise ConnectionError("qdrant down")

    monkeypatch.setattr(documents, "set_document_group_everywhere", boom)
    monkeypatch.setattr(documents, "get_qdrant_client", lambda: object())

    documents._relabel_chunks_best_effort("p.pdf", "g1")  # must not raise


def test_dimensions_are_requested_only_when_shortening_a_text_embedding_3_model():
    f = openai_client.embedding_dimensions_param
    assert f("text-embedding-3-small", 1536) is None  # native size
    assert f("text-embedding-3-large", 1024) == 1024
    assert f("text-embedding-3-small", None) is None
    assert f("some-other-model", 512) is None


def test_embedding_request_omits_dimensions_unless_set(monkeypatch):
    seen = []

    class Emb:
        def create(self, **kw):
            seen.append(kw)
            return type("R", (), {"data": [type("D", (), {"embedding": [0.0]})() for _ in kw["input"]]})()

    monkeypatch.setattr(openai_client, "get_openai_client", lambda: type("C", (), {"embeddings": Emb()})())

    openai_client._create_embeddings_batch(["a"])
    openai_client._create_embeddings_batch(["a"], model="text-embedding-3-large", dimensions=256)

    assert "dimensions" not in seen[0]
    assert seen[1]["dimensions"] == 256 and seen[1]["model"] == "text-embedding-3-large"


def test_clear_response_cache_empties_it():
    set_cached("k", {"v": 1})
    clear_response_cache()
    assert get_cached("k") is None
