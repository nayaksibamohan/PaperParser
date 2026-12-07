import dataclasses

import pytest

from app import qdrant_store
from app.qdrant_store import StagingPromotionError, deterministic_point_id, promote_points, staging_collection_name


def test_deterministic_point_id_is_stable():
    id_a = deterministic_point_id("paper.pdf", "0:3")
    id_b = deterministic_point_id("paper.pdf", "0:3")
    assert id_a == id_b


def test_deterministic_point_id_differs_by_filename():
    id_a = deterministic_point_id("paper_a.pdf", "0:3")
    id_b = deterministic_point_id("paper_b.pdf", "0:3")
    assert id_a != id_b


def test_deterministic_point_id_differs_by_seed():
    id_a = deterministic_point_id("paper.pdf", "0:3")
    id_b = deterministic_point_id("paper.pdf", "0:4")
    assert id_a != id_b


def test_deterministic_point_id_is_valid_uuid():
    import uuid

    point_id = deterministic_point_id("paper.pdf", "0:3")
    uuid.UUID(point_id)  # raises ValueError if malformed


def test_warn_if_insecure_transport_logs_for_plain_http(monkeypatch, caplog):
    import logging

    patched = dataclasses.replace(qdrant_store.settings, qdrant_url="http://qdrant:6333")
    monkeypatch.setattr(qdrant_store, "settings", patched)

    with caplog.at_level(logging.WARNING, logger="app.qdrant_store"):
        qdrant_store.warn_if_insecure_transport()

    assert any(r.message == "qdrant_connection_not_encrypted_in_transit" for r in caplog.records)


def test_warn_if_insecure_transport_is_silent_for_https(monkeypatch, caplog):
    import logging

    patched = dataclasses.replace(qdrant_store.settings, qdrant_url="https://qdrant.example.com:6333")
    monkeypatch.setattr(qdrant_store, "settings", patched)

    with caplog.at_level(logging.WARNING, logger="app.qdrant_store"):
        qdrant_store.warn_if_insecure_transport()

    assert not any(r.message == "qdrant_connection_not_encrypted_in_transit" for r in caplog.records)


def test_staging_collection_name_derives_from_production_by_default():
    assert staging_collection_name("research_papers") == "research_papers_staging"


def test_staging_collection_name_honors_explicit_override(monkeypatch):
    patched = dataclasses.replace(qdrant_store.settings, qdrant_staging_collection="custom_staging")
    monkeypatch.setattr(qdrant_store, "settings", patched)
    assert staging_collection_name("research_papers") == "custom_staging"


class _FakePointStruct:
    def __init__(self, point_id):
        self.id = point_id


class _FakeQdrantClient:
    """Minimal fake covering exactly what ensure_collection/upsert_points/

    promote_points call - collections start out not-found (so
    ensure_collection always takes its create_collection branch, matching a
    fresh staging collection on first use).
    """

    def __init__(self, retrieve_returns=None):
        self.created_collections: list[str] = []
        self.upserts: list[tuple[str, list]] = []
        self.deletes: list[tuple[str, object]] = []
        self.u_retrieve_returns = retrieve_returns

    def get_collection(self, collection_name):
        raise Exception("collection not found")

    def create_collection(self, collection_name, **kwargs):
        self.created_collections.append(collection_name)

    def create_payload_index(self, **kwargs):
        pass

    def upsert(self, collection_name, points):
        self.upserts.append((collection_name, points))

    def retrieve(self, collection_name, ids, with_payload=False, with_vectors=False):
        if self.u_retrieve_returns is not None:
            return self.u_retrieve_returns
        return [object() for _ in ids]

    def delete(self, collection_name, points_selector):
        self.deletes.append((collection_name, points_selector))


def test_promote_points_is_a_noop_for_an_empty_list():
    client = _FakeQdrantClient()
    promote_points(client, "staging", "production", [])
    assert client.upserts == []


def test_promote_points_writes_staging_then_production_then_cleans_up_staging():
    client = _FakeQdrantClient()
    points = [_FakePointStruct("id-1"), _FakePointStruct("id-2")]

    promote_points(client, "staging", "production", points)

    assert client.created_collections == ["staging", "production"]
    assert [c for c, _ in client.upserts] == ["staging", "production"]
    assert client.upserts[0][1] == points
    assert client.upserts[1][1] == points
    assert len(client.deletes) == 1
    assert client.deletes[0][0] == "staging"


def test_promote_points_raises_and_skips_production_if_staging_verification_fails():
    client = _FakeQdrantClient(retrieve_returns=[object()])  # only 1 of 2 points found
    points = [_FakePointStruct("id-1"), _FakePointStruct("id-2")]

    with pytest.raises(StagingPromotionError):
        promote_points(client, "staging", "production", points)

    # Only staging was written to - production was never touched.
    assert [c for c, _ in client.upserts] == ["staging"]
    assert client.deletes == []
