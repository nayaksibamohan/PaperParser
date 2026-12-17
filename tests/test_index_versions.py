"""Index versions: the registry, alias resolution, startup bootstrap, write
targets, and group-scoped retrieval - against an in-memory Qdrant and the
real Postgres registry."""

import dataclasses

import pytest
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import Distance, SparseVectorParams, VectorParams

from app import cache, index_registry as registry, qdrant_store, retrieval
from app.qdrant_store import (
    GROUP_FILTER_SCHEMA_VERSION,
    LEGACY_SCHEMA_VERSION,
    TENANT_FIELD,
    IndexSpec,
    default_index_spec,
    ensure_collection,
    get_alias_target,
    set_alias,
)
from tests.vector_helpers import ALIAS, ingest, make_group, points_by_file


def _spec(name, model="fake-small", dim=4, schema=GROUP_FILTER_SCHEMA_VERSION, sparse="fake-sparse"):
    return IndexSpec(name, model, dim, sparse, schema)


def _create_live(env, name=f"{ALIAS}__v1", **kw):
    spec = _spec(name, **kw)
    ensure_collection(env.client, name, spec)
    set_alias(env.client, ALIAS, name)
    registry.register_version(spec, registry.STATUS_LIVE, alias_name=ALIAS)
    return spec


# ---------------------------------------------------------------- bootstrap


def test_bootstrap_on_a_fresh_install_creates_v1_alias_and_a_live_registry_row(vector_env):
    spec = registry.bootstrap_serving_index(vector_env.client)

    assert spec.collection_name == f"{ALIAS}__v1"
    assert spec.supports_group_filter
    assert get_alias_target(vector_env.client, ALIAS) == f"{ALIAS}__v1"
    [row] = registry.list_versions(ALIAS)
    assert (row.collection_name, row.status, row.payload_schema_version) == (f"{ALIAS}__v1", "live", 2)
    assert (row.embedding_model, row.embedding_dim, row.sparse_model) == ("fake-small", 4, "fake-sparse")


def test_bootstrap_twice_does_not_create_a_second_version(vector_env):
    registry.bootstrap_serving_index(vector_env.client)
    registry.bootstrap_serving_index(vector_env.client)

    assert [v.collection_name for v in registry.list_versions(ALIAS)] == [f"{ALIAS}__v1"]
    assert {c.name for c in vector_env.client.get_collections().collections} == {f"{ALIAS}__v1"}


def test_bootstrap_keeps_serving_a_populated_legacy_collection_untouched(vector_env):
    client = vector_env.client
    client.create_collection(
        ALIAS,
        vectors_config={"text-dense": VectorParams(size=4, distance=Distance.COSINE)},
        sparse_vectors_config={"text-sparse": SparseVectorParams()},
    )
    from qdrant_client.models import PointStruct

    client.upsert(ALIAS, [PointStruct(id=1, vector={"text-dense": [1, 0, 0, 0]}, payload={"filename": "old.pdf"})])

    spec = registry.bootstrap_serving_index(client)

    assert spec.collection_name == ALIAS
    assert not spec.supports_group_filter  # legacy layout: filter by filename list
    assert get_alias_target(client, ALIAS) is None
    assert registry.list_versions(ALIAS) == []
    assert client.count(ALIAS).count == 1  # nothing deleted


def test_bootstrap_replaces_an_empty_legacy_collection_with_an_alias(vector_env):
    client = vector_env.client
    client.create_collection(
        ALIAS,
        vectors_config={"text-dense": VectorParams(size=4, distance=Distance.COSINE)},
        sparse_vectors_config={"text-sparse": SparseVectorParams()},
    )

    spec = registry.bootstrap_serving_index(client)

    assert spec.collection_name == f"{ALIAS}__v1"
    assert get_alias_target(client, ALIAS) == f"{ALIAS}__v1"
    assert ALIAS not in {c.name for c in client.get_collections().collections}


def test_bootstrap_recreates_the_live_collection_when_qdrant_storage_was_wiped(vector_env):
    registry.bootstrap_serving_index(vector_env.client)
    from qdrant_client import QdrantClient

    fresh = QdrantClient(":memory:")  # Qdrant lost its data, Postgres remembers
    spec = registry.bootstrap_serving_index(fresh)

    assert spec.collection_name == f"{ALIAS}__v1"  # same name, not a stray __v2
    assert get_alias_target(fresh, ALIAS) == f"{ALIAS}__v1"
    assert len(registry.list_versions(ALIAS)) == 1


def test_a_collection_created_with_the_tenant_layout_indexes_document_group_id(vector_env, monkeypatch):
    calls = []
    real = vector_env.client.create_payload_index
    monkeypatch.setattr(
        vector_env.client,
        "create_payload_index",
        lambda **kw: (calls.append(kw), real(**kw))[1],
    )

    ensure_collection(vector_env.client, "tenant_c", _spec("tenant_c"))
    ensure_collection(vector_env.client, "legacy_c", _spec("legacy_c", schema=LEGACY_SCHEMA_VERSION))

    tenant_fields = [c for c in calls if c["collection_name"] == "tenant_c" and c["field_name"] == TENANT_FIELD]
    assert len(tenant_fields) == 1 and tenant_fields[0]["field_schema"].is_tenant is True
    assert not [c for c in calls if c["collection_name"] == "legacy_c" and c["field_name"] == TENANT_FIELD]


def test_per_tenant_hnsw_is_opt_in(vector_env, monkeypatch):
    created = []
    real = vector_env.client.create_collection
    monkeypatch.setattr(vector_env.client, "create_collection", lambda **kw: (created.append(kw), real(**kw))[1])

    ensure_collection(vector_env.client, "plain_c", _spec("plain_c"))
    monkeypatch.setattr(
        qdrant_store, "settings", dataclasses.replace(qdrant_store.settings, qdrant_per_tenant_hnsw=True)
    )
    ensure_collection(vector_env.client, "hnsw_c", _spec("hnsw_c"))

    by_name = {c["collection_name"]: c for c in created}
    assert "hnsw_config" not in by_name["plain_c"]
    assert (by_name["hnsw_c"]["hnsw_config"].m, by_name["hnsw_c"]["hnsw_config"].payload_m) == (0, 16)


# --------------------------------------------------------------- resolution


def test_the_live_index_takes_its_models_from_the_collection_not_from_configuration(vector_env):
    # Configuration says fake-small/4; the live collection was built with fake-large/6.
    _create_live(vector_env, f"{ALIAS}__v7", model="fake-large", dim=6)

    index = registry.resolve_index(vector_env.client, ALIAS)

    assert (index.collection_name, index.embedding_model, index.embedding_dim) == (f"{ALIAS}__v7", "fake-large", 6)
    dense, _ = retrieval.embed_query("hello", index)
    assert len(dense) == 6
    assert vector_env.embed_calls[-1][:2] == ("fake-large", 6)


def test_an_unregistered_collection_resolves_to_the_legacy_layout_and_configured_models(vector_env):
    spec = registry.resolve_index(vector_env.client, "something_unregistered")

    assert not spec.supports_group_filter
    assert (spec.embedding_model, spec.embedding_dim) == ("fake-small", 4)


def test_write_targets_are_live_plus_building_ready_and_standby_but_not_retired_or_failed(vector_env):
    _create_live(vector_env, f"{ALIAS}__v1")
    for name, status in [(f"{ALIAS}__v2", "building"), (f"{ALIAS}__v3", "ready"), (f"{ALIAS}__v4", "standby"),
                         (f"{ALIAS}__v5", "retired"), (f"{ALIAS}__v6", "failed")]:
        registry.register_version(_spec(name), status, alias_name=ALIAS)

    targets = registry.get_write_targets(vector_env.client, ALIAS)

    assert targets[0].collection_name == f"{ALIAS}__v1"  # live first: its failure fails the write
    assert {t.collection_name for t in targets} == {f"{ALIAS}__v1", f"{ALIAS}__v2", f"{ALIAS}__v3", f"{ALIAS}__v4"}


def test_a_specific_physical_collection_name_is_its_own_single_write_target(vector_env):
    _create_live(vector_env)
    registry.register_version(_spec(f"{ALIAS}__v2"), "building", alias_name=ALIAS)

    [only] = registry.get_write_targets(vector_env.client, f"{ALIAS}__v2")

    assert only.collection_name == f"{ALIAS}__v2"


def test_only_one_version_can_be_live_per_alias(vector_env):
    from sqlalchemy.exc import IntegrityError

    _create_live(vector_env, f"{ALIAS}__v1")
    with pytest.raises(IntegrityError):
        registry.register_version(_spec(f"{ALIAS}__v2"), registry.STATUS_LIVE, alias_name=ALIAS)


def test_promote_to_live_demotes_the_previous_live_to_standby(vector_env):
    _create_live(vector_env, f"{ALIAS}__v1")
    registry.register_version(_spec(f"{ALIAS}__v2"), "ready", alias_name=ALIAS)

    registry.promote_to_live(f"{ALIAS}__v2")

    statuses = {v.collection_name: v.status for v in registry.list_versions(ALIAS)}
    assert statuses == {f"{ALIAS}__v1": "standby", f"{ALIAS}__v2": "live"}


def test_next_collection_name_skips_versions_seen_in_qdrant_or_the_registry(vector_env):
    ensure_collection(vector_env.client, f"{ALIAS}__v3", _spec(f"{ALIAS}__v3"))
    registry.register_version(_spec(f"{ALIAS}__v5"), "retired", alias_name=ALIAS)

    assert registry.next_collection_name(vector_env.client, ALIAS) == f"{ALIAS}__v6"


def test_resolution_is_cached_for_the_ttl_and_a_switch_is_noticed_after_it(vector_env, monkeypatch):
    monkeypatch.setattr(
        registry, "settings", dataclasses.replace(registry.settings, index_resolution_ttl_s=3600.0)
    )
    _create_live(vector_env, f"{ALIAS}__v1")
    ensure_collection(vector_env.client, f"{ALIAS}__v2", _spec(f"{ALIAS}__v2"))
    registry.register_version(_spec(f"{ALIAS}__v2"), "ready", alias_name=ALIAS)
    assert registry.get_serving_index(vector_env.client).collection_name == f"{ALIAS}__v1"

    set_alias(vector_env.client, ALIAS, f"{ALIAS}__v2")

    # Still within the TTL: this process keeps using the OLD collection with the OLD
    # models - consistent, just not yet new.
    assert registry.get_serving_index(vector_env.client).collection_name == f"{ALIAS}__v1"
    registry.invalidate_resolution_cache()
    assert registry.get_serving_index(vector_env.client).collection_name == f"{ALIAS}__v2"


def test_noticing_a_switch_clears_this_process_response_cache(vector_env):
    _create_live(vector_env, f"{ALIAS}__v1")
    ensure_collection(vector_env.client, f"{ALIAS}__v2", _spec(f"{ALIAS}__v2"))
    registry.register_version(_spec(f"{ALIAS}__v2"), "ready", alias_name=ALIAS)
    registry.get_serving_index(vector_env.client)
    cache.set_cached("some-key", {"answer": "from the old index"})
    assert cache.get_cached("some-key") is not None

    set_alias(vector_env.client, ALIAS, f"{ALIAS}__v2")
    registry.get_serving_index(vector_env.client)  # ttl is 0 in tests: re-resolves, sees the change

    assert cache.get_cached("some-key") is None


def test_resolution_reuses_the_previous_value_when_qdrant_is_unreachable(vector_env, monkeypatch):
    _create_live(vector_env)
    first = registry.get_serving_index(vector_env.client)

    class Down:
        def get_aliases(self):
            raise ConnectionError("qdrant is down")

    assert registry.get_serving_index(Down()) == first


def test_resolution_with_nothing_to_fall_back_on_raises(vector_env):
    class Down:
        def get_aliases(self):
            raise ConnectionError("qdrant is down")

    with pytest.raises(ConnectionError):
        registry.get_serving_index(Down())


def test_heal_registry_follows_the_alias_when_the_status_column_is_stale(vector_env):
    _create_live(vector_env, f"{ALIAS}__v1")
    ensure_collection(vector_env.client, f"{ALIAS}__v2", _spec(f"{ALIAS}__v2"))
    registry.register_version(_spec(f"{ALIAS}__v2"), "ready", alias_name=ALIAS)
    # A crash after the alias moved but before the table was updated:
    set_alias(vector_env.client, ALIAS, f"{ALIAS}__v2")

    assert registry.heal_registry(vector_env.client) == f"{ALIAS}__v2"

    statuses = {v.collection_name: v.status for v in registry.list_versions(ALIAS)}
    assert statuses == {f"{ALIAS}__v1": "standby", f"{ALIAS}__v2": "live"}


def test_heal_registry_registers_a_collection_that_was_aliased_by_hand(vector_env):
    ensure_collection(vector_env.client, "handmade", _spec("handmade"))
    set_alias(vector_env.client, ALIAS, "handmade")

    registry.heal_registry(vector_env.client)

    [row] = registry.list_versions(ALIAS)
    assert (row.collection_name, row.status, row.payload_schema_version) == ("handmade", "live", LEGACY_SCHEMA_VERSION)


# ---------------------------------------------------------------- set_alias


def test_repointing_an_alias_is_one_atomic_request(vector_env, monkeypatch):
    ensure_collection(vector_env.client, "c1", _spec("c1"))
    ensure_collection(vector_env.client, "c2", _spec("c2"))
    requests = []
    real = vector_env.client.update_collection_aliases
    monkeypatch.setattr(
        vector_env.client, "update_collection_aliases", lambda **kw: (requests.append(kw), real(**kw))[1]
    )

    set_alias(vector_env.client, "a", "c1")
    set_alias(vector_env.client, "a", "c2")

    assert len(requests[0]["change_aliases_operations"]) == 1  # create
    assert len(requests[1]["change_aliases_operations"]) == 2  # delete + create in the SAME request
    assert get_alias_target(vector_env.client, "a") == "c2"


# ------------------------------------------------------ retrieval scoping


def test_query_filter_uses_the_group_id_alone_when_the_whole_group_is_searched():
    index = _spec("c")
    flt = retrieval.build_query_filter(index, ["a.pdf", "b.pdf"], "g1", narrowed=False)

    [condition] = flt.must
    assert condition.key == TENANT_FIELD and condition.match.value == "g1"


def test_query_filter_adds_filenames_only_when_the_caller_narrowed_the_search():
    flt = retrieval.build_query_filter(_spec("c"), ["a.pdf"], "g1", narrowed=True)

    assert [c.key for c in flt.must] == [TENANT_FIELD, "filename"]
    assert flt.must[1].match.any == ["a.pdf"]


def test_query_filter_falls_back_to_the_filename_list_on_a_legacy_index():
    legacy = _spec("c", schema=LEGACY_SCHEMA_VERSION)

    flt = retrieval.build_query_filter(legacy, ["a.pdf", "b.pdf"], "g1", narrowed=False)

    assert [c.key for c in flt.must] == ["filename"]
    assert flt.must[0].match.any == ["a.pdf", "b.pdf"]


def test_query_filter_without_a_group_or_filenames_is_unfiltered():
    assert retrieval.build_query_filter(_spec("c"), None, None) is None


def _two_groups(env):
    registry.bootstrap_serving_index(env.client)
    g1, g2 = make_group("alpha"), make_group("beta")
    ingest(env, "a1.pdf", g1.id, ["gradient descent converges", "learning rate schedules"])
    ingest(env, "a2.pdf", g1.id, ["batch normalization layers"])
    ingest(env, "b1.pdf", g2.id, ["gradient descent diverges", "secret beta-only finding"])
    return g1, g2


def test_search_is_confined_to_the_requested_document_group(vector_env):
    g1, g2 = _two_groups(vector_env)

    chunks = retrieval.hybrid_search(
        vector_env.client, ALIAS, "gradient descent", document_group_id=g1.id, final_limit=10, prefetch_limit=10
    )

    assert {c.filename for c in chunks} == {"a1.pdf", "a2.pdf"}  # never b1.pdf, however well it matches


def test_search_group_filter_does_not_need_the_filename_list(vector_env):
    g1, _ = _two_groups(vector_env)

    # filenames=None, narrowed=False: nothing but the group scopes this search.
    chunks = retrieval.hybrid_search(vector_env.client, ALIAS, "batch normalization", document_group_id=g1.id)

    assert chunks and all(c.filename in {"a1.pdf", "a2.pdf"} for c in chunks)


def test_a_narrowed_search_can_only_narrow_within_the_group(vector_env):
    g1, _ = _two_groups(vector_env)

    narrowed = retrieval.hybrid_search(
        vector_env.client, ALIAS, "gradient descent", filenames=["a2.pdf"], document_group_id=g1.id, narrowed=True
    )
    outside = retrieval.hybrid_search(
        vector_env.client, ALIAS, "gradient descent", filenames=["b1.pdf"], document_group_id=g1.id, narrowed=True
    )

    assert {c.filename for c in narrowed} == {"a2.pdf"}
    assert outside == []  # asking for another group's file yields nothing, not that file


def test_a_legacy_index_still_scopes_by_filename_list(vector_env):
    # No registry rows: ALIAS is a plain legacy collection of the old layout.
    vector_env.client.create_collection(
        ALIAS,
        vectors_config={"text-dense": VectorParams(size=4, distance=Distance.COSINE)},
        sparse_vectors_config={"text-sparse": SparseVectorParams()},
    )
    registry.bootstrap_serving_index(vector_env.client) if False else None
    group = make_group("alpha")
    other = make_group("beta")
    ingest(vector_env, "a1.pdf", group.id, ["gradient descent converges"])
    ingest(vector_env, "b1.pdf", other.id, ["gradient descent diverges"])

    chunks = retrieval.hybrid_search(
        vector_env.client, ALIAS, "gradient descent", filenames=["a1.pdf"], document_group_id=group.id
    )

    assert {c.filename for c in chunks} == {"a1.pdf"}


def test_search_re_resolves_once_when_the_collection_it_resolved_has_vanished(vector_env, monkeypatch):
    registry.bootstrap_serving_index(vector_env.client)
    g1 = make_group("alpha")
    ingest(vector_env, "a1.pdf", g1.id, ["gradient descent"])
    real = vector_env.client.query_points
    attempts = []

    def flaky(collection_name, **kw):
        attempts.append(collection_name)
        if len(attempts) == 1:
            raise UnexpectedResponse(404, "Not Found", b"collection missing", {})
        return real(collection_name=collection_name, **kw)

    monkeypatch.setattr(vector_env.client, "query_points", flaky)

    chunks = retrieval.hybrid_search(vector_env.client, ALIAS, "gradient descent", document_group_id=g1.id)

    assert len(attempts) == 2 and chunks


def test_points_are_stamped_with_their_document_group(vector_env):
    registry.bootstrap_serving_index(vector_env.client)
    g1 = make_group("alpha")

    payloads = ingest(vector_env, "a1.pdf", g1.id, ["one", "two"])

    assert {p["document_group_id"] for p in payloads} == {g1.id}
    stored = vector_env.client.scroll(f"{ALIAS}__v1", limit=10, with_payload=True)[0]
    assert {p.payload[TENANT_FIELD] for p in stored} == {g1.id}


def test_default_index_spec_is_the_legacy_layout():
    spec = default_index_spec("x")
    assert spec.payload_schema_version == LEGACY_SCHEMA_VERSION and not spec.supports_group_filter
