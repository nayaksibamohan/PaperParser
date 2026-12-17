"""Reindex tooling: build / verify / evaluate / switch / rollback / retire,
dual-writing during a build, and legacy adoption."""

import pytest
from qdrant_client.models import Distance, PointStruct, SparseVector, SparseVectorParams, VectorParams

from app import index_registry as registry, reindex
from app.qdrant_store import get_alias_target
from tests.vector_helpers import ALIAS, ingest, make_group, points_by_file

quiet = lambda *_a, **_k: None  # noqa: E731


def _seed(env, files=None):
    registry.bootstrap_serving_index(env.client)
    g1, g2 = make_group("alpha"), make_group("beta")
    ingest(env, "a1.pdf", g1.id, ["gradient descent converges", "learning rate schedules"])
    ingest(env, "b1.pdf", g2.id, ["gradient descent diverges", "beta only finding"])
    return g1, g2


def _build(env, **kw):
    kw.setdefault("settle_seconds", 0)
    kw.setdefault("progress", quiet)
    return reindex.build_candidate(env.client, **kw)


def _pass_eval(info):
    registry.record_evaluation(info.collection_name, True, {"ok": True})


def test_same_model_build_copies_vectors_without_calling_the_embedding_api(vector_env):
    _seed(vector_env)
    before = vector_env.embedded_texts()

    info, report = _build(vector_env)

    assert vector_env.embedded_texts() == before
    assert report.clean and info.status == "ready" and info.point_count == 4
    assert points_by_file(vector_env.client, info.collection_name) == {"a1.pdf": 2, "b1.pdf": 2}


def test_new_model_build_re_embeds_stored_text_with_the_new_model_and_dimension(vector_env):
    _seed(vector_env)

    info, report = _build(vector_env, embedding_model="fake-large", embedding_dim=6)

    assert report.clean and info.embedding_dim == 6
    assert ("fake-large", 6, 2) in vector_env.embed_calls or sum(
        n for m, d, n in vector_env.embed_calls if (m, d) == ("fake-large", 6)
    ) == 4


def test_only_one_candidate_may_be_in_flight(vector_env):
    _seed(vector_env)
    _build(vector_env)

    with pytest.raises(reindex.ReindexError, match="already"):
        _build(vector_env)


def test_uploads_during_a_build_reach_both_indexes(vector_env):
    g1, _ = _seed(vector_env)
    info, _ = _build(vector_env)

    ingest(vector_env, "a2.pdf", g1.id, ["new paper during reindex"])

    assert points_by_file(vector_env.client, f"{ALIAS}__v1")["a2.pdf"] == 1
    assert points_by_file(vector_env.client, info.collection_name)["a2.pdf"] == 1


def test_a_failed_write_to_a_non_live_index_is_tolerated_and_repaired_by_verify(vector_env, monkeypatch):
    monkeypatch.setattr('tenacity.nap.time.sleep', lambda *_: None)
    g1, _ = _seed(vector_env)
    info, _ = _build(vector_env)
    real = vector_env.client.upsert

    def flaky(collection_name, **kw):
        if collection_name.startswith(info.collection_name):
            raise ConnectionError("candidate unavailable")
        return real(collection_name=collection_name, **kw)

    monkeypatch.setattr(vector_env.client, "upsert", flaky)
    ingest(vector_env, "a2.pdf", g1.id, ["written while candidate was down"])  # must not raise
    monkeypatch.setattr(vector_env.client, "upsert", real)
    assert "a2.pdf" not in points_by_file(vector_env.client, info.collection_name)

    report = reindex.verify_candidate(vector_env.client, info.collection_name, progress=quiet)

    assert report.clean
    assert points_by_file(vector_env.client, info.collection_name)["a2.pdf"] == 1


def test_a_failed_write_to_the_live_index_fails_the_ingest(vector_env, monkeypatch):
    monkeypatch.setattr('tenacity.nap.time.sleep', lambda *_: None)
    g1, _ = _seed(vector_env)
    real = vector_env.client.upsert

    def down(collection_name, **kw):
        raise ConnectionError("live down")

    monkeypatch.setattr(vector_env.client, "upsert", down)
    with pytest.raises(Exception):
        ingest(vector_env, "a2.pdf", g1.id, ["x"])
    monkeypatch.setattr(vector_env.client, "upsert", real)


def test_verify_detects_and_repairs_missing_extra_and_mislabelled_points(vector_env):
    _seed(vector_env)
    info, _ = _build(vector_env)
    c = vector_env.client
    cand = info.collection_name
    from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue

    c.delete(cand, FilterSelector(filter=Filter(must=[FieldCondition(key="filename", match=MatchValue(value="b1.pdf"))])))
    c.upsert(cand, [PointStruct(id=999, vector={"text-dense": [1, 0, 0, 0]}, payload={"filename": "ghost.pdf", "document_group_id": "x"})])
    c.set_payload(cand, {"document_group_id": "wrong"}, points=[p.id for p in c.scroll(cand, limit=50)[0] if p.payload["filename"] == "a1.pdf"])

    report = reindex.audit(c, registry.get_resolution(c, force=True).live, info.spec)
    assert not report.clean

    fixed = reindex.verify_candidate(c, cand, progress=quiet)
    assert fixed.clean
    assert points_by_file(c, cand) == {"a1.pdf": 2, "b1.pdf": 2}


def test_switch_requires_ready_status_and_a_passed_eval(vector_env):
    _seed(vector_env)
    info, _ = _build(vector_env)

    with pytest.raises(reindex.ReindexError, match="eval"):
        reindex.switch_to(vector_env.client, info.collection_name, progress=quiet)

    registry.set_status(info.collection_name, registry.STATUS_BUILDING)
    with pytest.raises(reindex.ReindexError, match="ready"):
        reindex.switch_to(vector_env.client, info.collection_name, skip_eval=True, progress=quiet)


def test_evaluate_candidate_gates_on_tolerance(vector_env, tmp_path):
    _seed(vector_env)
    info, _ = _build(vector_env)
    import json

    dataset = tmp_path / "eval.json"
    dataset.write_text(json.dumps([{"query": "q1"}, {"query": "q2"}]))
    scores = {f"{ALIAS}__v1": 0.80, info.collection_name: 0.75}

    def fake_eval(client, entry, use_rerank, top_k, collection):
        return {m: scores[collection] for m in reindex._EVAL_METRICS}

    result = reindex.evaluate_candidate(
        vector_env.client, info.collection_name, dataset_path=dataset, evaluate_fn=fake_eval
    )
    assert result["passed"] is False  # dropped 0.05 > 0.02 tolerance
    assert registry.get_version(info.collection_name).eval_passed is False

    scores[info.collection_name] = 0.79
    result = reindex.evaluate_candidate(
        vector_env.client, info.collection_name, dataset_path=dataset, evaluate_fn=fake_eval
    )
    assert result["passed"] is True
    assert registry.get_version(info.collection_name).eval_passed is True


def test_switch_repoints_the_alias_atomically_and_keeps_the_old_index_as_standby(vector_env):
    _seed(vector_env)
    info, _ = _build(vector_env)
    _pass_eval(info)

    reindex.switch_to(vector_env.client, info.collection_name, progress=quiet)

    assert get_alias_target(vector_env.client, ALIAS) == info.collection_name
    statuses = {v.collection_name: v.status for v in registry.list_versions(ALIAS)}
    assert statuses == {f"{ALIAS}__v1": "standby", info.collection_name: "live"}
    assert registry.get_serving_index(vector_env.client).collection_name == info.collection_name


def test_the_standby_keeps_receiving_writes_so_rollback_loses_nothing(vector_env):
    g1, _ = _seed(vector_env)
    info, _ = _build(vector_env)
    _pass_eval(info)
    reindex.switch_to(vector_env.client, info.collection_name, progress=quiet)

    ingest(vector_env, "a3.pdf", g1.id, ["uploaded after the switch"])
    rolled = reindex.rollback(vector_env.client, progress=quiet)

    assert rolled.collection_name == f"{ALIAS}__v1"
    assert get_alias_target(vector_env.client, ALIAS) == f"{ALIAS}__v1"
    assert points_by_file(vector_env.client, ALIAS)["a3.pdf"] == 1  # through the alias
    assert registry.get_version(info.collection_name).status == "standby"


def test_rollback_without_a_standby_is_an_error(vector_env):
    _seed(vector_env)
    with pytest.raises(reindex.ReindexError, match="standby"):
        reindex.rollback(vector_env.client, progress=quiet)


def test_retire_stops_writes_and_refuses_the_live_index(vector_env):
    g1, _ = _seed(vector_env)
    info, _ = _build(vector_env)

    with pytest.raises(reindex.ReindexError, match="live"):
        reindex.retire(vector_env.client, f"{ALIAS}__v1", progress=quiet)

    reindex.retire(vector_env.client, info.collection_name, progress=quiet)
    ingest(vector_env, "a2.pdf", g1.id, ["after retire"])
    assert "a2.pdf" not in points_by_file(vector_env.client, info.collection_name)

    reindex.retire(vector_env.client, info.collection_name, delete_data=True, progress=quiet)
    names = {c.name for c in vector_env.client.get_collections().collections}
    assert info.collection_name not in names


def test_resume_finishes_an_interrupted_backfill(vector_env, monkeypatch):
    _seed(vector_env)
    calls = {"n": 0}
    real = reindex._copy_page

    def dying(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("interrupted")
        return real(*a, **k)

    monkeypatch.setattr(reindex, "_copy_page", dying)
    with pytest.raises(RuntimeError):
        _build(vector_env)
    [cand] = [v for v in registry.list_versions(ALIAS) if v.status == "building"]
    monkeypatch.setattr(reindex, "_copy_page", real)

    report = reindex.resume_candidate(vector_env.client, cand.collection_name, progress=quiet)

    assert report.clean and registry.get_version(cand.collection_name).status == "ready"


def test_estimate_and_status_report_describe_the_indexes(vector_env):
    _seed(vector_env)
    est = reindex.estimate(vector_env.client)
    rep = reindex.status_report(vector_env.client)

    assert isinstance(est, dict) and est
    assert isinstance(rep, dict) and rep


# ------------------------------------------------------------- legacy path


def _legacy(env, with_unknown=True):
    c = env.client
    c.create_collection(
        ALIAS,
        vectors_config={"text-dense": VectorParams(size=4, distance=Distance.COSINE)},
        sparse_vectors_config={"text-sparse": SparseVectorParams()},
    )
    g = make_group("alpha")
    from tests.vector_helpers import make_document, fake_dense_vector

    make_document("old.pdf", g.id)
    pts = [PointStruct(id=1, vector={"text-dense": fake_dense_vector("t", "fake-small", 4), "text-sparse": SparseVector(indices=[1], values=[1.0])},
                       payload={"filename": "old.pdf", "child_text": "legacy text"})]
    if with_unknown:
        pts.append(PointStruct(id=2, vector={"text-dense": [0, 1, 0, 0], "text-sparse": SparseVector(indices=[2], values=[1.0])}, payload={"filename": "orphan.pdf", "child_text": "x"}))
    c.upsert(ALIAS, pts)
    registry.bootstrap_serving_index(c)
    return g


def test_legacy_backfill_adds_group_labels_and_skips_points_of_unknown_documents(vector_env):
    g = _legacy(vector_env)

    info, _ = _build(vector_env, verify=False)

    pts = {p.payload["filename"]: p.payload for p in vector_env.client.scroll(info.collection_name, limit=10, with_payload=True)[0]}
    assert pts["old.pdf"]["document_group_id"] == g.id
    assert "orphan.pdf" not in pts  # no document row -> no group -> not copied into the tenant index


def test_switching_off_a_plain_legacy_collection_needs_explicit_confirmation(vector_env):
    _legacy(vector_env, with_unknown=False)
    info, _ = _build(vector_env)
    _pass_eval(info)

    with pytest.raises(reindex.ReindexError, match="confirm"):
        reindex.switch_to(vector_env.client, info.collection_name, progress=quiet)
    assert vector_env.client.count(ALIAS).count == 1  # untouched

    reindex.switch_to(vector_env.client, info.collection_name, confirm_legacy_delete=True, progress=quiet)
    assert get_alias_target(vector_env.client, ALIAS) == info.collection_name


def test_cli_status_runs(vector_env, monkeypatch, capsys):
    _seed(vector_env)
    monkeypatch.setattr(reindex, "get_qdrant_client", lambda: vector_env.client, raising=False)

    code = reindex.main(["status"])

    assert code == 0
    assert ALIAS in capsys.readouterr().out
