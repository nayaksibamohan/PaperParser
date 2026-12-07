import dataclasses
import json

from fastapi.testclient import TestClient

import api
from app.routers import query
from app import generation
from app.document_groups import QueryScope
from app.retrieval import RetrievedChunk

# Every /ask/stream request below now needs user_group_id/document_group_id
# (ACCESS_CONTROL_DESIGN.md sec.4); these tests are about the streaming
# generator's own behavior (trace_id propagation, PII redaction, faithfulness
# retraction), not the access-control chain itself, so it's stubbed to a
# fixed non-empty scope the same way hybrid_search etc. are stubbed below.
_GROUP_FIELDS = {"user_group_id": "ug-1", "document_group_id": "dg-1"}


def _stub_scope(monkeypatch):
    monkeypatch.setattr(
        query, "resolve_query_scope", lambda *a, **k: QueryScope(object_keys=["f.pdf"], content_version=1, document_group_id="dg-1")
    )


def _install_common_stream_mocks(monkeypatch, chunk_text="X is a distributed database."):
    disabled_rate_limit = dataclasses.replace(api.settings, api_rate_limit_per_minute=0, api_key=None)
    monkeypatch.setattr(api, "settings", disabled_rate_limit)
    _stub_scope(monkeypatch)

    chunk = RetrievedChunk(
        child_id="c1",
        parent_id="p1",
        text=chunk_text,
        parent_text="",
        paper_title="T",
        filename="f.pdf",
        page_number=3,
        tools=[],
        technologies=[],
        strategies=[],
        score=0.9,
    )

    monkeypatch.setattr(api, "get_qdrant_client", lambda: object())
    monkeypatch.setattr(query, "hybrid_search", lambda *a, **k: [chunk])
    monkeypatch.setattr(query, "rerank", lambda query, chunks, top_k=None: chunks)
    monkeypatch.setattr(query, "rewrite_query", lambda history, question: question)
    monkeypatch.setattr(query, "answer_from_tables", lambda question, filenames=None: None)
    monkeypatch.setattr(query, "get_cached", lambda key: None)
    monkeypatch.setattr(query, "set_cached", lambda key, value: None)
    monkeypatch.setattr(query, "judge_faithfulness", lambda answer, blocks: {"faithful": "yes", "explanation": "ok"})
    monkeypatch.setattr(query, "remember_qa", lambda *a, **k: None)


def _sse_events(raw_text: str) -> list[dict]:
    return [json.loads(line[len("data: ") :]) for line in raw_text.splitlines() if line.startswith("data: ")]


def test_ask_stream_completes_without_crashing_and_reassembles_correctly(monkeypatch):
    """Regression test for the trace_id context-propagation crash: before
    the fix, every /ask/stream request raised an unhandled ValueError
    ("Token ... was created in a different context") during generator
    cleanup once more than one chunk had been yielded, TestClient
    (raise_server_exceptions=True by default) re-raises any such exception
    into the test, so this failing would show up as a test error, not a
    silent pass."""
    _install_common_stream_mocks(monkeypatch)
    deltas = ["The database ", "is called ", "X and it ", "is distributed."]
    monkeypatch.setattr(query, "generate_grounded_answer_stream", lambda q, blocks: iter(deltas))

    client = TestClient(api.app)
    response = client.post("/ask/stream", json={"question": "What is X?", **_GROUP_FIELDS})

    assert response.status_code == 200
    events = _sse_events(response.text)
    done_events = [e for e in events if e.get("done")]
    assert len(done_events) == 1
    assert done_events[0]["trace_id"]
    assert done_events[0]["pii_flagged"] is False

    reassembled = "".join(e["delta"] for e in events if "delta" in e)
    assert reassembled == "".join(deltas)


def test_ask_stream_cache_hit_path_also_completes_without_crashing(monkeypatch):
    """cached_event_stream() had the identical bug (two yields inside one
    bind_trace_id block) - this exercises that path specifically."""
    disabled_rate_limit = dataclasses.replace(api.settings, api_rate_limit_per_minute=0, api_key=None)
    monkeypatch.setattr(api, "settings", disabled_rate_limit)
    _stub_scope(monkeypatch)
    monkeypatch.setattr(query, "remember_qa", lambda *a, **k: None)
    monkeypatch.setattr(
        query,
        "get_cached",
        lambda key: {
            "response": {
                "answer": "Cached answer.",
                "rewritten_question": "What is X?",
                "citations": [],
                "table_result": None,
                "faithfulness": "yes",
            },
        },
    )

    client = TestClient(api.app)
    response = client.post("/ask/stream", json={"question": "What is X?", **_GROUP_FIELDS})

    assert response.status_code == 200
    events = _sse_events(response.text)
    assert any(e.get("delta") == "Cached answer." for e in events)
    done_events = [e for e in events if e.get("done")]
    assert len(done_events) == 1
    assert done_events[0]["trace_id"]


def test_ask_stream_redacts_pii_before_it_reaches_the_client(monkeypatch):
    _install_common_stream_mocks(monkeypatch)
    # Split into many small deltas (like real token-by-token streaming) and
    # padded well past the 80-char holdback buffer, so the email is fully
    # buffered - never flushed - before the incremental PII scan ever runs.
    deltas = [
        "Contact ", "the ", "author ", "at ", "bob@example.com ", "for ", "more ",
        "details ", "about ", "this ", "important ", "groundbreaking ", "research ",
        "work ", "described ", "in ", "this ", "very ", "same ", "paper.",
    ]
    monkeypatch.setattr(query, "generate_grounded_answer_stream", lambda q, blocks: iter(deltas))

    client = TestClient(api.app)
    response = client.post("/ask/stream", json={"question": "How do I contact the author?", **_GROUP_FIELDS})

    assert response.status_code == 200
    assert "bob@example.com" not in response.text

    events = _sse_events(response.text)
    assert any(e.get("redacted") for e in events)
    done_events = [e for e in events if e.get("done")]
    assert done_events[0]["pii_flagged"] is True


def test_ask_stream_redacts_pii_found_only_in_the_final_holdback_tail(monkeypatch):
    """PII sitting entirely within the last <=80 held-back characters is
    only caught by the post-loop final-buffer scan, not the incremental
    release-time scan - a distinct code path from the test above."""
    _install_common_stream_mocks(monkeypatch)
    deltas = ["My phone number is 555-123-4567."]
    monkeypatch.setattr(query, "generate_grounded_answer_stream", lambda q, blocks: iter(deltas))

    client = TestClient(api.app)
    response = client.post("/ask/stream", json={"question": "What is the contact number?", **_GROUP_FIELDS})

    assert response.status_code == 200
    assert "555-123-4567" not in response.text
    events = _sse_events(response.text)
    assert any(e.get("redacted") for e in events)


def test_ask_stream_signals_retraction_on_unfaithful_answer(monkeypatch):
    """Streaming can't un-send tokens already delivered, but the final
    `done` event should still tell a cooperating client to discard what it
    just displayed and show corrected_answer instead, once the post-hoc
    faithfulness judge (which can only run after the full answer has been
    streamed) comes back "no"."""
    _install_common_stream_mocks(monkeypatch)
    monkeypatch.setattr(query, "judge_faithfulness", lambda answer, blocks: {"faithful": "no", "explanation": "not grounded"})
    deltas = ["X invented ", "a time machine."]
    monkeypatch.setattr(query, "generate_grounded_answer_stream", lambda q, blocks: iter(deltas))

    client = TestClient(api.app)
    response = client.post("/ask/stream", json={"question": "What is X?", **_GROUP_FIELDS})

    assert response.status_code == 200
    events = _sse_events(response.text)
    # The (unfaithful) tokens were still streamed - that part can't be undone.
    reassembled = "".join(e["delta"] for e in events if "delta" in e)
    assert reassembled == "".join(deltas)

    done_events = [e for e in events if e.get("done")]
    assert len(done_events) == 1
    assert done_events[0]["faithfulness"] == "no"
    assert done_events[0]["retract"] is True
    assert done_events[0]["corrected_answer"] == query.FAITHFULNESS_CHECK_FAILED_MESSAGE


def test_ask_stream_cache_hit_never_signals_retraction(monkeypatch):
    """A cached entry is only ever stored when faithfulness != "no" (see the
    set_cached call in the live-generation path), so the cached response
    path should always report retract=False for a consistent done-event
    shape regardless of cache hit/miss."""
    disabled_rate_limit = dataclasses.replace(api.settings, api_rate_limit_per_minute=0, api_key=None)
    monkeypatch.setattr(api, "settings", disabled_rate_limit)
    _stub_scope(monkeypatch)
    monkeypatch.setattr(query, "remember_qa", lambda *a, **k: None)
    monkeypatch.setattr(
        query,
        "get_cached",
        lambda key: {
            "response": {
                "answer": "Cached answer.",
                "rewritten_question": "What is X?",
                "citations": [],
                "table_result": None,
                "faithfulness": "yes",
            },
        },
    )

    client = TestClient(api.app)
    response = client.post("/ask/stream", json={"question": "What is X?", **_GROUP_FIELDS})

    done_events = [e for e in _sse_events(response.text) if e.get("done")]
    assert done_events[0]["retract"] is False
    assert done_events[0]["corrected_answer"] is None


def test_ask_stream_not_found_path_completes_without_crashing(monkeypatch):
    _install_common_stream_mocks(monkeypatch)
    below_threshold_settings = dataclasses.replace(api.settings, api_rate_limit_per_minute=0, api_key=None, relevance_score_threshold=1.1)
    # filter_relevant_chunks lives in app.generation and reads its own
    # module-level `settings` binding, not api's - both must be patched.
    monkeypatch.setattr(api, "settings", below_threshold_settings)
    monkeypatch.setattr(generation, "settings", below_threshold_settings)

    def fail_if_called(*a, **k):
        raise AssertionError("generate_grounded_answer_stream should not be called with no relevant context")

    monkeypatch.setattr(query, "generate_grounded_answer_stream", fail_if_called)

    client = TestClient(api.app)
    response = client.post("/ask/stream", json={"question": "What is X?", **_GROUP_FIELDS})

    assert response.status_code == 200
    events = _sse_events(response.text)
    assert any(e.get("delta") == query.NOT_FOUND_MESSAGE for e in events)
