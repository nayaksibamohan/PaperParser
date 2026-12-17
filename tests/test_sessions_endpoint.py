import dataclasses
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import api
from app.auth import create_access_token
from app.cost_tracking import record_cost
from app.document_groups import QueryScope
from app.routers import query, sessions
from tests.conftest import reset_app_db

# POST /sessions/{id}/messages now requires user_group_id/document_group_id
# on every request (ACCESS_CONTROL_DESIGN.md sec.4/5) - these tests are
# about session/cost persistence, not the access-control chain itself (see
# test_documents_endpoint.py for that), so the chain is stubbed to a fixed
# result and the fields are merged into every request body below.
_GROUP_FIELDS = {"user_group_id": "ug-1", "document_group_id": "dg-1"}


def _stub_scope(monkeypatch):
    monkeypatch.setattr(
        query, "resolve_query_scope", lambda *a, **k: QueryScope(object_keys=["f.pdf"], content_version=1, document_group_id="dg-1")
    )


def _disable_auth_gates(monkeypatch):
    disabled = dataclasses.replace(api.settings, api_rate_limit_per_minute=0, api_key=None)
    monkeypatch.setattr(api, "settings", disabled)


def _bearer_for(user_id: str, role: str = "user") -> dict:
    user = SimpleNamespace(id=user_id, email=f"{user_id}@example.com", role=role)
    return {"Authorization": f"Bearer {create_access_token(user)}"}


def _seed_stub_groups() -> None:
    """_stub_scope fakes access control with the literal ids in
    _GROUP_FIELDS, but persisted QueryMessage rows carry real FKs to
    user_groups/document_groups - so those ids must exist as rows."""
    from app.db import get_session
    from app.models import DocumentGroup, UserGroup

    with get_session() as session:
        session.add(UserGroup(id=_GROUP_FIELDS["user_group_id"], name="stub-ug", owner_id="stub-owner", created_by="stub-owner"))
        session.add(DocumentGroup(id=_GROUP_FIELDS["document_group_id"], name="stub-dg", owner_id="stub-owner", created_by="stub-owner"))


@pytest.fixture
def client(monkeypatch):
    reset_app_db()
    _seed_stub_groups()
    _disable_auth_gates(monkeypatch)
    return TestClient(api.app)


def _install_ask_pipeline_mocks(monkeypatch, answer="An answer.", record_a_call=True):
    """Mocks the same pipeline pieces api.ask() calls - matching the
    convention already used throughout tests/test_api_routes.py - so
    POST /sessions/{id}/messages (which calls ask() directly, not over
    HTTP) exercises real session/cost wiring around a fake generation
    call."""
    _stub_scope(monkeypatch)
    monkeypatch.setattr(query, "get_qdrant_client", lambda: object())
    monkeypatch.setattr(query, "hybrid_search", lambda *a, **k: [])
    monkeypatch.setattr(query, "rerank", lambda q, chunks, top_k=None: chunks)
    monkeypatch.setattr(query, "rewrite_query", lambda history, question: question)
    monkeypatch.setattr(query, "answer_from_tables", lambda question, filenames=None: None)
    monkeypatch.setattr(query, "get_cached", lambda key: None)
    monkeypatch.setattr(query, "set_cached", lambda key, value: None)
    monkeypatch.setattr(query, "remember_qa", lambda *a, **k: None)

    def fake_answer_question(q, chunks, table_answer):
        if record_a_call:
            # Simulates a real OpenAI call happening inside generation,
            # under whatever trace_id/session_id ask()/post_session_message
            # have bound at this point - this is what makes the cost
            # rollup assertions below meaningful rather than trivially 0.
            record_cost("generation", "gpt-4o-mini-2024-07-18", prompt_tokens=100, completion_tokens=50)
        return (answer, [], None, "yes", "")

    monkeypatch.setattr(query, "answer_question", fake_answer_question)


def test_create_session_returns_it_with_no_title_by_default(client):
    response = client.post("/sessions", json={}, headers=_bearer_for("user-a"))
    assert response.status_code == 201
    assert response.json()["title"] is None


def test_list_sessions_only_returns_current_principals_own_sessions(client):
    client.post("/sessions", json={"title": "a1"}, headers=_bearer_for("user-a"))
    client.post("/sessions", json={"title": "b1"}, headers=_bearer_for("user-b"))

    response_a = client.get("/sessions", headers=_bearer_for("user-a"))
    assert [s["title"] for s in response_a.json()] == ["a1"]


def test_get_get_session_returns_404_for_another_users_session(client):
    created = client.post("/sessions", json={}, headers=_bearer_for("user-a"))
    session_id = created.json()["id"]

    own = client.get(f"/sessions/{session_id}", headers=_bearer_for("user-a"))
    other = client.get(f"/sessions/{session_id}", headers=_bearer_for("user-b"))

    assert own.status_code == 200
    assert other.status_code == 404


def test_get_session_returns_404_for_unknown_id(client):
    response = client.get("/sessions/does-not-exist", headers=_bearer_for("user-a"))
    assert response.status_code == 404


def test_post_session_message_persists_both_turns_and_returns_the_answer(client, monkeypatch):
    _install_ask_pipeline_mocks(monkeypatch, answer="X is a distributed database.")

    created = client.post("/sessions", json={}, headers=_bearer_for("user-a"))
    session_id = created.json()["id"]

    response = client.post(
        f"/sessions/{session_id}/messages", json={"question": "What is X?", **_GROUP_FIELDS}, headers=_bearer_for("user-a")
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "X is a distributed database."
    assert body["trace_id"]
    assert body["prompt_tokens"] == 100
    assert body["completion_tokens"] == 50
    assert body["cost_usd"] > 0

    detail = client.get(f"/sessions/{session_id}", headers=_bearer_for("user-a")).json()
    assert [(m["role"], m["content"]) for m in detail["messages"]] == [
        ("user", "What is X?"),
        ("assistant", "X is a distributed database."),
    ]
    assert detail["title"] == "What is X?"


def test_post_session_message_persists_citations_and_faithfulness_for_reload(client, monkeypatch):
    """Regression test: citations/faithfulness/reasoning used to only ever
    exist in the immediate POST response - a page reload (GET /sessions/{id})
    re-fetched persisted messages that never carried them."""
    from app.schemas import Citation

    citation = Citation(filename="paper.pdf", paper_title="A Paper", page_number=3, chunk_id="c1", score=0.9)
    _stub_scope(monkeypatch)
    monkeypatch.setattr(query, "get_qdrant_client", lambda: object())
    monkeypatch.setattr(query, "hybrid_search", lambda *a, **k: [])
    monkeypatch.setattr(query, "rerank", lambda q, chunks, top_k=None: chunks)
    monkeypatch.setattr(query, "rewrite_query", lambda history, question: question)
    monkeypatch.setattr(query, "answer_from_tables", lambda question, filenames=None: None)
    monkeypatch.setattr(query, "get_cached", lambda key: None)
    monkeypatch.setattr(query, "set_cached", lambda key, value: None)
    monkeypatch.setattr(
        query,
        "answer_question",
        lambda q, chunks, table_answer: ("X is a database.", [citation], None, "partially", "block 1 says so"),
    )

    created = client.post("/sessions", json={}, headers=_bearer_for("user-a"))
    session_id = created.json()["id"]

    response = client.post(
        f"/sessions/{session_id}/messages", json={"question": "What is X?", **_GROUP_FIELDS}, headers=_bearer_for("user-a")
    )
    assert response.status_code == 200

    detail = client.get(f"/sessions/{session_id}", headers=_bearer_for("user-a")).json()
    user_message, assistant_message = detail["messages"]
    assert user_message["citations"] == []
    assert user_message["faithfulness"] is None
    assert assistant_message["citations"] == [citation.model_dump(mode="json")]
    assert assistant_message["faithfulness"] == "partially"
    assert assistant_message["reasoning"] == "block 1 says so"


def test_post_session_message_returns_404_for_another_users_session(client, monkeypatch):
    _install_ask_pipeline_mocks(monkeypatch)

    created = client.post("/sessions", json={}, headers=_bearer_for("user-a"))
    session_id = created.json()["id"]

    response = client.post(
        f"/sessions/{session_id}/messages", json={"question": "What is X?", **_GROUP_FIELDS}, headers=_bearer_for("user-b")
    )
    assert response.status_code == 404


def test_post_session_message_threads_prior_turns_as_history(client, monkeypatch):
    """The whole point of a server-side session: the client doesn't resend
    history - the server derives it from persisted messages and passes it
    into the same rewrite_query() the plain /ask endpoint uses."""
    _install_ask_pipeline_mocks(monkeypatch, answer="first answer")

    captured_history = []

    def fake_rewrite_query(history, question):
        captured_history.append(history)
        return question

    monkeypatch.setattr(query, "rewrite_query", fake_rewrite_query)

    created = client.post("/sessions", json={}, headers=_bearer_for("user-a"))
    session_id = created.json()["id"]

    client.post(f"/sessions/{session_id}/messages", json={"question": "Who is Bob?", **_GROUP_FIELDS}, headers=_bearer_for("user-a"))
    assert captured_history[-1] == []

    _install_ask_pipeline_mocks(monkeypatch, answer="second answer")
    monkeypatch.setattr(query, "rewrite_query", fake_rewrite_query)
    client.post(f"/sessions/{session_id}/messages", json={"question": "How old is he?", **_GROUP_FIELDS}, headers=_bearer_for("user-a"))

    assert captured_history[-1] == [
        {"role": "user", "content": "Who is Bob?"},
        {"role": "assistant", "content": "first answer"},
    ]


def test_session_cost_endpoint_sums_across_two_messages(client, monkeypatch):
    _install_ask_pipeline_mocks(monkeypatch)

    created = client.post("/sessions", json={}, headers=_bearer_for("user-a"))
    session_id = created.json()["id"]

    client.post(f"/sessions/{session_id}/messages", json={"question": "Q1", **_GROUP_FIELDS}, headers=_bearer_for("user-a"))
    client.post(f"/sessions/{session_id}/messages", json={"question": "Q2", **_GROUP_FIELDS}, headers=_bearer_for("user-a"))

    cost = client.get(f"/sessions/{session_id}/cost", headers=_bearer_for("user-a")).json()

    assert cost["prompt_tokens"] == 200
    assert cost["completion_tokens"] == 100
    assert len(cost["calls"]) == 2


def test_session_cost_endpoint_returns_404_for_another_users_session(client, monkeypatch):
    _install_ask_pipeline_mocks(monkeypatch)

    created = client.post("/sessions", json={}, headers=_bearer_for("user-a"))
    session_id = created.json()["id"]
    client.post(f"/sessions/{session_id}/messages", json={"question": "Q1", **_GROUP_FIELDS}, headers=_bearer_for("user-a"))

    response = client.get(f"/sessions/{session_id}/cost", headers=_bearer_for("user-b"))
    assert response.status_code == 404


def test_trace_cost_endpoint_scoped_to_the_owning_principal(client, monkeypatch):
    _install_ask_pipeline_mocks(monkeypatch)

    created = client.post("/sessions", json={}, headers=_bearer_for("user-a"))
    session_id = created.json()["id"]
    message = client.post(
        f"/sessions/{session_id}/messages", json={"question": "Q1", **_GROUP_FIELDS}, headers=_bearer_for("user-a")
    ).json()
    trace_id = message["trace_id"]

    own_response = client.get(f"/trace/{trace_id}/cost", headers=_bearer_for("user-a"))
    other_response = client.get(f"/trace/{trace_id}/cost", headers=_bearer_for("user-b"))

    assert own_response.status_code == 200
    assert own_response.json()["prompt_tokens"] == 100
    assert other_response.status_code == 404


def test_trace_cost_endpoint_returns_404_for_a_trace_with_no_session(client):
    response = client.get("/trace/some-random-trace-id/cost", headers=_bearer_for("user-a"))
    assert response.status_code == 404


def test_trace_cost_endpoint_returns_200_for_a_cache_hit_turn(client, monkeypatch):
    """Regression test: a turn served from ask()'s exact-match cache makes
    zero OpenAI calls (so zero CallCost rows), but the trace still belongs
    to a real session the caller owns - get_trace_owner must resolve that
    via the QueryMessage row post_session_message always writes, not just
    via CallCost."""
    _install_ask_pipeline_mocks(monkeypatch)
    monkeypatch.setattr(
        query,
        "get_cached",
        lambda key: {
            "response": {
                "answer": "Cached answer.",
                "rewritten_question": "Q1",
                "citations": [],
                "table_result": None,
                "faithfulness": "yes",
            }
        },
    )

    created = client.post("/sessions", json={}, headers=_bearer_for("user-a"))
    session_id = created.json()["id"]

    message = client.post(
        f"/sessions/{session_id}/messages", json={"question": "Q1", **_GROUP_FIELDS}, headers=_bearer_for("user-a")
    ).json()
    assert message["answer"] == "Cached answer."
    assert message["cost_usd"] == 0.0

    response = client.get(f"/trace/{message['trace_id']}/cost", headers=_bearer_for("user-a"))
    assert response.status_code == 200
    assert response.json()["prompt_tokens"] == 0


def test_post_session_message_caps_history_to_the_configured_window(client, monkeypatch):
    """Regression test: history used to be rebuilt from the session's
    entire, ever-growing message list on every turn - unbounded per-turn
    OpenAI cost/latency as a conversation grows. It's now capped to the
    most recent sessions.SESSION_HISTORY_WINDOW_TURNS turns."""
    captured_history_lengths = []

    def fake_rewrite_query(history, question):
        captured_history_lengths.append(len(history))
        return question

    created = client.post("/sessions", json={}, headers=_bearer_for("user-a"))
    session_id = created.json()["id"]

    for i in range(sessions.SESSION_HISTORY_WINDOW_TURNS + 5):
        _install_ask_pipeline_mocks(monkeypatch, answer=f"answer-{i}")
        monkeypatch.setattr(query, "rewrite_query", fake_rewrite_query)
        client.post(
            f"/sessions/{session_id}/messages", json={"question": f"question-{i}", **_GROUP_FIELDS}, headers=_bearer_for("user-a")
        )

    assert max(captured_history_lengths) <= sessions.SESSION_HISTORY_WINDOW_TURNS
    assert captured_history_lengths[-1] == sessions.SESSION_HISTORY_WINDOW_TURNS


def test_post_session_message_rejects_an_overly_long_question(client, monkeypatch):
    _install_ask_pipeline_mocks(monkeypatch)
    created = client.post("/sessions", json={}, headers=_bearer_for("user-a"))
    session_id = created.json()["id"]

    response = client.post(
        f"/sessions/{session_id}/messages", json={"question": "x" * 8001, **_GROUP_FIELDS}, headers=_bearer_for("user-a")
    )
    assert response.status_code == 422


# --- answer modes: agentic / search / streaming ------------------------------


def _install_pipeline_stubs_without_generation(monkeypatch):
    """Everything _install_ask_pipeline_mocks stubs EXCEPT answer_question -
    for the agentic/search/stream modes, which don't go through it."""
    _stub_scope(monkeypatch)
    monkeypatch.setattr(query, "get_qdrant_client", lambda: object())
    monkeypatch.setattr(query, "rerank", lambda q, chunks, top_k=None: chunks)
    monkeypatch.setattr(query, "rewrite_query", lambda history, question: question)
    monkeypatch.setattr(query, "answer_from_tables", lambda question, filenames=None: None)
    monkeypatch.setattr(query, "get_cached", lambda key: None)
    monkeypatch.setattr(query, "set_cached", lambda key, value: None)
    monkeypatch.setattr(query, "remember_qa", lambda *a, **k: None)


def _make_chunk(text="X is a distributed database."):
    from app.retrieval import RetrievedChunk

    return RetrievedChunk(
        child_id="c1",
        parent_id="p1",
        text=text,
        parent_text="",
        paper_title="A Paper",
        filename="f.pdf",
        page_number=3,
        tools=[],
        technologies=[],
        strategies=[],
        score=0.9,
    )


def _new_session(client) -> str:
    return client.post("/sessions", json={}, headers=_bearer_for("user-a")).json()["id"]


def test_post_session_message_agentic_mode_runs_the_agent_and_persists_the_turn(client, monkeypatch):
    _install_pipeline_stubs_without_generation(monkeypatch)
    captured = {}

    def fake_agentic_ask(question, history=None, filenames=None, max_iterations=4, **kwargs):
        captured["max_iterations"] = max_iterations
        record_cost("agent", "gpt-4o-mini-2024-07-18", prompt_tokens=100, completion_tokens=50)
        return {
            "answer": "Agent answer.",
            "citations": [],
            "iterations": 2,
            "tool_calls_made": ["search_papers", "query_tables"],
            "faithfulness": "yes",
        }

    monkeypatch.setattr(query, "agentic_ask", fake_agentic_ask)
    session_id = _new_session(client)

    response = client.post(
        f"/sessions/{session_id}/messages",
        json={"question": "What is X?", "mode": "agentic", "max_iterations": 6, **_GROUP_FIELDS},
        headers=_bearer_for("user-a"),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "agentic"
    assert body["answer"] == "Agent answer."
    assert body["iterations"] == 2
    assert body["tool_calls_made"] == ["search_papers", "query_tables"]
    assert body["prompt_tokens"] == 100  # cost is attributed to the session/trace
    assert captured["max_iterations"] == 6

    detail = client.get(f"/sessions/{session_id}", headers=_bearer_for("user-a")).json()
    assert [(m["role"], m["content"]) for m in detail["messages"]] == [
        ("user", "What is X?"),
        ("assistant", "Agent answer."),
    ]


def test_post_session_message_search_mode_returns_passages_without_generating(client, monkeypatch):
    _install_pipeline_stubs_without_generation(monkeypatch)
    monkeypatch.setattr(query, "hybrid_search", lambda *a, **k: [_make_chunk()])

    def fail_if_called(*a, **k):
        raise AssertionError("search mode must not call the answer generator")

    monkeypatch.setattr(query, "answer_question", fail_if_called)
    session_id = _new_session(client)

    response = client.post(
        f"/sessions/{session_id}/messages",
        json={"question": "distributed database", "mode": "search", **_GROUP_FIELDS},
        headers=_bearer_for("user-a"),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "search"
    assert "X is a distributed database." in body["answer"]
    assert body["citations"][0]["filename"] == "f.pdf"
    assert body["citations"][0]["page_number"] == 3

    detail = client.get(f"/sessions/{session_id}", headers=_bearer_for("user-a")).json()
    assert detail["messages"][-1]["role"] == "assistant"
    assert "X is a distributed database." in detail["messages"][-1]["content"]


def test_post_session_message_rejects_an_unknown_mode(client):
    session_id = _new_session(client)
    response = client.post(
        f"/sessions/{session_id}/messages",
        json={"question": "x", "mode": "telepathy", **_GROUP_FIELDS},
        headers=_bearer_for("user-a"),
    )
    assert response.status_code == 422


def _sse_events(raw_text: str) -> list[dict]:
    import json

    return [json.loads(line[len("data: ") :]) for line in raw_text.splitlines() if line.startswith("data: ")]


def test_post_session_message_stream_relays_tokens_and_persists_the_turn(client, monkeypatch):
    _install_pipeline_stubs_without_generation(monkeypatch)
    monkeypatch.setattr(query, "hybrid_search", lambda *a, **k: [_make_chunk()])
    monkeypatch.setattr(query, "judge_faithfulness", lambda answer, blocks: {"faithful": "yes", "explanation": "ok"})
    monkeypatch.setattr(query, "generate_grounded_answer_stream", lambda q, blocks: iter(["X is ", "a database."]))
    session_id = _new_session(client)

    response = client.post(
        f"/sessions/{session_id}/messages/stream",
        json={"question": "What is X?", **_GROUP_FIELDS},
        headers=_bearer_for("user-a"),
    )

    assert response.status_code == 200
    events = _sse_events(response.text)
    streamed = "".join(e["delta"] for e in events if "delta" in e)
    done = [e for e in events if e.get("done")]
    assert streamed == "X is a database."
    assert len(done) == 1 and done[0]["faithfulness"] == "yes"

    detail = client.get(f"/sessions/{session_id}", headers=_bearer_for("user-a")).json()
    assert [(m["role"], m["content"]) for m in detail["messages"]] == [
        ("user", "What is X?"),
        ("assistant", "X is a database."),
    ]
    assert detail["messages"][-1]["trace_id"] == done[0]["trace_id"]
    assert detail["messages"][-1]["citations"][0]["filename"] == "f.pdf"


def test_post_session_message_stream_persists_corrected_answer_when_retracted(client, monkeypatch):
    _install_pipeline_stubs_without_generation(monkeypatch)
    monkeypatch.setattr(query, "hybrid_search", lambda *a, **k: [_make_chunk()])
    monkeypatch.setattr(query, "judge_faithfulness", lambda answer, blocks: {"faithful": "no", "explanation": "bad"})
    monkeypatch.setattr(query, "generate_grounded_answer_stream", lambda q, blocks: iter(["An unsupported claim."]))
    session_id = _new_session(client)

    response = client.post(
        f"/sessions/{session_id}/messages/stream",
        json={"question": "What is X?", **_GROUP_FIELDS},
        headers=_bearer_for("user-a"),
    )

    done = [e for e in _sse_events(response.text) if e.get("done")][0]
    assert done["retract"] is True
    detail = client.get(f"/sessions/{session_id}", headers=_bearer_for("user-a")).json()
    assert detail["messages"][-1]["content"] == done["corrected_answer"]


def test_post_session_message_stream_returns_404_for_another_users_session(client):
    session_id = _new_session(client)
    response = client.post(
        f"/sessions/{session_id}/messages/stream",
        json={"question": "x", **_GROUP_FIELDS},
        headers=_bearer_for("user-b"),
    )
    assert response.status_code == 404
