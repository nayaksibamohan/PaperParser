import dataclasses
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import api
from app.routers import query
import app.auth as auth_module
from api import app
from app.auth import Principal
from app.document_groups import QueryScope

# A fixed, non-empty scope stand-in for the access-control chain
# (app.document_groups.resolve_query_scope) - these are unit tests for
# ask()/search()/ask_agentic()'s OWN logic (cache/citations/cost/PII), not
# for the access-control chain itself (see test_documents_endpoint.py and
# the dedicated app.document_groups/app.user_groups test modules for that),
# so the chain is monkeypatched to a fixed non-empty result the same way
# hybrid_search/answer_from_tables are mocked below.
_FAKE_SCOPE = QueryScope(object_keys=["f.pdf"], content_version=1, document_group_id="dg-1")


def _stub_scope(monkeypatch, scope=_FAKE_SCOPE):
    monkeypatch.setattr(query, "resolve_query_scope", lambda *a, **k: scope)


def test_new_routes_are_registered():
    paths = set(app.openapi()["paths"])
    assert "/feedback" in paths
    assert "/ask/stream" in paths
    assert "/ask" in paths
    assert "/search" in paths
    assert "/ask/agentic" in paths


def test_ask_response_model_includes_trace_id():
    from app.schemas import AskResponse

    assert "trace_id" in AskResponse.model_fields


def test_ask_response_model_includes_faithfulness():
    from app.schemas import AskResponse

    assert "faithfulness" in AskResponse.model_fields


def test_search_response_model_includes_trace_id():
    from app.schemas import SearchResponse

    assert "trace_id" in SearchResponse.model_fields


def test_ask_response_model_includes_reasoning():
    from app.schemas import AskResponse

    assert "reasoning" in AskResponse.model_fields


def test_agentic_ask_request_is_distinct_from_ask_request():
    from app.schemas import AgenticAskRequest, AskRequest

    # The original gap: agentic_ask() already accepted max_iterations, but
    # /ask/agentic reused AskRequest, which has no such field - so it was
    # unreachable through the API. AgenticAskRequest also drops top_k, which
    # has no meaning for the agentic loop (the model decides retrieval
    # internally, not a fixed top_k).
    assert "max_iterations" in AgenticAskRequest.model_fields
    assert "max_iterations" not in AskRequest.model_fields
    assert "top_k" not in AgenticAskRequest.model_fields
    assert "top_k" in AskRequest.model_fields

def test_ask_agentic_passes_max_iterations_through_to_agentic_ask(monkeypatch):
    from app.schemas import AgenticAskRequest

    disabled_rate_limit = dataclasses.replace(api.settings, api_rate_limit_per_minute=0, api_key=None)
    monkeypatch.setattr(api, "settings", disabled_rate_limit)
    _stub_scope(monkeypatch)
    monkeypatch.setattr(query, "get_cached", lambda key: None)
    monkeypatch.setattr(query, "set_cached", lambda key, value: None)
    monkeypatch.setattr(query, "remember_qa", lambda *a, **k: None)

    captured = {}

    def fake_agentic_ask(question, history=None, filenames=None, max_iterations=4, **kwargs):
        captured["max_iterations"] = max_iterations
        return {"answer": "ok", "citations": [], "iterations": 1, "tool_calls_made": [], "faithfulness": None}

    monkeypatch.setattr(query, "agentic_ask", fake_agentic_ask)

    query.ask_agentic(
        AgenticAskRequest(question="What is X?", user_group_id="ug-1", document_group_id="dg-1", max_iterations=7),
        principal=Principal(id="test-user", email="", role="user"),
    )

    assert captured["max_iterations"] == 7


def test_citation_includes_language():
    from app.schemas import Citation

    assert "language" in Citation.model_fields


# --- get_current_principal: auth + rate limiting ----------------------------


@pytest.fixture(autouse=True)
def reset_rate_limit_window():
    """check_rate_limit uses a module-level LRUTLCache keyed by
    hash(key):window - use a distinct, unpredictable-to-collide api key per
    test (via a counter) rather than trying to clear global state."""
    from app.rate_limit import _window_store

    yield
    # Best-effort cleanup so later tests in the same process aren't affected
    # by a prior test's counts against the "anonymous"/no-key bucket.
    with _window_store.lock:
        _window_store.store.clear()


def _jwt_for(user_id: str, role: str = "user") -> str:
    user = SimpleNamespace(id=user_id, email=f"{user_id}@example.com", role=role)
    return "Bearer " + auth_module.create_access_token(user)

def test_get_current_principal_rejects_wrong_api_key(monkeypatch):
    configured = dataclasses.replace(api.settings, api_key="secret", api_rate_limit_per_minute=0)
    monkeypatch.setattr(auth_module, "settings", configured)

    with pytest.raises(HTTPException) as exc_info:
        auth_module.get_current_principal(authorization=None, x_api_key="wrong")
    assert exc_info.value.status_code == 401


def test_get_current_principal_accepts_correct_api_key(monkeypatch):
    configured = dataclasses.replace(api.settings, api_key="secret", api_rate_limit_per_minute=0)
    monkeypatch.setattr(auth_module, "settings", configured)

    principal = auth_module.get_current_principal(authorization=None, x_api_key="secret")
    assert principal.role == "service"


def test_get_current_principal_accepts_valid_jwt(monkeypatch):
    configured = dataclasses.replace(api.settings, api_key=None, api_rate_limit_per_minute=0)
    monkeypatch.setattr(auth_module, "settings", configured)

    principal = auth_module.get_current_principal(authorization=_jwt_for("user-123", role="admin"), x_api_key=None)
    assert principal.id == "user-123"
    assert principal.role == "admin"


def test_get_current_principal_rejects_garbage_jwt(monkeypatch):
    configured = dataclasses.replace(api.settings, api_key=None, api_rate_limit_per_minute=0)
    monkeypatch.setattr(auth_module, "settings", configured)

    with pytest.raises(HTTPException) as exc_info:
        auth_module.get_current_principal(authorization="Bearer not-a-real-token", x_api_key=None)
    assert exc_info.value.status_code == 401


def test_get_current_principal_falls_back_to_anonymous_when_auth_disabled(monkeypatch):
    configured = dataclasses.replace(api.settings, api_key=None, api_rate_limit_per_minute=0)
    monkeypatch.setattr(auth_module, "settings", configured)

    principal = auth_module.get_current_principal(authorization=None, x_api_key=None)
    assert principal.id == "anonymous"

def test_get_current_principal_enforces_rate_limit(monkeypatch):
    configured = dataclasses.replace(api.settings, api_key=None, api_rate_limit_per_minute=2)
    monkeypatch.setattr(auth_module, "settings", configured)
    import app.rate_limit as rate_limit_module

    monkeypatch.setattr(rate_limit_module, "settings", configured)

    auth_module.get_current_principal(authorization=None, x_api_key=None)
    auth_module.get_current_principal(authorization=None, x_api_key=None)
    with pytest.raises(HTTPException) as exc_info:
        auth_module.get_current_principal(authorization=None, x_api_key=None)
    assert exc_info.value.status_code == 429


def test_get_current_principal_rate_limits_independently_per_user(monkeypatch):
    configured = dataclasses.replace(api.settings, api_key=None, api_rate_limit_per_minute=1)
    monkeypatch.setattr(auth_module, "settings", configured)
    import app.rate_limit as rate_limit_module

    monkeypatch.setattr(rate_limit_module, "settings", configured)

    auth_module.get_current_principal(authorization=_jwt_for("user-alpha"), x_api_key=None)
    # different logged-in user, independent budget - should not raise
    auth_module.get_current_principal(authorization=_jwt_for("user-beta"), x_api_key=None)


# --- Cache key: history fingerprinting (fixes a real cache-collision risk) --


def test_history_fingerprint_is_none_for_empty_history():
    assert query._history_fingerprint([]) is None


def test_history_fingerprint_differs_for_different_histories():
    a = query._history_fingerprint([{"role": "user", "content": "who is Bob?"}])
    b = query._history_fingerprint([{"role": "user", "content": "who is Emily?"}])
    assert a != b


def test_history_fingerprint_stable_for_same_history():
    history = [{"role": "user", "content": "who is Bob?"}, {"role": "assistant", "content": "Bob is..."}]
    assert query._history_fingerprint(history) == query._history_fingerprint(list(history))


def test_ask_cache_key_differs_by_history_fingerprint():
    key_no_history = query.make_cache_key(endpoint="ask", question="q", filenames=[], top_k=5, history_fingerprint=None)
    key_with_history = query.make_cache_key(
        endpoint="ask", question="q", filenames=[], top_k=5, history_fingerprint=query._history_fingerprint([{"role": "user", "content": "x"}])
    )
    assert key_no_history != key_with_history

# --- /search output-PII redaction (closes the /search-vs-/ask guardrail asymmetry) --


def test_agentic_ask_response_model_includes_faithfulness():
    assert "faithfulness" in query.AgenticAskResponse.model_fields


def test_ask_passes_citations_to_remember_qa(monkeypatch):
    from app.schemas import AskRequest, Citation

    disabled_rate_limit = dataclasses.replace(api.settings, api_rate_limit_per_minute=0, api_key=None)
    monkeypatch.setattr(api, "settings", disabled_rate_limit)
    _stub_scope(monkeypatch)

    monkeypatch.setattr(api, "get_qdrant_client", lambda: object())
    monkeypatch.setattr(query, "hybrid_search", lambda *a, **k: [])
    monkeypatch.setattr(query, "rerank", lambda query, chunks, top_k=None: chunks)
    monkeypatch.setattr(query, "rewrite_query", lambda history, question: question)
    monkeypatch.setattr(query, "answer_from_tables", lambda question, filenames=None: None)
    monkeypatch.setattr(query, "get_cached", lambda key: None)
    monkeypatch.setattr(query, "set_cached", lambda key, value: None)

    citation = Citation(filename="paper.pdf", paper_title="T", page_number=3, chunk_id="c1", score=0.9)
    monkeypatch.setattr(
        query, "answer_question", lambda q, chunks, table_answer: ("An answer.", [citation], None, "yes", "some reasoning")
    )

    captured = {}
    monkeypatch.setattr(query, "remember_qa", lambda trace_id, question, answer, citations=None: captured.update(citations=citations))

    query.ask(
        AskRequest(question="What is X?", user_group_id="ug-1", document_group_id="dg-1"),
        principal=Principal(id="test-user", email="", role="user"),
    )

    assert captured["citations"] == [citation.model_dump()]


def test_ask_agentic_response_surfaces_faithfulness_from_agent_result(monkeypatch):
    from app.schemas import AgenticAskRequest

    disabled_rate_limit = dataclasses.replace(api.settings, api_rate_limit_per_minute=0, api_key=None)
    monkeypatch.setattr(api, "settings", disabled_rate_limit)
    _stub_scope(monkeypatch)
    monkeypatch.setattr(query, "get_cached", lambda key: None)
    monkeypatch.setattr(query, "set_cached", lambda key, value: None)
    monkeypatch.setattr(query, "remember_qa", lambda *a, **k: None)
    monkeypatch.setattr(
        query,
        "agentic_ask",
        lambda question, history=None, filenames=None, max_iterations=4, **kwargs: {
            "answer": "A faithful answer.",
            "citations": [],
            "iterations": 1,
            "tool_calls_made": ["search_papers"],
            "faithfulness": "yes",
        },
    )

    response = query.ask_agentic(
        AgenticAskRequest(question="What is X?", user_group_id="ug-1", document_group_id="dg-1"),
        principal=Principal(id="test-user", email="", role="user"),
    )

    assert response.faithfulness == "yes"

def test_ask_records_cost_goodput(monkeypatch):
    from app.schemas import AskRequest

    disabled_rate_limit = dataclasses.replace(api.settings, api_rate_limit_per_minute=0, api_key=None)
    monkeypatch.setattr(api, "settings", disabled_rate_limit)
    _stub_scope(monkeypatch)
    monkeypatch.setattr(api, "get_qdrant_client", lambda: object())
    monkeypatch.setattr(query, "hybrid_search", lambda *a, **k: [])
    monkeypatch.setattr(query, "rerank", lambda query, chunks, top_k=None: chunks)
    monkeypatch.setattr(query, "rewrite_query", lambda history, question: question)
    monkeypatch.setattr(query, "answer_from_tables", lambda question, filenames=None: None)
    monkeypatch.setattr(query, "get_cached", lambda key: None)
    monkeypatch.setattr(query, "set_cached", lambda key, value: None)
    monkeypatch.setattr(query, "answer_question", lambda q, chunks, table_answer: ("An answer.", [], None, "yes", ""))
    monkeypatch.setattr(query, "remember_qa", lambda *a, **k: None)

    reset_calls = []
    cost_calls = []
    monkeypatch.setattr(query, "reset_request_cost", lambda: reset_calls.append(True))
    monkeypatch.setattr(query, "get_request_cost", lambda: 0.003)
    monkeypatch.setattr(query, "record_cost_goodput", lambda endpoint, cost: cost_calls.append((endpoint, cost)))

    query.ask(
        AskRequest(question="What is X?", user_group_id="ug-1", document_group_id="dg-1"),
        principal=Principal(id="test-user", email="", role="user"),
    )

    assert reset_calls == [True]
    assert cost_calls == [("ask", 0.003)]


def test_search_redacts_pii_in_retrieved_chunk_text(monkeypatch):
    from app.retrieval import RetrievedChunk
    from app.schemas import SearchRequest

    disabled_rate_limit = dataclasses.replace(api.settings, api_rate_limit_per_minute=0, api_key=None)
    monkeypatch.setattr(api, "settings", disabled_rate_limit)
    _stub_scope(monkeypatch)

    clean_chunk = RetrievedChunk(
        child_id="c1", parent_id="p1", text="This paper discusses distributed systems.",
        parent_text="", paper_title="T", filename="f.pdf", page_number=1,
        tools=[], technologies=[], strategies=[], score=0.9,
    )
    pii_chunk = RetrievedChunk(
        child_id="c2", parent_id="p1", text="Contact the author at bob@example.com for details.",
        parent_text="", paper_title="T", filename="f.pdf", page_number=2,
        tools=[], technologies=[], strategies=[], score=0.8,
    )

    monkeypatch.setattr(api, "get_qdrant_client", lambda: object())
    monkeypatch.setattr(query, "hybrid_search", lambda *a, **k: [clean_chunk, pii_chunk])
    monkeypatch.setattr(query, "rerank", lambda query, chunks, top_k=None: chunks)
    monkeypatch.setattr(query, "get_cached", lambda key: None)
    monkeypatch.setattr(query, "set_cached", lambda key, value: None)

    response = query.search(
        SearchRequest(query="tell me about the paper", user_group_id="ug-1", document_group_id="dg-1", top_k=5),
        principal=Principal(id="test-user", email="", role="user"),
    )

    texts = [r.text for r in response.results]
    assert "This paper discusses distributed systems." in texts
    assert "bob@example.com" not in " ".join(texts)
    assert query.OUTPUT_PII_FALLBACK_MESSAGE in texts

# --- ACCESS_CONTROL_DESIGN.md sec.5: cache key is namespaced by Document
# Group + content_version instead of caller identity - two callers
# authorized against the same Document Group deliberately SHARE a cache
# entry, since access is already fully gated by the access-control chain
# that runs before every cache lookup. ----------------------------------------


def test_ask_cache_key_excludes_caller_identity_by_design(monkeypatch):
    """Two different principals, both authorized for the same
    Document Group, asking the identical question DO share one cache
    entry now - user_group_id/user_id are deliberately excluded from the
    key (ACCESS_CONTROL_DESIGN.md sec.5), unlike the old user_id-keyed
    design this replaces. Deliberately does NOT mock get_cached/set_cached
    since the real cache is exactly what this needs to exercise."""
    from app.cache import _response_cache
    from app.schemas import AskRequest

    _response_cache.store.clear()

    disabled_rate_limit = dataclasses.replace(api.settings, api_rate_limit_per_minute=0, api_key=None)
    monkeypatch.setattr(api, "settings", disabled_rate_limit)
    _stub_scope(monkeypatch)
    monkeypatch.setattr(api, "get_qdrant_client", lambda: object())
    monkeypatch.setattr(query, "hybrid_search", lambda *a, **k: [])
    monkeypatch.setattr(query, "rerank", lambda query, chunks, top_k=None: chunks)
    monkeypatch.setattr(query, "rewrite_query", lambda history, question: question)
    monkeypatch.setattr(query, "answer_from_tables", lambda question, filenames=None: None)
    monkeypatch.setattr(query, "remember_qa", lambda *a, **k: None)

    call_count = {"n": 0}

    def fake_answer_question(q, chunks, table_answer):
        call_count["n"] += 1
        return (f"answer for caller #{call_count['n']}", [], None, "yes", "")

    monkeypatch.setattr(query, "answer_question", fake_answer_question)

    principal_a = Principal(id="user-a", email="a@example.com", role="user")
    principal_b = Principal(id="user-b", email="b@example.com", role="user")

    response_a = query.ask(
        AskRequest(question="What is X?", user_group_id="ug-1", document_group_id="dg-1"), principal=principal_a
    )
    response_b = query.ask(
        AskRequest(question="What is X?", user_group_id="ug-1", document_group_id="dg-1"), principal=principal_b
    )

    assert call_count["n"] == 1  # the second caller's identical, equally-authorized request hit the cache
    assert response_a.answer == response_b.answer


def test_access_control_chain_runs_before_every_cache_lookup(monkeypatch):
    """ACCESS_CONTROL_DESIGN.md sec.5's "single most important invariant":
    the access-control chain must run before make_cache_key/get_cached on
    both the hit and miss paths - never inferred from or skipped because of
    a cache hit. A caller the chain rejects must never reach the cache,
    even if an identical, cache-populating request from an authorized
    caller ran moments earlier."""
    from app.cache import _response_cache
    from app.document_groups import GroupAccessDenied
    from app.schemas import AskRequest

    _response_cache.store.clear()

    disabled_rate_limit = dataclasses.replace(api.settings, api_rate_limit_per_minute=0, api_key=None)
    monkeypatch.setattr(api, "settings", disabled_rate_limit)
    monkeypatch.setattr(api, "get_qdrant_client", lambda: object())
    monkeypatch.setattr(query, "hybrid_search", lambda *a, **k: [])
    monkeypatch.setattr(query, "rerank", lambda query, chunks, top_k=None: chunks)
    monkeypatch.setattr(query, "rewrite_query", lambda history, question: question)
    monkeypatch.setattr(query, "answer_from_tables", lambda question, filenames=None: None)
    monkeypatch.setattr(query, "answer_question", lambda q, chunks, table_answer: ("An answer.", [], None, "yes", ""))
    monkeypatch.setattr(query, "remember_qa", lambda *a, **k: None)

    # First, an authorized caller populates the cache for this question.
    _stub_scope(monkeypatch)
    query.ask(
        AskRequest(question="What is X?", user_group_id="ug-1", document_group_id="dg-1"),
        principal=Principal(id="user-a", email="a@example.com", role="user"),
    )

    # Then a second caller, denied by the chain, must be rejected outright -
    # never served the first caller's now-cached answer.
    def denied(*a, **k):
        raise GroupAccessDenied("not a member")

    monkeypatch.setattr(query, "resolve_query_scope", denied)

    with pytest.raises(HTTPException) as exc_info:
        query.ask(
            AskRequest(question="What is X?", user_group_id="ug-1", document_group_id="dg-1"),
            principal=Principal(id="user-b", email="b@example.com", role="user"),
        )
    assert exc_info.value.status_code == 403
