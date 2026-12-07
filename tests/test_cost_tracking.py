from app import cost_tracking
from app.models import CallCost
from app.session_context import bind_session_id
from app.trace_context import bind_trace_id
from tests.conftest import reset_app_db


def test_record_cost_computes_from_pricing_table():
    cost = cost_tracking.record_cost("entity_extraction", "gpt-4o-mini-2024-07-18", prompt_tokens=1000, completion_tokens=1000)
    input_price, output_price = cost_tracking.MODEL_PRICING_PER_1K_TOKENS["gpt-4o-mini"]
    assert cost == input_price + output_price


def test_record_cost_matches_by_prefix_for_dated_model_snapshots():
    cost = cost_tracking.record_cost("generation", "gpt-3.5-turbo-0125", prompt_tokens=1000, completion_tokens=0)
    input_price, _ = cost_tracking.MODEL_PRICING_PER_1K_TOKENS["gpt-3.5-turbo"]
    assert cost == input_price


def test_record_cost_returns_zero_for_unknown_model():
    cost = cost_tracking.record_cost("generation", "some-unlisted-model", prompt_tokens=1000, completion_tokens=1000)
    assert cost == 0.0


def test_embedding_calls_have_no_output_cost():
    cost = cost_tracking.record_cost("embedding", "text-embedding-3-small", prompt_tokens=1000, completion_tokens=0)
    input_price, output_price = cost_tracking.MODEL_PRICING_PER_1K_TOKENS["text-embedding-3-small"]
    assert output_price == 0.0
    assert cost == input_price


def test_request_cost_accumulates_within_a_reset_bucket():
    cost_tracking.reset_request_cost()
    assert cost_tracking.get_request_cost() == 0.0

    cost_tracking.record_cost("generation", "gpt-4o-mini-2024-07-18", prompt_tokens=1000, completion_tokens=0)
    cost_tracking.record_cost("entity_extraction", "gpt-4o-mini-2024-07-18", prompt_tokens=1000, completion_tokens=0)

    input_price, _ = cost_tracking.MODEL_PRICING_PER_1K_TOKENS["gpt-4o-mini"]
    assert cost_tracking.get_request_cost() == input_price * 2


def test_request_cost_resets_between_requests():
    cost_tracking.reset_request_cost()
    cost_tracking.record_cost("generation", "gpt-4o-mini-2024-07-18", prompt_tokens=1000, completion_tokens=0)
    assert cost_tracking.get_request_cost() > 0.0

    cost_tracking.reset_request_cost()
    assert cost_tracking.get_request_cost() == 0.0


def test_get_request_cost_is_zero_when_never_reset():
    """Simulates /ask/stream, which deliberately never calls
    reset_request_cost (see app.cost_tracking's module docstring) - the
    ContextVar's default is None, so accumulation is a no-op rather than an
    error, and get_request_cost reports 0 rather than raising."""
    import contextvars

    ctx = contextvars.copy_context()

    def _in_fresh_context():
        return cost_tracking.get_request_cost()

    assert ctx.run(_in_fresh_context) == 0.0


# --- Durable per-call persistence (Phase 3: CallCost rows, as opposed to the
# # in-memory/Prometheus-only tracking above) -----------------------------


def _call_costs():
    from app.db import get_session

    with get_session() as session:
        rows = session.query(CallCost).all()
        for row in rows:
            session.expunge(row)
        return rows


def test_record_cost_does_not_persist_without_a_bound_trace_id():
    """No request-scoped trace_id means nothing to attribute the call to -
    see _persist_call_cost's docstring/comment for why this is a deliberate
    skip, not a bug."""
    reset_app_db()
    cost_tracking.record_cost("generation", "gpt-4o-mini-2024-07-18", prompt_tokens=100, completion_tokens=50)
    assert _call_costs() == []


def test_record_cost_persists_a_call_cost_row_when_trace_id_is_bound():
    reset_app_db()
    with bind_trace_id("trace-abc"):
        cost_tracking.record_cost("generation", "gpt-4o-mini-2024-07-18", prompt_tokens=100, completion_tokens=50)

    rows = _call_costs()
    assert len(rows) == 1
    assert rows[0].trace_id == "trace-abc"
    assert rows[0].session_id is None
    assert rows[0].prompt_tokens == 100
    assert rows[0].completion_tokens == 50
    assert rows[0].cost_usd > 0


def test_record_cost_attributes_to_the_bound_session_id_too():
    from app.query_sessions import create_session

    reset_app_db()
    # call_costs.session_id is a real FK to query_sessions, so bind a real one.
    session_id = create_session("user-1").id
    with bind_trace_id("trace-abc"), bind_session_id(session_id):
        cost_tracking.record_cost("generation", "gpt-4o-mini-2024-07-18", prompt_tokens=100, completion_tokens=50)

    rows = _call_costs()
    assert rows[0].session_id == session_id


def test_record_cost_persists_even_for_an_unknown_model_at_zero_cost():
    reset_app_db()
    with bind_trace_id("trace-unknown"):
        cost_tracking.record_cost("generation", "some-unlisted-model", prompt_tokens=100, completion_tokens=50)

    rows = _call_costs()
    assert len(rows) == 1
    assert rows[0].cost_usd == 0.0
    assert rows[0].prompt_tokens == 100


def test_record_cost_persists_multiple_calls_under_the_same_trace():
    reset_app_db()
    with bind_trace_id("trace-multi"):
        cost_tracking.record_cost("query_rewrite", "gpt-4o-mini-2024-07-18", prompt_tokens=50, completion_tokens=100)
        cost_tracking.record_cost("generation", "gpt-4o-mini-2024-07-18", prompt_tokens=200, completion_tokens=100)

    rows = _call_costs()
    assert len(rows) == 2
    assert {row.call_type for row in rows} == {"query_rewrite", "generation"}


def test_record_cost_does_not_raise_when_persistence_fails(monkeypatch, caplog):
    """Regression test: _persist_call_cost runs AFTER a real OpenAI call
    has already succeeded (see app.openai_client._timed_call) - a
    transient DB failure while logging that call's cost must never
    propagate and discard an already-successful, already-billed response."""
    import logging

    def _raising_get_session():
        raise RuntimeError("simulated database is locked")

    monkeypatch.setattr(cost_tracking, "get_session", _raising_get_session)

    with bind_trace_id("trace-persistence-fails"):
        with caplog.at_level(logging.ERROR, logger="app.cost_tracking"):
            cost = cost_tracking.record_cost(
                "generation", "gpt-4o-mini-2024-07-18", prompt_tokens=100, completion_tokens=50
            )

    assert cost > 0.0
    assert any(r.message == "call_cost_persistence_failed" for r in caplog.records)
