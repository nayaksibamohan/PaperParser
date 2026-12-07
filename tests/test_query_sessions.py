from app.models import CallCost
from app.query_sessions import (
    add_message,
    create_session,
    get_session_by_id,
    get_session_cost,
    get_trace_cost,
    get_trace_owner,
    list_messages,
    list_sessions,
    set_title_if_unset,
)
from tests.conftest import reset_app_db

def _use_tmp_db():
    reset_app_db()

def test_create_session_and_get_by_id_round_trip():
    _use_tmp_db()
    created = create_session("user-a", title="My session")

    fetched = get_session_by_id(created.id)

    assert fetched is not None
    assert fetched.owner_user_id == "user-a"
    assert fetched.title == "My session"

def test_list_sessions_scopes_to_owner():
    _use_tmp_db()
    create_session("user-a", title="a1")
    create_session("user-a", title="a2")
    create_session("user-b", title="b1")

    sessions_a = list_sessions("user-a")

    assert {s.title for s in sessions_a} == {"a1", "a2"}

def test_list_sessions_orders_by_most_recently_updated():
    _use_tmp_db()
    first = create_session("user-a", title="first")
    second = create_session("user-a", title="second")

    add_message(first.id, "user", "a later message on the first session")

    ordered = list_sessions("user-a")
    assert ordered[0].id == first.id
    assert ordered[1].id == second.id

def test_set_title_if_unset_only_sets_once():
    _use_tmp_db()
    session = create_session("user-a")

    set_title_if_unset(session.id, "first question")
    set_title_if_unset(session.id, "should not overwrite")

    refreshed = get_session_by_id(session.id)
    assert refreshed.title == "first question"

def test_set_title_if_unset_truncates_long_titles():
    _use_tmp_db()
    session = create_session("user-a")

    set_title_if_unset(session.id, "x" * 500)

    refreshed = get_session_by_id(session.id)
    assert len(refreshed.title) == 200

def test_add_message_and_list_messages_preserve_order():
    _use_tmp_db()
    session = create_session("user-a")

    add_message(session.id, "user", "What is X?", trace_id="trace-1")
    add_message(session.id, "assistant", "X is a distributed database.", trace_id="trace-1")

    messages = list_messages(session.id)
    assert [(m.role, m.content) for m in messages] == [
        ("user", "What is X?"),
        ("assistant", "X is a distributed database."),
    ]
    assert all(m.trace_id == "trace-1" for m in messages)

def _insert_call_cost(session_id, trace_id, call_type, model, prompt_tokens, completion_tokens, cost_usd):
    from app.db import get_session as get_db_session

    with get_db_session() as db_session:
        db_session.add(
            CallCost(
                trace_id=trace_id,
                session_id=session_id,
                call_type=call_type,
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=cost_usd,
            )
        )

def test_get_session_cost_sums_across_multiple_calls_and_traces():
    _use_tmp_db()
    session = create_session("user-a")

    _insert_call_cost(session.id, "trace-1", "query_rewrite", "gpt-4o-mini", 100, 20, 0.001)
    _insert_call_cost(session.id, "trace-1", "generation", "gpt-4o-mini", 500, 200, 0.01)
    _insert_call_cost(session.id, "trace-2", "generation", "gpt-4o-mini", 300, 100, 0.005)

    cost = get_session_cost(session.id)

    assert cost["prompt_tokens"] == 900
    assert cost["completion_tokens"] == 320
    assert cost["cost_usd"] == 0.016
    assert len(cost["calls"]) == 3

def test_get_trace_cost_only_includes_that_trace():
    _use_tmp_db()
    session = create_session("user-a")

    _insert_call_cost(session.id, "trace-1", "generation", "gpt-4o-mini", 500, 200, 0.01)
    _insert_call_cost(session.id, "trace-2", "generation", "gpt-4o-mini", 300, 100, 0.005)

    cost = get_trace_cost("trace-1")

    assert cost["prompt_tokens"] == 500
    assert cost["completion_tokens"] == 200
    assert cost["cost_usd"] == 0.01
    assert len(cost["calls"]) == 1

def test_get_trace_owner_returns_session_owner():
    _use_tmp_db()
    session = create_session("user-a")
    _insert_call_cost(session.id, "trace-1", "generation", "gpt-4o-mini", 500, 200, 0.01)

    assert get_trace_owner("trace-1") == "user-a"

def test_get_trace_owner_returns_none_for_a_trace_with_no_session():
    _use_tmp_db()
    _insert_call_cost(None, "trace-standalone", "generation", "gpt-4o-mini", 500, 200, 0.01)

    assert get_trace_owner("trace-standalone") is None

def test_get_trace_owner_returns_none_for_unknown_trace():
    _use_tmp_db()
    assert get_trace_owner("never-seen-trace") is None

def test_get_trace_owner_falls_back_to_query_message_when_no_call_cost_rows():
    """Regression test: a turn answered from ask()'s exact-match cache
    makes no OpenAI calls at all, so it has zero CallCost rows - but it
    still has a real QueryMessage row (post_session_message persists both
    turns unconditionally), which must be enough to derive ownership from."""
    _use_tmp_db()
    session = create_session("user-a")
    add_message(session.id, "user", "What is X?", trace_id="trace-cache-hit")
    add_message(session.id, "assistant", "X is a distributed database.", trace_id="trace-cache-hit")

    assert get_trace_owner("trace-cache-hit") == "user-a"

def test_set_title_if_unset_is_race_safe_under_concurrent_first_messages():
    """Regression test: two concurrent first messages in the same session
    used to non-atomically overwrite each other's title depending on
    commit order. The fix (a single UPDATE...WHERE TITLE IS NULL) means
    exactly one of the two titles deterministically wins and is never
    overwritten afterward."""
    import threading

    _use_tmp_db()
    session = create_session("user-a")
    barrier = threading.Barrier(2)

    def set_title(title):
        barrier.wait()
        set_title_if_unset(session.id, title)

    threads = [threading.Thread(target=set_title, args=(title,)) for title in ("Q1", "Q2")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    refreshed = get_session_by_id(session.id)
    assert refreshed.title in ("Q1", "Q2")

    set_title_if_unset(session.id, "Q3")
    assert get_session_by_id(session.id).title == refreshed.title
