from app import session_context


def test_get_session_id_defaults_to_none():
    assert session_context.get_session_id() is None


def test_set_and_reset_session_id():
    token = session_context.set_session_id("session-abc")
    assert session_context.get_session_id() == "session-abc"
    session_context.reset_session_id(token)
    assert session_context.get_session_id() is None


def test_bind_session_id_context_manager_resets_on_exit():
    with session_context.bind_session_id("session-xyz"):
        assert session_context.get_session_id() == "session-xyz"
    assert session_context.get_session_id() is None


def test_bind_session_id_resets_even_on_exception():
    try:
        with session_context.bind_session_id("session-boom"):
            assert session_context.get_session_id() == "session-boom"
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert session_context.get_session_id() is None


def test_nested_bind_restores_outer_session_id():
    with session_context.bind_session_id("outer"):
        with session_context.bind_session_id("inner"):
            assert session_context.get_session_id() == "inner"
        assert session_context.get_session_id() == "outer"
    assert session_context.get_session_id() is None


def test_set_session_id_for_segment_sets_without_a_resettable_token():
    session_context.set_session_id_for_segment("segment-session")
    assert session_context.get_session_id() == "segment-session"
    # cleanup so this doesn't leak into later tests in the same process
    session_context.session_id_var.set(None)
