"""Request-scoped query-session id propagation via contextvars, mirroring
app.trace_context's exact pattern (see that module's docstring for the full
rationale behind why a contextvar rather than a threaded parameter).

app.cost_tracking.record_cost reads this alongside app.trace_context's
trace_id to attribute each persisted CallCost row to the QuerySession it
was made within, without threading a session_id parameter through every
function between a route handler and the OpenAI call sites in
app/openai_client.py.
"""

from contextlib import contextmanager
from contextvars import ContextVar, Token

session_id_var: ContextVar[str | None] = ContextVar("session_id", default=None)


def set_session_id(session_id: str) -> Token:
    return session_id_var.set(session_id)


def reset_session_id(token: Token) -> None:
    session_id_var.reset(token)


def get_session_id() -> str | None:
    return session_id_var.get()


@contextmanager
def bind_session_id(session_id: str):
    """Context-manager form for wrapping a block of code with a bound
    session_id. Safe ONLY when the wrapped block executes as a single,
    uninterrupted synchronous call - see app.trace_context.bind_trace_id's
    docstring for the exact hazard this avoids (a StreamingResponse
    generator's yields are dispatched through a freshly copied context on
    every resumption, so a token created before one yield can't be reset()
    after a later one). Use set_session_id_for_segment instead inside a
    generator body.
    """
    token = set_session_id(session_id)
    try:
        yield session_id
    finally:
        reset_session_id(token)


def set_session_id_for_segment(session_id: str) -> None:
    """Re-establishes session_id in the CURRENT execution context, with no
    token captured and nothing to reset - see
    app.trace_context.set_trace_id_for_segment's docstring for when and why
    to use this instead of bind_session_id.
    """
    session_id_var.set(session_id)
