"""Request-scoped trace_id propagation via contextvars, so a trace_id set
once at the top of an api.py request handler automatically reaches log
lines emitted from anywhere in the call graph (app/retrieval.py,
app/generation.py, app/openai_client.py, app/tables.py, app/agent.py)
without threading a trace_id parameter through every function signature.

This closes the specific gap api.py's own docstring used to admit: "Log
lines emitted from inside app/retrieval.py, app/generation.py, or
app/openai_client.py are unchanged and do not yet carry trace_id". The
logging Filter in app.logging_config reads trace_id_var and stamps it onto
every LogRecord for the duration this context is bound.
"""
from contextlib import contextmanager
from contextvars import ContextVar, Token

trace_id_var: ContextVar[str | None] = ContextVar("trace_id", default=None)
# Who the request is for. Bound together with the trace id so every OpenAI call
# made while serving the request can be charged to that user's budget
# (app.cost_tracking.record_cost -> app.cost_budget) without threading a user
# parameter through every function between the endpoint and the model call.
user_id_var: ContextVar[str | None] = ContextVar("user_id", default=None)


def set_trace_id(trace_id: str) -> Token:
    return trace_id_var.set(trace_id)


def reset_trace_id(token: Token) -> None:
    trace_id_var.reset(token)


def get_trace_id() -> str | None:
    return trace_id_var.get()


def get_user_id() -> str | None:
    return user_id_var.get()


@contextmanager
def bind_user_id(user_id: str | None):
    """Binds only the acting user (the ingestion worker knows the uploader but
    has no use for a second trace id)."""
    token = user_id_var.set(user_id)
    try:
        yield user_id
    finally:
        user_id_var.reset(token)


@contextmanager
def bind_trace_id(trace_id: str, user_id: str | None = None):
    """Context-manager form for wrapping a block of code with a bound
    trace_id. Safe ONLY when the wrapped block executes as a single,
    uninterrupted synchronous call - which holds for a normal FastAPI
    sync-def request handler (api.py's /search, /ask, /ask/agentic each run
    via one `run_in_threadpool` call for their whole body), but NOT for a
    multi-yield generator consumed via Starlette's StreamingResponse.

    Do NOT use this for a StreamingResponse generator body. Starlette's
    `iterate_in_threadpool` dispatches each `next()` on such a generator
    through `anyio.to_thread.run_sync`, which calls `contextvars.copy_context()`
    fresh for EVERY call - so a token created while setting the var in one
    `next()` call cannot be reset() from a later `next()` call (raises
    "ValueError: Token ... was created in a different Context"), and a value
    set before one yield is simply invisible after it, since each resumption
    runs in its own throwaway copy of the ambient context, not a continuation
    of the previous one's mutations. Use `set_trace_id_for_segment` instead,
    called at the top of the generator AND as the first statement after every
    `yield` (loop bodies, exception handlers, post-loop code)."""
    token = set_trace_id(trace_id)
    user_token = user_id_var.set(user_id) if user_id is not None else None
    try:
        yield trace_id
    finally:
        if user_token is not None:
            user_id_var.reset(user_token)
        reset_trace_id(token)


def set_trace_id_for_segment(trace_id: str, user_id: str | None = None) -> None:
    """Re-establishes trace_id in the CURRENT execution context, with no
    token captured and nothing to reset. Use this instead of `bind_trace_id`
    inside a generator whose `yield` points are dispatched through
    Starlette's `iterate_in_threadpool` (i.e. any StreamingResponse body) -
    see `bind_trace_id`'s docstring for why token-based reset is unsafe
    there. Each `next()` call on such a generator runs inside its own
    disposable copy of the ambient context (discarded by anyio once that
    call returns), so there is nothing to leak or reset: call this once at
    the top of the generator and again as the first statement after every
    `yield`, and every log line in between will carry trace_id correctly."""
    trace_id_var.set(trace_id)
    if user_id is not None:
        user_id_var.set(user_id)
